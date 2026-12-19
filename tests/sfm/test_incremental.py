import json
from dataclasses import replace

import numpy as np
import pycolmap
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from romav2.sfm.colmap import reconstruct
from romav2.sfm.priors import Priors


@pytest.mark.parametrize("stall", [None, "before_ba", "missing_landmarks"])
def test_incremental_registration_uses_only_existing_map_and_keeps_metric_units(
    tmp_path,
    monkeypatch,
    stall,
):
    if stall:
        from romav2.sfm import incremental, metric_ba

        localize = incremental._localize
        adjust = metric_ba.adjust
        refined = []

        def localize_after_refinement(model, *args):
            if stall == "missing_landmarks" and model.num_reg_images() == 6:
                return None, {"status": "insufficient_tracks"}
            if (
                stall == "before_ba"
                and model.num_reg_images() >= 3
                and not any(model is m for m in refined)
            ):
                return None, {"status": "stalled_before_map_refinement"}
            return localize(model, *args)

        def mark_refined(model, *args, **kwargs):
            accepted = adjust(model, *args, **kwargs)
            if accepted:
                refined.append(model)
            return accepted

        monkeypatch.setattr(incremental, "_localize", localize_after_refinement)
        monkeypatch.setattr(metric_ba, "adjust", mark_refined)

    images = tmp_path / "images"
    images.mkdir()
    names = [f"{i}.png" for i in range(8)]
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-0.65, -0.75, 4], [0.65, 0.75, 6], (180, 3))
    camera = np.array([510, 500, 320, 240])
    coords, poses = {}, {}
    for i, name in enumerate(names):
        Image.new("RGB", (640, 480)).save(images / name)
        pose = np.eye(4)
        pose[:3, 3] = [0.34 * (i - 3), 0.035 * (i % 2), 0]
        local = xyz - pose[:3, 3]
        coords[name] = local[:, :2] / local[:, 2:] * camera[:2] + camera[2:]
        pose[1, 3] += 0.006 * (-1) ** i
        poses[name] = pose

    def matcher(a, b):
        if b.name == names[-1]:
            return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
        return coords[a.name], coords[b.name], np.ones(len(xyz))

    pairs = [(n, m) for i, n in enumerate(names) for m in names[i + 1 : i + 3]]
    estimates = []
    for scale in (1, 2):
        output = tmp_path / f"out-{scale}"
        scaled = {name: pose.copy() for name, pose in poses.items()}
        for pose in scaled.values():
            pose[:3, 3] *= scale
        reconstruct(
            images,
            output,
            names,
            pairs,
            matcher,
            priors=Priors(dict.fromkeys(names, camera), scaled, 0.02 * scale, 1),
            use_intrinsics_prior=True,
            fix_intrinsics=True,
            incremental_prior=True,
            prior_iterations=1,
            num_threads=1,
            seed=5,
        )
        report = json.loads((output / "incremental_registration.json").read_text())
        if stall == "missing_landmarks":
            bridge = report["frames"][report["order"][-1]]
            assert report["landmark_registered"] == 6
            assert len(bridge["held_support_by_reference"]) >= 2
            assert bridge["held_inliers"] >= 12
        if stall == "before_ba":
            first_round = report["seed_attempts"][0]["map_refinement"][0]
            assert first_round["before"] == 3
            assert first_round["after"] == len(names) - 1
            assert first_round["accepted"]
        order = report["order"]
        model = pycolmap.Reconstruction(str(output / "sparse/0"))
        assert (
            set(order)
            == {im.name for im in model.images.values() if im.has_pose}
            == set(names[:-1])
        )
        assert report["frames"][names[-1]]["status"] != "registered"
        assert set(report["frames"][order[2]]["references"]) <= set(order[:2])
        for j, name in enumerate(order[2:], 2):
            detail = report["frames"][name]
            assert detail["status"] == "registered"
            assert set(detail["references"]) <= set(order[:j])
            assert detail["held_inliers"] >= 3
            if detail["source"] != "multireference_epipolar":
                assert detail["evaluations"] >= 1
        assert any(
            set(report["frames"][name]["references"]).isdisjoint(order[:2])
            for name in order[2:]
        )
        assert (
            json.loads((output / "sparse/0/prior_refinement.json").read_text())[
                "alignment_scale"
            ]
            == 1
        )
        estimates.append(
            np.stack(
                [model.find_image_with_name(n).projection_center() for n in names[:-1]]
            )
        )
    np.testing.assert_allclose(estimates[1], 2 * estimates[0], atol=2e-4)


def test_pose_only_ba_corrects_metric_pose_and_rejects_inconsistent_geometry(
    monkeypatch,
):
    from types import SimpleNamespace

    from romav2.sfm.incremental import _localize
    from romav2.sfm.options import PipelineOptions

    camera = pycolmap.Camera(
        model="PINHOLE", width=640, height=480, params=[500, 500, 320, 240]
    )
    rng = np.random.default_rng(3)
    points = rng.uniform([-1.5, -1, 3], [1.5, 1, 6], (200, 3))
    xyz = [SimpleNamespace(xyz=p) for p in points]
    model = SimpleNamespace(point3D=xyz.__getitem__)
    query = SimpleNamespace(camera=camera, image_id=7)
    pixels = camera.img_from_cam(points)
    edges = [(i, i, p) for i, p in enumerate(pixels)]
    start = pycolmap.Rigid3d(
        pycolmap.Rotation3d(np.array([0.008, 0, 0])), np.array([0.02, 0.01, 0.005])
    )
    priors = SimpleNamespace(position_sigma=0.05, rotation_sigma_deg=3)
    options = PipelineOptions()
    result, detail = _localize(model, query, edges, start, priors, options)
    assert detail["status"] == "registered"
    pose, _ = result
    assert pose.rotation.angle() < start.rotation.angle()
    assert np.linalg.norm(pose.inverse().translation) < np.linalg.norm(
        start.inverse().translation
    )

    # The solver must still consider the other start when a PnP fit is rejected.
    from romav2.sfm import incremental

    least_squares = incremental.least_squares

    def failed_pnp_fit(residual, initial, **kwargs):
        if np.linalg.norm(initial) > 0:
            return SimpleNamespace(x=np.full(6, np.nan), nfev=1)
        return least_squares(residual, initial, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(incremental, "least_squares", failed_pnp_fit)
        result, detail = _localize(model, query, edges, start, priors, options)
    assert result is not None
    assert detail["selected_start"] == "initial_pose"
    assert detail["trials"]["pnp"]["status"] == "nonfinite_pose"
    np.testing.assert_allclose(
        detail["ba_start_camera_to_world"], start.inverse().matrix()
    )

    # Shuffle associations within the held-out pixels, preserving the image split.
    _, groups = np.unique(np.floor(pixels / 48), axis=0, return_inverse=True)
    held_tiles = np.random.default_rng(query.image_id).permutation(groups.max() + 1)[
        ::4
    ]
    held = np.flatnonzero(np.isin(groups, held_tiles))
    for i, j in zip(held, np.roll(held, 1)):
        edges[i] = (i, i, pixels[j])
    rejected, detail = _localize(model, query, edges, start, priors, options)
    assert rejected is None and detail["status"] == "pose_validation_failed"


def test_incremental_pose_refinement_falls_back_when_it_loses_a_view(
    tmp_path, monkeypatch
):
    from romav2.sfm import pose_graph

    images = tmp_path / "images"
    images.mkdir()
    names = [f"{i}.png" for i in range(6)]
    points = np.random.default_rng(7).uniform([-1, -1, 4], [1, 1, 7], (150, 3))
    camera = np.array([510, 500, 320, 240])
    poses, pixels = {}, {}
    for i, name in enumerate(names):
        Image.new("RGB", (640, 480)).save(images / name)
        pose = np.eye(4)
        pose[:3, 3] = [0.35 * (i - 2), 0.04 * (i % 2), 0]
        local = points - pose[:3, 3]
        pixels[name] = local[:, :2] / local[:, 2:] * camera[:2] + camera[2:]
        poses[name] = pose

    def matcher(a, b):
        return pixels[a.name], pixels[b.name], np.ones(len(points))

    def regress_one_view(path, pairs, ids, priors, options):
        changed = priors.poses[names[-1]].copy()
        changed[:3, :3] = Rotation.from_rotvec([0.6, 0, 0]).as_matrix()
        return replace(priors, poses={**priors.poses, names[-1]: changed}), {
            "status": "refined"
        }

    monkeypatch.setattr(pose_graph, "refine_pose_graph", regress_one_view)
    output = tmp_path / "output"
    summary = reconstruct(
        images,
        output,
        names,
        [(name, other) for i, name in enumerate(names) for other in names[i + 1 :]],
        matcher,
        priors=Priors(dict.fromkeys(names, camera), poses, 0.05, 3),
        use_intrinsics_prior=True,
        fix_intrinsics=True,
        incremental_prior=True,
        refine_initial_pose="graph",
        prior_iterations=1,
        num_threads=1,
    )
    report = json.loads((output / "initial_pose_refinement.json").read_text())
    assert report["status"] == "kept_input_poses"
    assert report["initial_map_largest_component"] == {
        "refined_poses": 5,
        "input_poses": 6,
    }
    registration = json.loads((output / "incremental_registration.json").read_text())
    assert set(registration["order"]) == set(names)
    assert summary["models"][0]["registered_images"] == len(names)
    with pycolmap.Database.open(str(output / "database.db")) as db:
        ids = {image.name: image.image_id for image in db.read_all_images()}
        inliers = db.read_two_view_geometry(
            ids[names[0]], ids[names[-1]]
        ).inlier_matches
    assert len(inliers) == summary["verified_inliers"][f"{names[0]} {names[-1]}"] > 100


def test_pose_holdout_balances_sparse_tiles_without_splitting_them():
    from romav2.sfm.incremental import _pose_train_mask

    order = np.random.default_rng(9).permutation(8)
    tile_counts = np.full(8, 10)
    tile_counts[order[::4]] = 1
    tiles = np.repeat(np.arange(8), tile_counts)
    xy = np.column_stack((48 * tiles + 1, np.ones(len(tiles))))
    train = _pose_train_mask(xy, seed=9)
    assert (~train).sum() == 12
    assert not set(tiles[train]) & set(tiles[~train])


def test_local_warp_requires_nearby_verified_samples():
    from romav2.sfm.incremental import _transfer_pixels

    samples = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [100, 100]])
    mapped = samples @ np.array([[1, 0.2], [-0.1, 1]]) + [4, 2]
    xy = np.array([[4, 6], [60, 60], [-1, 3]])
    uv, valid = _transfer_pixels(samples, mapped, xy)
    assert valid.tolist() == [True, False, False]
    back, valid = _transfer_pixels(mapped, samples, uv[:1])
    assert valid.all()
    np.testing.assert_allclose(back, xy[:1])


def test_seed_repeat_support_only_counts_triangulatable_landmarks():
    from types import SimpleNamespace

    from romav2.sfm.incremental import _rank_seeds

    camera = pycolmap.Camera(
        model="PINHOLE", width=640, height=480, params=[520, 500, 320, 240]
    )
    names = {1: "a", 2: "b", 3: "q"}
    poses = {}
    points = np.random.default_rng(24).uniform([-1, -0.6, 3], [1, 0.6, 5], (64, 3))
    points[32:48, 2] *= -1
    pixels = {}
    for i, name in names.items():
        pose = np.eye(4)
        pose[0, 3] = 0.4 * (i - 1)
        poses[name] = pose
        local = points - pose[:3, 3]
        pixels[i] = local[:, :2] / local[:, 2:] * camera.params[:2] + camera.params[2:]
    # These front-facing correspondences violate the seed epipolar geometry.
    pixels[2][48:, 1] += 60
    cache = SimpleNamespace(
        images={i: SimpleNamespace(camera_id=1) for i in names}, cameras={1: camera}
    )
    pairs = np.tile(np.arange(len(points))[:, None], 2)
    priors = Priors({}, poses)
    for repeated, expected in ((pairs[32:48], 0), (pairs[48:], 0), (pairs[:16], 16)):
        links = {1: {2: pairs, 3: repeated}, 2: {1: pairs}, 3: {1: repeated}}
        ranked = _rank_seeds(links, priors, names, cache, pixels, 1.5, 4, None)
        seed = next(item for item in ranked if item[-2:] == (1, 2))
        assert seed[1:3] == (expected, 32)


def test_stalled_map_can_retry_a_different_interior_seed_once():
    from romav2.sfm.incremental import _restart_seeds

    interior = (False, 20, 40, 1, 2)
    boundary = (False, 15, 30, 2, 4)
    distant = (False, 25, 50, 4, 5)
    registered = {1, 2, 3}
    candidates = [distant, interior, boundary]
    assert _restart_seeds(candidates, registered, interior) == [
        interior,
        boundary,
        distant,
    ]
    assert _restart_seeds(candidates, registered, boundary) == [boundary, distant]
    # Do not resurrect a seed that has already been tried.
    assert _restart_seeds([distant, boundary], registered, interior) == [
        boundary,
        distant,
    ]


def test_post_ba_retry_freezes_map_and_uses_original_prior(tmp_path, monkeypatch):
    from itertools import combinations

    from romav2.sfm import incremental

    images = tmp_path / "images"
    images.mkdir()
    names = [f"{i}.png" for i in range(6)]
    k = np.array([510, 500, 320, 240])
    points = np.random.default_rng(20).uniform([-1, -1, 4], [1, 1, 6], (150, 3))
    poses, pixels = {}, {}
    for i, name in enumerate(names):
        Image.new("RGB", (640, 480)).save(images / name)
        pose = np.eye(4)
        pose[0, 3] = 0.25 * (i - 2)
        local = points - pose[:3, 3]
        pixels[name] = local[:, :2] / local[:, 2:] * k[:2] + k[2:]
        poses[name] = pose
    # The last camera can only see the omitted view. It must not use a
    # newly recovered camera as a reference in the same frozen pass.
    pairs = [*combinations(names[:5], 2), (names[4], names[5])]
    priors = Priors(dict.fromkeys(names, k), poses)
    rank = incremental._rank_seeds
    grow = incremental._grow

    def fixed_seed(links, initial, mapping, *args):
        seeds = rank(links, initial, mapping, *args)
        return [s for s in seeds if {mapping[i] for i in s[-2:]} == set(names[:2])]

    def displaced_start(
        model,
        manager,
        tr,
        tri,
        seed,
        links,
        xy,
        mapping,
        initial,
        priors,
        options,
        **kwargs,
    ):
        # Simulate a graph initialization outside the 4-sigma position gate.
        bad = initial.poses[names[4]].copy()
        bad[0, 3] += 0.25
        initial = replace(initial, poses={**initial.poses, names[4]: bad})
        return grow(
            model,
            manager,
            tr,
            tri,
            seed,
            links,
            xy,
            mapping,
            initial,
            priors,
            options,
            **kwargs,
        )

    monkeypatch.setattr(incremental, "_rank_seeds", fixed_seed)
    monkeypatch.setattr(incremental, "_grow", displaced_start)

    def run(label, **kwargs):
        out = tmp_path / label
        result = reconstruct(
            images,
            out,
            names,
            pairs,
            lambda a, b: (pixels[a.name], pixels[b.name], np.ones(len(points))),
            priors=priors,
            use_intrinsics_prior=True,
            fix_intrinsics=True,
            incremental_prior=True,
            recover_stalled=False,
            num_threads=1,
            prior_iterations=1,
            **kwargs,
        )
        model = pycolmap.Reconstruction(str(out / "sparse/0"))
        reg = json.loads((out / "incremental_registration.json").read_text())
        refinement = json.loads((out / "sparse/0/prior_refinement.json").read_text())
        assert result["models"][0]["registered_images"] == len(reg["order"])
        assert refinement["registered_component_sizes"] == [model.num_reg_images()]
        assert reg.get("post_ba_retry") == refinement.get("post_ba_retry")
        return model, reg

    baseline, original = run("disabled", post_ba_retry=False)
    assert "post_ba_retry" not in original
    assert set(original["order"]) == set(names[:4])
    direct = original["frames"][names[4]]["direct_attempt"]
    assert direct["pnp_inliers"] > 100
    assert direct["status"] == "outside_pose_gate"
    assert direct["pnp_rejection"]["center_delta_m"] > 0.2

    model, reg = run("enabled")
    assert reg["post_ba_retry"] == {"before": 4, "after": 5, "recovered": [names[4]]}
    assert reg["order"] == [*original["order"], names[4]]
    assert reg["frames"][names[5]]["status"] == "no_registered_references"
    detail = reg["frames"][names[4]]
    assert detail["before_retry"] == original["frames"][names[4]]
    assert detail["map_links"] >= 3 and detail["held_inliers"] >= 3
    np.testing.assert_allclose(detail["initial_camera_to_world"], poses[names[4]][:3])
    np.testing.assert_allclose(
        model.find_image_with_name(names[4]).projection_center(),
        poses[names[4]][:3, 3],
        atol=1e-3,
    )
    assert model.num_points3D() == baseline.num_points3D()
    for key, point in baseline.points3D.items():
        np.testing.assert_array_equal(model.point3D(key).xyz, point.xyz)
    for i in baseline.reg_image_ids():
        np.testing.assert_array_equal(
            model.image(i).cam_from_world().matrix(),
            baseline.image(i).cam_from_world().matrix(),
        )


def test_frozen_retry_rejects_warp_only_support(monkeypatch):
    from types import SimpleNamespace

    from romav2.sfm import incremental

    # An interpolated keypoint can have an index but no verified association.
    direct = [(i, i, None) for i in range(3)]
    interpolated = [(i, i, None) for i in range(3, 30)]
    model = SimpleNamespace(image=lambda _: SimpleNamespace(name="query"))
    priors = SimpleNamespace(cam_from_world=lambda _: pycolmap.Rigid3d())
    monkeypatch.setattr(incremental, "_map_observations", lambda *args: direct)
    monkeypatch.setattr(
        incremental,
        "_visual_pose",
        lambda *args: ((pycolmap.Rigid3d(), direct[:2] + interpolated), {}),
    )
    pose, keep, detail = incremental._frozen_pose(
        model, 1, [2], {}, {}, priors, None, None
    )
    assert pose is None and not keep
    assert detail == {"status": "insufficient_map_support", "map_links": 2}
