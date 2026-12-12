import json

import numpy as np
import pycolmap
import pytest
from PIL import Image

from romav2.sfm.colmap import reconstruct
from romav2.sfm.early_depth import fill_missing_endpoint, weak_points
from romav2.sfm.incremental import InsufficientRegistrationGeometry
from romav2.sfm.priors import Priors
from romav2.sfm.tracks import track_component_sizes


def test_only_replace_unstable_endpoint():
    z = np.array([[2.0, 2.0]] * 4)
    spread = np.array([[0.0, 0.0], [0.0, 0.2], [0.2, 0.2], [0.0, 0.2]])
    pred = np.array([[2.1, 2.1], [2.1, 2.04], [2.0, 2.0], [2.0, 3.0]])
    out = fill_missing_endpoint(z, spread, pred, spread * 0)
    np.testing.assert_allclose(
        out, [[2.0, 2.0], [2.0, 2.04], [np.nan, np.nan], [2.0, np.nan]]
    )
    origins = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]])
    rays = np.broadcast_to([[0.0, 0.0, 1.0], [-0.005, 0.0, 1.0]], (4, 2, 3)).copy()
    rays[3, 1, 0] = -0.1
    xyz, valid = weak_points(
        origins, rays, np.array([[2.0, 2.0], [2.0, 3.0], [0.0, 0.0], [2.0, 2.0]]), 1.5
    )
    assert valid.tolist() == [True, False, False, False]
    np.testing.assert_allclose(xyz[0], [0.0, 0.0, 2.0])


@pytest.mark.parametrize("supply", ["valid", "rescue", "missing", "bad"])
def test_weak_seed_survives_final_filter_only_with_metric_support(tmp_path, supply):
    images = tmp_path / "images"
    depth = tmp_path / "depth"
    images.mkdir()
    depth.mkdir()
    names = [f"{i}.png" for i in range(4)]
    poses, coords = {}, {}
    x, y = np.meshgrid(np.arange(100, 550, 40), np.arange(80, 411, 40))
    k = np.array([500.0, 500.0, 320.0, 240.0])
    for i, n in enumerate(names):
        Image.new("RGB", (640, 480)).save(images / n)
        poses[n] = np.eye(4)
        poses[n][0, 3] = i * 0.01
        coords[n] = np.column_stack((x.ravel() - i * 2.5, y.ravel())).astype(float)
        np.save(
            depth / f"{n}.npy",
            np.full(
                (120, 160), 2.0 if supply in ("valid", "rescue") else np.nan, np.float32
            ),
        )

    def match(a, b):
        return coords[a.name], coords[b.name], np.ones(x.size)

    def run():
        reconstruct(
            images,
            tmp_path / "out",
            names,
            [(n, m) for i, n in enumerate(names) for m in names[i + 1 :]],
            match,
            priors=Priors(dict.fromkeys(names, k), poses, 0.02, 1),
            use_intrinsics_prior=True,
            fix_intrinsics=True,
            incremental_prior=True,
            early_depth_priors=depth if supply != "missing" else None,
            early_depth_mode="rescue" if supply == "rescue" else "all",
            prior_iterations=1,
            num_threads=1,
            seed=5,
        )

    if supply not in ("valid", "rescue"):
        with pytest.raises(InsufficientRegistrationGeometry):
            run()
        return
    run()
    model = pycolmap.Reconstruction(str(tmp_path / "out/sparse/0"))
    assert track_component_sizes(model) == [4]
    assert model.num_points3D() >= 16
    assert model.compute_mean_reprojection_error() < 0.05
    info = json.loads((tmp_path / "out/sparse/0/prior_refinement.json").read_text())
    assert info["weak_points_restored"] > 0


def test_depth_pnp_without_query_depth_and_reverse_seed_gate(tmp_path):
    from types import SimpleNamespace
    from romav2.sfm.early_depth import EarlyDepth, split_correction
    from romav2.sfm.options import PipelineOptions

    camera = pycolmap.Camera(
        model="PINHOLE", width=640, height=480, params=[500.0, 500.0, 320.0, 240.0]
    )
    identity = pycolmap.Rigid3d()
    ref = SimpleNamespace(
        image_id=1, name="ref.png", camera=camera, cam_from_world=lambda: identity
    )
    query = SimpleNamespace(image_id=2, name="query.png", camera=camera)
    model = SimpleNamespace(image={1: ref, 2: query}.__getitem__)
    x, y = np.meshgrid(np.arange(80, 560, 20), np.arange(60, 430, 20))
    pixels = np.column_stack((x.ravel(), y.ravel())).astype(float)
    arrays = {1: pixels, 2: pixels - [20, 0]}
    links = {1: {2: np.repeat(np.arange(x.size)[:, None], 2, axis=1)}}
    start = pycolmap.Rigid3d(pycolmap.Rotation3d(), [-0.11, 0.0, 0.0])
    args = (model, 2, [1], links, start, Priors({}, {}, 0.04, 1), PipelineOptions())
    np.save(tmp_path / "ref.png.npy", np.full((120, 160), 2.0, np.float32))
    depth = EarlyDepth(tmp_path, arrays)
    pose, info = depth.propose(*args)
    assert pose is not None and info["held_after_px"] < info["held_before_px"]
    assert depth.propose(*args, seed=True)[0] is None
    np.save(tmp_path / "query.png.npy", np.full((120, 160), 2.0, np.float32))
    proposal, info = EarlyDepth(tmp_path, arrays).propose(*args, seed=True)
    assert proposal is not None and info["reverse_inliers"] >= 6
    a, b = split_correction(identity, start, proposal)
    np.testing.assert_allclose((b * a.inverse()).matrix(), proposal.matrix(), atol=1e-8)
    np.testing.assert_allclose(
        a.inverse().translation + b.inverse().translation,
        start.inverse().translation,
        atol=1e-8,
    )
    np.save(tmp_path / "query.png.npy", np.full((120, 160), 5.0, np.float32))
    bad, info = EarlyDepth(tmp_path, arrays).propose(*args, seed=True)
    assert bad is None and info["status"] == "reverse_transfer_failed"


def test_partial_transfer_graph_cannot_veto_bundle_adjustment(monkeypatch):
    from types import SimpleNamespace
    from romav2.sfm import depth_transfer
    from romav2.sfm.early_depth import transfer_scores

    camera = SimpleNamespace(params=np.array([500.0, 500.0, 320.0, 240.0]))

    def model(offset):
        images = {}
        for i in range(6):
            pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), [offset * i, 0.0, 0.0])
            images[i] = SimpleNamespace(
                image_id=i,
                camera=camera,
                has_pose=True,
                cam_from_world=lambda p=pose: p,
            )
        return SimpleNamespace(images=images, image=images.__getitem__)

    x = np.tile([0.0, 0.0, 2.0], (100, 1))
    factors = SimpleNamespace(
        src=np.arange(100) % 5, dst=(np.arange(100) + 1) % 5, x=x, y=x
    )
    monkeypatch.setattr(
        depth_transfer, "build_transfers", lambda *args, **kw: (factors, dict(pairs=5))
    )
    args = model(0), model(0.05), ".", "db", 4
    partial = transfer_scores(*args)
    assert partial["covered"] == 5 and not partial["reject"]
    factors.dst[-10:] = 5
    full = transfer_scores(*args)
    assert full["reject"] and full["after_px"] > full["before_px"]


@pytest.mark.parametrize(
    "before,after,parts,expected",
    [(6, None, [], 6), (4, 4, [4], 4), (4, 5, [4, 1], 4), (4, 5, [5], 5)],
)
def test_depth_seed_retry_requires_connected_gain(
    tmp_path, monkeypatch, before, after, parts, expected
):
    from types import SimpleNamespace
    from romav2.sfm import incremental
    from romav2.sfm.options import PipelineOptions

    opts = PipelineOptions(
        init_from_poses=True,
        incremental_prior=True,
        fix_intrinsics=True,
        early_depth_priors=str(tmp_path),
        early_depth_mode="coverage",
    )
    filename = "incremental_registration.json"
    (tmp_path / filename).write_text("original")

    def replay(db, images, sparse, initial, priors, options):
        assert after is not None and options.early_depth_mode == "seed"
        (sparse.parent / filename).write_text("new")
        return {0: SimpleNamespace(num_reg_images=lambda: after)}

    monkeypatch.setattr(incremental, "incremental_from_priors", replay)
    monkeypatch.setattr(incremental, "track_component_sizes", lambda trial: parts)
    models, report = incremental._retry_depth_seed(
        {0: SimpleNamespace(num_reg_images=lambda: before)},
        None,
        None,
        tmp_path / "sparse",
        list(range(6)),
        None,
        None,
        opts,
    )
    assert models[0].num_reg_images() == expected
    assert report["selected"] == ("seed" if expected > before else "rgb")
    assert (tmp_path / filename).read_text() == (
        "new" if expected > before else "original"
    )


@pytest.mark.parametrize("success", [True, False])
def test_retry_after_failed_rgb_mapping(tmp_path, monkeypatch, success):
    from types import SimpleNamespace
    from romav2.sfm import colmap, incremental
    from romav2.sfm.options import PipelineOptions

    options = PipelineOptions(
        init_from_poses=True,
        incremental_prior=True,
        fix_intrinsics=True,
        early_depth_priors=str(tmp_path),
        early_depth_mode="coverage",
    )
    calls = []
    filename = "incremental_registration.json"

    def register(db, images, sparse, initial, priors, opts, preferred=None):
        calls.append((opts.early_depth_mode, opts.early_depth_priors))
        (sparse.parent / filename).write_text(opts.early_depth_mode)
        if not opts.early_depth_priors or not success:
            raise InsufficientRegistrationGeometry("insufficient support")
        return {0: SimpleNamespace(num_reg_images=lambda: 4)}

    monkeypatch.setattr(incremental, "incremental_from_priors", register)
    monkeypatch.setattr(incremental, "track_component_sizes", lambda model: [4])
    args = (
        None,
        None,
        tmp_path / "sparse",
        list(range(4)),
        None,
        None,
        options,
        None,
        "stats",
        None,
    )
    if success:
        models, stats, _ = colmap._incremental_with_pose_validation(*args)
        assert models[0].num_reg_images() == 4 and stats == "stats"
        assert (tmp_path / "sparse/0").is_dir()
    else:
        with pytest.raises(InsufficientRegistrationGeometry, match="both failed"):
            colmap._incremental_with_pose_validation(*args)
    assert calls == [("all", None), ("seed", str(tmp_path))]
    decision = json.loads((tmp_path / "depth_seed_selection.json").read_text())
    assert decision["selected"] == ("seed" if success else None)
    assert (tmp_path / filename).read_text() == ("seed" if success else "all")


def test_lidar_seed_and_late_promptda_pipeline(tmp_path):
    from itertools import combinations

    images, raw, prompt, output = [
        tmp_path / d for d in ("images", "raw", "pred", "out")
    ]
    for path in (images, raw, prompt):
        path.mkdir()
    names = [f"{i}.png" for i in range(6)]
    k = np.array([500.0, 500.0, 320.0, 240.0])
    poses, xy = {}, {}
    x, y = np.meshgrid(np.arange(145, 500, 25), np.arange(80, 400, 25))
    for i, name in enumerate(names):
        Image.new("RGB", (640, 480)).save(images / name)
        poses[name] = np.eye(4)
        poses[name][:2, 3] = [0.2 * (i - 2), 0.1 * (i % 2)]
        xy[name] = np.c_[x.ravel(), y.ravel()] - poses[name][:2, 3] * 500 / 3
        np.save(raw / f"{name}.npy", np.full((120, 160), 3.0, np.float32))
        if i < 4:
            # Global prediction bias must not set the scale. Missing/invalid
            # predictions must still leave the LiDAR-only views in the graph.
            np.save(prompt / f"{name}.npy", np.full((240, 320), 6.0, np.float32))
        if i == 4:
            np.save(prompt / f"{name}.npy", np.full((240, 320), np.nan, np.float32))

    def run(directory):
        return reconstruct(
            images,
            output,
            names,
            list(combinations(names, 2)),
            lambda a, b: (xy[a.name], xy[b.name], np.ones(x.size)),
            priors=Priors(dict.fromkeys(names, k), poses, 0.02, 1),
            use_intrinsics_prior=True,
            fix_intrinsics=True,
            incremental_prior=True,
            depth_priors=raw,
            promptda_priors=directory,
            num_threads=1,
        )

    with pytest.raises(ValueError, match="separate"):
        run(raw)
    run(prompt)
    config = json.loads((output / "config.json").read_text())
    assert config["early_depth_mode"] == "coverage"
    assert config["early_depth_priors"] == config["depth_prior_directory"] == str(raw)
    assert config["promptda_directory"] == str(prompt)
    selection = json.loads((output / "depth_seed_selection.json").read_text())
    assert selection == {"selected": "rgb", "rgb": 6, "reason": "complete"}
    report = json.loads((output / "sparse/0/prior_refinement.json").read_text())
    assert report["depth_transfer"]["promptda_views"] == 4
    assert report["depth_transfer"]["pairs"] == 15
    assert "weak_points_restored" not in report
    assert "free_space_removed" in report
    model = pycolmap.Reconstruction(str(output / "sparse/0"))
    assert track_component_sizes(model) == [6]
    np.testing.assert_allclose(
        np.median([p.xyz[2] for p in model.points3D.values()]), 3, atol=0.01
    )
