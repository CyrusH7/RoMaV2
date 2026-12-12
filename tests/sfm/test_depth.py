import json
from itertools import combinations

import numpy as np
import pycolmap
import pytest
from PIL import Image

from romav2.sfm.colmap import reconstruct
from romav2.sfm.priors import Priors


def test_joint_ba_uses_metric_depth_to_correct_biased_triangulation(tmp_path):
    image_dir, depth_dir = tmp_path / "images", tmp_path / "depth"
    image_dir.mkdir()
    depth_dir.mkdir()
    names = [f"{i}.png" for i in range(6)]
    k = np.array([120.0, 120.0, 80.0, 60.0])
    x, y = np.meshgrid(np.linspace(-0.8, 0.8, 11), np.linspace(-0.8, 0.8, 9))
    landmarks = np.c_[x.ravel(), y.ravel(), np.full(x.size, 3.0)]
    poses, pixels = {}, {}
    for i, name in enumerate(names):
        Image.new("RGB", (160, 120)).save(image_dir / name)
        center = np.array([(i - 2.5) * 0.24, 0.1 * (i % 2), 0])
        local = landmarks - center
        pixels[name] = local[:, :2] / local[:, 2:] * k[:2] + k[2:]
        poses[name] = np.eye(4)
        poses[name][:3, 3] = center * (4 / 3)
        if name != names[-1]:
            np.save(depth_dir / f"{name}.npy", np.full((30, 40), 3.0, dtype=np.float32))

    def matcher(a, b):
        return pixels[a.name], pixels[b.name], np.ones(len(landmarks))

    errors, camera_centers = [], []
    for i, depth in enumerate((None, depth_dir)):
        output = tmp_path / f"out-{i}"
        summary = reconstruct(
            image_dir,
            output,
            names,
            list(combinations(names, 2)),
            matcher,
            priors=Priors(dict.fromkeys(names, k), poses, position_sigma=0.2),
            use_intrinsics_prior=True,
            fix_intrinsics=True,
            init_from_poses=True,
            joint_prior_ba=True,
            depth_priors=depth,
            prior_iterations=2,
            num_threads=1,
        )
        assert summary["models"][0]["registered_images"] == len(names)
        model = pycolmap.Reconstruction(str(output / "sparse/0"))
        camera_centers.append(
            np.stack([model.find_image_with_name(n).projection_center() for n in names])
        )
        held_out = model.find_image_with_name(names[-1])
        xyz = np.stack(
            [
                model.point3D(p.point3D_id).xyz
                for p in held_out.points2D
                if p.has_point3D()
            ]
        )
        errors.append(np.median(np.abs((held_out.cam_from_world() * xyz)[:, 2] - 3)))
        if depth is not None:
            report = json.loads((output / "sparse/0/prior_refinement.json").read_text())
            assert report["depth_transfer"]["accepted"]
            assert report["alignment_scale"] == 1.0
            assert {"completed_tracks", "free_space_removed"} <= report.keys()
    true_baseline = 5 * 0.24
    baseline_error = [abs((c[-1, 0] - c[0, 0]) - true_baseline) for c in camera_centers]
    assert baseline_error[1] < baseline_error[0]
    assert errors[1] < errors[0]


def test_depth_jacobian_matches_finite_differences():
    from scipy.spatial.transform import Rotation

    from romav2.sfm.metric_ba import _depth_derivative

    point = np.array([0.2, -0.7, 2.6])
    center = np.array([0.4, 0.1, -0.3])
    rotation = Rotation.from_rotvec([0.11, 0.2, -0.08]).as_matrix()
    camera = rotation @ (point - center)
    expected = _depth_derivative(camera[None], rotation[None, 2])[0]

    def depth(step):
        dr, dc, dx = np.split(step, 3)
        r = Rotation.from_rotvec(dr).as_matrix() @ rotation
        return (r @ (point + dx - center - dc))[2]

    h = 1e-6
    numerical = [(depth(h * e) - depth(-h * e)) / (2 * h) for e in np.eye(9)]
    np.testing.assert_allclose(numerical, expected, atol=1e-9)


def test_depth_cleanup_removes_gross_conflicts_but_preserves_visual_tracks(tmp_path):
    from romav2.sfm.depth import prune_depth_inconsistent_tracks

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    names = ["0.png", "1.png", "2.png"]
    k = np.array([120.0, 120.0, 80.0, 60.0])
    rng = np.random.default_rng(8)
    xyz = rng.uniform([-0.8, -0.8, 2.9], [0.8, 0.8, 3.1], (100, 3))
    poses, xy = {}, {}
    for index, name in enumerate(names):
        Image.new("RGB", (160, 120)).save(image_dir / name)
        center = np.array([0.40 * index, 0.08 * (index % 2), 0.0])
        pose = np.eye(4)
        pose[:3, 3] = center
        poses[name] = pose
        camera_points = xyz - center
        xy[name] = camera_points[:, :2] / camera_points[:, 2:] * k[:2] + k[2:]
        if index < 2:
            np.save(depth_dir / f"{name}.npy", np.full((30, 40), 3.0, dtype=np.float32))

    def match(a, b):
        return xy[a.name], xy[b.name], np.ones(len(xyz))

    output = tmp_path / "out"
    reconstruct(
        image_dir,
        output,
        names,
        list(combinations(names, 2)),
        match,
        priors=Priors(dict.fromkeys(names, k), poses),
        use_intrinsics_prior=True,
        fix_intrinsics=True,
        fix_poses=True,
    )
    model = pycolmap.Reconstruction(str(output / "sparse/0"))
    point_id = next(
        pid for pid, point in model.points3D.items() if point.track.length() == 3
    )
    model.point3D(point_id).xyz = [0.0, 0.0, 20.0]
    total = model.num_points3D()
    assert prune_depth_inconsistent_tracks(model, depth_dir, 0.05) == 1
    assert model.num_points3D() == total - 1
    assert model.num_reg_images() == 3

    from romav2.sfm.depth import filter_free_space

    front, behind = list(model.points3D)[:2]
    model.point3D(front).xyz = [0.0, 0.0, 2.0]
    model.point3D(behind).xyz = [0.0, 0.0, 4.0]
    assert filter_free_space(model, depth_dir, 0.05) == 1
    assert front not in model.points3D and behind in model.points3D
    assert model.num_reg_images() == 3


def test_depth_sampling_excludes_discontinuities_and_invalid_neighbors(tmp_path):
    from romav2.sfm.depth import sample_stable_depth

    image = np.full((20, 20), 2.0, dtype=np.float32)
    image[:, 10:] = 3
    image[5, 2] = np.nan
    path = tmp_path / "depth.npy"
    np.save(path, image)
    pixels = np.array([[4.5, 15.5], [9.5, 10.5], [5.5, 5.5], [0.5, 10.5]])
    np.testing.assert_allclose(
        sample_stable_depth(path, pixels, (20, 20), 0.05),
        [2.0, np.nan, np.nan, np.nan],
    )


def test_surface_completion_needs_two_depth_views_and_preserves_direct_samples(
    tmp_path,
):
    from types import SimpleNamespace

    from romav2.sfm.depth import complete_track_depths

    cam = pycolmap.Camera(model="PINHOLE", width=64, height=48, params=[50, 50, 32, 24])
    images = []
    for i in range(3):
        center = np.array([0.08 * i, 0, 0])
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), -center)
        images.append(
            SimpleNamespace(
                name=str(i),
                camera=cam,
                cam_from_world=lambda p=pose: p,
                projection_center=lambda c=center: c,
            )
        )
    for i in (0, 1):
        np.save(tmp_path / f"{i}.npy", np.full((48, 64), 2, dtype=np.float32))

    def complete():
        sampled = np.array([1.5, np.nan, np.nan, np.nan])
        total = complete_track_depths(
            tmp_path,
            images,
            np.array([0, 2, 2, 2]),
            np.array([[20.0, 20.0], [18.0, 20.0], [32.0, 24.0], [35.0, 24.0]]),
            np.array([1, 1, 2, 2]),
            sampled,
            0.05,
        )
        return total, sampled

    total, values = complete()
    assert total == 1 and values[0] == 1.5 and np.isnan(values[1])
    np.testing.assert_allclose(values[2:][np.isfinite(values[2:])], [2.0])
    (tmp_path / "0.npy").unlink()
    assert complete()[0] == 0


@pytest.mark.parametrize("redescending", [False, True])
@pytest.mark.parametrize("ray_weighted", [False, True])
def test_metric_pair_factor_gradient_with_rotated_cameras(ray_weighted, redescending):
    from scipy.spatial.transform import Rotation

    from romav2.sfm.depth_transfer import MetricTransfers

    rng = np.random.default_rng(4)
    rot = Rotation.random(3, random_state=rng).as_matrix()
    centers = rng.normal(size=(3, 3))
    factors = MetricTransfers(
        np.array([0, 1]),
        np.array([1, 2]),
        rng.normal(size=(2, 3)),
        rng.normal(size=(2, 3)),
        np.ones(2, dtype=bool),
        np.array([0.5, 0.8]),
        0.07,
        redescending=redescending,
    )
    if ray_weighted:
        factors.whitening = np.linalg.cholesky(
            np.eye(3) + rot @ np.diag([2, 4, 6]) @ rot.transpose(0, 2, 1)
        )[:2]
    _, rhs = factors.linearize(rot, centers, 18)

    def cost(step):
        dr, dc = np.split(step.reshape(3, 6), 2, axis=1)
        return factors.cost(Rotation.from_rotvec(dr).as_matrix() @ rot, centers + dc)

    h = 1e-6
    gradient = [(cost(h * e) - cost(-h * e)) / (2 * h) for e in np.eye(18)]
    np.testing.assert_allclose(gradient, -rhs, atol=2e-8)


def test_stability_checks_native_neighbors_in_low_resolution_depth(tmp_path):
    from romav2.sfm.depth import sample_stable_depth

    path = tmp_path / "depth.npy"
    depth = np.full((8, 8), 2, np.float32)
    depth[:, 5:] = 3
    np.save(path, depth)
    samples = sample_stable_depth(path, np.array([[36, 36], [20, 36]]), (64, 64), 0.05)
    assert np.isnan(samples[0])
    assert samples[1] == 2


@pytest.mark.parametrize("mode", [None, "structure", "all"])
def test_depth_calibration_recovers_scale_and_noise_of_biased_depth(
    tmp_path, monkeypatch, mode
):
    from romav2.sfm.depth import calibrate_depth

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    depth_dir = tmp_path / "depth"
    depth_dir.mkdir()
    names = ["0.png", "1.png", "2.png"]
    k = np.array([120.0, 120.0, 80.0, 60.0])
    rng = np.random.default_rng(3)
    xyz = np.column_stack((rng.uniform(-0.8, 0.8, (150, 2)), np.full(150, 3.0)))
    poses, xy = {}, {}
    for index, name in enumerate(names):
        Image.new("RGB", (160, 120)).save(image_dir / name)
        center = np.array([0.40 * index, 0.08 * (index % 2), 0.0])
        pose = np.eye(4)
        pose[:3, 3] = center
        poses[name] = pose
        camera_points = xyz - center
        xy[name] = camera_points[:, :2] / camera_points[:, 2:] * k[:2] + k[2:]
        # The sensor reads 4 % long with 1 % noise; one corner is a depth edge.
        depth = 3.0 * 1.04 * np.exp(rng.normal(0, 0.01, (30, 40)))
        depth[:8, :8] = 9.0
        np.save(depth_dir / f"{name}.npy", depth.astype(np.float32))

    output = tmp_path / "out"
    reconstruct(
        image_dir,
        output,
        names,
        list(combinations(names, 2)),
        lambda a, b: (xy[a.name], xy[b.name], np.ones(len(xyz))),
        priors=Priors(dict.fromkeys(names, k), poses),
        use_intrinsics_prior=True,
        fix_intrinsics=True,
        fix_poses=True,
    )
    model = pycolmap.Reconstruction(str(output / "sparse/0"))
    images = [model.image(i) for i in sorted(model.reg_image_ids())]
    calibration = calibrate_depth(model, images, depth_dir)
    assert calibration["observations"] >= 100
    np.testing.assert_allclose(calibration["scale"], 1 / 1.04, rtol=2e-3)
    assert 0.005 < calibration["relative_sigma"] < 0.02
    assert calibrate_depth(model, images, tmp_path) is None
    from romav2.sfm.priors import refine_with_pose_priors

    from romav2.sfm import depth_transfer

    original = depth_transfer.build_transfers
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs["calibration"])
        return original(*args, **kwargs)

    monkeypatch.setattr(depth_transfer, "build_transfers", capture)

    # The same scale must be applied before projecting missing tracks and
    # when comparing the refined geometry with free space.
    from romav2.sfm import depth as depth_module

    checked = {}

    def intercept(name):
        implementation = getattr(depth_module, name)

        def record(*args, **kwargs):
            checked[name] = kwargs["calibration"]
            return implementation(*args, **kwargs)

        monkeypatch.setattr(depth_module, name, record)

    for name in (
        "complete_track_depths",
        "prune_depth_inconsistent_tracks",
        "filter_free_space",
    ):
        intercept(name)
    report = refine_with_pose_priors(
        model,
        Priors(dict.fromkeys(names, k), poses),
        joint_prior_ba=True,
        fix_intrinsics=True,
        preserve_metric_frame=True,
        depth_priors=depth_dir,
        depth_calibrated=True,
        depth_frame_scale=mode,
        replay_rgb=True,
        database_path=output / "database.db",
    )
    assert report.get("depth_frame_scale") == mode
    assert len(checked) == 3
    assert all(cal == report["depth_calibration"] for cal in checked.values())
    assert len(calls) == 1
    assert ("frame_scales" in calls[0]) == (mode == "all")
    if mode is not None:
        assert set(report["depth_calibration"]["frame_scales"]) == set(names)
    assert report["depth_structure_updated"]


def test_calibrated_transfers_scale_depth_and_weight_each_sample(tmp_path):
    from types import SimpleNamespace

    from romav2.sfm.depth_transfer import build_transfers

    k = np.array([120.0, 120.0, 80.0, 60.0])
    database = tmp_path / "database.db"
    rng = np.random.default_rng(5)
    xyz = np.column_stack((rng.uniform(-1.5, 1.5, (300, 2)) * [1, 0.6], np.full(300, 3.0)))
    centers = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.15, 0], [0.2, 0.15, 0.0]])
    camera = pycolmap.Camera(
        model="PINHOLE", width=160, height=120, params=k, camera_id=1
    )
    images = []
    with pycolmap.Database.open(str(database)) as db:
        db.write_camera(camera, use_camera_id=True)
        for index, center in enumerate(centers):
            name = f"{index}.png"
            local = xyz - center
            pixels = local[:, :2] / local[:, 2:] * k[:2] + k[2:]
            db.write_image(
                pycolmap.Image(name=name, camera_id=1, image_id=index + 1),
                use_image_id=True,
            )
            db.write_keypoints(index + 1, pixels.astype(np.float32))
            # The sensor reads 5 % long; the right quarter is a foreground edge.
            depth = np.full((30, 40), 3.0 * 1.05, np.float32)
            depth[:, 30:] = 3.3 * 1.05
            np.save(tmp_path / f"{name}.npy", depth)
            images.append(
                SimpleNamespace(
                    image_id=index + 1,
                    name=name,
                    camera=camera,
                    cam_from_world=lambda c=center: pycolmap.Rigid3d(
                        pycolmap.Rotation3d(), -c
                    ),
                    projection_center=lambda c=center: c,
                )
            )
        matches = np.tile(np.arange(len(xyz), dtype=np.uint32)[:, None], 2)
        for a in range(1, 5):
            for b in range(a + 1, 5):
                geometry = pycolmap.TwoViewGeometry()
                geometry.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
                geometry.inlier_matches = matches
                db.write_two_view_geometry(a, b, geometry)

    calibration = {"scale": 1 / 1.05, "relative_sigma": 0.01}
    fixed, _ = build_transfers(images, database, tmp_path, 0.05, ray_weighted=True)
    local, report = build_transfers(
        images, database, tmp_path, 0.05, calibration=calibration
    )
    assert report["weighting"] == "calibrated_ray_covariance"
    assert local.redescending and not fixed.redescending
    # A gross residual loses influence under the calibrated loss only.
    still = np.stack([np.eye(3)] * 4), np.array(centers, dtype=float)
    moved = still[0], still[1] + [[0, 0, 0], [0, 0, 5.0], [0, 0, 0], [0, 0, 0]]
    assert local.cost(*moved) - local.cost(*still) < 0.1 * (
        fixed.cost(*moved) - fixed.cost(*still)
    )
    # Depth is brought into the map frame before it constrains the poses.
    assert np.isin(np.round(fixed.x[:, 2], 3), [3.15, 3.465]).all()
    assert np.isin(np.round(local.x[:, 2], 3), [3.0, 3.3]).all()
    assert np.isfinite(local.whitening).all()
    # Axial weight: 1 % of depth on flat footprints, the footprint range across edges.
    axial = 1 / np.linalg.norm(np.linalg.inv(local.whitening)[:, 2], axis=1)
    flat = axial.max()
    np.testing.assert_allclose(flat, 1 / (0.03 * np.sqrt(2)), rtol=0.05)
    assert axial.min() < 0.3 * flat
    # The fixed-sigma factors drop edge footprints instead of down-weighting them.
    assert len(local.x) > len(fixed.x)
    # Only the first view uses a custom scale. All others use the global one.
    calibration["frame_scales"] = {"0.png": 1.01 / 1.05}
    scaled, _ = build_transfers(
        images, database, tmp_path, 0.05, calibration=calibration, sampling_seed=7
    )
    assert np.any(scaled.src == 0)
    assert np.isin(np.round(scaled.x[scaled.src == 0, 2], 3), [3.03, 3.333]).all()
    assert np.isin(np.round(scaled.y[:, 2], 3), [3.0, 3.3]).all()


def test_frame_scale_caps_shrinks_and_falls_back():
    from romav2.sfm.depth import depth_scale, estimate_depth_scales

    assert estimate_depth_scales({"zero": np.zeros(99)}, per_frame=True) is None
    groups = {
        "anchor": np.zeros(500),
        "biased": np.full(100, 0.02),
        "outlier": np.full(100, -1.0),
        "sparse": np.full(29, 1.0),
    }
    global_cal = estimate_depth_scales(groups)
    cal = estimate_depth_scales(groups, per_frame=True)
    assert "frame_scales" not in global_cal
    assert cal["relative_sigma"] == global_cal["relative_sigma"]
    assert depth_scale(cal, "missing") == depth_scale(cal, "sparse") == 1
    assert depth_scale(global_cal, "biased") == 1
    np.testing.assert_allclose(depth_scale(cal, "biased"), np.exp(0.01))
    np.testing.assert_allclose(depth_scale(cal, "outlier"), np.exp(-0.015))


def test_lidar_metric_anchor_limits_global_and_frame_drift():
    from romav2.sfm.depth import bound_lidar_scale

    original = dict(scale=1.5, frame_scales={"near": 0.6, "far": 1.01}, relative_sigma=0.02)
    bounded = bound_lidar_scale(original)
    assert bounded["scale"] == 1.03
    assert bounded["frame_scales"] == {"near": 0.97, "far": 1.01}
    assert bounded["relative_sigma"] == original["relative_sigma"]
    assert original["scale"] == 1.5 and original["frame_scales"]["near"] == 0.6
