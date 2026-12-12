"""Regression checks for the optional LiDAR + PromptDA structure pass."""

import json
from itertools import combinations

import numpy as np
from PIL import Image
import pycolmap
import pytest

from romav2.sfm.colmap import reconstruct
from romav2.sfm.depth_detail import (
    DepthView,
    anchor_detail,
    correct_local_bias,
    neighbors_from_pairs,
    select_surface,
    support_votes,
)
from romav2.sfm.priors import Priors, refine_with_pose_priors


def frame(z, x=0):
    depth = np.full((16, 16), z, dtype=np.float32)
    return DepthView(
        np.array([16.0, 16.0, 8.0, 8.0]),
        np.eye(3),
        np.array([-x, 0.0, 0.0]),
        (16, 16),
        depth,
        depth.copy(),
    )


def test_anchor_transfers_detail_and_preserves_support():
    raw = np.full((12, 12), 2.0, np.float32)
    pred = np.tile(np.array([3.8, 4.2], np.float32), (24, 12))
    scaled = anchor_detail(raw, pred)
    np.testing.assert_allclose(scaled, pred / 2, rtol=1e-6)
    raw[4, 4] = np.nan
    pred[1, 1] = 0
    scaled = anchor_detail(raw, pred)
    assert np.isnan(scaled[8:10, 8:10]).all() and np.isnan(scaled[1, 1])
    assert np.isnan(anchor_detail(np.zeros_like(raw), pred)).all()
    with pytest.raises(ValueError):
        anchor_detail(raw, pred[:20])


def test_local_scale_excludes_self_and_other_depth_layers():
    source = frame(2)
    xy = np.array([[8.0, 8.0]])
    anchors = np.tile(xy, (10, 1))
    z = np.full(10, 2.1)
    np.testing.assert_allclose(correct_local_bias(source, xy, "raw", anchors, z), 2)
    anchors[:, 0] += 2.2
    # The radius is proportional to RGB size.
    source.size = (1008, 1008)
    estimate = correct_local_bias(source, xy, "raw", anchors, z)
    assert 2 < estimate[0] < 2 * np.exp(0.035)
    np.testing.assert_allclose(correct_local_bias(source, xy, "raw", anchors, z * 2), 2)
    assert np.isnan(correct_local_bias(source, -xy, "raw", anchors, z)).all()


def test_votes_exclude_target_occluder_and_outside():
    source = frame(2)
    others = {
        0: source,
        1: frame(2, 0.1),
        2: frame(2, -0.1),
        3: frame(1),
        4: frame(4),
        5: frame(2, 8),
    }
    xy = np.array([[8.0, 8.0]] * 3)
    z = np.array([2.0, 2.0, np.nan])
    out = support_votes(source, others, xy, z, "detail", exclude=np.array([1, 3, 2]))
    np.testing.assert_array_equal(out, [1, 2, 0])


def test_surface_selection_never_blends_foreground_and_background():
    z, raw, verified = select_surface(
        np.array([2.0, 2.0, 2.0, np.nan, 2.0]),
        np.array([1.0, 1.0, 1.0, 1.0, np.nan]),
        np.array([2, 0, 3, 0, 3]),
        np.array([0, 0, 2, 2, 0]),
    )
    np.testing.assert_allclose(z, [2, 1, 1, np.nan, 2])
    np.testing.assert_array_equal(raw, [True, False, False, False, True])
    np.testing.assert_array_equal(verified, [True, False, True, False, True])


def test_rank_only_verified_registered_neighbors():
    pairs = {f"0 {i}": {"track_consistent_inliers": 10 * i} for i in range(12)}
    graph = neighbors_from_pairs([str(i) for i in range(10)], pairs)
    assert graph[0] == [9, 8, 7, 6, 5, 4]
    assert graph[2] == [] and graph[3] == [0]


def test_structure_fusion_keeps_raw_pose_update(tmp_path):
    images, raw, detail = (tmp_path / f for f in ("images", "raw", "sr"))
    for p in images, raw, detail:
        p.mkdir()
    k = np.array([120.0, 120.0, 80.0, 60.0])
    rng = np.random.default_rng(18)
    points = np.c_[rng.uniform(-0.65, 0.65, (200, 2)), rng.uniform(2.95, 3.05, 200)]
    names = [f"{i}.png" for i in range(4)]
    poses, pixels = {}, {}
    for i, n in enumerate(names):
        Image.new("RGB", (160, 120)).save(images / n)
        pose = np.eye(4)
        pose[:3, 3] = [i * 0.18, 0.05 * (i % 2), 0.0]
        poses[n] = pose
        local = points - pose[:3, 3]
        pixels[n] = local[:, :2] / local[:, 2:] * k[:2] + k[2:]
        np.save(raw / (n + ".npy"), np.full((30, 40), 3.05, np.float32))
        np.save(
            detail / (n + ".npy"), np.tile(np.array([3.0, 3.01], np.float32), (120, 80))
        )
    base = tmp_path / "base"
    prior = Priors(dict.fromkeys(names, k), poses)
    reconstruct(
        images,
        base,
        names,
        list(combinations(names, 2)),
        lambda a, b: (pixels[a.name], pixels[b.name], np.ones(len(points))),
        priors=prior,
        use_intrinsics_prior=True,
        fix_intrinsics=True,
        fix_poses=True,
        num_threads=1,
    )
    assert json.loads((base / "pair_statistics.json").read_text())

    def replay(directory):
        m = pycolmap.Reconstruction(str(base / "sparse/0"))
        report = refine_with_pose_priors(
            m,
            prior,
            joint_prior_ba=True,
            fix_intrinsics=True,
            preserve_metric_frame=True,
            replay_rgb=True,
            database_path=base / "database.db",
            depth_priors=raw,
            depth_calibrated=True,
            depth_detail_priors=directory,
        )
        return np.stack(
            [m.find_image_with_name(n).cam_from_world().matrix() for n in names]
        ), report

    before, _ = replay(None)
    after, report = replay(detail)
    np.testing.assert_allclose(before, after, atol=1e-10)
    assert report["depth_frame_scale"] == "structure"
    stats = report["detail_fusion"]
    assert stats["eligible"] > 0 and stats["verified_detail"] > 0
    assert (
        stats["eligible"]
        == stats["verified_detail"] + stats["lidar_switches"] + stats["unresolved"]
    )
    with pytest.raises(ValueError, match="separate"):
        replay(raw)


def test_verified_updates_only_witnessed_boundary_samples(tmp_path):
    from types import SimpleNamespace
    from romav2.sfm.depth_detail import refine_structure_depths

    lidar, sr = tmp_path / "raw", tmp_path / "detail"
    lidar.mkdir()
    sr.mkdir()
    images = []
    camera = pycolmap.Camera(
        model="PINHOLE",
        width=64,
        height=64,
        params=[32.0, 32.0, 32.0, 32.0],
        camera_id=1,
    )
    for i in range(3):
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([i * 0.005, 0.0, 0.0]))
        images.append(
            SimpleNamespace(name=str(i), camera=camera, cam_from_world=lambda p=pose: p)
        )
        raw = np.full((16, 16), 2.0, dtype=np.float32)
        raw[:, 8:] = 3.0
        detail = np.full((64, 64), 2.0, dtype=np.float32)
        detail[:, 30:] = 3.0
        np.save(lidar / f"{i}.npy", raw)
        np.save(sr / f"{i}.npy", detail)
    samples = np.array([2.0, 2.0, np.nan])
    spread = np.array([1.0, 0.0, 0.0])
    pairs = {
        "0 1": {"track_consistent_inliers": 50},
        "0 2": {"track_consistent_inliers": 40},
    }
    stats = refine_structure_depths(
        images,
        np.zeros(3, dtype=int),
        np.arange(3),
        np.array([[31.0, 32.0], [15.0, 32.0], [31.0, 32.0]]),
        np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]]),
        lidar,
        sr,
        {"scale": 1.0, "relative_sigma": 0.02},
        pairs,
        samples,
        spread,
        policy="verified",
    )
    assert stats["updated"] == 1
    np.testing.assert_allclose(samples, [3.0, 2.0, np.nan])
