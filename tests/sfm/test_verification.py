from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest
from scipy.spatial.transform import Rotation

from romav2.sfm.database import _pair_pose_within_prior, _verify_prior_geometry

FOCAL, CENTER, SIZE = 500.0, (320.0, 240.0), (640, 480)
SIGMA_DEG, SIGMA_M = 3.0, 0.05


def _camera():
    return pycolmap.Camera(
        model="PINHOLE",
        width=SIZE[0],
        height=SIZE[1],
        params=[FOCAL, FOCAL, *CENTER],
        camera_id=1,
    )


def _rigid(rotvec, translation):
    return pycolmap.Rigid3d(
        pycolmap.Rotation3d(Rotation.from_rotvec(rotvec).as_matrix()), translation
    )


def _project(pose, xyz):
    local = pose * xyz
    return local[:, :2] / local[:, 2:] * FOCAL + CENTER


class _Database:
    """The four reads and one write that prior verification needs."""

    def __init__(self, xy_a, xy_b):
        self.keypoints = {1: xy_a, 2: xy_b}
        self.matches = np.tile(np.arange(len(xy_a), dtype=np.uint32)[:, None], 2)
        self.written = None

    def read_all_images(self):
        return [SimpleNamespace(name=n, camera_id=1) for n in ("a", "b")]

    def read_all_cameras(self):
        return [_camera()]

    def read_keypoints(self, image_id):
        return self.keypoints[image_id]

    def read_matches(self, a, b):
        return self.matches

    def write_two_view_geometry(self, a, b, geometry):
        self.written = geometry


def _verify(xy_a, xy_b, prior_b, refine):
    db = _Database(xy_a, xy_b)
    poses = {"a": pycolmap.Rigid3d(), "b": prior_b}
    priors = SimpleNamespace(
        cam_from_world=poses.__getitem__,
        rotation_sigma_deg=SIGMA_DEG,
        position_sigma=SIGMA_M,
    )
    _verify_prior_geometry(db, [("a", "b")], {"a": 1, "b": 2}, priors, 4.0, refine)
    return set(db.written.inlier_matches[:, 0].tolist()), db.written.cam2_from_cam1


def _scene(seed, count=400):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([-1.2, -0.9, 2.0], [1.2, 0.9, 5.0], (count, 3))
    return rng, xyz, _rigid([0.0, 0.1, 0.0], [-0.4, 0.0, 0.05])


def test_pair_pose_inside_prior_uncertainty_recovers_valid_matches():
    rng, xyz, true_b = _scene(0)
    xy_a = _project(pycolmap.Rigid3d(), xyz) + rng.normal(0, 0.5, (len(xyz), 2))
    xy_b = _project(true_b, xyz) + rng.normal(0, 0.5, (len(xyz), 2))
    wrong = np.arange(len(xyz)) % 5 == 0
    xy_b[wrong] = rng.uniform(0, SIZE, (wrong.sum(), 2))
    # A prior about one sigma away from the pose that produced the matches.
    prior_b = _rigid(np.deg2rad([2.0, -2.0, 1.5]), [0.03, -0.04, 0.03]) * true_b

    strict, strict_pose = _verify(xy_a, xy_b, prior_b, refine=False)
    local, local_pose = _verify(xy_a, xy_b, prior_b, refine=True)
    correct = set(np.flatnonzero(~wrong).tolist())
    assert len(strict & correct) < 0.5 * len(correct)
    assert len(local & correct) > 0.97 * len(correct)
    assert len(local - correct) < 0.2 * wrong.sum()
    np.testing.assert_allclose(strict_pose.matrix(), prior_b.matrix())
    # Two-view correspondences determine translation direction, but not scale.
    assert np.linalg.norm(local_pose.translation) == pytest.approx(
        np.linalg.norm(prior_b.translation), rel=1e-4
    )
    error = local_pose * true_b.inverse()
    assert np.rad2deg(error.rotation.angle()) < 0.2
    # Without refine the prior test is exactly what it was.
    assert strict == _verify(xy_a, xy_b, prior_b, refine=False)[0]


def test_minority_consensus_and_bound_solutions_keep_the_prior_test():
    rng, xyz, prior_b = _scene(1)
    rival_b = _rigid(np.deg2rad([4.0, 0.0, 0.0]), [0.0, 0.05, 0.0]) * prior_b
    xy_a = _project(pycolmap.Rigid3d(), xyz)
    xy_b = _project(prior_b, xyz)
    group = np.arange(len(xyz)) % 20
    rival = group < 9
    xy_b[rival] = _project(rival_b, xyz[rival])
    noise = group >= 16
    xy_b[noise] = rng.uniform(0, SIZE, (noise.sum(), 2))
    # 45 % follow a rival pose the prior allows, 35 % the prior: no majority.
    assert _verify(xy_a, xy_b, prior_b, True) == _verify(xy_a, xy_b, prior_b, False)

    far_b = _rigid(np.deg2rad([0.0, 20.0, 0.0]), [0.5, 0.0, 0.0]) * prior_b
    xy_far = _project(far_b, xyz)
    rays = [
        np.column_stack(((xy - CENTER) / FOCAL, np.ones(len(xy))))
        for xy in (xy_a, xy_far)
    ]
    sigma = np.sqrt(2) * np.array([np.deg2rad(SIGMA_DEG), SIGMA_M])
    assert _pair_pose_within_prior(prior_b, *rays, FOCAL, FOCAL, *sigma, 4.0) is None
    kept, pose = _verify(xy_a, xy_far, prior_b, True)
    assert kept == _verify(xy_a, xy_far, prior_b, False)[0]
    np.testing.assert_allclose(pose.matrix(), prior_b.matrix())


@pytest.mark.parametrize("incremental", [False, True])
def test_pair_refinement_is_limited_to_incremental_prior_runs(
    tmp_path, monkeypatch, incremental
):
    from romav2.sfm import database

    path = tmp_path / "database.db"
    with pycolmap.Database.open(str(path)):
        pass
    seen = []
    monkeypatch.setattr(
        database,
        "_verify_prior_geometry",
        lambda *args, refine=False: seen.append(refine),
    )
    monkeypatch.setattr(database, "filter_verified_tracks", lambda *args: ({}, 0))
    options = SimpleNamespace(
        triangulate_from_priors=True,
        incremental_prior=incremental,
        geometric_max_error=4.0,
    )
    database.verify_database(path, None, [], [], {}, None, options, priors=None)
    assert seen == [incremental]
