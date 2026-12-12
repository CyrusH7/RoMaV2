"""Cross-check the optional full-sequence BA replay on a small noisy map."""

from pathlib import Path
import numpy as np
import pycolmap
import pytest

from romav2.sfm.metric_ba import adjust
from romav2.sfm.priors import Priors


def test_cuda_matches_cpu_with_metric_priors(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from primo_cuda_ba import adjust_rgb

    opt = pycolmap.SyntheticDatasetOptions(
        num_rigs=1,
        num_frames_per_rig=6,
        camera_model_id=pycolmap.CameraModelId.PINHOLE,
        camera_params=[1200.0, 1190.0, 512.0, 384.0],
    )
    pycolmap.set_random_seed(123)
    source = pycolmap.synthesize_dataset(opt)
    priors = Priors(
        {},
        {
            im.name: np.vstack(
                (im.cam_from_world().inverse().matrix(), [0.0, 0.0, 0.0, 1.0])
            )
            for im in source.images.values()
        },
    )
    rng = np.random.default_rng(5)
    for pt in source.points3D.values():
        pt.xyz = pt.xyz + rng.normal(size=3) * 0.003
    for im in source.images.values():
        pose = im.cam_from_world()
        im.frame.set_cam_from_world(
            im.camera_id,
            pycolmap.Rigid3d(
                pose.rotation, pose.translation + rng.normal(size=3) * 0.015
            ),
        )

    def fit(fn):
        model = pycolmap.Reconstruction(source)
        images = list(model.images.values())
        assert fn(model, images, priors, np.deg2rad(3.0), 1.0, 2)
        return (
            np.stack([im.cam_from_world().matrix() for im in images]),
            np.stack([p.xyz for p in model.points3D.values()]),
        )

    for expected, actual in zip(fit(adjust), fit(adjust_rgb)):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
