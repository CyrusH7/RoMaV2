"""Metric pose graph from verified matches with depth at both endpoints."""

from dataclasses import dataclass

import numpy as np
import pycolmap
from scipy.sparse import coo_matrix

from .depth import (
    depth_scale,
    load_metric_depth,
    sample_array_depth_spread,
    sample_stable_depth,
)
from .depth_detail import anchor_detail
from .metric_ba import MAX_VISUAL_WEIGHT_PER_IMAGE, _skew


def build_transfers(
    images,
    database,
    directory,
    sigma,
    *,
    ray_weighted=False,
    pixel_sigma=1.0,
    calibration=None,
    sampling_seed=None,
    promptda_priors=None,
):
    """3D-3D factors between verified matches with depth at both endpoints.

    With a depth calibration every sample is scaled into the map frame and carries
    its own axial sigma (relative noise and the local depth range), which replaces
    the fixed sigma in the ray covariance. Residuals are then in units of measured
    noise, so the factors use a redescending loss: depth that is several sigma off
    (see-through or specular surfaces) is wrong and must not keep pulling a pose.
    """
    ray_weighted = ray_weighted or calibration is not None
    index = {im.image_id: i for i, im in enumerate(images)}
    rotation = np.stack([im.cam_from_world().rotation.matrix().T for im in images])
    center = np.stack([im.projection_center() for im in images])
    clouds, pixels, axial = {}, {}, {}
    detail_views = detail_samples = 0
    rng = np.random.default_rng(0)
    blocks = []
    with pycolmap.Database.open(str(database)) as db:
        for i, im in enumerate(images):
            path = directory / f"{im.name}.npy"
            if not path.is_file():
                continue
            cam = im.camera
            xy = db.read_keypoints(im.image_id)[:, :2].astype(float)
            if calibration is None:
                z = sample_stable_depth(path, xy, (cam.width, cam.height), sigma)
                axial[i] = np.full(len(z), sigma)
            else:
                size = (cam.width, cam.height)
                raw = load_metric_depth(path, size)
                z, spread = sample_array_depth_spread(raw, xy, size)
                if promptda_priors is not None:
                    prediction = promptda_priors / f"{im.name}.npy"
                    if prediction.is_file():
                        detail = anchor_detail(raw, load_metric_depth(prediction, size))
                        dz, ds = sample_array_depth_spread(detail, xy, size)
                        # Allow local detail at mixed cells, but never invent a range
                        # outside the measured footprint plus the sensor tolerance.
                        use = np.isfinite(ds) & (np.abs(dz - z) <= spread + 2 * sigma)
                        z[use], spread[use] = dz[use], ds[use]
                        detail_views += int(use.any())
                        detail_samples += int(use.sum())
                # A footprint that leaves the map has no measured range.
                scale = depth_scale(calibration, im.name)
                z = np.where(np.isfinite(spread), z, np.nan) * scale
                spread = np.nan_to_num(spread) * scale
                # A sloped or broken footprint is less certain, not wrong.
                axial[i] = np.hypot(calibration["relative_sigma"] * z, spread / 2)
            ray = np.column_stack((cam.cam_from_img(xy), np.ones(len(xy))))
            clouds[i], pixels[i] = ray * z[:, None], xy
        keys, counts = db.read_two_view_geometry_num_inliers()
        for key, count in sorted(zip(keys, counts)):
            a, b = pycolmap.pair_id_to_image_pair(key)
            i, j = index.get(a), index.get(b)
            if count < 8 or i not in clouds or j not in clouds:
                continue
            p, q = db.read_two_view_geometry(a, b).inlier_matches.T
            x, y = clouds[i][p], clouds[j][q]
            diff = x @ rotation[i].T - y @ rotation[j].T + center[i] - center[j]
            good = np.linalg.norm(diff, axis=1) < 4 * np.sqrt(2) * sigma
            if sampling_seed is None:
                valid = rng.permutation(np.flatnonzero(good))
            else:
                # Paired ablations need a depth-independent match priority.
                order = np.random.default_rng([sampling_seed, int(key)]).permutation(
                    len(p)
                )
                valid = order[good[order]]
            if not len(valid):
                continue
            cam = images[i].camera
            cell = min(48, max(1, min(cam.width, cam.height) // 8))
            _, unique = np.unique(
                np.floor(pixels[i][p[valid]] / cell), axis=0, return_index=True
            )
            take = valid[np.sort(unique)[:64]]
            if len(take) >= 6:
                blocks.append(
                    (i, j, x[take], y[take], axial[i][p[take]], axial[j][q[take]])
                )
    report = {"pairs": len(blocks), "accepted": False}
    if promptda_priors is not None:
        report.update(promptda_views=detail_views, promptda_samples=detail_samples)
        if calibration is None:
            report["promptda_skipped"] = "insufficient_rgb_anchors"
    if len(blocks) < 4:
        return None, report
    if sampling_seed is not None:
        rng = np.random.default_rng(sampling_seed)
    held = set(rng.permutation(len(blocks))[::4])
    src, dst, train = np.concatenate(
        [
            np.tile([i, j, int(k not in held)], (len(x), 1))
            for k, (i, j, x, *_) in enumerate(blocks)
        ]
    ).T
    train = train.astype(bool)
    x, y, sigma_x, sigma_y = (
        np.concatenate([block[k] for block in blocks]) for k in range(2, 6)
    )
    counts = np.bincount(np.r_[src[train], dst[train]], minlength=len(images))
    weights = np.minimum(
        1,
        2
        * MAX_VISUAL_WEIGHT_PER_IMAGE
        / np.maximum(counts[src[train]], counts[dst[train]]),
    )
    report.update(fit_matches=int(train.sum()), check_matches=int((~train).sum()))
    whitening = None
    if ray_weighted:
        # Propagate optical-axis depth and image-plane noise independently.
        # Freeze the covariance in the world frame at the RGB solution.
        covariance = np.zeros((len(x), 3, 3))
        for views, cloud, depth_sigma in ((src, x, sigma_x), (dst, y, sigma_y)):
            focal = np.stack([im.camera.params[:2] for im in images])[views]
            z = cloud[:, 2:]
            jac = np.zeros_like(covariance)
            jac[:, 0, 0], jac[:, 1, 1] = (z * pixel_sigma / focal).T
            jac[:, :, 2] = depth_sigma[:, None] * cloud / z
            jac = rotation[views] @ jac
            covariance += jac @ jac.transpose(0, 2, 1)
        whitening = np.linalg.inv(np.linalg.cholesky(covariance))
    report["weighting"] = (
        "calibrated_ray_covariance"
        if calibration is not None
        else "ray_covariance"
        if ray_weighted
        else "isotropic"
    )
    return MetricTransfers(
        src,
        dst,
        x,
        y,
        train,
        weights,
        sigma * np.sqrt(2),
        whitening,
        redescending=calibration is not None,
    ), report


@dataclass
class MetricTransfers:
    src: np.ndarray
    dst: np.ndarray
    x: np.ndarray
    y: np.ndarray
    train: np.ndarray
    weights: np.ndarray
    sigma: float

    whitening: np.ndarray | None = None
    redescending: bool = False

    def whiten(self, values, mask):
        if self.whitening is None:
            return values / self.sigma
        return self.whitening[mask] @ values

    def errors(self, rot, centers, mask):
        i, j = self.src[mask], self.dst[mask]
        delta = (
            (
                rot[i].transpose(0, 2, 1) @ self.x[mask, :, None]
                - rot[j].transpose(0, 2, 1) @ self.y[mask, :, None]
            )[:, :, 0]
            + centers[i]
            - centers[j]
        )
        return self.whiten(delta[:, :, None], mask)[:, :, 0]

    def held_score(self, rot, centers):
        return float(
            np.linalg.norm(self.errors(rot, centers, ~self.train), axis=1).mean()
        )

    def cost(self, rot, centers):
        squared = np.sum(self.errors(rot, centers, self.train) ** 2, axis=1)
        if self.redescending:
            return self.weights @ (0.5 * np.log1p(squared))
        return self.weights @ (np.sqrt(1 + squared) - 1)

    def linearize(self, rot, centers, variables):
        i, j = self.src[self.train], self.dst[self.train]
        e = self.errors(rot, centers, self.train)
        identity = np.broadcast_to(np.eye(3), (len(i), 3, 3))
        derivative = self.whiten(
            np.concatenate(
                (
                    rot[i].transpose(0, 2, 1) @ _skew(self.x[self.train]),
                    identity,
                    -rot[j].transpose(0, 2, 1) @ _skew(self.y[self.train]),
                    -identity,
                ),
                axis=2,
            ),
            self.train,
        )
        columns = np.column_stack(
            (6 * i[:, None] + np.arange(6), 6 * j[:, None] + np.arange(6))
        )
        rows = np.arange(3 * len(i)).reshape(len(i), 3, 1)
        jac = coo_matrix(
            (
                derivative.ravel(),
                (
                    np.broadcast_to(rows, derivative.shape).ravel(),
                    np.broadcast_to(columns[:, None], derivative.shape).ravel(),
                ),
            ),
            shape=(3 * len(i), variables),
        ).tocsr()
        influence = 1 + np.sum(e**2, axis=1)
        if not self.redescending:
            influence = np.sqrt(influence)
        w = np.repeat(self.weights / influence, 3)
        return jac.T @ jac.multiply(w[:, None]), -jac.T @ (w * e.ravel())
