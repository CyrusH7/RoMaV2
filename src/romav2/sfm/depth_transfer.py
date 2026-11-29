"""Metric pose graph from verified matches with depth at both endpoints."""

from dataclasses import dataclass

import numpy as np
import pycolmap
from scipy.sparse import coo_matrix

from .depth import sample_stable_depth
from .metric_ba import MAX_VISUAL_WEIGHT_PER_IMAGE, _skew


def build_transfers(images, database, directory, sigma):
    index = {im.image_id: i for i, im in enumerate(images)}
    rotation = np.stack([im.cam_from_world().rotation.matrix().T for im in images])
    center = np.stack([im.projection_center() for im in images])
    clouds, pixels = {}, {}
    rng = np.random.default_rng(0)
    blocks = []
    with pycolmap.Database.open(str(database)) as db:
        for i, im in enumerate(images):
            path = directory / f"{im.name}.npy"
            if not path.is_file():
                continue
            cam = im.camera
            xy = db.read_keypoints(im.image_id)[:, :2].astype(float)
            z = sample_stable_depth(path, xy, (cam.width, cam.height), sigma)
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
            valid = rng.permutation(
                np.flatnonzero(np.linalg.norm(diff, axis=1) < 4 * np.sqrt(2) * sigma)
            )
            if not len(valid):
                continue
            cam = images[i].camera
            cell = min(48, max(1, min(cam.width, cam.height) // 8))
            _, unique = np.unique(
                np.floor(pixels[i][p[valid]] / cell), axis=0, return_index=True
            )
            take = valid[np.sort(unique)[:64]]
            if len(take) >= 6:
                blocks.append((i, j, x[take], y[take]))
    report = {"pairs": len(blocks), "accepted": False}
    if len(blocks) < 4:
        return None, report
    held = set(rng.permutation(len(blocks))[::4])
    src, dst, train = np.concatenate(
        [
            np.tile([i, j, int(k not in held)], (len(x), 1))
            for k, (i, j, x, _) in enumerate(blocks)
        ]
    ).T
    train = train.astype(bool)
    x, y = (np.concatenate([b[k] for b in blocks]) for k in (2, 3))
    counts = np.bincount(np.r_[src[train], dst[train]], minlength=len(images))
    weights = np.minimum(
        1,
        2
        * MAX_VISUAL_WEIGHT_PER_IMAGE
        / np.maximum(counts[src[train]], counts[dst[train]]),
    )
    report.update(fit_matches=int(train.sum()), check_matches=int((~train).sum()))
    return MetricTransfers(src, dst, x, y, train, weights, sigma * np.sqrt(2)), report


@dataclass
class MetricTransfers:
    src: np.ndarray
    dst: np.ndarray
    x: np.ndarray
    y: np.ndarray
    train: np.ndarray
    weights: np.ndarray
    sigma: float

    def errors(self, rot, centers, mask):
        i, j = self.src[mask], self.dst[mask]
        return (
            (
                rot[i].transpose(0, 2, 1) @ self.x[mask, :, None]
                - rot[j].transpose(0, 2, 1) @ self.y[mask, :, None]
            )[:, :, 0]
            + centers[i]
            - centers[j]
        ) / self.sigma

    def held_score(self, rot, centers):
        return float(
            np.linalg.norm(self.errors(rot, centers, ~self.train), axis=1).mean()
        )

    def cost(self, rot, centers):
        e = self.errors(rot, centers, self.train)
        return self.weights @ (np.sqrt(1 + np.sum(e**2, axis=1)) - 1)

    def linearize(self, rot, centers, variables):
        i, j = self.src[self.train], self.dst[self.train]
        e = self.errors(rot, centers, self.train)
        identity = np.broadcast_to(np.eye(3), (len(i), 3, 3))
        derivative = (
            np.concatenate(
                (
                    rot[i].transpose(0, 2, 1) @ _skew(self.x[self.train]),
                    identity,
                    -rot[j].transpose(0, 2, 1) @ _skew(self.y[self.train]),
                    -identity,
                ),
                axis=2,
            )
            / self.sigma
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
        w = np.repeat(self.weights / np.sqrt(1 + np.sum(e**2, axis=1)), 3)
        return jac.T @ jac.multiply(w[:, None]), -jac.T @ (w * e.ravel())
