"""LiDAR-anchored detail and visibility checks on calibrated pinhole frames."""

from dataclasses import dataclass

import cv2
import numpy as np

from .depth import _sample_depth


def anchor_detail(raw, prediction):
    """Transfer high frequencies in log depth, excluding mixed LiDAR cells.

    Fit low-frequency multiplicative bias on locally continuous cells only.
    With insufficient local support the frame median sets the metric scale.
    Neither missing LiDAR support nor missing prediction produces a new surface.
    """
    if (
        raw.ndim != 2
        or prediction.ndim != 2
        or raw.shape[1] * prediction.shape[0] != prediction.shape[1] * raw.shape[0]
    ):
        raise ValueError("Depth maps must have identical aspect ratio")
    raw = np.asarray(raw, dtype=np.float32)
    prediction = np.asarray(prediction, dtype=np.float32)
    valid = np.isfinite(raw) & (raw > 0)
    good = np.isfinite(prediction) & (prediction > 0)
    low = cv2.resize(
        np.where(good, prediction, 0), raw.shape[::-1], interpolation=cv2.INTER_AREA
    )
    complete = (
        cv2.resize(
            good.astype(np.float32), raw.shape[::-1], interpolation=cv2.INTER_AREA
        )
        > 0.999
    )
    base = np.where(valid, raw, 0)
    kernel = np.ones((3, 3), np.uint8)
    spread = cv2.dilate(base, kernel) - cv2.erode(base, kernel)
    usable = valid & complete & (low > 0) & (spread <= 0.03 * base)
    if not usable.any():
        return np.full_like(prediction, np.nan)
    bias = np.zeros_like(raw)
    bias[usable] = np.log(raw[usable] / low[usable])
    offset = np.median(bias[usable])
    # Bound influence of foreground/background disagreement on a 9x9 low-res patch.
    residual = np.where(usable, np.clip(bias - offset, -0.03, 0.03), 0)
    weight = cv2.blur(usable.astype(np.float32), (9, 9))
    correction = offset + cv2.blur(residual, (9, 9)) / np.maximum(weight, 0.25)
    depth = prediction * cv2.resize(np.exp(correction), prediction.shape[::-1])
    y, x = [
        np.floor((np.arange(n) + 0.5) * m / n).astype(int)
        for n, m in zip(prediction.shape, raw.shape)
    ]
    return np.where(good & valid[np.ix_(y, x)], depth, np.nan)


@dataclass
class DepthView:
    k: np.ndarray  # fx, fy, cx, cy
    rotation: np.ndarray  # world to camera
    translation: np.ndarray
    size: tuple  # RGB width, height
    raw: np.ndarray  # already in map units
    detail: np.ndarray

    def rays(self, xy):
        return np.column_stack(((xy - self.k[2:]) / self.k[:2], np.ones(len(xy))))

    def sample(self, xy, field):
        return _sample_depth(getattr(self, field), xy, self.size)


def project(source, target, rays, z):
    rotation = target.rotation @ source.rotation.T
    shift = target.translation - rotation @ source.translation
    direction = rays @ rotation.T
    xyz = direction * z[:, None] + shift
    pix = xyz[:, :2] / np.maximum(xyz[:, 2:], 1e-8) * target.k[:2] + target.k[2:]
    return pix, xyz[:, 2], direction[:, 2]


def consensus(source, neighbors, xy, field="detail", exclude=None):
    """Test depth against distinct neighboring views. Reject closer occluders
    and free-space conflicts symmetrically. Average only compatible depths.
    """
    rays = source.rays(xy)
    z = source.sample(xy, field)
    count = np.zeros(len(z), dtype=np.int32)
    total = np.zeros_like(z)
    weight = np.zeros_like(z)
    for index, other in neighbors.items():
        uv, expected, slope = project(source, other, rays, z)
        valid = (expected > 0.05) & (slope > 0.25) & np.isfinite(uv).all(axis=1)
        if exclude is not None:
            valid &= index != exclude
        obs = other.sample(np.where(valid[:, None], uv, -1), field)
        scale = 0.02 * expected
        residual = obs - expected
        ok = valid & (np.abs(residual) <= 2 * scale)
        w = 1 / (1 + (residual[ok] / scale[ok]) ** 2)
        total[ok] += w * residual[ok] / slope[ok]
        weight[ok] += w
        count += ok
    fused = z + total / (1 + weight)
    return fused, count


def correct_local_bias(view, xy, field, anchor_xy, anchor_z):
    """Estimate smooth bias from other RGB landmarks on the same depth layer.

    Query coordinates and anchor coordinates are in the RGB pixel convention.
    Exclude a two-pixel neighborhood to prevent a landmark fitting itself.
    """
    from scipy.spatial import cKDTree

    z = view.sample(xy, field)
    measured = view.sample(anchor_xy, field)
    keep = (
        (anchor_z > 0)
        & np.isfinite(measured)
        & (abs(measured - anchor_z) < 0.06 * measured)
    )
    valid = np.isfinite(z)
    if keep.sum() < 5 or not valid.any():
        return z
    pixels = anchor_xy[keep]

    # A 100 px radius on the 1008x756 phone captures, with distance in log z
    # to avoid importing foreground bias into a background surface.
    def features(uv, depth):
        return np.column_stack(
            (uv / (max(view.size) * 100 / 1008), np.log(depth) / 0.08)
        )

    tree = cKDTree(features(pixels, measured[keep]))
    dist, index = tree.query(features(xy[valid], z[valid]), k=min(12, len(pixels)))
    w = np.exp(-(dist**2))
    w[np.sum((pixels[index] - xy[valid, None]) ** 2, axis=-1) < 4] = 0
    delta = np.clip(np.log(anchor_z[keep] / measured[keep]), -0.035, 0.035)
    z[valid] *= np.exp((w * delta[index]).sum(axis=1) / (w.sum(axis=1) + 2))
    return z


def support_votes(source, neighbors, xy, z, field, exclude=None):
    """Count compatible depths, skipping occluded or out-of-view candidates."""
    rays = source.rays(xy)
    count = np.zeros(len(xy), dtype=np.int16)
    for index, other in neighbors.items():
        if source is other:
            continue
        uv, expected, slope = project(source, other, rays, z)
        valid = (
            np.isfinite(z)
            & (expected > 0.05)
            & (slope > 0.25)
            & np.isfinite(uv).all(axis=1)
        )
        if exclude is not None:
            valid &= index != exclude
        obs = other.sample(np.where(valid[:, None], uv, -1), field)
        count += valid & (np.abs(obs - expected) <= 0.04 * expected)
    return count


def select_surface(raw, detail, raw_votes, detail_votes):
    """Switch to LiDAR only when it has two witnesses and detail does not.

    An unresolved sample keeps a provisional depth with a separate uncertainty
    flag. Never average across a depth discontinuity or expand LiDAR support.
    """
    use_raw = ~np.isfinite(detail) | ((raw_votes >= 2) & (detail_votes < 2))
    z = np.where(np.isfinite(raw), np.where(use_raw, raw, detail), np.nan)
    supported = np.isfinite(z) & (np.where(use_raw, raw_votes, detail_votes) >= 2)
    return z, use_raw, supported


def fuse_samples(source, neighbors, xy, anchor_xy, anchor_z, *, exclude=None):
    raw = correct_local_bias(source, xy, "raw", anchor_xy, anchor_z)
    detail = correct_local_bias(source, xy, "detail", anchor_xy, anchor_z)
    raw_votes = support_votes(source, neighbors, xy, raw, "raw", exclude)
    detail_votes = support_votes(source, neighbors, xy, detail, "detail", exclude)
    z, use_raw, supported = select_surface(raw, detail, raw_votes, detail_votes)
    return dict(
        depth=z,
        use_raw=use_raw,
        supported=supported,
        raw=raw,
        detail=detail,
        raw_votes=raw_votes,
        detail_votes=detail_votes,
    )


def neighbors_from_pairs(names, pairs):
    by_name = {n: i for i, n in enumerate(names)}
    rank = [{} for _ in names]
    for pair, info in pairs.items():
        left, right = pair.split()
        n = info["track_consistent_inliers"]
        if n >= 30 and left in by_name and right in by_name and left != right:
            i, j = by_name[left], by_name[right]
            rank[i][j] = rank[j][i] = n
    return [sorted(r, key=r.get, reverse=True)[:6] for r in rank]


def local_range(view, xy, field):
    radius = np.maximum(3.0, np.asarray(view.size) / getattr(view, field).shape[::-1])
    offsets = radius * np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    return np.ptp([view.sample(xy + offset, field) for offset in offsets], axis=0)


def refine_structure_depths(
    images,
    views,
    point,
    pixels,
    xyz,
    raw_dir,
    detail_dir,
    calibration,
    pairs,
    samples,
    spread,
    policy="verified",
):
    """Update measurements in map units for fixed-pose BA only."""
    from functools import lru_cache
    from pathlib import Path
    from .depth import load_metric_depth, depth_scale

    names = [im.name for im in images]
    neighbors = neighbors_from_pairs(names, pairs)
    paths = [(Path(raw_dir) / f"{n}.npy", Path(detail_dir) / f"{n}.npy") for n in names]
    available = {i for i, (a, b) in enumerate(paths) if a.is_file() and b.is_file()}

    @lru_cache(maxsize=12)
    def load(i):
        im = images[i]
        cam = im.camera
        size = (cam.width, cam.height)
        raw = load_metric_depth(paths[i][0], size) * np.float32(
            depth_scale(calibration, im.name)
        )
        pred = load_metric_depth(paths[i][1], size)
        pose = im.cam_from_world()
        return DepthView(
            cam.params.copy(),
            pose.rotation.matrix(),
            pose.translation.copy(),
            size,
            raw,
            anchor_detail(raw, pred),
        )

    long = np.bincount(point, minlength=len(xyz))[point] >= 3
    stats = dict(
        frames=len(available),
        policy=policy,
        updated=0,
        eligible=0,
        verified_detail=0,
        lidar_switches=0,
        unresolved=0,
    )
    for i in sorted(available):
        indices = np.flatnonzero((views == i) & np.isfinite(samples))
        if not len(indices):
            continue
        view = load(i)
        others = {j: load(j) for j in neighbors[i] if j in available}
        if len(others) < 2:
            continue
        anchors = indices[long[indices]]
        z = xyz[point[anchors]] @ view.rotation[2] + view.translation[2]
        xy = pixels[indices]
        result = fuse_samples(view, others, xy, pixels[anchors], z)
        detail = np.isfinite(result["detail"])
        switched = detail & result["use_raw"]
        verified = detail & ~switched & result["supported"]
        uncertain = detail & ~result["supported"]
        ranges = local_range(view, xy, "detail")
        boundary = (spread[indices] > 0.02 * samples[indices]) | (
            ranges > 0.02 * view.sample(xy, "detail")
        )
        if policy in ("verified", "corroborated"):
            update = boundary & result["supported"] & detail
            if policy == "corroborated":
                # A depth step may be an occlusion in only one camera. Ask
                # whether the proposed surface agrees better with RGB as well.
                rgb_z = xyz[point[indices]] @ view.rotation[2] + view.translation[2]
                update &= verified & (
                    np.abs(rgb_z - result["depth"]) < np.abs(rgb_z - samples[indices])
                )
        elif policy == "selected":
            # Ablation retaining unresolved detail with reduced precision.
            update = detail
        else:
            raise ValueError("Unknown depth detail policy")
        samples[indices[update]] = result["depth"][update]
        accepted = update & ~switched
        spread[indices[accepted]] = ranges[accepted]
        weak = indices[accepted & uncertain]
        floor = 4 * calibration["relative_sigma"] * samples[weak]
        spread[weak] = np.fmax(spread[weak], floor)
        stats["updated"] += int(update.sum())
        stats["eligible"] += int(detail.sum())
        stats["verified_detail"] += int(verified.sum())
        stats["lidar_switches"] += int(switched.sum())
        stats["unresolved"] += int(uncertain.sum())
    load.cache_clear()
    return stats
