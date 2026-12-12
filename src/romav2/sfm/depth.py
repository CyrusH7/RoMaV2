"""Sample RGB-aligned optical-axis depth in metres at COLMAP observations."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import maximum_filter, minimum_filter

from .tracks import track_component_sizes


def load_metric_depth(path, image_size):
    depth = np.load(path, allow_pickle=False)
    width, height = image_size
    if (
        depth.ndim != 2
        or not depth.size
        or depth.dtype.kind != "f"
        or depth.shape[1] * height != depth.shape[0] * width
    ):
        raise ValueError(f"Expected an RGB-aligned floating-point depth map at {path}")
    return depth


def sample_metric_depth(path, pixels, image_size):
    depth = load_metric_depth(path, image_size)
    return _sample_depth(depth, pixels, image_size)


def _sample_depth(depth, pixels, image_size):
    width, height = image_size
    size = np.array(depth.shape[::-1])
    indices = np.floor(pixels * size / [width, height]).astype(int)
    inside = ((indices >= 0) & (indices < size)).all(axis=1)
    samples = np.full(len(pixels), np.nan)
    x, y = indices[inside].T
    samples[inside] = depth[y, x]
    return np.where(np.isfinite(samples) & (samples > 0), samples, np.nan)


def sample_stable_depth(path, pixels, image_size, sigma_m):
    depth, spread = sample_depth_spread(path, pixels, image_size)
    return np.where(spread <= 2 * sigma_m, depth, np.nan)


def sample_depth_spread(path, pixels, image_size):
    """Depth at each pixel and its range over the footprint used for stability."""
    depth = load_metric_depth(path, image_size)
    return sample_array_depth_spread(depth, pixels, image_size)


def sample_array_depth_spread(depth, pixels, image_size):
    radius = np.maximum(3, np.asarray(image_size) / depth.shape[::-1])
    offsets = radius * np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    samples = np.stack(
        [_sample_depth(depth, pixels + shift, image_size) for shift in offsets]
    )
    return samples[0], np.ptp(samples, axis=0)


def sample_depth_priors(directory, images, cameras, views, pixels, spread=False):
    samples = np.full(len(pixels), np.nan)
    if spread:
        ranges = np.full(len(pixels), np.nan)
    for i, image in enumerate(images):
        path = Path(directory) / f"{image.name}.npy"
        if path.is_file():
            mask = views == i
            size = (cameras[image.camera_id].width, cameras[image.camera_id].height)
            if spread:
                samples[mask], ranges[mask] = sample_depth_spread(
                    path, pixels[mask], size
                )
            else:
                samples[mask] = sample_metric_depth(path, pixels[mask], size)
    return (samples, ranges) if spread else samples


def estimate_depth_scales(groups, *, per_frame=False):
    """Use only flat, multi-view RGB anchors. Keep the global noise floor."""
    ratios = np.concatenate(list(groups.values())) if groups else np.empty(0)
    if len(ratios) < 100:
        return None
    offset = np.median(ratios)
    relative_sigma = 1.4826 * np.median(np.abs(ratios - offset))
    result = {
        "scale": float(np.exp(offset)),
        "relative_sigma": float(max(relative_sigma, np.finfo(np.float32).eps)),
        "observations": len(ratios),
    }
    if per_frame:
        # Shrink noisy frame estimates toward the scene median. Count is a
        # heuristic for support, since neighbouring observations correlate.
        scales = {}
        for name, values in groups.items():
            n = len(values)
            if n >= 30:
                shift = np.clip(np.median(values) - offset, -0.03, 0.03)
                scales[name] = float(np.exp(offset + shift * n / (n + 100)))
        result["frame_scales"] = scales
    return result


def bound_lidar_scale(calibration):
    """Allow small sensor bias without absorbing arbitrary visual scale drift."""
    if calibration is None:
        return None
    result = calibration.copy()
    result["scale"] = float(np.clip(result["scale"], 0.97, 1.03))
    if "frame_scales" in result:
        result["frame_scales"] = {
            name: float(np.clip(scale, 0.97, 1.03))
            for name, scale in result["frame_scales"].items()
        }
    return result


def depth_scale(calibration, name):
    if calibration is None:
        return 1.0
    return calibration.get("frame_scales", {}).get(name, calibration["scale"])


def calibrate_depth(model, images, directory, *, per_frame=False):
    """Scale and relative noise of the depth maps in the frame of the RGB map.

    Metric depth and metric pose priors come from different sensors and need not
    share a scale. Landmarks seen by three or more views are compared with depth on
    locally flat footprints: the median log ratio is the scale that maps depth into
    the map frame, its robust spread the relative noise of one depth sample.
    """
    groups = {}
    for image in images:
        path = Path(directory) / f"{image.name}.npy"
        if not path.is_file():
            continue
        observations = [
            p
            for p in image.points2D
            if p.has_point3D() and model.point3D(p.point3D_id).track.length() >= 3
        ]
        if not observations:
            continue
        camera = image.camera
        depth, spread = sample_depth_spread(
            path, np.stack([p.xy for p in observations]), (camera.width, camera.height)
        )
        world = np.stack([model.point3D(p.point3D_id).xyz for p in observations])
        z = (image.cam_from_world() * world)[:, 2]
        flat = np.isfinite(depth) & (z > 0) & (spread <= 0.02 * depth)
        groups[image.name] = np.log(z[flat] / depth[flat])
    return estimate_depth_scales(groups, per_frame=per_frame)


def prune_depth_inconsistent_tracks(model, directory, sigma_m, *, calibration=None):
    """Remove gross metric-depth conflicts while preserving camera connectivity."""
    measured, conflicts, severe = Counter(), Counter(), Counter()
    for image_id in model.reg_image_ids():
        image = model.image(image_id)
        path = Path(directory) / f"{image.name}.npy"
        if not path.is_file():
            continue
        observations = [p for p in image.points2D if p.has_point3D()]
        if not observations:
            continue
        camera = image.camera
        depths = sample_metric_depth(
            path, np.stack([p.xy for p in observations]), (camera.width, camera.height)
        )
        valid = np.flatnonzero(np.isfinite(depths))
        if not len(valid):
            continue
        ids = [observations[i].point3D_id for i in valid]
        world = np.stack([model.point3D(i).xyz for i in ids])
        z = (image.cam_from_world() * world)[:, 2]
        d = depths[valid] * depth_scale(calibration, image.name)
        positive = z > 0
        ratio = np.maximum(z / d, d / np.maximum(z, 1e-8))
        gross = positive & (np.abs(z - d) > max(1.0, 5 * sigma_m))
        for point_id, usable, disagrees, scale_ratio in zip(
            ids, positive, gross, ratio
        ):
            if usable:
                measured[point_id] += 1
            if disagrees and scale_ratio > 2:
                conflicts[point_id] += 1
                if scale_ratio > 4:
                    severe[point_id] += 1

    rejected = {
        point_id
        for point_id, count in conflicts.items()
        if count == measured[point_id]
        and (
            count >= 2
            or (severe[point_id] and model.point3D(point_id).track.length() == 2)
        )
    }
    if measured.keys() <= rejected:
        return 0
    return _remove_tracks(model, rejected)


def _remove_tracks(model, rejected):
    if not rejected or len(rejected) == model.num_points3D():
        return 0
    if track_component_sizes(model, excluded_points=rejected) != track_component_sizes(
        model
    ):
        return 0
    manager = pycolmap.ObservationManager(model)
    for point_id in sorted(rejected):
        manager.delete_point3D(point_id)
    return len(rejected)


def complete_track_depths(
    directory, images, views, pixels, point, samples, sigma_m, *, calibration=None
):
    """Add at most one multi-view surface measurement to a depthless landmark."""
    directory = Path(directory)
    missing = ~np.isin(point, point[np.isfinite(samples)])
    if not missing.any():
        return 0
    cameras = [im.camera for im in images]
    paths = [directory / f"{im.name}.npy" for im in images]
    measured = [i for i, path in enumerate(paths) if path.is_file()]
    if len(measured) < 2:
        return 0
    rotations = np.stack([im.cam_from_world().rotation.matrix() for im in images])
    centers = np.stack([im.projection_center() for im in images])

    @lru_cache(maxsize=8)
    def cloud(i):
        cam = cameras[i]
        depth = load_metric_depth(paths[i], (cam.width, cam.height))
        stride = max(1, int(np.ceil(max(depth.shape) / 640)))
        z = depth[::stride, ::stride] * depth_scale(calibration, images[i].name)
        y, x = np.nonzero(np.isfinite(z) & (z > 0))
        xy = (np.column_stack((x, y)) * stride + 0.5) * [
            cam.width / depth.shape[1],
            cam.height / depth.shape[0],
        ]
        focal, principal = np.split(cam.params, 2)
        rays = np.column_stack(((xy - principal) / focal, np.ones(len(xy))))
        world = (rays * z[y, x, None]) @ rotations[i] + centers[i]
        return world.astype(np.float32)

    best = {}
    for i, cam in enumerate(cameras):
        idx = np.flatnonzero(missing & (views == i))
        if not len(idx):
            continue
        nearby = []
        for source in measured:
            baseline = np.linalg.norm(centers[i] - centers[source])
            if baseline >= 0.02 and rotations[i, 2] @ rotations[source, 2] > 0.5:
                nearby.append((baseline, source))
        nearby.sort()
        if len(nearby) < 2:
            continue
        focal, principal = np.split(cam.params, 2)
        cell = max(1, int(np.ceil(max(cam.width, cam.height) / 320)))
        width, height = (cam.width + cell - 1) // cell, (cam.height + cell - 1) // cell
        cells = np.floor(pixels[idx] / cell).astype(int)
        inside = ((cells >= 0) & (cells < [width, height])).all(axis=1)
        idx, cells = idx[inside], cells[inside]
        layers = []
        for _, source in nearby[:6]:
            local = (cloud(source) - centers[i]) @ rotations[i].T
            local = local[local[:, 2] > 0.05]
            projected = local[:, :2] / local[:, 2:] * focal + principal
            uv = np.floor(projected / cell).astype(int)
            valid = ((uv >= 0) & (uv < [width, height])).all(axis=1)
            buffer = np.full((height, width), np.inf, dtype=np.float32)
            np.minimum.at(buffer, (uv[valid, 1], uv[valid, 0]), local[valid, 2])
            layers.append(buffer[cells[:, 1], cells[:, 0]])
        layers = np.stack(layers)
        valid = np.isfinite(layers)
        count = valid.sum(axis=0)
        enough = count >= 2
        if not enough.any():
            continue
        idx, count, layers = idx[enough], count[enough], layers[:, enough]
        depth = np.nanmedian(np.where(np.isfinite(layers), layers, np.nan), axis=0)
        votes = (np.abs(layers - depth) <= 2 * sigma_m).sum(axis=0)
        for k in np.flatnonzero((votes >= 2) & (2 * votes > count)):
            j = idx[k]
            if point[j] not in best or votes[k] > best[point[j]][0]:
                best[point[j]] = (votes[k], j, depth[k])
    for _, j, depth in best.values():
        samples[j] = depth
    return len(best)


def filter_free_space(model, directory, sigma_m, *, calibration=None):
    """Reject points repeatedly seen in measured free space by distinct viewpoints."""
    ids = list(model.points3D)
    if not ids:
        return 0
    world = np.stack([model.point3D(pid).xyz for pid in ids])
    conflicts = np.zeros(len(ids), dtype=int)
    support = np.zeros_like(conflicts)
    first_center = np.zeros_like(world)
    separated = np.zeros(len(ids), dtype=bool)
    for im in model.images.values():
        path = Path(directory) / f"{im.name}.npy"
        if not im.has_pose or not path.is_file():
            continue
        cam = im.camera
        depth = load_metric_depth(path, (cam.width, cam.height))
        if calibration is not None:
            depth = depth * depth_scale(calibration, im.name)
        valid = np.isfinite(depth) & (depth > 0)
        # Require clear space across the footprint, even next to holes or foreground edges.
        near = minimum_filter(
            np.where(valid, depth, 0), size=5, mode="constant", cval=0
        )
        far = maximum_filter(np.where(valid, depth, 0), size=5, mode="constant", cval=0)
        local = im.cam_from_world() * world
        idx = np.flatnonzero(local[:, 2] > 0.05)
        uv = (
            cam.img_from_cam(local[idx])
            * np.array(depth.shape[::-1])
            / [cam.width, cam.height]
        )
        inside = ((uv >= 0) & (uv < depth.shape[::-1])).all(axis=1)
        idx = idx[inside]
        x, y = uv[inside].astype(int).T
        z = local[idx, 2]
        close, distant = near[y, x], far[y, x]
        tol = 3 * sigma_m
        support[idx] += (close > 0) & (z >= close - tol) & (z <= distant + tol)
        wrong = idx[z < close - tol]
        center = im.projection_center()
        first_center[wrong[conflicts[wrong] == 0]] = center
        separated[wrong] |= (
            np.linalg.norm(first_center[wrong] - center, axis=1) >= sigma_m
        )
        conflicts[wrong] += 1
    rejected = {
        ids[i]
        for i in np.flatnonzero(
            separated & (conflicts >= 2) & (conflicts > 2 * support)
        )
    }
    return _remove_tracks(model, rejected)
