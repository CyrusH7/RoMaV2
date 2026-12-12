"""Joint sparse bundle adjustment with fixed pinhole calibration and metric pose priors."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

# Dense, pairwise matches in the same image share sources of error. Cap their
# total weight so denser sampling does not silently weaken a pose measurement.
MAX_VISUAL_WEIGHT_PER_IMAGE = 16


def _skew(v):
    x, y, z = v.T
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), axis=1).reshape(-1, 3, 3)


def _depth_derivative(camera_points, rotation_rows):
    rotation = -_skew(camera_points)[:, 2, :]
    return np.column_stack((rotation, -rotation_rows, rotation_rows))


def adjust(
    model,
    images,
    priors,
    rotation_sigma,
    pixel_sigma,
    iterations,
    *,
    depth_priors=None,
    depth_sigma_m=0.05,
    depth_report=None,
    transfers=None,
    depth_calibration=None,
    depth_detail_priors=None,
    detail_pairs=None,
    detail_policy="verified",
):
    import pycolmap

    ids = list(model.points3D)
    indices = {key: j for j, key in enumerate(ids)}
    xyz = np.array([model.points3D[key].xyz for key in ids])
    observations = [
        (i, indices[p.point3D_id], p.xy)
        for i, im in enumerate(images)
        for p in im.points2D
        if p.has_point3D()
    ]
    if not observations:
        return False
    view, point, pixels = map(np.asarray, zip(*observations))
    del observations, indices
    refine_poses = depth_priors is None
    depth_index = np.empty(0, dtype=int)
    if depth_priors is not None:
        from .depth import complete_track_depths, depth_scale, sample_depth_priors

        depth_samples = sample_depth_priors(
            depth_priors,
            images,
            model.cameras,
            view,
            pixels,
            spread=depth_calibration is not None,
        )
        if depth_calibration is None:
            samples = depth_samples
        else:
            samples, spread = depth_samples
        # Complete and compare observations in one coordinate system, even
        # when only a scene-wide calibration is available.
        if depth_calibration is not None:
            scales = np.array([depth_scale(depth_calibration, im.name) for im in images])[view]
            samples *= scales
            spread *= scales
            if depth_detail_priors is not None:
                from .depth_detail import refine_structure_depths

                details = refine_structure_depths(
                    images,
                    view,
                    point,
                    pixels,
                    xyz,
                    depth_priors,
                    depth_detail_priors,
                    depth_calibration,
                    detail_pairs,
                    samples,
                    spread,
                    detail_policy,
                )
                if depth_report is not None:
                    depth_report["detail_fusion"] = details
        completed = complete_track_depths(
            depth_priors,
            images,
            view,
            pixels,
            point,
            samples,
            depth_sigma_m,
            calibration=depth_calibration,
        )
        if depth_report is not None:
            depth_report["completed_tracks"] = completed
        depth_index = np.flatnonzero(np.isfinite(samples))
        if not len(depth_index):
            raise ValueError("No registered observations have valid metric depth")
        measured_depth = samples[depth_index]
        if depth_calibration is not None:
            # Depth in the map frame, each sample with its own sigma. Footprints
            # with missing neighbours keep the nominal sigma as their range.
            footprint = np.nan_to_num(spread[depth_index], nan=2 * depth_sigma_m)
            depth_sigma_m = np.hypot(
                depth_calibration["relative_sigma"] * measured_depth,
                footprint / 2,
            )
    k = np.array([model.cameras[im.camera_id].params for im in images])[view]
    focal, principal = k[:, :2], k[:, 2:]
    rotations = np.array([im.cam_from_world().rotation.matrix() for im in images])
    centers = np.array([im.projection_center() for im in images])
    prior = np.array([priors.poses[im.name] for im in images])
    n = len(images)
    counts = np.bincount(view, minlength=n)
    visual_weight = (
        MAX_VISUAL_WEIGHT_PER_IMAGE / np.maximum(counts, MAX_VISUAL_WEIGHT_PER_IMAGE)
    )[view]
    rows = np.arange(2 * len(view)).reshape(-1, 2, 1)
    columns = np.column_stack(
        (6 * view[:, None] + np.arange(6), 6 * n + 3 * point[:, None] + np.arange(3))
    )
    row = np.broadcast_to(rows, (len(view), 2, 9)).ravel()
    col = np.broadcast_to(columns[:, None], (len(view), 2, 9)).ravel()
    pose_rows = rows.size + np.arange(6 * n).reshape(n, 6, 1)
    pose_end = rows.size + 6 * n
    depth_views = view[depth_index]
    depth_counts = np.bincount(depth_views, minlength=n)
    depth_weight = (
        MAX_VISUAL_WEIGHT_PER_IMAGE
        / np.maximum(depth_counts, MAX_VISUAL_WEIGHT_PER_IMAGE)
    )[depth_views]
    pose_cols = np.arange(6 * n).reshape(n, 1, 6)
    row = np.r_[row, np.broadcast_to(pose_rows, (n, 6, 6)).ravel()]
    col = np.r_[col, np.broadcast_to(pose_cols, (n, 6, 6)).ravel()]

    if len(depth_index):
        depth_rows = pose_end + np.arange(len(depth_index))
        row = np.r_[row, np.repeat(depth_rows, 9)]
        col = np.r_[col, columns[depth_index].ravel()]

    def evaluate(rot, center, points, jacobian=False):
        camera = (rot[view] @ (points[point] - center[view])[:, :, None])[:, :, 0]
        if np.any(camera[:, 2] <= 1e-8):
            return None
        uv = camera[:, :2] / camera[:, 2:]
        orientation = Rotation.from_matrix(rot @ prior[:, :3, :3]).as_rotvec()
        res = np.r_[
            ((uv * focal + principal - pixels) / pixel_sigma).ravel(),
            np.column_stack(
                (
                    orientation / rotation_sigma,
                    (center - prior[:, :3, 3]) / priors.position_sigma,
                )
            ).ravel(),
        ]
        if len(depth_index):
            res = np.r_[res, (camera[depth_index, 2] - measured_depth) / depth_sigma_m]
        if not jacobian:
            return res
        projection = np.empty((len(view), 2, 3))
        projection[:, :, :2] = np.eye(2)
        projection[:, :, 2] = -uv
        projection *= (focal / (pixel_sigma * camera[:, 2:]))[:, :, None]
        world = projection @ rot[view]
        visual = np.concatenate((-projection @ _skew(camera), -world, world), axis=2)
        # Differential of log(exp(delta) R) for the left rotation update.
        angle = np.linalg.norm(orientation, axis=1).clip(1e-5)
        hat = _skew(orientation)
        coeff = (1 - 0.5 * angle / np.tan(0.5 * angle)) / angle**2
        pose = np.zeros((n, 6, 6))
        pose[:, :3, :3] = (
            np.eye(3) - 0.5 * hat + coeff[:, None, None] * (hat @ hat)
        ) / rotation_sigma
        pose[:, 3:, 3:] = np.eye(3) / priors.position_sigma
        derivative = np.r_[visual.ravel(), pose.ravel()]
        if len(depth_index):
            depth_jacobian = _depth_derivative(camera[depth_index], rot[depth_views, 2])
            scaled = depth_jacobian / np.reshape(depth_sigma_m, (-1, 1))
            derivative = np.r_[derivative, scaled.ravel()]
        jac = coo_matrix(
            (derivative, (row, col)),
            shape=(len(res), 6 * n + xyz.size),
        ).tocsr()
        return res, jac

    def loss(residual):
        pixels = residual[: rows.size].reshape(-1, 2)
        pixel_scale = np.sqrt(1 + np.sum(pixels**2, axis=1))
        pose = residual[rows.size : pose_end]
        depth_scale = np.hypot(1, residual[pose_end:])
        cost = (visual_weight @ (pixel_scale - 1)) + 0.5 * (pose @ pose)
        cost += depth_weight @ (depth_scale - 1)
        return cost, pixel_scale, depth_scale

    if transfers is not None:
        held_before = transfers.held_score(rotations, centers)
    initial_xyz = xyz
    damping = 1e-3
    accepted = False
    for _ in range(10 * iterations):
        result = evaluate(rotations, centers, xyz, True)
        if result is None:
            return False
        residual, jac = result
        cost, pixel_scale, depth_scale = loss(residual)
        weight = np.r_[
            np.repeat(visual_weight / pixel_scale, 2),
            np.ones(6 * n),
            depth_weight / depth_scale,
        ]
        normal = jac.T @ jac.multiply(weight[:, None])
        rhs = -jac.T @ (weight * residual)
        if transfers is not None:
            extra_normal, extra_rhs = transfers.linearize(
                rotations, centers, normal.shape[0]
            )
            normal += extra_normal
            rhs += extra_rhs
            cost += transfers.cost(rotations, centers)
        system = (normal + diags(damping * normal.diagonal().clip(1e-8))).tocsr()
        del normal, jac, result
        # Each landmark contributes a single independent 3x3 diagonal block.
        cut = 6 * n
        inverse = system[cut:, cut:].tobsr(blocksize=(3, 3))
        inverse.data[:] = np.linalg.inv(inverse.data)
        if refine_poses:
            cross = system[:cut, cut:]
            reduced = cross @ inverse
            poses_step = spsolve(
                (system[:cut, :cut] - reduced @ cross.T).tocsc(),
                rhs[:cut] - reduced @ rhs[cut:],
            )
            points_step = inverse @ (rhs[cut:] - cross.T @ poses_step)
            del reduced, cross
        else:
            poses_step = np.zeros(cut)
            points_step = inverse @ rhs[cut:]
        del inverse, system
        step = np.r_[poses_step, points_step]
        if not np.isfinite(step).all():
            break
        dr, dc = np.split(step[: 6 * n].reshape(n, 6), 2, axis=1)
        trial = (
            Rotation.from_rotvec(dr).as_matrix() @ rotations,
            centers + dc,
            xyz + step[6 * n :].reshape(-1, 3),
        )
        candidate = evaluate(*trial)
        if candidate is not None:
            trial_cost = loss(candidate)[0]
            if transfers is not None:
                trial_cost += transfers.cost(*trial[:2])
            gain = cost - trial_cost
            if gain > 0:
                accepted = True
                rotations, centers, xyz = trial
                damping = max(1e-8, damping / 3)
                if gain < 1e-7 * max(1, cost):
                    break
                continue
        damping *= 10
        if damping > 1e8:
            break
    if transfers is not None:
        held_after = transfers.held_score(rotations, centers)
        accepted = bool(accepted and held_after < held_before)
        if depth_report is not None:
            depth_report.update(
                held_before=held_before, held_after=held_after, accepted=accepted
            )
    if not accepted:
        return False
    if not refine_poses:

        def reprojection_error(points):
            residual = evaluate(rotations, centers, points)[: rows.size]
            return np.linalg.norm(residual.reshape(-1, 2), axis=1)

        # Retain the RGB solution for a track if depth would invalidate its observations.
        initial_error = reprojection_error(initial_xyz)
        rejected = reprojection_error(xyz) > np.maximum(initial_error, 4.0) + 1e-8
        xyz[point[rejected]] = initial_xyz[point[rejected]]
        if np.array_equal(xyz, initial_xyz):
            return False
    else:
        for im, r, c in zip(images, rotations, centers):
            model.frames[im.frame_id].set_cam_from_world(
                im.camera_id, pycolmap.Rigid3d(pycolmap.Rotation3d(r), -r @ c)
            )
    for key, value in zip(ids, xyz):
        model.points3D[key].xyz = value
    return True
