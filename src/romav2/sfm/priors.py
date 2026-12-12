"""Validated OpenCV camera priors and metric pose/structure refinement.

All poses are camera-to-world, with x right, y down, z forward. Translations
and position sigmas are in meters.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .calibration import validate_camera_to_world


@dataclass
class Priors:
    cameras: dict
    poses: dict
    position_sigma: float = 0.05
    rotation_sigma_deg: float = 3.0
    calibration: dict | None = None
    rig_calibration: dict | None = None

    def cam_from_world(self, name):
        """Convert the input camera-to-world prior to COLMAP's pose convention."""
        return pycolmap.Rigid3d(self.poses[name][:3]).inverse()


def load_priors(path, names):
    data = json.loads(Path(path).read_text())
    if data.get("pose_convention") != "camera_to_world_opencv":
        raise ValueError(
            "prior JSON must declare pose_convention=camera_to_world_opencv"
        )
    if data.get("units") != "meters":
        raise ValueError("prior JSON must declare units=meters")
    if data.get("pose_sensor") == "depth":
        raise ValueError("Convert depth camera poses to RGB before using RGB images")
    cameras, poses = {}, {}
    for name in names:
        entry = data.get("images", {}).get(name)
        if entry is None:
            raise ValueError(f"Missing prior entry for {name}")
        if "intrinsics" in entry:
            k = np.asarray(entry["intrinsics"], dtype=float)
            if k.shape != (4,) or not np.isfinite(k).all() or np.any(k[:2] <= 0):
                raise ValueError(f"Invalid fx fy cx cy for {name}")
            cameras[name] = k
        if "camera_to_world" in entry:
            poses[name] = validate_camera_to_world(entry["camera_to_world"], name)
    position_sigma = float(data.get("position_sigma", 0.05))
    rotation_sigma = float(data.get("rotation_sigma_deg", 3.0))
    if not all(np.isfinite(x) and x > 0 for x in (position_sigma, rotation_sigma)):
        raise ValueError("Prior standard deviations must be finite and positive")
    return Priors(
        cameras,
        poses,
        position_sigma,
        rotation_sigma,
        calibration=data.get("calibration"),
        rig_calibration=data.get("rig_calibration"),
    )


def align_to_pose_priors(model, priors):
    """Align the SfM gauge using both orientation and center priors, keeping units."""
    images = [
        im for im in model.images.values() if im.has_pose and im.name in priors.poses
    ]
    if len(images) < 3:
        raise ValueError(
            "At least three registered cameras with pose priors are required"
        )
    transform = _pose_similarity(images, priors)
    model.transform(transform)
    return float(transform.scale)


def _pose_similarity(images, priors):
    orientations = [
        priors.poses[im.name][:3, :3] @ im.cam_from_world().rotation.matrix()
        for im in images
    ]
    u, _, vt = np.linalg.svd(np.sum(orientations, axis=0))
    d = np.eye(3)
    d[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ d @ vt
    a = np.stack([im.projection_center() for im in images])
    b = np.stack([priors.poses[im.name][:3, 3] for im in images])
    ac, bc = a - a.mean(0), b - b.mean(0)
    denom = np.sum(ac**2)
    if denom < 1e-12 or np.sum(bc**2) < 1e-12:
        raise ValueError(
            "Pose priors need a nonzero camera baseline to constrain scale"
        )
    scale = np.sum((ac @ rotation.T) * bc) / denom
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            "Pose priors and reconstruction have incompatible scale/orientations"
        )
    translation = b.mean(0) - scale * rotation @ a.mean(0)
    return pycolmap.Sim3d(scale, pycolmap.Rotation3d(rotation), translation)


def _prepare_prior_frame(model, priors):
    """Keep a supported metric gauge; recover an unaligned gauge from camera centers."""
    images = [
        im for im in model.images.values() if im.has_pose and im.name in priors.poses
    ]
    if len(images) < 3:
        raise ValueError("At least three registered pose priors are required")
    centers = np.stack([im.projection_center() for im in images])
    targets = np.stack([priors.poses[im.name][:3, 3] for im in images])
    # Allow for initial visual error without relaxing the BA prior weights.
    scene_radius = np.median(
        np.linalg.norm(targets - np.median(targets, axis=0), axis=1)
    )
    measurement_radius = np.sqrt(7.815) * priors.position_sigma
    radius = max(measurement_radius, 0.05 * scene_radius)
    required = max(3, len(images) // 2 + 1)
    distances = np.linalg.norm(centers - targets, axis=1)
    if np.max(np.linalg.norm(targets - targets.mean(0), axis=1)) < 1e-6:
        raise ValueError(
            "Pose priors need a nonzero camera baseline to constrain scale"
        )
    if np.count_nonzero(distances <= measurement_radius) >= required:
        return "preserved", 1.0
    # A straight path leaves rotation about the trajectory unobservable from centers.
    if np.linalg.matrix_rank(centers - centers.mean(0), tol=1e-6) < 2:
        transform = _pose_similarity(images, priors)
        action = "recovered_from_centers_and_orientations"
    else:
        action = "recovered_from_centers"
        options = pycolmap.RANSACOptions(max_error=radius, random_seed=0)
        transform = pycolmap.align_reconstruction_to_locations(
            model, [im.name for im in images], targets, 3, options
        )
    if transform is None:
        raise ValueError(
            "Cannot establish a metric frame consistent with the position priors"
        )
    aligned = transform * centers
    residual = np.linalg.norm(aligned - targets, axis=1)
    inliers = residual <= radius
    if np.count_nonzero(inliers) < required:
        raise ValueError(
            "Cannot establish a metric frame consistent with the position priors"
        )
    # Distinguish a coherent gauge shift from scatter in the initial visual poses.
    correction = np.linalg.norm(aligned[inliers] - centers[inliers], axis=1)
    if np.median(correction) <= np.median(residual[inliers]):
        return "preserved", 1.0
    model.transform(transform)
    return action, float(transform.scale)


def refine_with_pose_priors(
    model,
    priors,
    *,
    iterations=3,
    fix_intrinsics=False,
    pixel_sigma=1.0,
    num_threads=4,
    joint_prior_ba=False,
    preserve_metric_frame=False,
    depth_priors=None,
    depth_sigma_m=0.05,
    depth_ray_weighted=False,
    depth_calibrated=False,
    depth_frame_scale=None,
    depth_detail_priors=None,
    promptda_priors=None,
    database_path=None,
    replay_rgb=False,
    rgb_adjust=None,
    early_depth_priors=None,
    early_depth_detail=None,
):
    """Refine metric structure and poses with soft center and orientation priors."""
    if iterations < 1:
        raise ValueError("prior refinement iterations must be positive")
    if promptda_priors is not None:
        promptda_priors = Path(promptda_priors).resolve()
        if depth_priors is None or promptda_priors == Path(depth_priors).resolve():
            raise ValueError("PromptDA requires a separate raw LiDAR directory")
        depth_calibrated = depth_ray_weighted = True
    detail_pairs = None
    if depth_detail_priors is not None:
        depth_frame_scale = depth_frame_scale or "structure"
        if depth_priors is None or database_path is None:
            raise ValueError("Detail fusion requires LiDAR and a verified database")
        depth_detail_priors = Path(depth_detail_priors)
        if not depth_detail_priors.is_dir() or depth_detail_priors.resolve() == Path(depth_priors).resolve():
            raise ValueError("Expected a separate PromptDA depth directory")
        pair_path = Path(database_path).parent / "pair_statistics.json"
        if not pair_path.is_file():
            raise ValueError("Detail fusion requires pair_statistics.json beside the database")
        detail_pairs = json.loads(pair_path.read_text())
    if depth_frame_scale not in (None, "structure", "all"):
        raise ValueError("Unknown per-frame depth scale mode")
    if depth_frame_scale and depth_priors is None:
        raise ValueError("Per-frame depth calibration requires depth priors")
    if replay_rgb and (depth_priors is None or not preserve_metric_frame):
        raise ValueError("Depth replay requires a completed metric RGB model and depth priors")
    if depth_priors is not None:
        if not joint_prior_ba or database_path is None:
            raise ValueError(
                "Metric depth refinement requires joint BA and verified matches"
            )
        if not np.isfinite(depth_sigma_m) or depth_sigma_m <= 0:
            raise ValueError("Depth sigma must be positive and finite")
        depth_priors = Path(depth_priors)
    frame_action, scale = (
        ("preserved", 1.0)
        if preserve_metric_frame
        else _prepare_prior_frame(model, priors)
    )
    rotation_sigma = np.deg2rad(priors.rotation_sigma_deg)
    images = [im for im in model.images.values() if im.has_pose]
    if depth_priors is not None and (not images or not model.num_points3D()):
        raise ValueError("Depth BA requires registered cameras and triangulated points")
    joint = False
    if joint_prior_ba and images and model.num_points3D():
        if not fix_intrinsics or any(
            im.name not in priors.poses
            or model.cameras[im.camera_id].model.name != "PINHOLE"
            or len(model.frames[im.frame_id].data_ids) != 1
            for im in images
        ):
            raise ValueError(
                "Joint prior BA requires calibrated single-camera frames and complete pose priors"
            )
        from .metric_ba import adjust

        joint = replay_rgb or (rgb_adjust or adjust)(
            model, images, priors, rotation_sigma, pixel_sigma, iterations
        )
    if not joint:
        _alternate_refinement(
            model,
            priors,
            rotation_sigma,
            iterations,
            fix_intrinsics,
            pixel_sigma,
            num_threads,
        )
    depth_report = {}
    if depth_priors is not None:
        from .depth import (
            bound_lidar_scale,
            calibrate_depth,
            filter_free_space,
            prune_depth_inconsistent_tracks,
        )
        from .depth_transfer import build_transfers

        calibration = None
        if depth_calibrated or depth_frame_scale:
            # Measured on the RGB solution, before depth moves anything.
            calibration = calibrate_depth(
                model, images, depth_priors, per_frame=depth_frame_scale is not None
            )
            if promptda_priors is not None and calibration is not None:
                depth_report["unbounded_lidar_scale"] = calibration["scale"]
                calibration = bound_lidar_scale(calibration)
            depth_report["depth_calibration"] = calibration
            if depth_detail_priors is not None and calibration is None:
                depth_report["detail_fusion"] = {"skipped": "insufficient_rgb_anchors"}
        transfer_calibration = calibration
        if depth_frame_scale:
            depth_report["depth_frame_scale"] = depth_frame_scale
            if depth_frame_scale == "structure" and calibration is not None:
                # Keep pose estimates identical to global calibrated fusion.
                transfer_calibration = calibration.copy()
                transfer_calibration.pop("frame_scales")
        factors, transfer_report = build_transfers(
            images,
            database_path,
            depth_priors,
            depth_sigma_m,
            ray_weighted=depth_ray_weighted,
            pixel_sigma=pixel_sigma,
            calibration=transfer_calibration,
            promptda_priors=promptda_priors,
        )
        depth_report["depth_transfer"] = transfer_report
        if factors is not None:
            adjust(
                model,
                images,
                priors,
                rotation_sigma,
                pixel_sigma,
                iterations,
                transfers=factors,
                depth_report=transfer_report,
            )
        depth_report["depth_outlier_tracks_removed"] = prune_depth_inconsistent_tracks(
            model,
            depth_priors,
            depth_sigma_m,
            calibration=calibration,
        )
        depth_report["depth_structure_updated"] = adjust(
            model,
            images,
            priors,
            rotation_sigma,
            pixel_sigma,
            iterations,
            depth_priors=depth_priors,
            depth_sigma_m=depth_sigma_m,
            depth_report=depth_report,
            depth_calibration=calibration,
            depth_detail_priors=depth_detail_priors,
            detail_pairs=detail_pairs,
        )
    # Pose updates can invalidate the parallax as well as the reprojection test.
    before_points = model.num_points3D()
    min_angle = pycolmap.IncrementalMapperOptions().filter_min_tri_angle
    rejected = pycolmap.ObservationManager(model).filter_all_points3D(
        4 * pixel_sigma, min_angle
    )
    if early_depth_priors is not None:
        from .early_depth import restore_weak

        report = json.loads(
            (Path(database_path).parent / "incremental_registration.json").read_text()
        )
        depth_report["weak_points_restored"] = restore_weak(
            model,
            early_depth_priors,
            report,
            min_angle,
            4 * pixel_sigma,
            early_depth_detail,
        )
    if model.num_points3D() == 0:
        raise EmptyRefinedMap(
            "Pose-prior refinement left no valid points; check prior conventions and weights"
        )
    if depth_priors is not None:
        depth_report["free_space_removed"] = filter_free_space(
            model,
            depth_priors,
            depth_sigma_m,
            calibration=calibration,
        )
    model.update_point_3d_errors()
    return {
        "prior_frame_action": frame_action,
        "solver": "joint_metric" if joint else "alternating",
        **depth_report,
        "alignment_scale": scale,
        "iterations": iterations,
        "observations_rejected_after_refinement": rejected,
        "min_triangulation_angle_deg": min_angle,
        "points_removed_after_refinement": before_points - model.num_points3D(),
        "position_sigma_m": priors.position_sigma,
        "rotation_sigma_deg": priors.rotation_sigma_deg,
    }


def _alternate_refinement(
    model, priors, rotation_sigma, iterations, fix_intrinsics, pixel_sigma, num_threads
):
    for _ in range(iterations):
        for image in model.images.values():
            if not image.has_pose or image.name not in priors.poses:
                continue
            frame = model.frames[image.frame_id]
            if len(frame.data_ids) != 1:
                raise ValueError(
                    "Pose-prior refinement currently supports one camera per frame"
                )
            points = [p for p in image.points2D if p.has_point3D()]
            if len(points) < 6:
                continue
            xyz = np.stack([model.points3D[p.point3D_id].xyz for p in points])
            xy = np.stack([p.xy for p in points])
            camera = model.cameras[image.camera_id]
            prior = priors.poses[image.name]
            base_r = image.cam_from_world().rotation.matrix().T
            base_c = image.projection_center()

            def residual(delta):
                r = Rotation.from_rotvec(delta[:3]).as_matrix() @ base_r
                center = base_c + delta[3:]
                cam_xyz = (xyz - center) @ r
                predicted = camera.img_from_cam(cam_xyz)
                reproj = np.nan_to_num(
                    (predicted - xy) / pixel_sigma, nan=1e4, posinf=1e4, neginf=-1e4
                ).ravel()
                orientation = (
                    Rotation.from_matrix(prior[:3, :3].T @ r).as_rotvec()
                    / rotation_sigma
                )
                position = (center - prior[:3, 3]) / priors.position_sigma
                return np.concatenate((reproj, orientation, position))

            fit = least_squares(
                residual,
                np.zeros(6),
                loss="soft_l1",
                max_nfev=30,
                ftol=1e-6,
                xtol=1e-6,
                gtol=1e-6,
            )
            if (
                not np.isfinite(fit.x).all()
                or fit.cost
                > 0.5 * np.sum(2 * (np.sqrt(1 + residual(np.zeros(6)) ** 2) - 1)) + 1e-6
            ):
                continue
            r = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ base_r
            center = base_c + fit.x[3:]
            frame.set_cam_from_world(
                image.camera_id,
                pycolmap.Rigid3d(pycolmap.Rotation3d(r.T), -r.T @ center),
            )
        ba = pycolmap.BundleAdjustmentOptions()
        ba.refine_rig_from_world = False
        ba.refine_sensor_from_rig = False
        ba.refine_focal_length = not fix_intrinsics
        ba.refine_extra_params = not fix_intrinsics
        ba.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
        ba.loss_function_scale = pixel_sigma
        ba.solver_options.num_threads = num_threads
        ba.solver_options.max_num_iterations = 30
        ba.print_summary = False
        pycolmap.bundle_adjustment(model, ba)


class EmptyRefinedMap(ValueError):
    """No point survived the geometric filters after bundle adjustment."""


def refine_connected_map(
    model,
    priors,
    *,
    guard_connectivity=False,
    transfer_directory=None,
    transfer_limit=4.0,
    **kwargs,
):
    """Reject the entire BA trial if it destroys a connected early-depth map."""
    from .tracks import track_component_sizes

    if not guard_connectivity:
        return model, refine_with_pose_priors(model, priors, **kwargs)
    trial = pycolmap.Reconstruction(model)
    scores = None
    try:
        result = refine_with_pose_priors(trial, priors, **kwargs)
    except EmptyRefinedMap:
        components = []
    else:
        components = track_component_sizes(trial)
        if components == [model.num_reg_images()]:
            if transfer_directory is not None:
                from .early_depth import transfer_scores

                scores = transfer_scores(
                    model,
                    trial,
                    transfer_directory,
                    kwargs["database_path"],
                    transfer_limit,
                )
                result["early_transfer_check"] = scores
            if not scores or not scores["reject"]:
                return trial, result
    if track_component_sizes(model) != [model.num_reg_images()]:
        raise RuntimeError("Early depth registration did not produce a connected map")
    return model, {
        "status": "kept_connected_initial_map",
        "rejected_ba_component_sizes": components,
        "rejected_ba_reason": "metric_transfer" if scores else "connectivity",
        "early_transfer_check": scores,
        "alignment_scale": 1.0,
        "solver": "initial_map",
    }
