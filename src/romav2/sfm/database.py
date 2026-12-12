"""COLMAP image/camera import, feature storage and geometric verification."""

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .seed_landmarks import sampson_pixels
from .tracks import filter_verified_tracks


def create_database(path, images, names, sizes, store, options, camera_params, priors):
    if path.exists():
        raise FileExistsError(f"Refusing to replace an existing database: {path}")
    with pycolmap.Database.open(str(path)):
        pass
    if options.use_intrinsics_prior:
        groups = {}
        for name in names:
            groups.setdefault((*sizes[name], *priors.cameras[name]), []).append(name)
        for calibration, group in sorted(groups.items()):
            reader = pycolmap.ImageReaderOptions()
            reader.camera_model = "PINHOLE"
            reader.camera_params = ",".join(map(str, calibration[2:]))
            pycolmap.import_images(
                str(path),
                str(images),
                camera_mode=pycolmap.CameraMode.SINGLE,
                image_names=group,
                options=reader,
            )
    else:
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = options.camera_model or "SIMPLE_RADIAL"
        mode = (
            pycolmap.CameraMode.SINGLE
            if options.single_camera
            else pycolmap.CameraMode.AUTO
        )
        if camera_params is not None:
            reader.camera_model = "PINHOLE"
            reader.camera_params = ",".join(map(str, camera_params))
            mode = pycolmap.CameraMode.SINGLE
        pycolmap.import_images(
            str(path), str(images), camera_mode=mode, image_names=names, options=reader
        )
    with pycolmap.Database.open(str(path)) as db:
        ids = {im.name: im.image_id for im in db.read_all_images()}
        if set(ids) != set(names):
            raise RuntimeError(
                f"COLMAP imported unexpected images: {set(names) ^ set(ids)}"
            )
        with pycolmap.DatabaseTransaction(db):
            for name in names:
                # RoMaV2 already uses COLMAP's half-pixel origin.
                db.write_keypoints(ids[name], store.keypoints(name))
                if options.use_pose_prior:
                    db.write_pose_prior(
                        ids[name],
                        pycolmap.PosePrior(
                            priors.poses[name][:3, 3],
                            np.eye(3) * priors.position_sigma**2,
                            pycolmap.PosePriorCoordinateSystem.CARTESIAN,
                        ),
                    )
            for (a, b), matches in store.matches.items():
                db.write_matches(ids[a], ids[b], matches)
        cameras = {
            str(cam.camera_id): {
                "model": cam.model.name,
                "width": cam.width,
                "height": cam.height,
                "params": cam.params.tolist(),
            }
            for cam in db.read_all_cameras()
        }
    return ids, cameras


def _prior_inliers(rel, rays_a, rays_b, focal_a, focal_b, max_error):
    """Matches in front of both cameras, max_error px from the epipolar lines of rel."""
    essential = pycolmap.essential_matrix_from_pose(rel)
    line_a, line_b = rays_b @ essential, rays_a @ essential.T
    numerator = np.abs(np.sum(line_b * rays_b, axis=1))
    # PINHOLE fx and fy can differ, so scale each normal per axis.
    normal_a = np.linalg.norm(line_a[:, :2] / focal_a, axis=1)
    normal_b = np.linalg.norm(line_b[:, :2] / focal_b, axis=1)
    normal = np.minimum(normal_a, normal_b)
    valid = (normal > 1e-15) & (numerator <= max_error * normal)
    # Cross products recover the depth signs in both cameras.
    ray_a_in_b = rays_a @ rel.rotation.matrix().T
    cross = np.cross(ray_a_in_b, rays_b)
    depth_a = np.sum(np.cross(rays_b, rel.translation) * cross, axis=1)
    depth_b = np.sum(np.cross(ray_a_in_b, rel.translation) * cross, axis=1)
    parallel = np.linalg.norm(cross, axis=1) <= (
        1e-12 * np.linalg.norm(ray_a_in_b, axis=1) * np.linalg.norm(rays_b, axis=1)
    )
    return valid & (parallel | ((depth_a > 0) & (depth_b > 0))), essential


def _pair_pose_within_prior(
    rel, rays_a, rays_b, focal_a, focal_b, sigma_r, sigma_p, max_error
):
    """Relative pose that the pair's own matches support inside the prior uncertainty.

    Incremental registration re-estimates every camera, so its matches only have to
    agree with *a* relative pose the prior considers plausible, not with the prior
    mean. Steps are in units of the relative prior sigma and bounded at 3 sigma. A
    solution on the bound means the matches ask for a pose the prior contradicts
    (repeated structure, degenerate geometry); None then keeps the prior mean.
    """
    rotation, translation, bound = rel.rotation.matrix(), rel.translation, 3.0

    baseline = np.linalg.norm(translation)

    def pose(step):
        return (
            Rotation.from_rotvec(sigma_r * step[:3]).as_matrix() @ rotation,
            translation + sigma_p * step[3:],
        )

    def sampson(step):
        matrix, offset = pose(step)
        # Epipolar residuals contain no information about baseline length.
        # Anchor that null direction to the metric prior so arbitrary scale
        # drift cannot trip the componentwise translation bound.
        baseline_error = (np.linalg.norm(offset) - baseline) / sigma_p
        pixels = sampson_pixels(matrix, offset, rays_a, rays_b, focal_a, focal_b)
        return np.r_[pixels, baseline_error]

    step = np.zeros(6)
    # Soft-L1 finds the basin; the redescending loss then ignores outlier matches.
    for loss, scale in (("soft_l1", max_error), ("cauchy", max_error / 2)):
        step = least_squares(
            sampson, step, bounds=(-bound, bound), loss=loss, f_scale=scale, max_nfev=40
        ).x
    if not np.isfinite(step).all() or np.abs(step).max() > bound - 1e-3:
        return None
    matrix, offset = pose(step)
    return pycolmap.Rigid3d(pycolmap.Rotation3d(matrix), offset)


def _verify_prior_geometry(db, pairs, ids, priors, max_error, refine=False):
    """Screen raw matches against the cameras that will actually triangulate them.

    With refine, those cameras are still uncertain: each pair is screened with the
    same pixel threshold against its best relative pose within the prior uncertainty.
    """
    images = {im.name: im for im in db.read_all_images()}
    cameras = {cam.camera_id: cam for cam in db.read_all_cameras()}
    cam_from_world = {name: priors.cam_from_world(name) for name in ids}
    keypoints = {name: db.read_keypoints(i)[:, :2] for name, i in ids.items()}
    # Independent per-camera errors add up in a relative pose.
    sigma_r = np.sqrt(2) * np.deg2rad(priors.rotation_sigma_deg)
    sigma_p = np.sqrt(2) * priors.position_sigma
    for a, b in pairs:
        matches = db.read_matches(ids[a], ids[b])
        geometry = pycolmap.TwoViewGeometry()
        if len(matches):
            cam_a, cam_b = (cameras[images[n].camera_id] for n in (a, b))
            rel = cam_from_world[b] * cam_from_world[a].inverse()
            xy_a = keypoints[a][matches[:, 0]]
            xy_b = keypoints[b][matches[:, 1]]
            rays_a = np.column_stack((cam_a.cam_from_img(xy_a), np.ones(len(matches))))
            rays_b = np.column_stack((cam_b.cam_from_img(xy_b), np.ones(len(matches))))
            if np.linalg.norm(rel.translation) < 1e-9:
                # With identical centers only the rotation constrains a correspondence.
                pred_b = cam_b.img_from_cam(rays_a @ rel.rotation.matrix().T)
                pred_a = cam_a.img_from_cam(rays_b @ rel.rotation.matrix())
                valid = (np.linalg.norm(pred_a - xy_a, axis=1) <= max_error) & (
                    np.linalg.norm(pred_b - xy_b, axis=1) <= max_error
                )
                geometry.config = pycolmap.TwoViewGeometryConfiguration.PANORAMIC
            else:
                focal = cam_a.params[:2], cam_b.params[:2]
                valid, essential = _prior_inliers(
                    rel, rays_a, rays_b, *focal, max_error
                )
                if refine and len(matches) >= 8 and min(sigma_r, sigma_p) > 0:
                    local = _pair_pose_within_prior(
                        rel, rays_a, rays_b, *focal, sigma_r, sigma_p, max_error
                    )
                    if local is not None:
                        supported, local_essential = _prior_inliers(
                            local, rays_a, rays_b, *focal, max_error
                        )
                        # Require a majority before replacing the prior geometry.
                        # Repeated or see-through structure can support a rival pose.
                        if supported.sum() > max(valid.sum(), len(matches) / 2):
                            rel, valid, essential = local, supported, local_essential
                geometry.config = pycolmap.TwoViewGeometryConfiguration.CALIBRATED
                geometry.E = essential
            geometry.cam2_from_cam1 = rel
            geometry.inlier_matches = matches[valid]
        db.write_two_view_geometry(ids[a], ids[b], geometry)


def verify_database(path, pairs_path, names, pairs, ids, store, options, priors=None):
    verifier = getattr(options, "pair_verifier", "auto")
    if verifier == "auto":
        if not options.triangulate_from_priors:
            verifier = "ransac"
        else:
            verifier = "bounded" if options.incremental_prior else "prior_mean"
    if verifier == "ransac":
        geometry = pycolmap.TwoViewGeometryOptions()
        geometry.min_num_inliers = options.min_matches
        geometry.ransac.random_seed = options.seed
        geometry.ransac.max_error = options.geometric_max_error
        geometry.ransac.max_num_trials = options.geometric_max_trials
        geometry.ransac.min_inlier_ratio = options.geometric_min_inlier_ratio
        pycolmap.verify_matches(str(path), str(pairs_path), geometry)
    with pycolmap.Database.open(str(path)) as db:
        if verifier != "ransac":
            with pycolmap.DatabaseTransaction(db):
                _verify_prior_geometry(
                    db,
                    pairs,
                    ids,
                    priors,
                    options.geometric_max_error,
                    refine=verifier == "bounded",
                )
        verified_counts = {
            f"{a} {b}": len(db.read_two_view_geometry(ids[a], ids[b]).inlier_matches)
            for a, b in pairs
        }
        with pycolmap.DatabaseTransaction(db):
            filtered_counts, rejected = filter_verified_tracks(
                db, names, pairs, ids, store
            )
    return verified_counts, filtered_counts, rejected


def reuse_verified_database(path, source, pairs, ids):
    """Import a shared RANSAC graph after checking the correspondence arrays."""
    with pycolmap.Database.open(str(source)) as shared, pycolmap.Database.open(str(path)) as dest:
        source_ids = {im.name: im.image_id for im in shared.read_all_images()}
        if set(source_ids) != set(ids):
            raise ValueError("Shared verification used a different set of images")
        for name, image_id in ids.items():
            other_id = source_ids[name]
            if not np.array_equal(shared.read_keypoints(other_id), dest.read_keypoints(image_id)):
                raise ValueError(f"Shared keypoints differ in {name}")
        counts = {}
        with pycolmap.DatabaseTransaction(dest):
            dest.clear_two_view_geometries()
            for a, b in pairs:
                src_ids, dst_ids = (source_ids[a], source_ids[b]), (ids[a], ids[b])
                if not np.array_equal(shared.read_matches(*src_ids), dest.read_matches(*dst_ids)):
                    raise ValueError(f"Shared matches differ in {a}, {b}")
                geometry = shared.read_two_view_geometry(*src_ids)
                dest.write_two_view_geometry(*dst_ids, geometry)
                counts[f"{a} {b}"] = len(geometry.inlier_matches)
    return counts, counts, 0
