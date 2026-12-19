"""Grow a metric reconstruction from a verified pair and pose-only bundle adjustment."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .early_depth import EarlyDepth, split_correction
from .io import write_json
from .tracks import track_component_sizes


class InsufficientRegistrationGeometry(RuntimeError):
    """No seed could grow a geometrically validated reconstruction."""


def _map_observations(model, query_id, references, links):
    from .registration import _correspondences

    edges, _ = _correspondences(
        (model.image(i), links[i][query_id]) for i in references
    )
    query = model.image(query_id)
    return [(pid, k, query.point2D(k).xy) for k, pid in sorted(edges)]


def _transfer_pixels(source, target, xy):
    mesh = Delaunay(source)
    simplex = mesh.find_simplex(xy)
    vertices = mesh.simplices[simplex]
    transform = mesh.transform[simplex]
    first = np.einsum("nij,nj->ni", transform[:, :2], xy - transform[:, 2])
    weights = np.column_stack((first, 1 - first.sum(axis=1)))
    transferred = (weights[:, :, None] * target[vertices]).sum(axis=1)
    distances = np.linalg.norm(source[vertices] - xy[:, None], axis=2)
    valid = (
        (simplex >= 0)
        & (distances.max(axis=1) <= 40)
        & np.isfinite(transferred).all(axis=1)
    )
    return transferred, valid


def _transfer_landmarks(model, query_id, references, pixels, links, direct):
    # Independently sampled RoMa pairs rarely reuse all landmark pixels. Interpolate
    # the verified local warp in both directions. Only database pixels can be attached.
    observations = {pid: (pid, k, xy) for pid, k, xy in direct}
    occupied = {k for _, k, _ in direct}
    tree = cKDTree(pixels[query_id])
    for i in references[:3]:
        ref = model.image(i)
        idx = np.asarray(ref.get_observation_point2D_idxs(), dtype=int)
        matches = links[i][query_id]
        if not len(idx) or len(matches) < 4:
            continue
        source, target = pixels[i][matches[:, 0]], pixels[query_id][matches[:, 1]]
        try:
            dest, inside = _transfer_pixels(source, target, pixels[i][idx])
            dest, idx = dest[inside], idx[inside]
            if not len(idx):
                continue
            back, valid = _transfer_pixels(target, source, dest)
        except QhullError:
            continue
        valid &= np.linalg.norm(back - pixels[i][idx], axis=1) < 1.0
        distance, keys = tree.query(dest[valid])
        for j, uv, d, key in zip(idx[valid], dest[valid], distance, keys):
            pid = ref.point2D(int(j)).point3D_id
            if pid in observations:
                continue
            k = int(key) if d <= 1 and key not in occupied else None
            if k is not None:
                occupied.add(k)
            observations[pid] = (pid, k, pixels[query_id][k] if k is not None else uv)
    return list(observations.values())


def _pose_train_mask(xy, seed):
    # Hold out whole image tiles so nearby dense samples do not straddle the split.
    _, groups = np.unique(np.floor(xy / 48).astype(int), axis=0, return_inverse=True)
    order = np.random.default_rng(seed % 2**32).permutation(groups.max() + 1)
    held_tiles = order[::4]
    held = np.isin(groups, held_tiles)
    if 8 * held.sum() < len(groups):
        # A quarter of the tiles can contain very few observations. Extend the
        # holdout towards a quarter of the observations before fitting any pose.
        order = np.r_[held_tiles, np.delete(order, np.s_[::4])]
        counts = np.cumsum(np.bincount(groups)[order])[:-1]
        split = np.argmin(np.abs(counts - len(groups) / 4)) + 1
        held = np.isin(groups, order[:split])
    return ~held


def _localize(model, query, edges, start, priors, options, *, lifted=None):
    limit = options.geometric_max_error
    report = {"candidates": len(edges), "status": "insufficient_tracks"}
    if len(edges) < 16:
        return None, report
    xy = np.stack([pixel for _, _, pixel in edges])
    xyz = (
        lifted
        if lifted is not None
        else np.stack([model.point3D(p).xyz for p, _, _ in edges])
    )
    train = _pose_train_mask(xy, options.seed + query.image_id)
    if train.sum() < 8 or (~train).sum() < 3:
        return None, {**report, "status": "poor_image_coverage"}
    est = pycolmap.AbsolutePoseEstimationOptions()
    est.ransac.max_error = limit
    est.ransac.random_seed = options.seed
    pnp = pycolmap.estimate_absolute_pose(xy[train], xyz[train], query.camera, est)
    focal, principal = np.split(query.camera.params, 2)
    sigma_r = np.deg2rad(priors.rotation_sigma_deg)
    center = start.inverse().translation
    rotation = start.rotation.matrix()

    def step_from(pose):
        return np.r_[
            Rotation.from_matrix(pose.rotation.matrix() @ rotation.T).as_rotvec()
            / sigma_r,
            (pose.inverse().translation - center) / priors.position_sigma,
        ]

    def project(step, points):
        r = Rotation.from_rotvec(step[:3] * sigma_r).as_matrix() @ rotation
        c = center + step[3:] * priors.position_sigma
        local = (points - c) @ r.T
        uv = local[:, :2] / np.maximum(local[:, 2:], 1e-8) * focal + principal
        return uv, local[:, 2]

    def residual(step, support):
        uv, _ = project(step, xyz[support])
        delta = uv - xy[support]
        weight = np.sqrt(2 / (1 + np.sqrt(1 + np.sum(delta**2, axis=1))))
        return np.r_[
            (delta * weight[:, None]).ravel() * np.sqrt(min(1.0, 2 / len(support))),
            step,
        ]

    def errors(step):
        uv, depth = project(step, xyz)
        return np.where(depth > 0, np.linalg.norm(uv - xy, axis=1), np.inf)

    zero = np.zeros(6)

    def credible(step):
        return all(np.linalg.norm(part) <= 4 for part in np.split(step, 2))

    prior_errors = errors(zero)
    candidates = [
        ("initial_pose", zero, np.flatnonzero(train & (prior_errors <= 2 * limit)))
    ]
    report["initial_support"] = len(candidates[0][2])
    report["pnp_inliers"] = int(pnp["num_inliers"]) if pnp is not None else 0
    if pnp is not None and pnp["num_inliers"] >= 8:
        proposal = step_from(pnp["cam_from_world"])
        if credible(proposal):
            candidates.append(
                ("pnp", proposal, np.flatnonzero(train)[pnp["inlier_mask"]])
            )
        elif np.isfinite(proposal).all():
            report["pnp_rejection"] = {
                "reason": "outside_pose_gate",
                "center_delta_m": float(
                    np.linalg.norm(proposal[3:]) * priors.position_sigma
                ),
                "rotation_delta_deg": float(
                    np.linalg.norm(proposal[:3]) * priors.rotation_sigma_deg
                ),
            }
        else:
            report["pnp_rejection"] = {"reason": "nonfinite_pose"}

    before = float(np.minimum(prior_errors[~train], limit).mean())
    minimum_held = max(3, (~train).sum() * options.geometric_min_inlier_ratio)
    attachable = np.array([idx is not None for _, idx, _ in edges])
    best = None
    trials = {}
    for name, initial, support in candidates:
        if len(support) < 8:
            continue
        step, evaluations = initial, 0
        if options.registration_iterations:
            fit = least_squares(
                residual,
                initial,
                args=(support,),
                max_nfev=options.registration_iterations + 1,
            )
            step, evaluations = fit.x, fit.nfev
        if not np.isfinite(step).all():
            trials[name] = {"status": "nonfinite_pose", "evaluations": evaluations}
            continue
        err = errors(step)
        held = err[~train]
        held_after = float(np.minimum(held, limit).mean())
        inliers = err <= limit
        details = {
            "center_update_m": float(np.linalg.norm(step[3:]) * priors.position_sigma),
            "rotation_update_deg": float(
                np.linalg.norm(step[:3]) * priors.rotation_sigma_deg
            ),
            "attachable_inliers": int((inliers & attachable).sum()),
            "held_out": len(held),
            "held_inliers": int((held <= limit).sum()),
            "held_before_px": before,
            "held_after_px": held_after,
            "inliers": int(inliers.sum()),
            "evaluations": evaluations,
            "status": "pose_validation_failed",
        }
        trials[name] = details
        if not credible(step):
            details["status"] = "outside_pose_gate"
            continue
        if (
            details["attachable_inliers"] < 3
            or details["inliers"] < 12
            or details["held_inliers"] < minimum_held
            or held_after > before + 0.25
        ):
            continue
        uv = xy[inliers]
        spread = np.linalg.svd(uv - uv.mean(axis=0), compute_uv=False)
        if spread[-1] / np.sqrt(len(uv)) < limit:
            details["status"] = "poor_image_coverage"
            continue
        # Use the same robust visual weight and standardized pose penalty as the fit.
        cost = 2 * np.mean(np.hypot(1, np.minimum(held, limit)) - 1) + 0.5 * (
            step @ step
        )
        details.update(status="accepted", validation_cost=float(cost))
        if best is None or cost < best[0]:
            best = cost, name, initial, step, inliers

    report["trials"] = trials
    if best is None:
        if trials:
            report.update(
                min(
                    trials.values(),
                    key=lambda trial: trial.get("held_after_px", np.inf),
                )
            )
        elif "pnp_rejection" in report:
            report["status"] = report["pnp_rejection"]["reason"]
        else:
            report["status"] = "insufficient_inliers"
        return None, report

    _, name, initial, step, inliers = best

    def pose_at(delta):
        r = Rotation.from_rotvec(delta[:3] * sigma_r).as_matrix() @ rotation
        c = center + delta[3:] * priors.position_sigma
        return pycolmap.Rigid3d(pycolmap.Rotation3d(r), -r @ c)

    report.update(trials[name])
    report.update(
        status="registered",
        selected_start=name,
        ba_start_camera_to_world=pose_at(initial).inverse().matrix().tolist(),
    )
    return (pose_at(step), [edges[i] for i in np.flatnonzero(inliers)]), report


def _rank_seeds(links, initial, names, cache, pixels, min_angle, max_error, preferred):
    from .database import _prior_inliers

    seeds = []
    poses = {i: initial.cam_from_world(names[i]) for i in links}
    cameras = {i: cache.cameras[cache.images[i].camera_id] for i in links}
    rays = {
        i: np.column_stack(
            (cameras[i].cam_from_img(pixels[i]), np.ones(len(pixels[i])))
        )
        for i in links
    }
    min_tangent = np.tan(np.deg2rad(min_angle))
    for a in links:
        for b, matches in links[a].items():
            if a >= b or len(matches) < 16:
                continue
            relative = poses[b] * poses[a].inverse()
            if np.linalg.norm(relative.translation) < 1e-9:
                continue
            ray_a, ray_b = rays[a][matches[:, 0]], rays[b][matches[:, 1]]
            rotated = ray_a @ relative.rotation.matrix().T
            dot = np.sum(rotated * ray_b, axis=1)
            cross = np.linalg.norm(np.cross(rotated, ray_b), axis=1)
            angle_ok = (dot > 0) & (cross >= min_tangent * dot)
            if angle_ok.sum() < 16:
                continue
            # A match verified at a different pose may miss its epipolar line
            # or lie behind the seed cameras at their actual metric poses.
            consistent, _ = _prior_inliers(
                relative,
                ray_a,
                ray_b,
                cameras[a].params[:2],
                cameras[b].params[:2],
                max_error,
            )
            viable = matches[angle_ok & consistent]
            support = defaultdict(set)
            for i, j, idx in ((a, b, 0), (b, a, 1)):
                for q, mq in links[i].items():
                    if q != j:
                        repeated = np.isin(mq[:, 0], viable[:, idx])
                        support[q].update(mq[repeated, 1].tolist())
            seeds.append(
                (
                    {names[a], names[b]} == set(preferred or ()),
                    max(map(len, support.values()), default=0),
                    len(viable),
                    a,
                    b,
                )
            )
    return sorted(seeds, reverse=True)


def _restart_seeds(seeds, registered, alternate):
    # Boundary pairs try to bridge the current map. An interior pair can also
    # grow a different map because it triangulates landmarks from fresh poses.
    boundary = [seed for seed in seeds if not set(seed[-2:]) <= registered]
    boundary.sort(
        key=lambda seed: (len(registered.intersection(seed[-2:])) == 1, seed),
        reverse=True,
    )
    if alternate is not None and alternate in seeds:
        return [alternate, *(seed for seed in boundary if seed != alternate)]
    return boundary


def _register_pose(model, image_id, pose):
    image = model.image(image_id)
    model.frame(image.frame_id).set_cam_from_world(image.camera_id, pose)
    model.register_frame(image.frame_id)


def _visual_pose(model, q, refs, pixels, links, direct, start, priors, options):
    """Try existing tracks first and retain their diagnostics on a warp retry."""
    query = model.image(q)
    result, detail = _localize(model, query, direct, start, priors, options)
    detail["source"] = "verified_tracks"
    if result is not None:
        return result, detail
    edges = _transfer_landmarks(model, q, refs, pixels, links, direct)
    result, retry = _localize(model, query, edges, start, priors, options)
    retry.update(source="verified_tracks_and_local_warp", direct_attempt=detail)
    return result, retry


def _grow(
    model,
    manager,
    triangulator,
    tri,
    seed_pair,
    links,
    pixels,
    names,
    initial,
    priors,
    options,
    depth=None,
):
    if depth is None and options.early_depth_priors:
        depth = EarlyDepth(
            options.early_depth_priors, pixels, options.early_depth_detail
        )
    order = list(seed_pair)
    details = {}
    rescue = depth is not None and options.early_depth_mode == "rescue"
    stalled = False
    while True:
        remaining = set(links).difference(order)
        ranked = [
            (sum(len(links[q][i]) for i in order if i in links[q]), q)
            for q in remaining
        ]
        for strength, q in sorted(ranked, reverse=True):
            if not strength:
                continue
            refs = [i for i in order if i in links[q]]
            refs.sort(key=lambda i: len(links[i][q]), reverse=True)
            query = model.image(q)
            start = initial.cam_from_world(query.name)
            solution = None
            detail = {"status": "insufficient_tracks"}
            if not stalled:
                edges = _map_observations(model, q, refs, links)
                solution, detail = _visual_pose(
                    model, q, refs, pixels, links, edges, start, priors, options
                )
            if (
                solution is None
                and depth
                and (stalled or options.early_depth_mode in ("pnp", "all"))
            ):
                proposal, evidence = depth.propose(
                    model, q, refs, links, start, priors, options
                )
                if proposal is not None:
                    solution, detail = (proposal, []), evidence
                    detail["source"] = "metric_pnp"
                    if stalled:
                        detail["after_rgb_stall"] = True
                elif stalled:
                    details[query.name]["depth_retry"] = evidence["status"]
                    continue
            detail["attempts"] = details.get(query.name, {}).get("attempts", 0) + 1
            detail["references"] = [names[i] for i in refs]
            details[query.name] = detail
            if solution is None:
                continue
            pose, inliers = solution
            detail.update(
                initial_camera_to_world=start.inverse().matrix().tolist(),
                refined_camera_to_world=pose.inverse().matrix().tolist(),
            )
            _register_pose(model, q, pose)
            for pid, idx, _ in inliers:
                if idx is None:
                    continue
                manager.add_observation(pid, pycolmap.TrackElement(q, idx))
            triangulator.triangulate_image(tri, q)
            changed = {
                p.point3D_id for p in model.images[q].points2D if p.has_point3D()
            }
            if depth:
                backed = changed.intersection(depth.backed)
                if backed:
                    manager.filter_points3D(options.geometric_max_error, 0.0, backed)
                    changed -= backed
            manager.filter_points3D(options.geometric_max_error, tri.min_angle, changed)
            if depth and (
                options.early_depth_mode in ("weak", "all")
                or (rescue and (backed or query.num_points3D < 16))
            ):
                detail["weak_points"] = [
                    row
                    for i in refs[:2]
                    for row in depth.add_weak(
                        model,
                        manager,
                        i,
                        q,
                        links[i][q],
                        tri.min_angle,
                        options.geometric_max_error,
                    )
                ]
            if detail["source"] == "metric_pnp" and query.num_points3D < 3:
                manager.deregister_frame(query.frame_id)
                detail.update(status="no_map_connection", weak_points=[])
                continue
            order.append(q)
            stalled = False
            break
        else:
            # All visual candidates must fail on the same, unchanged map.
            # After each rescue give visual registration priority again.
            if rescue and not stalled and any(strength for strength, _ in ranked):
                stalled = True
                continue
            break
    return order, details


def _bridge_stalled_view(
    model, order, graph, tri, links, pixels, initial, priors, options
):
    from .registration import _refine_pose
    from .seed_landmarks import sampson_pixels

    registered = set(order)
    candidates = sorted(
        (
            (sum(len(m) for i, m in adj.items() if i in registered), q)
            for q, adj in links.items()
            if q not in registered
        ),
        reverse=True,
    )
    for _, q in candidates:
        query = model.image(q)
        prior = initial.cam_from_world(query.name)
        neighbors = [(i, m) for i, m in links[q].items() if i in registered]
        if len(neighbors) < 2:
            continue
        # Share the same spatial split across references observing the query.
        keys = np.unique(np.concatenate([m[:, 0] for _, m in neighbors]))
        if len(keys) < options.min_matches:
            continue
        train = _pose_train_mask(pixels[q][keys], options.seed + q)
        fit, validation = [], {}
        for i, matches in neighbors:
            query_keys, ref_keys = matches.T
            ref = model.image(i)
            if (
                np.linalg.norm(ref.projection_center() - prior.inverse().translation)
                < 1e-6
            ):
                continue
            xy = ref.camera.cam_from_img(pixels[i][ref_keys])
            uv = query.camera.cam_from_img(pixels[q][query_keys])
            a, b = (np.column_stack((v, np.ones(len(v)))) for v in (xy, uv))
            used = train[np.searchsorted(keys, query_keys)]
            if used.sum() < 8 or (~used).sum() < 3:
                continue
            pose = ref.cam_from_world().inverse()
            focal = ref.camera.params[:2]
            fit.append((pose, a[used], b[used], focal))
            validation[i] = (
                pose,
                a[~used],
                b[~used],
                focal,
                query_keys[~used],
                ref_keys[~used],
            )
        if len(fit) < 2:
            continue
        result = _refine_pose(
            fit,
            query.camera,
            prior,
            priors,
            np.empty((0, 2)),
            np.empty((0, 3)),
            options.geometric_max_error,
            joint_prior_ba=True,
        )
        if result is None:
            continue
        pose, _ = result
        delta = pose * prior.inverse()
        center_step = np.linalg.norm(
            pose.inverse().translation - prior.inverse().translation
        )
        angle = np.rad2deg(delta.rotation.angle())
        if (
            center_step > 4 * priors.position_sigma
            or angle > 4 * priors.rotation_sigma_deg
        ):
            continue
        trial = pycolmap.Reconstruction(model)
        _register_pose(trial, q, pose)
        manager = pycolmap.ObservationManager(trial, graph)
        mapper = pycolmap.IncrementalTriangulator(graph, trial, manager)
        mapper.triangulate_image(tri, q)
        im = trial.image(q)
        ids = {p.point3D_id for p in im.points2D if p.has_point3D()}
        manager.filter_points3D(options.geometric_max_error, tri.min_angle, ids)
        # Each supporting edge needs independent tiles, positive triangulated
        # landmarks shared with that actual reference, and held-out epipolar support.
        supported = {}
        accepted_keys = set()
        for i, (ref, a, b, focal, held_keys, ref_keys) in validation.items():
            relative = pose * ref
            err = abs(
                sampson_pixels(
                    relative.rotation.matrix(),
                    relative.translation,
                    a,
                    b,
                    focal,
                    query.camera.params[:2],
                )
            )
            hits = []
            for key, ref_key in zip(
                held_keys[err <= options.geometric_max_error],
                ref_keys[err <= options.geometric_max_error],
            ):
                obs = im.point2D(int(key))
                if obs.has_point3D() and any(
                    e.image_id == i and e.point2D_idx == ref_key
                    for e in trial.point3D(obs.point3D_id).track.elements
                ):
                    hits.append(int(key))
            if len(hits) >= max(3, len(held_keys) * options.geometric_min_inlier_ratio):
                supported[model.image(i).name] = len(hits)
                accepted_keys.update(hits)
        if len(supported) < 2 or len(accepted_keys) < 12:
            continue
        uv = pixels[q][sorted(accepted_keys)]
        spread = np.linalg.svd(uv - uv.mean(axis=0), compute_uv=False)
        if spread[-1] < options.geometric_max_error * np.sqrt(len(uv)):
            continue
        if track_component_sizes(trial) == [len(order) + 1]:
            return (
                trial,
                q,
                {
                    "status": "registered",
                    "source": "multireference_epipolar",
                    "held_support_by_reference": supported,
                    "held_inliers": len(accepted_keys),
                    "references": [model.image(i).name for i in validation],
                    "inliers": int(im.num_points3D),
                    "center_update_m": float(center_step),
                    "rotation_update_deg": float(angle),
                    "initial_camera_to_world": prior.inverse().matrix().tolist(),
                    "refined_camera_to_world": pose.inverse().matrix().tolist(),
                },
            )
    return None


def _resume_stalled_map(
    model, order, details, graph, tri, links, pixels, names, initial, priors, options
):
    from .metric_ba import adjust

    rounds = []
    while 3 <= len(order) < len(names):
        # Keep the last connected map if optimization cannot recover a view.
        trial = pycolmap.Reconstruction(model)
        manager = pycolmap.ObservationManager(trial, graph)
        triangulator = pycolmap.IncrementalTriangulator(graph, trial, manager)
        report = {"before": len(order), "after": len(order), "accepted": False}
        rounds.append(report)
        if not adjust(
            trial,
            [trial.image(i) for i in order],
            priors,
            np.deg2rad(priors.rotation_sigma_deg),
            1.0,
            options.prior_iterations,
        ):
            report["reason"] = "bundle_adjustment_did_not_update_map"
            break
        report["completed_observations"] = triangulator.complete_all_tracks(tri)
        report["merged_observations"] = triangulator.merge_all_tracks(tri)
        report["retriangulated_observations"] = triangulator.retriangulate(tri)
        manager.filter_all_points3D(options.geometric_max_error, tri.min_angle)
        if track_component_sizes(trial) != [len(order)]:
            report["reason"] = "refinement_disconnected_map"
            break

        extended, retried = _grow(
            trial,
            manager,
            triangulator,
            tri,
            order,
            links,
            pixels,
            names,
            initial,
            priors,
            options,
        )
        report["after"] = len(extended)
        if len(extended) == len(order):
            report["reason"] = "no_additional_validated_views"
            break
        if track_component_sizes(trial) != [len(extended)]:
            report["reason"] = "registration_disconnected_map"
            break
        report.update(
            accepted=True, recovered=[names[i] for i in extended[len(order) :]]
        )
        model, order = trial, extended
        details.update(retried)
    return model, order, details, rounds


def _registration_graph(db_path, options):
    with pycolmap.Database.open(str(db_path)) as db:
        cache = pycolmap.DatabaseCache.create(db, options.min_matches, False, set())
        names = {im.image_id: im.name for im in db.read_all_images()}
        pixels = {i: db.read_keypoints(i)[:, :2] for i in names}

    graph = cache.correspondence_graph
    links = defaultdict(dict)
    for key in graph.num_correspondences_between_all_images():
        a, b = pycolmap.pair_id_to_image_pair(key)
        matches = graph.find_correspondences_between_images(a, b)
        links[a][b] = matches
        links[b][a] = matches[:, ::-1]

    tri = pycolmap.IncrementalTriangulatorOptions()
    tri.ignore_two_view_tracks = False
    tri.random_seed = options.seed
    return cache, names, pixels, links, tri


def recover_stalled_views(
    model, db_path, images, report_path, initial, priors, options
):
    cache, names, pixels, links, tri = _registration_graph(db_path, options)
    report = json.loads(report_path.read_text())
    by_name = {name: i for i, name in names.items()}
    order = [by_name[name] for name in report["order"]]
    report["landmark_registered"] = len(order)
    while len(order) < len(names):
        bridge = _bridge_stalled_view(
            model,
            order,
            cache.correspondence_graph,
            tri,
            links,
            pixels,
            initial,
            priors,
            options,
        )
        if bridge is None:
            break
        trial, q, detail = bridge
        manager = pycolmap.ObservationManager(trial, cache.correspondence_graph)
        mapper = pycolmap.IncrementalTriangulator(
            cache.correspondence_graph, trial, manager
        )
        extended, details = _grow(
            trial,
            manager,
            mapper,
            tri,
            [*order, q],
            links,
            pixels,
            names,
            initial,
            priors,
            options,
        )
        if track_component_sizes(trial) != [len(extended)]:
            break
        model, order = trial, extended
        report["frames"].update(details)
        report["frames"][names[q]] = detail
        report["order"] = [names[i] for i in order]
        write_json(report_path, report)
    if len(order) > report["landmark_registered"]:
        model.extract_colors_for_all_images(str(images))
        model.update_point_3d_errors()
    return model


def _retry_depth_seed(models, db_path, images, sparse, names, initial, priors, options):
    """On the selected verification graph, break camera-count ties in favor of RGB."""
    count = models[0].num_reg_images() if models else 0
    if count == len(names):
        return models, {"selected": "rgb", "reason": "complete", "rgb": count}
    with TemporaryDirectory(dir=sparse.parent) as directory:
        stage = Path(directory) / "sparse"
        stage.mkdir()
        try:
            trial = incremental_from_priors(
                db_path,
                images,
                stage,
                initial,
                priors,
                replace(options, early_depth_mode="seed"),
            )
        except InsufficientRegistrationGeometry:
            return models, {
                "selected": "rgb" if models else None,
                "rgb": count,
                "reason": "failed_seed",
            }
        size = trial[0].num_reg_images()
        decision = {"rgb": count, "seed": size, "selected": "rgb" if models else None}
        if size > count and track_component_sizes(trial[0]) == [size]:
            decision["selected"] = "seed"
            (sparse / "0").mkdir(parents=True, exist_ok=True)
            copyfile(
                stage.parent / "incremental_registration.json",
                sparse.parent / "incremental_registration.json",
            )
            return trial, decision
        return models, decision


def register_with_seed_retry(
    register_rgb, db_path, images, sparse, names, initial, priors, options, stats=None
):
    """Run RGB first. A failed candidate must not replace the original report."""
    rgb_options = replace(
        options,
        early_depth_mode="all",
        early_depth_priors=None,
        early_depth_guard=False,
    )
    try:
        models, stats, initial = register_rgb(rgb_options)
    except InsufficientRegistrationGeometry:
        models = None
    models, decision = _retry_depth_seed(
        models, db_path, images, sparse, names, initial, priors, options
    )
    selection = sparse.parent / "depth_seed_selection.json"
    write_json(selection, decision)
    if models is None:
        raise InsufficientRegistrationGeometry(
            f"RGB registration and depth seed retry both failed; see {selection}"
        )
    return models, stats, initial


def incremental_from_priors(
    db_path, images, sparse, initial, priors, options, preferred=None
):
    if options.early_depth_mode == "coverage":
        # Direct graph replays bypass the pipeline's pose-selection wrapper.
        with pycolmap.Database.open(str(db_path)) as database:
            names = [im.name for im in database.read_all_images()]

        def register_rgb(rgb_options):
            models = incremental_from_priors(
                db_path, images, sparse, initial, priors, rgb_options, preferred
            )
            return models, None, initial

        return register_with_seed_retry(
            register_rgb, db_path, images, sparse, names, initial, priors, options
        )[0]

    cache, names, pixels, links, tri = _registration_graph(db_path, options)
    graph = cache.correspondence_graph
    seeds = _rank_seeds(
        links,
        initial,
        names,
        cache,
        pixels,
        tri.min_angle,
        options.geometric_max_error,
        preferred,
    )
    depth = (
        EarlyDepth(options.early_depth_priors, pixels, options.early_depth_detail)
        if options.early_depth_priors
        else None
    )
    seen = {s[-2:] for s in seeds}
    # If no pair passed the prior angle test, allow a depth correction to
    # recover a seed. The corrected pair still has to pass normal triangulation.
    if depth and (
        options.early_depth_mode in ("weak", "all", "rescue")
        or (options.early_depth_mode == "seed" and not seeds)
    ):
        seeds.extend(
            sorted(
                [
                    (False, 0, len(m), i, j)
                    for i in links
                    for j, m in links[i].items()
                    if i < j and (i, j) not in seen and len(m) >= 16
                ],
                reverse=True,
            )
        )

    # Give one restart to the pair with the strongest third-view support
    # after weighting by the fraction of usable seed matches.
    def weighted_support(seed):
        _, support, viable, a, b = seed
        return support * viable / len(links[a][b]), viable, a, b

    alternate = max((s for s in seeds if s[1] > 0), key=weighted_support, default=None)
    attempts = []
    report = {
        "units": "meters",
        "seed_attempts": attempts,
        "iteration_limit": options.registration_iterations,
    }
    path = sparse.parent / "incremental_registration.json"
    best_model = None
    best_order = []
    best_details = {}
    best_attempt = None
    while seeds:
        selected = seeds.pop(0)
        _, _, _, a, b = selected
        weighted_retry = bool(attempts) and selected == alternate
        if selected == alternate:
            alternate = None
        model = pycolmap.Reconstruction()
        model.load(cache)
        manager = pycolmap.ObservationManager(model, graph)
        triangulator = pycolmap.IncrementalTriangulator(graph, model, manager)

        if depth:
            depth.backed.clear()
        first, second = (initial.cam_from_world(names[i]) for i in (a, b))
        _register_pose(model, a, first)
        seed_info = {}
        fallback_seed = (
            depth
            and options.early_depth_mode == "rescue"
            and (selected[2] < 16 or (a, b) not in seen)
        )
        if depth and (options.early_depth_mode in ("seed", "all") or fallback_seed):
            proposal, seed_info = depth.propose(
                model, b, [a], links, second, priors, options, seed=True
            )
            if proposal is not None:
                first, second = split_correction(first, second, proposal)
                im = model.image(a)
                model.frame(im.frame_id).set_cam_from_world(im.camera_id, first)
        _register_pose(model, b, second)
        triangulator.triangulate_image(tri, b)
        manager.filter_all_points3D(options.geometric_max_error, tri.min_angle)
        weak = []
        if depth and (
            options.early_depth_mode in ("weak", "all")
            or (options.early_depth_mode == "rescue" and model.num_points3D() < 16)
        ):
            weak = depth.add_weak(
                model,
                manager,
                a,
                b,
                links[a][b],
                tri.min_angle,
                options.geometric_max_error,
            )
        attempts.append(
            dict(
                **({"depth_seed": seed_info, "weak_points": weak} if depth else {}),
                pair=[names[a], names[b]],
                weighted_support_restart=weighted_retry,
                both_in_previous_map=a in best_order and b in best_order,
                seed_points=model.num_points3D(),
                baseline_m=float(
                    np.linalg.norm(
                        model.image(a).projection_center()
                        - model.image(b).projection_center()
                    )
                ),
            )
        )
        if model.num_points3D() < 16:
            continue
        order, details = _grow(
            model,
            manager,
            triangulator,
            tri,
            (a, b),
            links,
            pixels,
            names,
            initial,
            priors,
            options,
            depth=depth,
        )
        attempts[-1]["registered_images"] = len(order)
        if len(order) < 3:
            continue
        if len(order) > len(best_order):
            best_model, best_order, best_details = model, order, details
            best_attempt = attempts[-1]
        if (
            len(order) == len(names)
            or sum(x.get("registered_images", 0) >= 3 for x in attempts) >= 3
        ):
            break
        seeds = _restart_seeds(seeds, set(best_order), alternate)
    if best_model is not None:
        model, order, details = best_model, best_order, best_details
        if options.recover_stalled and len(order) < len(names):
            best_attempt["registered_before_map_refinement"] = len(order)
            model, order, details, rounds = _resume_stalled_map(
                model,
                order,
                details,
                graph,
                tri,
                links,
                pixels,
                names,
                initial,
                priors,
                options,
            )
            best_attempt.update(map_refinement=rounds, registered_images=len(order))
        a, b = order[:2]
        report.update(
            order=[names[i] for i in order],
            frames={
                n: details.get(n, {"status": "insufficient_tracks"})
                for i, n in names.items()
                if i not in (a, b)
            },
        )
        if depth:
            report["selected_seed"] = best_attempt
        write_json(path, report)
        model.extract_colors_for_all_images(str(images))
        model.update_point_3d_errors()
        (sparse / "0").mkdir(exist_ok=True)
        return {0: model}
    write_json(path, report)
    raise InsufficientRegistrationGeometry(
        f"No seed supported a validated third view; see {path}"
    )


def _frozen_pose(model, q, refs, pixels, links, priors, options, depth):
    """Require real track associations even when local warps aid localization."""
    im = model.image(q)
    start = priors.cam_from_world(im.name)
    direct = _map_observations(model, q, refs, links)
    if len(direct) < 3 and depth is None:
        return (
            None,
            [],
            {"status": "insufficient_map_support", "candidates": len(direct)},
        )
    result, info = _visual_pose(
        model, q, refs, pixels, links, direct, start, priors, options
    )
    if result is not None:
        pose, inliers = result
        # A warp can add synthetic observations. Only verified pairs may
        # attach the new camera to the optimized landmarks.
        verified = {(pid, idx) for pid, idx, _ in direct}
        keep = [e for e in inliers if (e[0], e[1]) in verified]
        info["map_links"] = len(keep)
        if len(keep) >= 3:
            return pose, keep, info
        info["status"] = "insufficient_map_support"
    if depth is None:
        return None, [], info

    # Optional depth experiment, never used by the final RGB retry.
    from .early_depth import _error

    pose, evidence = depth.propose(model, q, refs, links, start, priors, options)
    evidence.update(source="metric_pnp", visual_attempt=info)
    keep = []
    if pose is not None and direct:
        target = np.stack([uv for _, _, uv in direct])
        xyz = np.stack([model.point3D(pid).xyz for pid, _, _ in direct])
        errors = _error(im.camera, pose, target, xyz)
        keep = [
            e for e, err in zip(direct, errors) if err <= options.geometric_max_error
        ]
    evidence["map_links"] = len(keep)
    return pose, keep, evidence


def extend_frozen_map(model, db_path, priors, options, *, use_depth=True):
    """Retry missing views once against the original BA cameras and landmarks.

    The optional depth experiment can also create dual-depth links and use
    them in subsequent rounds. PriMo's final pass is strictly visual.
    """
    cache, names, pixels, links, _ = _registration_graph(db_path, options)
    # Serialized COLMAP models omit unregistered images.
    if any(i not in model.images for i in links):
        model.load(cache)
    manager = pycolmap.ObservationManager(model, cache.correspondence_graph)
    depth = (
        EarlyDepth(options.early_depth_priors, pixels)
        if use_depth and options.early_depth_priors
        else None
    )
    report = {"before": model.num_reg_images(), "frames": {}}
    while True:
        registered = set(model.reg_image_ids())
        for q in sorted(set(names) - registered):
            refs = sorted(
                registered.intersection(links[q]), key=lambda i: (-len(links[q][i]), i)
            )
            if not refs:
                report["frames"][names[q]] = {"status": "no_registered_references"}
                continue
            pose, keep, info = _frozen_pose(
                model, q, refs, pixels, links, priors, options, depth
            )
            info.update(
                round_start=len(registered), references=[names[i] for i in refs]
            )
            report["frames"][names[q]] = info
            if pose is None:
                continue
            _register_pose(model, q, pose)
            if len(keep) >= 3:
                for pid, k, _ in keep:
                    manager.add_observation(pid, pycolmap.TrackElement(q, k))
            elif depth is not None:
                # Experimental metric PnP can instead validate both endpoints.
                rows = [
                    row
                    for i in refs[:3]
                    for row in depth.add_weak(
                        model,
                        manager,
                        i,
                        q,
                        links[i][q],
                        180.0,
                        options.geometric_max_error,
                    )
                ]
                info["dual_depth_links"] = len(rows)
                if len(rows) < 12:
                    manager.deregister_frame(model.image(q).frame_id)
                    info["status"] = "insufficient_map_support"
                    continue
            info.update(
                status="registered",
                initial_camera_to_world=priors.poses[names[q]][:3].tolist(),
                refined_camera_to_world=pose.inverse().matrix().tolist(),
            )
        if depth is None or model.num_reg_images() == len(registered):
            break
    report["after"] = model.num_reg_images()
    if report["after"] > report["before"]:
        model.update_point_3d_errors()
    return report


def finalize_registration(model, db_path, names, priors, options, refinement):
    """Validate the BA map and synchronize its final registration record."""
    components = track_component_sizes(model)
    if components != [model.num_reg_images()]:
        raise RuntimeError(f"Final BA disconnected the incremental map: {components}")
    refinement["registered_component_sizes"] = components
    if (
        not options.post_ba_retry
        or model.num_reg_images() == len(names)
        or refinement.get("solver") == "initial_map"
    ):
        return

    path = Path(db_path).parent / "incremental_registration.json"
    registration = json.loads(path.read_text())
    before = {
        i: model.image(i).cam_from_world().matrix() for i in model.reg_image_ids()
    }
    count = model.num_points3D()
    retry = extend_frozen_map(model, db_path, priors, options, use_depth=False)
    if model.num_points3D() != count or any(
        not np.array_equal(model.image(i).cam_from_world().matrix(), pose)
        for i, pose in before.items()
    ):
        raise RuntimeError("Visual retry changed the frozen map")
    recovered = []
    for name, detail in retry.pop("frames").items():
        detail["stage"] = "post_ba_retry"
        detail["before_retry"] = registration["frames"][name]
        registration["frames"][name] = detail
        if detail["status"] == "registered":
            recovered.append(name)
    if recovered:
        components = track_component_sizes(model)
        if components != [model.num_reg_images()]:
            raise RuntimeError(f"Disconnected post-BA registration: {components}")
        refinement["registered_component_sizes"] = components
    registration["order"].extend(recovered)
    if set(registration["order"]) != {
        model.image(i).name for i in model.reg_image_ids()
    }:
        raise RuntimeError("Final camera list disagrees with registration report")
    retry["recovered"] = recovered
    refinement["post_ba_retry"] = registration["post_ba_retry"] = retry
    write_json(path, registration)
