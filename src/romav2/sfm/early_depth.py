"""Metric observations for bootstrap, weak rays and absolute pose proposals."""

from pathlib import Path

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation

from .depth import sample_depth_spread


def stable(depth, spread):
    return np.isfinite(depth) & (depth > 0) & (spread <= 0.02 + 0.02 * depth)


def fill_missing_endpoint(raw, spread, prompt, prompt_spread):
    """Fill one unstable endpoint only. Keep the opposite metric anchor."""
    known = stable(raw, spread)
    rescue = ~known & known[:, ::-1] & stable(prompt, prompt_spread)
    rescue &= np.isfinite(raw) & (raw > 0) & (np.abs(prompt - raw) <= 0.08 * raw)
    return np.where(known, raw, np.where(rescue, prompt, np.nan))


def weak_points(origins, rays, depths, min_angle):
    """Constrain the ill-conditioned range along the two rays, in a common frame.

    Origins and rays have shape (N, 2, 3). Rays have camera-frame z=1 so
    depths are optical-axis distances. Reject mutually inconsistent surfaces.
    """
    endpoints = origins + depths[..., None] * rays
    unit = rays / np.linalg.norm(rays, axis=2, keepdims=True)
    dot = (unit[:, 0] * unit[:, 1]).sum(axis=1)
    separation = np.linalg.norm(endpoints[:, 0] - endpoints[:, 1], axis=1)
    valid = (dot > np.cos(np.deg2rad(min_angle))) & (depths > 0).all(axis=1)
    valid &= separation <= 0.04 + 0.03 * depths.min(axis=1)
    return endpoints.mean(axis=1), valid


def _lift(camera, pose, xy, z):
    rays = np.column_stack((camera.cam_from_img(xy), np.ones(len(xy))))
    return pose.inverse().translation, rays @ pose.rotation.matrix(), z


def _error(camera, pose, xy, xyz):
    local = pose * xyz
    uv = local[:, :2] / np.maximum(local[:, 2:], 1e-8)
    focal, principal = np.split(camera.params, 2)
    return np.where(
        local[:, 2] > 0, np.linalg.norm(uv * focal + principal - xy, axis=1), np.inf
    )


class EarlyDepth:
    def __init__(self, directory, pixels, detail=None):
        self.detail = Path(detail) if detail else None
        self.fields = {}
        self.directory = Path(directory)
        self.pixels = pixels
        self.samples = {}
        self.backed = set()

    def sample(self, im, keys):
        i = im.image_id
        if i not in self.samples:
            path = self.directory / f"{im.name}.npy"
            if path.is_file():
                z, spread = sample_depth_spread(
                    path, self.pixels[i], (im.camera.width, im.camera.height)
                )
                if self.detail:
                    pred = self.detail / f"{im.name}.npy"
                    if pred.is_file():
                        self.fields[i] = (
                            z,
                            spread,
                            *sample_depth_spread(
                                pred,
                                self.pixels[i],
                                (im.camera.width, im.camera.height),
                            ),
                        )
                self.samples[i] = np.where(stable(z, spread), z, np.nan)
            else:
                self.samples[i] = None
        if self.samples[i] is None:
            return np.full(len(keys), np.nan)
        return self.samples[i][keys]

    def propose(self, model, q, refs, links, start, priors, options, *, seed=False):
        """One vote per query pixel. Lift only from registered cameras."""
        from .incremental import _localize

        query = model.image(q)
        occupied, edges, xyz = set(), [], []
        source_keys = []
        for i in refs[:3]:
            im = model.image(i)
            a, b = links[i][q].T
            z = self.sample(im, a)
            valid = np.isfinite(z)
            if seed:
                valid &= np.isfinite(self.sample(query, b))
            indices = np.flatnonzero(valid)
            if not len(indices):
                continue
            c, rays, d = _lift(
                im.camera, im.cam_from_world(), self.pixels[i][a[indices]], z[indices]
            )
            for j, point in zip(indices, c + rays * d[:, None]):
                k = int(b[j])
                cell = tuple(np.floor(self.pixels[q][k] / 8).astype(int))
                if cell in occupied:
                    continue
                occupied.add(cell)
                edges.append((None, k, self.pixels[q][k]))
                xyz.append(point)
                if seed:
                    source_keys.append(a[j])
        solution, info = _localize(
            model, query, edges, start, priors, options, lifted=np.asarray(xyz)
        )
        if solution is None:
            return None, info
        pose, _ = solution
        if info["held_after_px"] >= info["held_before_px"] or info[
            "held_inliers"
        ] < max(6, 0.3 * info["held_out"]):
            info.update(status="weak_depth_support")
            return None, info
        if seed:
            # Reverse transfer on the same held-out tiles checks the other
            # sensor's depth and rejects poses fitting only the first image.
            from .incremental import _pose_train_mask

            i = refs[0]
            ref = model.image(i)
            xy = np.stack([p for _, _, p in edges])
            held = ~_pose_train_mask(xy, options.seed + q)
            keys = np.array([k for _, k, _ in edges])[held]
            target = self.pixels[i][np.asarray(source_keys)[held]]
            z = self.sample(query, keys)

            def reverse(candidate):
                c, rays, d = _lift(query.camera, candidate, xy[held], z)
                return _error(
                    ref.camera, ref.cam_from_world(), target, c + rays * d[:, None]
                )

            before, after = reverse(start), reverse(pose)
            limit = options.geometric_max_error
            info["reverse_inliers"] = int((after <= limit).sum())
            if (
                info["reverse_inliers"] < max(6, 0.3 * len(keys))
                or np.minimum(after, limit).mean() >= np.minimum(before, limit).mean()
            ):
                info.update(status="reverse_transfer_failed")
                return None, info
        return pose, info

    def add_weak(self, model, manager, i, q, matches, angle, limit):
        a, b = model.image(i), model.image(q)
        x, y = matches.T
        za, zb = self.sample(a, x), self.sample(b, y)
        rescued = ~np.isfinite(za) | ~np.isfinite(zb)
        if i in self.fields and q in self.fields:
            za, zb = fill_missing_endpoint(
                *[
                    np.column_stack((s[x], t[y]))
                    for s, t in zip(self.fields[i], self.fields[q])
                ]
            ).T
        use = np.isfinite(za) & np.isfinite(zb)
        if not use.any():
            return []
        u, v = self.pixels[i][x[use]], self.pixels[q][y[use]]
        ca, ra, _ = _lift(a.camera, a.cam_from_world(), u, za[use])
        cb, rb, _ = _lift(b.camera, b.cam_from_world(), v, zb[use])
        xyz, good = weak_points(
            np.stack([ca, cb]),
            np.stack([ra, rb], axis=1),
            np.stack([za[use], zb[use]], axis=1),
            angle,
        )
        error = np.maximum(
            _error(a.camera, a.cam_from_world(), u, xyz),
            _error(b.camera, b.cam_from_world(), v, xyz),
        )
        selected = []
        occupied = set()
        indices = np.flatnonzero(use)
        for j in np.lexsort((error, rescued[use])):
            if len(selected) >= 128:
                break
            if error[j] > limit:
                continue
            if not good[j]:
                continue
            cell = tuple(np.floor(v[j] / 16).astype(int))
            if cell in occupied:
                continue
            k, other_key = map(int, matches[indices[j]])
            left, right = a.point2D(k), b.point2D(other_key)
            if left.has_point3D():
                pid = left.point3D_id
                if pid not in self.backed:
                    continue
                if right.has_point3D():
                    if right.point3D_id != pid:
                        continue
                else:
                    point = model.point3D(pid)
                    if any(el.image_id == q for el in point.track.elements):
                        continue
                    if (
                        np.linalg.norm(point.xyz - xyz[j])
                        > 0.04 + 0.03 * zb[indices[j]]
                    ):
                        continue
                    if (
                        _error(
                            b.camera, b.cam_from_world(), v[j : j + 1], point.xyz[None]
                        )[0]
                        > limit
                    ):
                        continue
                    manager.add_observation(pid, pycolmap.TrackElement(q, other_key))
            elif right.has_point3D():
                continue
            else:
                track = pycolmap.Track(
                    [pycolmap.TrackElement(i, k), pycolmap.TrackElement(q, other_key)]
                )
                self.backed.add(manager.add_point3D(xyz[j], track))
            selected.append([i, k, q, other_key])
            occupied.add(cell)
        return selected


def split_correction(first, start, proposal):
    """Share a relative pose correction between two equally uncertain priors."""
    rotation = Rotation.from_matrix(
        start.rotation.matrix().T @ proposal.rotation.matrix()
    )
    r = Rotation.from_rotvec(rotation.as_rotvec() / 2).as_matrix()
    origin = first.inverse().translation
    t = (
        origin
        + start.inverse().translation
        - r @ (origin + proposal.inverse().translation)
    ) / 2
    transform = pycolmap.Rigid3d(pycolmap.Rotation3d(r), t).inverse()
    return first * transform, proposal * transform


def restore_weak(model, directory, report, angle, limit, detail=None):
    """Recheck only recorded pairs after normal BA filtering, at the new poses."""
    from collections import defaultdict

    pairs = defaultdict(list)
    used = defaultdict(set)
    entries = [
        report["selected_seed"],
        *(report["frames"][n] for n in report["order"][2:]),
    ]
    for entry in entries:
        for i, k, q, other_key in entry.get("weak_points", []):
            if not (model.image(i).has_pose and model.image(q).has_pose):
                continue
            if (
                model.image(i).point2D(k).has_point3D()
                or model.image(q).point2D(other_key).has_point3D()
            ):
                continue
            pairs[i, q].append([k, other_key])
            used[i].add(k)
            used[q].add(other_key)
    pixels = {}
    for i, keys in used.items():
        im = model.image(i)
        pixels[i] = np.zeros((max(keys) + 1, 2))
        indices = sorted(keys)
        pixels[i][indices] = [im.point2D(k).xy for k in indices]
    depth = EarlyDepth(directory, pixels, detail)
    manager = pycolmap.ObservationManager(model)
    for (i, q), matches in pairs.items():
        depth.add_weak(model, manager, i, q, np.array(matches), angle, limit)
    return len(depth.backed)


def transfer_scores(before, after, directory, database, limit):
    """Compare the same metric endpoints at two pose sets. No evaluation tracks."""
    from .depth_transfer import build_transfers

    images = sorted(
        (im for im in before.images.values() if im.has_pose), key=lambda im: im.image_id
    )
    factors, stats = build_transfers(
        images, database, Path(directory), 0.05, sampling_seed=0
    )
    if factors is None:
        return None
    k = np.stack([im.camera.params[:2] for im in images])

    def score(model):
        poses = [model.image(im.image_id).cam_from_world() for im in images]
        r = np.stack([pose.rotation.matrix() for pose in poses])
        c = np.stack([pose.inverse().translation for pose in poses])

        def transfer(i, j, x, y):
            world = np.einsum("nji,nj->ni", r[i], x) + c[i]
            local = np.einsum("nij,nj->ni", r[j], world - c[j])
            difference = (
                local[:, :2] / np.maximum(local[:, 2:], 1e-8) - y[:, :2] / y[:, 2:]
            )
            error = np.linalg.norm(difference * k[j], axis=1)
            return np.where(local[:, 2] > 0, np.minimum(error, 2 * limit), 2 * limit)

        a, b = factors.src, factors.dst
        return float(
            0.5
            * (
                transfer(a, b, factors.x, factors.y).mean()
                + transfer(b, a, factors.y, factors.x).mean()
            )
        )

    # A partial sensor graph cannot veto an update to the entire map.
    covered = len(np.unique(np.r_[factors.src, factors.dst]))
    prior, refined = score(before), score(after)
    return dict(
        pairs=stats["pairs"],
        count=len(factors.src),
        before_px=prior,
        after_px=refined,
        covered=covered,
        registered=len(images),
        reject=covered == len(images)
        and len(factors.src) >= 64
        and refined - prior > max(0.25, 0.05 * prior),
    )
