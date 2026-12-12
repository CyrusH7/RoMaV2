"""FP64 Schur solver for the frozen-intrinsics visual BA in the full replay.

Retains the robust visual loss, left pose increments, prior Jacobian, LM
damping and stopping rule of metric_ba.adjust. Optional pose transfer factors retain the CPU implementation.
"""

import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation
import torch
from romav2.sfm.metric_ba import MAX_VISUAL_WEIGHT_PER_IMAGE, _skew


def tensor(a):
    return torch.as_tensor(a, device="cuda")


def add_blocks(values, indices, count):
    out = values.new_zeros((count, *values.shape[1:]))
    out.index_add_(0, indices, values)
    return out


def matvec(m, x):
    return torch.bmm(m, x[:, :, None]).squeeze(2)


def invert3(h):
    cols = torch.linalg.cross(h[:, [1, 2, 0]], h[:, [2, 0, 1]])
    det = (cols[:, 0] * h[:, 0]).sum(1)
    return cols.transpose(1, 2) / det[:, None, None]


def pair_indices(pid):
    """For every point, enumerate its upper-triangular observation pairs once."""
    order = torch.argsort(pid)
    counts = torch.bincount(pid)
    offsets = counts.cumsum(0) - counts
    for length in counts.unique().tolist():
        first = offsets[counts == length]
        if length > 1:
            pairs = torch.triu_indices(length, length, 1, device="cuda")
            yield tuple(order[(first[:, None] + d).flatten()] for d in pairs)


@torch.no_grad()
def solve(
    xyz,
    view,
    point,
    pixels,
    intrinsics,
    rotations,
    centers,
    prior,
    rotation_sigma,
    position_sigma,
    pixel_sigma,
    iterations,
    transfers=None,
):
    n = len(rotations)
    xyz, view, point, pixels = map(tensor, (xyz, view, point, pixels))
    k = tensor(intrinsics)[view]
    weight = MAX_VISUAL_WEIGHT_PER_IMAGE / torch.bincount(
        view, minlength=n
    ).double().clamp_min(MAX_VISUAL_WEIGHT_PER_IMAGE)
    weight = weight[view]
    eye = torch.eye(3, device="cuda", dtype=torch.float64)
    diag = torch.arange(n, device="cuda")
    # Split hot camera sums across multiple bins before the final reduction.
    bins = 128
    slots = view * bins + torch.arange(len(view), device="cuda") % bins
    pairs = list(pair_indices(point))

    def camera_sum(x):
        return add_blocks(x, slots, n * bins).view(n, bins, *x.shape[1:]).sum(1)

    def evaluate(r, c, p, jac):
        R = tensor(r)[view]
        local = matvec(R, p[point] - tensor(c)[view])
        if local[:, 2].min() <= 1e-8:
            return None
        uv = local[:, :2] / local[:, 2:]
        err = (uv * k[:, :2] + k[:, 2:] - pixels) / pixel_sigma
        scale = torch.sqrt(1 + err.square().sum(1))
        orientation = Rotation.from_matrix(r @ prior[:, :3, :3]).as_rotvec()
        res = np.column_stack(
            (orientation / rotation_sigma, (c - prior[:, :3, 3]) / position_sigma)
        )
        cost = float(((scale - 1) * weight).sum()) + 0.5 * np.sum(res**2)
        if transfers is not None:
            cost += transfers.cost(r, c)
        if not jac:
            return cost
        proj = torch.cat(
            (eye[None, :2, :2].expand(len(view), 2, 2), -uv[:, :, None]), 2
        )
        proj *= (k[:, :2] / (pixel_sigma * local[:, 2:]))[:, :, None]
        world = proj @ R
        pose = torch.cat((torch.linalg.cross(local[:, None], proj), -world), 2)
        w = (weight / scale)[:, None, None]
        jt = pose.transpose(1, 2) * w
        pt = world.transpose(1, 2) * w
        angle = np.maximum(np.linalg.norm(orientation, axis=1), 1e-5)
        hat = _skew(orientation)
        coeff = (1 - 0.5 * angle / np.tan(0.5 * angle)) / angle**2
        reg = np.zeros((n, 6, 6))
        reg[:, :3, :3] = (
            np.eye(3) - 0.5 * hat + coeff[:, None, None] * (hat @ hat)
        ) / rotation_sigma
        reg[:, 3:, 3:] = np.eye(3) / position_sigma
        reg = tensor(reg)
        a = camera_sum(jt @ pose) + reg.transpose(1, 2) @ reg
        b = jt @ world
        d = add_blocks(pt @ world, point, len(xyz))
        g = -camera_sum(matvec(jt, err)) - matvec(reg.transpose(1, 2), tensor(res))
        h = -add_blocks(matvec(pt, err), point, len(xyz))
        return cost, a, b, d, g, h

    damping = 1e-3
    accepted = False
    for it in range(10 * iterations):
        factors = evaluate(rotations, centers, xyz, True)
        if factors is None:
            return None
        cost, a, b, d, g, h = factors
        if transfers is not None:
            extra, rhs_extra = transfers.linearize(rotations, centers, 6 * n)
            extra = tensor(extra.toarray()).view(n, 6, n, 6).transpose(1, 2)
            a += extra[diag, diag]
            extra[diag, diag] = 0
            g += tensor(rhs_extra.reshape(n, 6))
        for block in (a, d):
            values = block.diagonal(dim1=1, dim2=2)
            values.add_(damping * values.clamp_min(1e-8))
        inv = invert3(d)
        cross = b @ inv[point]
        schur = b.new_zeros((n * n, 6, 6))
        for ii, jj in pairs:
            for i, j in zip(ii.split(400000), jj.split(400000)):
                schur.index_add_(
                    0, view[i] * n + view[j], cross[i] @ b[j].transpose(1, 2)
                )
        schur = schur.view(n, n, 6, 6)
        schur = -schur - schur.permute(1, 0, 3, 2)
        schur[diag, diag] += a - camera_sum(cross @ b.transpose(1, 2))
        if transfers is not None:
            schur += extra
        rhs = g - camera_sum(matvec(cross, h[point]))
        step = np.linalg.solve(
            schur.permute(0, 2, 1, 3).reshape(n * 6, n * 6).cpu().numpy(),
            rhs.flatten().cpu().numpy(),
        ).reshape(n, 6)
        dp = matvec(
            inv,
            h
            - add_blocks(
                matvec(b.transpose(1, 2), tensor(step)[view]), point, len(xyz)
            ),
        )
        trial = (
            Rotation.from_rotvec(step[:, :3]).as_matrix() @ rotations,
            centers + step[:, 3:],
            xyz + dp,
        )
        value = evaluate(*trial, False)
        if value is not None and value < cost:
            accepted = True
            rotations, centers, xyz = trial
            damping = max(1e-8, damping / 3)
            if cost - value < 1e-7 * max(1, cost):
                break
        else:
            damping *= 10
            if damping > 1e8:
                break
    print(
        "BA steps",
        it + 1,
        "final cost",
        value,
        "peak GB",
        torch.cuda.max_memory_allocated() / 1e9,
        flush=True,
    )
    return (rotations, centers, xyz.cpu().numpy()) if accepted else None


def adjust_rgb(
    model,
    images,
    priors,
    rotation_sigma,
    pixel_sigma,
    iterations,
    *,
    transfers=None,
    report=None,
):
    ids = list(model.points3D)
    if not ids:
        return False
    lookup = {pid: i for i, pid in enumerate(ids)}
    xyz = np.array([model.point3D(i).xyz for i in ids])

    def observations(im):
        idx = im.get_observation_point2D_idxs()
        xy = np.empty((len(idx), 2))
        pid = np.empty(len(idx), dtype=np.int64)
        for j, k in enumerate(idx):
            p = im.point2D(k)
            xy[j] = p.xy
            pid[j] = lookup[p.point3D_id]
        return xy, pid

    xy, point = zip(*(observations(im) for im in images))
    view = np.repeat(np.arange(len(images)), [len(p) for p in xy])
    result = solve(
        xyz,
        view,
        np.concatenate(point),
        np.vstack(xy),
        np.stack([im.camera.params for im in images]),
        np.stack([im.cam_from_world().rotation.matrix() for im in images]),
        np.stack([im.projection_center() for im in images]),
        np.stack([priors.poses[im.name] for im in images]),
        rotation_sigma,
        priors.position_sigma,
        pixel_sigma,
        iterations,
        transfers=transfers,
    )
    if result is None:
        return False
    rotations, centers, xyz = result
    if transfers is not None:
        before = transfers.held_score(
            np.stack([im.cam_from_world().rotation.matrix() for im in images]),
            np.stack([im.projection_center() for im in images]),
        )
        after = transfers.held_score(rotations, centers)
        if report is not None:
            report.update(
                held_before=before, held_after=after, accepted=bool(after < before)
            )
        if not after < before:
            return False
    for im, r, c in zip(images, rotations, centers):
        model.frame(im.frame_id).set_cam_from_world(
            im.camera_id, pycolmap.Rigid3d(pycolmap.Rotation3d(r), -r @ c)
        )
    for pid, pt in zip(ids, xyz):
        model.point3D(pid).xyz = pt
    return True
