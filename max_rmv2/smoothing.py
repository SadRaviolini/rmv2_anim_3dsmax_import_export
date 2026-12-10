"""Compute 32-bit 3ds Max smoothing groups from imported normals and mesh topology.

Pure NumPy/Python implementation with zero `pymxs` imports so it can run both
inside 3ds Max 2026 and in headless Linux unit tests.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


def sg_uint32_to_max_int32(mask: int) -> int:
    """Convert an unsigned 32-bit smoothing-group mask to MAXScript signed int32.

    MAXScript's ``setFaceSmoothGroup`` expects a signed 32-bit ``<integer>``
    where bit 31 (SG 32, ``0x80000000``) is represented as ``-2147483648``.
    """
    u = int(mask) & 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def _pick_least_conflicting_bit(
    hard_neighbors: set[int],
    sg: np.ndarray,
) -> int:
    """Return bit index 0..31 minimizing conflicts with `hard_neighbors`."""
    best_bit = 0
    best_count = len(hard_neighbors) + 1
    for b in range(32):
        bit = 1 << b
        cnt = 0
        for h in hard_neighbors:
            if int(sg[h]) & bit:
                cnt += 1
        if cnt == 0:
            return b
        if cnt < best_count:
            best_count = cnt
            best_bit = b
    return best_bit


def _lowest_free_bit(forbidden_mask: int) -> int | None:
    """Return the lowest bit index in 0..31 not set in `forbidden_mask`, or None."""
    free = (~forbidden_mask) & 0xFFFFFFFF
    if free == 0:
        return None
    lsb = free & -free
    return int(lsb.bit_length() - 1)


def compute_smoothing_groups(
    positions: np.ndarray,
    tris: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    normals_per_loop: bool = False,
    normal_angle_deg: float = 5.0,
    fallback_angle_deg: float = 35.0,
    pos_tol: float | None = None,
) -> np.ndarray:
    """Compute per-face 32-bit 3ds Max smoothing-group bitmasks.

    Matches vertices spatially across split seams (UV splits, hard-edge vertex
    splits) regardless of scene unit scale, classifies shared geometric edges as
    smooth or hard using explicit normals (falling back to geometric dihedral
    angle when normals are unavailable or degenerate), and colors smooth islands
    into 3ds Max's 32 smoothing-group bits (handling self-conflicting slit
    islands with multi-bit masks).

    Returns ``(nf,)`` ``np.uint32`` array of bitmasks.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    nv = len(pos)
    nf = len(faces)
    if nf == 0:
        return np.zeros((0,), dtype=np.uint32)
    if nv == 0:
        return np.zeros((nf,), dtype=np.uint32)

    # Resolve per-corner normals carefully: always prefer (nv, 3) when
    # `normals_per_loop=False`, even if nv == nf * 3 (e.g. a single triangle).
    corner_nrm: np.ndarray | None = None
    if normals is not None:
        nrm = np.asarray(normals, dtype=np.float64)
        if nrm.ndim == 2 and nrm.shape[1] == 3:
            if normals_per_loop and nrm.shape[0] == nf * 3:
                corner_nrm = nrm.reshape(nf, 3, 3)
            elif nrm.shape[0] == nv:
                corner_nrm = nrm[faces]
            elif nrm.shape[0] == nf * 3:
                corner_nrm = nrm.reshape(nf, 3, 3)
        elif nrm.ndim == 3 and nrm.shape == (nf, 3, 3):
            corner_nrm = nrm

    if corner_nrm is not None:
        finite = np.isfinite(corner_nrm).all(axis=2)
        safe_c = np.where(finite[..., None], corner_nrm, 0.0)
        lens = np.linalg.norm(safe_c, axis=2)
        valid_corner = finite & (lens > 1e-6)
        denom = np.where(valid_corner, lens, 1.0)[..., None]
        unit_corner = np.where(valid_corner[..., None], safe_c / denom, 0.0)
    else:
        valid_corner = np.zeros((nf, 3), dtype=bool)
        unit_corner = np.zeros((nf, 3, 3), dtype=np.float64)

    # Scale-adaptive spatial vertex welding so UV seams & hard splits match
    p_finite = np.isfinite(pos).all(axis=1)
    p_safe = np.where(p_finite[:, None], pos, 0.0)
    bbox_diag = float(np.linalg.norm(p_safe.max(axis=0) - p_safe.min(axis=0)))
    tol = max(float(pos_tol), 1e-12) if pos_tol is not None else max(bbox_diag * 1e-5, 1e-6)
    qpos = np.round(p_safe / tol).astype(np.int64)
    _, spatial_vid = np.unique(qpos, axis=0, return_inverse=True)
    face_sv = spatial_vid[faces]  # (nf, 3)

    # Geometric face normals for normal-less formats / invalid corner fallback
    p0 = p_safe[faces[:, 0]]
    p1 = p_safe[faces[:, 1]]
    p2 = p_safe[faces[:, 2]]
    fn_raw = np.cross(p1 - p0, p2 - p0)
    fn_len = np.linalg.norm(fn_raw, axis=1)
    fn_valid = fn_len > 1e-12
    face_normals = np.where(
        fn_valid[:, None],
        fn_raw / np.where(fn_valid, fn_len, 1.0)[:, None],
        0.0,
    )

    cos_n = math.cos(math.radians(float(normal_angle_deg)))
    cos_g = math.cos(math.radians(float(fallback_angle_deg)))

    # Group faces sharing each unordered spatial edge, tracking local corner indices
    # ordered to match (lo_sv, hi_sv).
    edge_buckets: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for f in range(nf):
        sv0, sv1, sv2 = int(face_sv[f, 0]), int(face_sv[f, 1]), int(face_sv[f, 2])
        if sv0 != sv1:
            if sv0 < sv1:
                edge_buckets.setdefault((sv0, sv1), []).append((f, 0, 1))
            else:
                edge_buckets.setdefault((sv1, sv0), []).append((f, 1, 0))
        if sv1 != sv2:
            if sv1 < sv2:
                edge_buckets.setdefault((sv1, sv2), []).append((f, 1, 2))
            else:
                edge_buckets.setdefault((sv2, sv1), []).append((f, 2, 1))
        if sv2 != sv0:
            if sv2 < sv0:
                edge_buckets.setdefault((sv2, sv0), []).append((f, 2, 0))
            else:
                edge_buckets.setdefault((sv0, sv2), []).append((f, 0, 2))

    smooth_adj: list[set[int]] = [set() for _ in range(nf)]
    edge_hard_adj: list[set[int]] = [set() for _ in range(nf)]

    for inc in edge_buckets.values():
        if len(inc) < 2:
            continue
        items = inc[:32] if len(inc) > 32 else inc
        m = len(items)
        for i in range(m):
            f1, c1_lo, c1_hi = items[i]
            for j in range(i + 1, m):
                f2, c2_lo, c2_hi = items[j]
                if f1 == f2:
                    continue
                if (
                    valid_corner[f1, c1_lo]
                    and valid_corner[f2, c2_lo]
                    and valid_corner[f1, c1_hi]
                    and valid_corner[f2, c2_hi]
                ):
                    d_lo = float(np.dot(unit_corner[f1, c1_lo], unit_corner[f2, c2_lo]))
                    d_hi = float(np.dot(unit_corner[f1, c1_hi], unit_corner[f2, c2_hi]))
                    is_smooth = (d_lo >= cos_n) and (d_hi >= cos_n)
                else:
                    is_smooth = bool(
                        fn_valid[f1]
                        and fn_valid[f2]
                        and float(np.dot(face_normals[f1], face_normals[f2])) >= cos_g
                    )
                if is_smooth:
                    smooth_adj[f1].add(f2)
                    smooth_adj[f2].add(f1)
                else:
                    edge_hard_adj[f1].add(f2)
                    edge_hard_adj[f2].add(f1)

    # Ensure any face pair separated by any hard edge is strictly hard
    for f in range(nf):
        if edge_hard_adj[f]:
            smooth_adj[f].difference_update(edge_hard_adj[f])

    # Track vertex-only hard conflicts across faces touching only at a spatial vertex
    vert_hard_adj: list[set[int]] = [set() for _ in range(nf)]
    vert_buckets: dict[int, list[tuple[int, int]]] = {}
    for f in range(nf):
        for c in range(3):
            sv = int(face_sv[f, c])
            vert_buckets.setdefault(sv, []).append((f, c))

    for inc in vert_buckets.values():
        if not (2 <= len(inc) <= 64):
            continue
        m = len(inc)
        for i in range(m):
            f1, c1 = inc[i]
            for j in range(i + 1, m):
                f2, c2 = inc[j]
                if (
                    f1 == f2
                    or f2 in smooth_adj[f1]
                    or f2 in edge_hard_adj[f1]
                    or f2 in vert_hard_adj[f1]
                ):
                    continue
                if valid_corner[f1, c1] and valid_corner[f2, c2]:
                    is_diff = float(np.dot(unit_corner[f1, c1], unit_corner[f2, c2])) < cos_n
                elif fn_valid[f1] and fn_valid[f2]:
                    is_diff = float(np.dot(face_normals[f1], face_normals[f2])) < cos_g
                else:
                    is_diff = False
                if is_diff:
                    vert_hard_adj[f1].add(f2)
                    vert_hard_adj[f2].add(f1)

    # Partition faces into smooth connected components
    visited = [False] * nf
    self_conflicting: list[list[int]] = []
    clean_components: list[list[int]] = []

    for start in range(nf):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited[start] = True
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in smooth_adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        comp_set = set(comp)
        has_internal = any(
            (edge_hard_adj[f] & comp_set) or (vert_hard_adj[f] & comp_set)
            for f in comp
        )
        if has_internal:
            self_conflicting.append(comp)
        else:
            clean_components.append(comp)

    sg = np.zeros((nf,), dtype=np.uint32)

    # Color self-conflicting smooth islands first (e.g. cylinder with 1 hard slit)
    # by covering smooth edges with multi-bit masks while respecting hard edges.
    for comp in self_conflicting:
        comp_set = set(comp)
        smooth_edges: list[tuple[int, int]] = []
        for u in sorted(comp):
            for v in sorted(smooth_adj[u]):
                if u < v:
                    smooth_edges.append((u, v))

        for u, v in smooth_edges:
            if int(sg[u]) & int(sg[v]):
                continue
            hard_e = edge_hard_adj[u] | edge_hard_adj[v]
            hard_v = vert_hard_adj[u] | vert_hard_adj[v]

            primary_mask = 0
            for h in hard_e:
                primary_mask |= int(sg[h])
            secondary_mask = 0
            for h in hard_v:
                secondary_mask |= int(sg[h])

            bit_idx = _lowest_free_bit(primary_mask | secondary_mask)
            avoid_vert = True
            if bit_idx is None:
                bit_idx = _lowest_free_bit(primary_mask)
                avoid_vert = False
            if bit_idx is None:
                bit_idx = _pick_least_conflicting_bit(hard_e, sg)
                avoid_vert = False

            bit = 1 << bit_idx
            group: set[int] = {u, v}
            bfs = deque([u, v])
            while bfs:
                cur = bfs.popleft()
                for nxt in smooth_adj[cur]:
                    if nxt in group or nxt not in comp_set:
                        continue
                    if int(sg[cur]) & int(sg[nxt]):
                        continue
                    conflict = any(
                        (h in group) or ((int(sg[h]) & bit) != 0)
                        for h in edge_hard_adj[nxt]
                    )
                    if not conflict and avoid_vert:
                        conflict = any(
                            (h in group) or ((int(sg[h]) & bit) != 0)
                            for h in vert_hard_adj[nxt]
                        )
                    if not conflict:
                        group.add(nxt)
                        bfs.append(nxt)

            for f in group:
                sg[f] = np.uint32(int(sg[f]) | bit)

        # Ensure every face in the component belongs to at least one bit if it has smooth neighbors
        for f in comp:
            if int(sg[f]) == 0 and smooth_adj[f]:
                primary_mask = 0
                for h in edge_hard_adj[f]:
                    primary_mask |= int(sg[h])
                bit_idx = _lowest_free_bit(primary_mask)
                if bit_idx is None:
                    bit_idx = _pick_least_conflicting_bit(edge_hard_adj[f], sg)
                sg[f] = np.uint32(1 << bit_idx)

    # Order clean components by descending external hard-neighbor degree (Welsh-Powell)
    comp_info: list[tuple[int, int, list[int], set[int], set[int]]] = []
    for cid, comp in enumerate(clean_components):
        ext_e: set[int] = set()
        ext_v: set[int] = set()
        for f in comp:
            ext_e.update(edge_hard_adj[f])
            ext_v.update(vert_hard_adj[f])
        degree = len(ext_e) + len(ext_v)
        comp_info.append((-degree, cid, comp, ext_e, ext_v))

    comp_info.sort(key=lambda item: (item[0], item[1]))

    for _neg_deg, _cid, comp, ext_e, ext_v in comp_info:
        primary_mask = 0
        for h in ext_e:
            primary_mask |= int(sg[h])
        secondary_mask = 0
        for h in ext_v:
            secondary_mask |= int(sg[h])

        bit_idx = _lowest_free_bit(primary_mask | secondary_mask)
        if bit_idx is None:
            bit_idx = _lowest_free_bit(primary_mask)
        if bit_idx is None:
            if len(comp) == 1:
                # SG 0 in 3ds Max is faceted and never smooths with any face.
                sg[comp[0]] = np.uint32(0)
                continue
            bit_idx = _pick_least_conflicting_bit(ext_e, sg)

        mask_val = np.uint32(1 << bit_idx)
        for f in comp:
            sg[f] = mask_val

    return sg
