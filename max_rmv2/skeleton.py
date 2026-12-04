"""Skeleton discovery, bone indexing, skinning, and rigid attachment helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import math3d, metadata, scene_layout
from .max_backend import MaxSceneBackend

BONE_INDEX_PROP = "rmv2_bone_index"


def is_cloth_skeleton(backend: MaxSceneBackend, node: Any) -> bool:
    if node is None:
        return False
    ss = metadata.read_skeleton_settings(backend, node)
    return bool(ss is not None and ss.is_cloth_skeleton)


def is_skeleton_root(backend: MaxSceneBackend, node: Any) -> bool:
    if node is None:
        return False
    ss = metadata.read_skeleton_settings(backend, node)
    return bool(ss is not None and ss.is_rmv2_skeleton)


def bound_to_cloth_skeleton(backend: MaxSceneBackend, node: Any) -> bool:
    """True when `node` belongs to or is skinned to a cloth simulation skeleton."""
    if node is None:
        return False
    parent = backend.get_node_parent(node)
    if is_cloth_skeleton(backend, parent):
        return True
    skin_data = backend.read_skin_weights(node)
    if skin_data is not None:
        for bn in skin_data[0]:
            skel = find_skeleton_root_for_bone(backend, bn)
            if skel is not None and is_cloth_skeleton(backend, skel):
                return True
    return False


def find_skeleton_root_for_bone(backend: MaxSceneBackend, bone_node: Any) -> Any | None:
    """Walk up parents from a bone node to find its enclosing SkeletonSettings root."""
    cur = bone_node
    seen: set[int] = set()
    while cur is not None:
        h = backend.get_node_handle(cur)
        if h in seen:
            break
        seen.add(h)
        if is_skeleton_root(backend, cur):
            return cur
        cur = backend.get_node_parent(cur)
    return None


def find_skeleton_under_root(
    backend: MaxSceneBackend,
    root_node: Any,
    include_cloth: bool = False,
) -> Any | None:
    """Find a SkeletonSettings node parented under `root_node`."""
    for child in backend.get_node_children(root_node):
        if is_skeleton_root(backend, child) and (
            include_cloth or not is_cloth_skeleton(backend, child)
        ):
            return child
    return None


def find_context_skeleton(backend: MaxSceneBackend) -> Any | None:
    """Resolve the non-cloth skeleton most likely intended by current selection."""
    selection = backend.get_selection()
    for node in selection:
        if is_skeleton_root(backend, node) and not is_cloth_skeleton(backend, node):
            return node
    for node in selection:
        if backend.is_bone_node(node) or metadata.read_node_kind(backend, node) == "BONE":
            skel = find_skeleton_root_for_bone(backend, node)
            if skel is not None and not is_cloth_skeleton(backend, skel):
                return skel
    for node in selection:
        if backend.is_mesh_node(node):
            skin_data = backend.read_skin_weights(node)
            if skin_data is not None:
                bone_nodes, _ = skin_data
                for bn in bone_nodes:
                    skel = find_skeleton_root_for_bone(backend, bn)
                    if skel is not None and not is_cloth_skeleton(backend, skel):
                        return skel
            parent = backend.get_node_parent(node)
            if parent is not None and (
                backend.is_bone_node(parent) or metadata.read_node_kind(backend, parent) == "BONE"
            ):
                skel = find_skeleton_root_for_bone(backend, parent)
                if skel is not None and not is_cloth_skeleton(backend, skel):
                    return skel
        root = scene_layout.find_root_of(backend, node)
        if root is not None:
            skel = find_skeleton_under_root(backend, root)
            if skel is not None:
                return skel
    return None


def fallback_bone_name(index: int) -> str:
    """Standard fallback name before a .anim skeleton is loaded."""
    return f"bone_{index}"


def collect_skeleton_bones(backend: MaxSceneBackend, skeleton_root: Any) -> list[Any]:
    """Depth-first ordered list of bone nodes under `skeleton_root`."""
    bones: list[Any] = []
    seen: set[int] = set()

    def _walk(parent: Any) -> None:
        for child in backend.get_node_children(parent):
            kind = metadata.read_node_kind(backend, child)
            if kind in ("ROOT", "LOD", "SKELETON"):
                continue
            if backend.is_bone_node(child) or kind == "BONE":
                h = backend.get_node_handle(child)
                if h not in seen:
                    seen.add(h)
                    bones.append(child)
                _walk(child)

    _walk(skeleton_root)
    return bones


def bone_index_pairs(backend: MaxSceneBackend, skeleton_root: Any) -> list[tuple[int, Any]]:
    """Return `[(file_bone_index, bone_node)]` sorted by index."""
    bones = collect_skeleton_bones(backend, skeleton_root)
    pairs: list[tuple[int, Any]] = []
    taken: set[int] = set()
    unindexed: list[tuple[int, Any]] = []
    for pos, bone in enumerate(bones):
        meta = metadata.read_bone_metadata(backend, bone)
        if meta is not None and meta.bone_index >= 0:
            pairs.append((int(meta.bone_index), bone))
            taken.add(int(meta.bone_index))
        else:
            unindexed.append((pos, bone))
    next_free = 0
    for pos, bone in unindexed:
        idx = pos
        if idx in taken:
            idx = next_free
            while idx in taken:
                idx += 1
        taken.add(idx)
        next_free = idx + 1
        pairs.append((idx, bone))
    pairs.sort(key=lambda item: item[0])
    return pairs


def bone_name_by_index(backend: MaxSceneBackend, skeleton_root: Any) -> dict[int, str]:
    """`{file_bone_index: bone_name}`."""
    return {
        index: backend.get_node_name(bone)
        for index, bone in bone_index_pairs(backend, skeleton_root)
    }


def bone_index_by_name(backend: MaxSceneBackend, skeleton_root: Any) -> dict[str, int]:
    """`{bone_name: file_bone_index}`."""
    return {
        backend.get_node_name(bone): index
        for index, bone in bone_index_pairs(backend, skeleton_root)
    }


def bone_nodes_by_index(backend: MaxSceneBackend, skeleton_root: Any) -> dict[int, Any]:
    """`{file_bone_index: bone_node}`."""
    return dict(bone_index_pairs(backend, skeleton_root))


def attach_mesh_to_skeleton(
    backend: MaxSceneBackend,
    mesh_node: Any,
    skeleton_root: Any,
    bone_indices: np.ndarray | None = None,
    bone_weights: np.ndarray | None = None,
) -> bool:
    """Bind `mesh_node` to `skeleton_root` with a Skin modifier.

    If `bone_indices`/`bone_weights` are omitted, reads pending weights from
    AppData slot 1 and clears them once bound.  Returns True if bound.
    """
    from . import mesh_build

    if bone_indices is None or bone_weights is None:
        loaded = mesh_build.load_pending_weights(backend, mesh_node)
        if loaded is None:
            return False
        bone_indices, bone_weights = loaded

    pairs = bone_index_pairs(backend, skeleton_root)
    if not pairs:
        return False

    file_idx_to_pos = {file_idx: pos for pos, (file_idx, _) in enumerate(pairs)}
    bone_nodes = [bone for _, bone in pairs]

    idx_arr = np.asarray(bone_indices, dtype=np.int32)
    wgt_arr = np.asarray(bone_weights, dtype=np.float32)
    mapped_idx = np.full_like(idx_arr, -1)
    mapped_wgt = np.zeros_like(wgt_arr)

    for v in range(len(idx_arr)):
        for s in range(idx_arr.shape[1]):
            w = float(wgt_arr[v, s])
            if w <= 0.0:
                continue
            pos = file_idx_to_pos.get(int(idx_arr[v, s]))
            if pos is not None:
                mapped_idx[v, s] = pos
                mapped_wgt[v, s] = w

    if not np.any(mapped_wgt > 0.0):
        return False

    backend.apply_skin_weights(mesh_node, bone_nodes, mapped_idx, mapped_wgt)
    mesh_build.clear_pending_weights(backend, mesh_node)
    return True


def attach_rigid_to_bone(
    backend: MaxSceneBackend,
    mesh_node: Any,
    bone_node: Any,
) -> None:
    """Parent a rigid `matrix_index` piece under `bone_node` keeping its local offset on top of the bone."""
    settings = metadata.read_mesh_settings(backend, mesh_node)
    if not settings.assigned_lod_name:
        cur = backend.get_node_parent(mesh_node)
        seen: set[int] = set()
        while cur is not None:
            ch = backend.get_node_handle(cur)
            if ch in seen:
                break
            seen.add(ch)
            if metadata.read_node_kind(backend, cur) == "LOD":
                settings.assigned_lod_name = backend.get_node_name(cur)
                break
            cur = backend.get_node_parent(cur)

    local_pivot = backend.get_node_transform_mat4(mesh_node)
    # If already attached under a parent, use local transform relative to parent
    parent = backend.get_node_parent(mesh_node)
    if parent is not None:
        local_pivot = np.linalg.inv(backend.get_node_transform_mat4(parent)) @ local_pivot
    bone_world = backend.get_node_transform_mat4(bone_node)
    backend.set_node_parent(mesh_node, bone_node, keep_world=False)
    backend.set_node_transform_mat4(mesh_node, bone_world @ local_pivot)

    settings.rigid_bone_attached = True
    settings.matrix_index = -1
    metadata.write_mesh_settings(backend, mesh_node, settings)


def resolve_matrix_index(
    backend: MaxSceneBackend,
    mesh_node: Any,
    settings: metadata.MeshSettings,
) -> int:
    """Live bone index if rigidly parented to a skeleton bone, else stored `matrix_index`."""
    parent = backend.get_node_parent(mesh_node)
    if parent is not None:
        meta = metadata.read_bone_metadata(backend, parent)
        if meta is not None and meta.bone_index >= 0:
            return int(meta.bone_index)
        skel = find_skeleton_root_for_bone(backend, parent)
        if skel is not None:
            for idx, bnode in bone_index_pairs(backend, skel):
                if backend.get_node_handle(bnode) == backend.get_node_handle(parent):
                    return idx
    return int(settings.matrix_index)


def is_rigid_bone_parented(backend: MaxSceneBackend, mesh_node: Any) -> bool:
    """Return True if `mesh_node` is rigidly parented to a non-cloth skeleton bone."""
    parent = backend.get_node_parent(mesh_node)
    if parent is not None and (
        backend.is_bone_node(parent) or metadata.read_node_kind(backend, parent) == "BONE"
    ):
        skel = find_skeleton_root_for_bone(backend, parent)
        if skel is None or not is_cloth_skeleton(backend, skel):
            return True
    settings = metadata.read_mesh_settings(backend, mesh_node)
    return bool(settings.rigid_bone_attached)


def bind_frames_in_game_space(
    backend: MaxSceneBackend,
    skeleton_root: Any,
    scene_to_game_scale: float = 1.0,
) -> dict[int, np.ndarray]:
    """Return `{bone_index: 4x4 game-space bind transform}` in metres.

    `scene_to_game_scale` multiplies scene translations to convert them into
    game metres (pass `1.0 / import_scale` on import and `export_scale` on export).
    """
    conv = math3d.GAME_TO_MAX_M3
    skel_world = backend.get_node_transform_mat4(skeleton_root)
    inv_skel_world = np.linalg.inv(skel_world)
    is_shifted = bool(np.any(np.abs(skel_world - np.eye(4)) > 1e-6))
    s = float(scene_to_game_scale)
    frames: dict[int, np.ndarray] = {}

    for idx, bnode in bone_index_pairs(backend, skeleton_root):
        bm4 = backend.get_node_transform_mat4(bnode)
        if is_shifted:
            bm4 = inv_skel_world @ bm4
        m4 = np.eye(4, dtype=np.float64)
        m4[:3, :3] = conv.T @ bm4[:3, :3] @ conv
        m4[:3, 3] = (conv.T @ bm4[:3, 3]) * s
        frames[int(idx)] = m4
    return frames

