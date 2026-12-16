"""Build 3ds Max mesh nodes from decoded RMV2 geometry and store extra/weight channels."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np

from tw_formats import rmv2_format as rf
from tw_formats import utils

from . import math3d, metadata, skeleton, smoothing
from .max_backend import MaxSceneBackend


class MeshBuildError(Exception):
    """Geometry that cannot be turned into a 3ds Max mesh."""


def prepare_max_normals(game_normals: np.ndarray | None) -> np.ndarray | None:
    """Transform game-space normals into sanitized 3ds Max unit vectors.

    Filters out non-finite (NaN/Inf) rows before matrix transformation,
    normalizes valid rows (length > 1e-6), preserves ``(0, 0, 0)`` on individual
    degenerate vertices so explicit-normal application leaves those corners
    unspecified to fall back on smoothing groups, and returns ``None`` if no
    valid normal exists.
    """
    if game_normals is None:
        return None
    arr = np.asarray(game_normals, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        return None
    finite = np.isfinite(arr).all(axis=1)
    safe_g = np.where(finite[:, None], arr, 0.0)
    max_n = math3d.game_to_max_points(safe_g).astype(np.float64)
    norms = np.linalg.norm(max_n, axis=1)
    valid = finite & (norms > 1e-6)
    if not np.any(valid):
        return None
    denom = np.where(valid, norms, 1.0)[:, None]
    return np.where(valid[:, None], max_n / denom, 0.0).astype(np.float32)


def store_pending_weights(
    backend: MaxSceneBackend,
    mesh_node: Any,
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
) -> None:
    """Persist vertex bone weights on `mesh_node` until a `.anim` skeleton is imported."""
    idx = np.asarray(bone_indices, dtype=np.int32)
    wgt = np.asarray(bone_weights, dtype=np.float32)
    if idx.ndim != 2 or not idx.shape[1] or not len(idx):
        return
    if not np.any(wgt > 0.0):
        return
    payload = {
        "indices": idx.tolist(),
        "weights": np.round(wgt, 6).tolist(),
    }
    backend.set_app_data(mesh_node, metadata.APP_DATA_SLOT_PENDING_WEIGHTS, json.dumps(payload))


def load_pending_weights(
    backend: MaxSceneBackend,
    mesh_node: Any,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read pending weights from AppData slot 1, or None."""
    raw = backend.get_app_data(mesh_node, metadata.APP_DATA_SLOT_PENDING_WEIGHTS)
    if not raw:
        return None
    try:
        payload = json.loads(raw)
        idx = np.asarray(payload["indices"], dtype=np.uint8)
        wgt = np.asarray(payload["weights"], dtype=np.float32)
    except (ValueError, KeyError, TypeError):
        return None
    if idx.ndim != 2 or wgt.shape != idx.shape:
        return None
    return idx, wgt


def clear_pending_weights(backend: MaxSceneBackend, mesh_node: Any) -> None:
    backend.set_app_data(mesh_node, metadata.APP_DATA_SLOT_PENDING_WEIGHTS, "")


def store_extra_attributes(
    backend: MaxSceneBackend,
    mesh_node: Any,
    extras: dict[str, np.ndarray],
) -> None:
    """Persist vegetation/billboard/terrain extra per-vertex float channels in AppData slot 2."""
    if not extras:
        return
    payload = {}
    for key, values in sorted(extras.items()):
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == 2 and len(arr):
            payload[str(key)] = arr.tolist()
    if payload:
        backend.set_app_data(mesh_node, metadata.APP_DATA_SLOT_EXTRA_ATTRS, json.dumps(payload))


def load_extra_attributes(
    backend: MaxSceneBackend,
    mesh_node: Any,
    layout: dict[str, int],
) -> dict[str, np.ndarray]:
    """Read stored extra per-vertex float channels matching `layout`."""
    raw = backend.get_app_data(mesh_node, metadata.APP_DATA_SLOT_EXTRA_ATTRS)
    if not raw or not layout:
        return {}
    try:
        payload = json.loads(raw)
    except ValueError:
        return {}
    out: dict[str, np.ndarray] = {}
    for key, width in layout.items():
        if key not in payload:
            continue
        arr = np.asarray(payload[key], dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= width:
            out[key] = arr[:, :width]
    return out


def build_mesh_node(
    backend: MaxSceneBackend,
    name: str,
    mesh_data: rf.RmvMeshData,
    version: int,
    scale: float,
    pivot_max: np.ndarray,
    settings: metadata.MeshSettings,
    parent: Any | None = None,
    layer_name: str | None = None,
    skeleton_root: Any | None = None,
    warnings: list[str] | None = None,
    create_smoothing_groups: bool = True,
    import_explicit_normals: bool = True,
    import_as_editable_poly: bool = False,
    face_mat_ids: np.ndarray | None = None,
) -> Any:
    """Build a 3ds Max Editable_Mesh (or Editable_Poly) from decoded RMV2 mesh data."""
    n = int(mesh_data.vertex_count)
    tris = np.asarray(mesh_data.indices, dtype=np.int64)
    if tris.ndim == 1:
        usable = (len(tris) // 3) * 3
        if usable != len(tris) and warnings is not None:
            warnings.append(
                f"{name}: index count {len(tris)} is not a multiple of 3; ignoring remainder"
            )
        tris = tris[:usable]
    tris = tris.reshape(-1, 3)

    if n > 0 and len(tris) and int(tris.max()) >= n:
        raise MeshBuildError(
            f"{name}: index {int(tris.max())} out of range for {n} vertices"
        )

    pos_max = math3d.game_to_max_points(mesh_data.positions) * float(scale)
    tris_max = utils.reverse_winding(tris)
    uv0 = utils.flip_uv_v(mesh_data.uv0) if n > 0 else None
    uv1 = (
        utils.flip_uv_v(mesh_data.uv1)
        if n > 0 and mesh_data.raw_format == rf.VF_STATIC
        else None
    )
    colours = (
        np.clip(mesh_data.colours, 0.0, 1.0)
        if n > 0 and rf.has_colour(mesh_data.raw_format, version)
        else None
    )
    normals = prepare_max_normals(mesh_data.normals) if n > 0 else None
    sg_arr = (
        smoothing.compute_smoothing_groups(pos_max, tris_max, normals)
        if create_smoothing_groups
        else np.zeros((len(tris_max),), dtype=np.uint32)
    )

    world_mat4 = math3d.compose_mat4([1.0, 0.0, 0.0, 0.0], pivot_max)
    node = backend.create_mesh_node(
        name=name,
        positions=pos_max,
        tris=tris_max,
        uv0=uv0,
        uv1=uv1,
        colours=colours,
        normals=normals,
        smoothing_groups=sg_arr,
        apply_explicit_normals=bool(import_explicit_normals),
        import_as_editable_poly=bool(import_as_editable_poly),
        face_mat_ids=face_mat_ids,
        world_mat4=world_mat4,
        parent=parent,
    )
    if layer_name:
        backend.add_node_to_layer(layer_name, node)

    metadata.write_mesh_settings(backend, node, settings)
    if mesh_data.extras:
        store_extra_attributes(backend, node, mesh_data.extras)

    if (
        mesh_data.bone_indices.ndim == 2
        and mesh_data.bone_indices.shape[1] > 0
        and np.any(mesh_data.bone_weights > 0.0)
    ):
        if skeleton_root is not None:
            bound = skeleton.attach_mesh_to_skeleton(
                backend,
                node,
                skeleton_root,
                mesh_data.bone_indices,
                mesh_data.bone_weights,
            )
            if not bound:
                store_pending_weights(
                    backend, node, mesh_data.bone_indices, mesh_data.bone_weights
                )
        else:
            store_pending_weights(
                backend, node, mesh_data.bone_indices, mesh_data.bone_weights
            )

    return node


def build_combined_mesh_node(
    backend: MaxSceneBackend,
    name: str,
    parts: list[tuple[rf.RmvMeshData, np.ndarray, metadata.MeshSettings, int]],
    version: int,
    scale: float,
    parent: Any | None = None,
    layer_name: str | None = None,
    skeleton_root: Any | None = None,
    warnings: list[str] | None = None,
    create_smoothing_groups: bool = True,
    import_explicit_normals: bool = True,
    import_as_editable_poly: bool = False,
) -> Any:
    """Combine multiple RMV2 subobject meshes into one Editable Mesh/Poly with per-element Material IDs."""
    if not parts:
        raise MeshBuildError(f"{name}: no subobjects to combine")

    first_pivot = np.asarray(parts[0][1], dtype=np.float64)
    if all(np.allclose(np.asarray(p[1], dtype=np.float64), first_pivot, atol=1e-6) for p in parts):
        combined_pivot = first_pivot
    else:
        combined_pivot = np.zeros(3, dtype=np.float64)

    pos_chunks: list[np.ndarray] = []
    tri_chunks: list[np.ndarray] = []
    sg_chunks: list[np.ndarray] = []
    mat_id_chunks: list[np.ndarray] = []
    uv0_parts: list[np.ndarray | None] = []
    uv1_parts: list[np.ndarray | None] = []
    col_parts: list[np.ndarray | None] = []
    nrm_parts: list[np.ndarray | None] = []
    weight_parts: list[tuple[np.ndarray | None, np.ndarray | None, int]] = []
    part_nv: list[int] = []

    any_uv0 = False
    any_uv1 = False
    any_col = False
    any_nrm = False
    any_weights = False
    max_k = 0
    v_offset = 0

    for mesh_data, pivot_max, _settings, mat_id in parts:
        n = int(mesh_data.vertex_count)
        tris = np.asarray(mesh_data.indices, dtype=np.int64)
        if tris.ndim == 1:
            usable = (len(tris) // 3) * 3
            if usable != len(tris) and warnings is not None:
                warnings.append(
                    f"{name}: index count {len(tris)} is not a multiple of 3; ignoring remainder"
                )
            tris = tris[:usable]
        tris = tris.reshape(-1, 3)

        if n > 0 and len(tris) and int(tris.max()) >= n:
            raise MeshBuildError(
                f"{name}: index {int(tris.max())} out of range for {n} vertices"
            )

        pos_sub = math3d.game_to_max_points(mesh_data.positions) * float(scale)
        delta = np.asarray(pivot_max, dtype=np.float64) - combined_pivot
        if n > 0 and np.any(np.abs(delta) > 1e-8):
            pos_sub = (pos_sub.astype(np.float64) + delta).astype(np.float32)

        tris_sub = utils.reverse_winding(tris)
        uv0_sub = utils.flip_uv_v(mesh_data.uv0) if n > 0 else None
        uv1_sub = (
            utils.flip_uv_v(mesh_data.uv1)
            if n > 0 and mesh_data.raw_format == rf.VF_STATIC
            else None
        )
        col_sub = (
            np.clip(mesh_data.colours, 0.0, 1.0)
            if n > 0 and rf.has_colour(mesh_data.raw_format, version)
            else None
        )
        nrm_sub = prepare_max_normals(mesh_data.normals) if n > 0 else None

        # Compute smoothing groups per subobject before combining so elements never bleed SGs.
        sg_sub = (
            smoothing.compute_smoothing_groups(pos_sub, tris_sub, nrm_sub)
            if create_smoothing_groups
            else np.zeros((len(tris_sub),), dtype=np.uint32)
        )
        mat_sub = np.full((len(tris_sub),), max(1, int(mat_id)), dtype=np.int32)

        pos_chunks.append(np.asarray(pos_sub, dtype=np.float32).reshape(-1, 3))
        tri_chunks.append(np.asarray(tris_sub, dtype=np.int32).reshape(-1, 3) + v_offset)
        sg_chunks.append(sg_sub)
        mat_id_chunks.append(mat_sub)
        part_nv.append(n)
        v_offset += n

        if uv0_sub is not None and len(uv0_sub) == n:
            uv0_parts.append(np.asarray(uv0_sub, dtype=np.float32).reshape(n, 2))
            any_uv0 = True
        else:
            uv0_parts.append(None)

        if uv1_sub is not None and len(uv1_sub) == n:
            uv1_parts.append(np.asarray(uv1_sub, dtype=np.float32).reshape(n, 2))
            any_uv1 = True
        else:
            uv1_parts.append(None)

        if col_sub is not None and len(col_sub) == n:
            col_parts.append(np.asarray(col_sub, dtype=np.float32).reshape(n, 4))
            any_col = True
        else:
            col_parts.append(None)

        if nrm_sub is not None and len(nrm_sub) == n:
            nrm_parts.append(np.asarray(nrm_sub, dtype=np.float32).reshape(n, 3))
            any_nrm = True
        else:
            nrm_parts.append(None)

        if (
            n > 0
            and mesh_data.bone_indices.ndim == 2
            and mesh_data.bone_indices.shape[1] > 0
            and len(mesh_data.bone_indices) == n
            and np.any(mesh_data.bone_weights > 0.0)
        ):
            any_weights = True
            k = int(mesh_data.bone_indices.shape[1])
            max_k = max(max_k, k)
            weight_parts.append(
                (
                    np.asarray(mesh_data.bone_indices, dtype=np.int32),
                    np.asarray(mesh_data.bone_weights, dtype=np.float32),
                    n,
                )
            )
        else:
            weight_parts.append((None, None, n))

    all_pos = np.concatenate(pos_chunks, axis=0) if pos_chunks else np.zeros((0, 3), dtype=np.float32)
    all_tris = np.concatenate(tri_chunks, axis=0) if tri_chunks else np.zeros((0, 3), dtype=np.int32)
    all_sgs = np.concatenate(sg_chunks, axis=0) if sg_chunks else np.zeros((0,), dtype=np.uint32)
    all_mat_ids = np.concatenate(mat_id_chunks, axis=0) if mat_id_chunks else np.zeros((0,), dtype=np.int32)

    all_uv0 = (
        np.concatenate(
            [
                arr if arr is not None else np.zeros((n_sub, 2), dtype=np.float32)
                for arr, n_sub in zip(uv0_parts, part_nv)
            ],
            axis=0,
        )
        if any_uv0
        else None
    )
    all_uv1 = (
        np.concatenate(
            [
                arr if arr is not None else np.zeros((n_sub, 2), dtype=np.float32)
                for arr, n_sub in zip(uv1_parts, part_nv)
            ],
            axis=0,
        )
        if any_uv1
        else None
    )
    all_col = (
        np.concatenate(
            [
                arr if arr is not None else np.ones((n_sub, 4), dtype=np.float32)
                for arr, n_sub in zip(col_parts, part_nv)
            ],
            axis=0,
        )
        if any_col
        else None
    )
    all_nrm = (
        np.concatenate(
            [
                arr if arr is not None else np.zeros((n_sub, 3), dtype=np.float32)
                for arr, n_sub in zip(nrm_parts, part_nv)
            ],
            axis=0,
        )
        if any_nrm
        else None
    )

    world_mat4 = math3d.compose_mat4([1.0, 0.0, 0.0, 0.0], combined_pivot)
    node = backend.create_mesh_node(
        name=name,
        positions=all_pos,
        tris=all_tris,
        uv0=all_uv0,
        uv1=all_uv1,
        colours=all_col,
        normals=all_nrm,
        smoothing_groups=all_sgs,
        apply_explicit_normals=bool(import_explicit_normals),
        import_as_editable_poly=bool(import_as_editable_poly),
        face_mat_ids=all_mat_ids,
        world_mat4=world_mat4,
        parent=parent,
    )
    if layer_name:
        backend.add_node_to_layer(layer_name, node)

    combined_settings = copy.copy(parts[0][2])
    combined_settings.model_name = name[:31]
    metadata.write_mesh_settings(backend, node, combined_settings)
    if len(parts) == 1 and parts[0][0].extras:
        store_extra_attributes(backend, node, parts[0][0].extras)

    if any_weights and max_k > 0:
        bidx_padded: list[np.ndarray] = []
        bwgt_padded: list[np.ndarray] = []
        for bi, bw, n_sub in weight_parts:
            p_bi = np.zeros((n_sub, max_k), dtype=np.int32)
            p_bw = np.zeros((n_sub, max_k), dtype=np.float32)
            if bi is not None and bw is not None and n_sub > 0:
                cols = bi.shape[1]
                p_bi[:, :cols] = bi
                p_bw[:, :cols] = bw
            bidx_padded.append(p_bi)
            bwgt_padded.append(p_bw)
        all_bi = np.concatenate(bidx_padded, axis=0)
        all_bw = np.concatenate(bwgt_padded, axis=0)
        if skeleton_root is not None:
            bound = skeleton.attach_mesh_to_skeleton(
                backend,
                node,
                skeleton_root,
                all_bi,
                all_bw,
            )
            if not bound:
                store_pending_weights(backend, node, all_bi, all_bw)
        else:
            store_pending_weights(backend, node, all_bi, all_bw)

    return node


def build_combined_arrays_node(
    backend: MaxSceneBackend,
    name: str,
    parts: list[dict[str, Any]],
    *,
    parent: Any | None = None,
    layer_name: str | None = None,
    skeleton_root: Any | None = None,
    create_smoothing_groups: bool = True,
    import_explicit_normals: bool = True,
    import_as_editable_poly: bool = False,
) -> Any:
    """Combine already-scaled Max-space subobject arrays into one Editable Mesh/Poly with MatIDs."""
    if not parts:
        raise MeshBuildError(f"{name}: no subobjects to combine")

    pos_chunks: list[np.ndarray] = []
    tri_chunks: list[np.ndarray] = []
    sg_chunks: list[np.ndarray] = []
    mat_id_chunks: list[np.ndarray] = []
    uv0_parts: list[np.ndarray | None] = []
    uv1_parts: list[np.ndarray | None] = []
    col_parts: list[np.ndarray | None] = []
    nrm_parts: list[np.ndarray | None] = []
    weight_parts: list[tuple[np.ndarray | None, np.ndarray | None, int]] = []
    part_nv: list[int] = []

    any_uv0 = False
    any_uv1 = False
    any_col = False
    any_nrm = False
    any_weights = False
    max_k = 0
    v_offset = 0

    for part in parts:
        pos_sub = np.asarray(part["positions"], dtype=np.float32).reshape(-1, 3)
        tris_sub = np.asarray(part["tris"], dtype=np.int32).reshape(-1, 3)
        n = len(pos_sub)
        nrm_raw = part.get("normals")
        nrm_sub = (
            np.asarray(nrm_raw, dtype=np.float32).reshape(n, 3)
            if nrm_raw is not None and len(nrm_raw) == n
            else None
        )
        sg_sub = (
            smoothing.compute_smoothing_groups(pos_sub, tris_sub, nrm_sub)
            if create_smoothing_groups and len(tris_sub) > 0
            else np.zeros((len(tris_sub),), dtype=np.uint32)
        )
        mat_sub = np.full(
            (len(tris_sub),), max(1, int(part["mat_id"])), dtype=np.int32
        )

        pos_chunks.append(pos_sub)
        tri_chunks.append(tris_sub + v_offset)
        sg_chunks.append(sg_sub)
        mat_id_chunks.append(mat_sub)
        part_nv.append(n)
        v_offset += n

        uv0_raw = part.get("uv0")
        if uv0_raw is not None and len(uv0_raw) == n:
            uv0_parts.append(np.asarray(uv0_raw, dtype=np.float32).reshape(n, 2))
            any_uv0 = True
        else:
            uv0_parts.append(None)

        uv1_raw = part.get("uv1")
        if uv1_raw is not None and len(uv1_raw) == n:
            uv1_parts.append(np.asarray(uv1_raw, dtype=np.float32).reshape(n, 2))
            any_uv1 = True
        else:
            uv1_parts.append(None)

        col_raw = part.get("colours")
        if col_raw is not None and len(col_raw) == n:
            col_parts.append(np.asarray(col_raw, dtype=np.float32).reshape(n, 4))
            any_col = True
        else:
            col_parts.append(None)

        if nrm_sub is not None:
            nrm_parts.append(nrm_sub)
            any_nrm = True
        else:
            nrm_parts.append(None)

        b_idx = part.get("bone_indices")
        b_wgt = part.get("bone_weights")
        if (
            n > 0
            and b_idx is not None
            and b_wgt is not None
            and np.asarray(b_idx).ndim == 2
            and np.asarray(b_idx).shape[1] > 0
            and len(b_idx) == n
            and np.any(np.asarray(b_wgt) > 0.0)
        ):
            any_weights = True
            k = int(np.asarray(b_idx).shape[1])
            max_k = max(max_k, k)
            weight_parts.append(
                (
                    np.asarray(b_idx, dtype=np.int32),
                    np.asarray(b_wgt, dtype=np.float32),
                    n,
                )
            )
        else:
            weight_parts.append((None, None, n))

    all_pos = (
        np.concatenate(pos_chunks, axis=0)
        if pos_chunks
        else np.zeros((0, 3), dtype=np.float32)
    )
    all_tris = (
        np.concatenate(tri_chunks, axis=0)
        if tri_chunks
        else np.zeros((0, 3), dtype=np.int32)
    )
    all_sgs = (
        np.concatenate(sg_chunks, axis=0)
        if sg_chunks
        else np.zeros((0,), dtype=np.uint32)
    )
    all_mat_ids = (
        np.concatenate(mat_id_chunks, axis=0)
        if mat_id_chunks
        else np.zeros((0,), dtype=np.int32)
    )

    all_uv0 = (
        np.concatenate(
            [
                arr if arr is not None else np.zeros((n_sub, 2), dtype=np.float32)
                for arr, n_sub in zip(uv0_parts, part_nv)
            ],
            axis=0,
        )
        if any_uv0
        else None
    )
    all_uv1 = (
        np.concatenate(
            [
                arr if arr is not None else np.zeros((n_sub, 2), dtype=np.float32)
                for arr, n_sub in zip(uv1_parts, part_nv)
            ],
            axis=0,
        )
        if any_uv1
        else None
    )
    all_col = (
        np.concatenate(
            [
                arr if arr is not None else np.ones((n_sub, 4), dtype=np.float32)
                for arr, n_sub in zip(col_parts, part_nv)
            ],
            axis=0,
        )
        if any_col
        else None
    )
    all_nrm = (
        np.concatenate(
            [
                arr if arr is not None else np.zeros((n_sub, 3), dtype=np.float32)
                for arr, n_sub in zip(nrm_parts, part_nv)
            ],
            axis=0,
        )
        if any_nrm
        else None
    )

    node = backend.create_mesh_node(
        name=name,
        positions=all_pos,
        tris=all_tris,
        uv0=all_uv0,
        uv1=all_uv1,
        colours=all_col,
        normals=all_nrm,
        smoothing_groups=all_sgs,
        apply_explicit_normals=bool(import_explicit_normals),
        import_as_editable_poly=bool(import_as_editable_poly),
        face_mat_ids=all_mat_ids,
        world_mat4=np.eye(4, dtype=np.float64),
        parent=parent,
    )
    if layer_name:
        backend.add_node_to_layer(layer_name, node)

    combined_settings = copy.copy(parts[0]["settings"])
    combined_settings.model_name = name[:31]
    combined_settings.assigned_lod_name = layer_name or ""
    metadata.write_mesh_settings(backend, node, combined_settings)

    if any_weights and max_k > 0:
        bidx_padded: list[np.ndarray] = []
        bwgt_padded: list[np.ndarray] = []
        for bi, bw, n_sub in weight_parts:
            p_bi = np.zeros((n_sub, max_k), dtype=np.int32)
            p_bw = np.zeros((n_sub, max_k), dtype=np.float32)
            if bi is not None and bw is not None and n_sub > 0:
                cols = bi.shape[1]
                p_bi[:, :cols] = bi
                p_bw[:, :cols] = bw
            bidx_padded.append(p_bi)
            bwgt_padded.append(p_bw)
        all_bi = np.concatenate(bidx_padded, axis=0)
        all_bw = np.concatenate(bwgt_padded, axis=0)
        if skeleton_root is not None:
            bound = skeleton.attach_mesh_to_skeleton(
                backend,
                node,
                skeleton_root,
                all_bi,
                all_bw,
            )
            if not bound:
                store_pending_weights(backend, node, all_bi, all_bw)
        else:
            store_pending_weights(backend, node, all_bi, all_bw)

    return node
