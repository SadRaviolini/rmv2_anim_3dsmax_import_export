"""Build 3ds Max mesh nodes from decoded RMV2 geometry and store extra/weight channels."""

from __future__ import annotations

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
