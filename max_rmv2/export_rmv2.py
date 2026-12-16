"""Exporter: 3ds Max scene hierarchy / selection -> .rigid_model_v2 (v0-v3, v5-v8)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np

from tw_formats import cs2_parsed as cp
from tw_formats import rmv2_format as rf
from tw_formats import utils

from . import import_rmv2, math3d, mesh_build, metadata, scene_layout, skeleton
from .max_backend import MaxSceneBackend, get_default_backend

_BONE_PATTERN = re.compile(r"^bone_(\d+)$")
_ROPE_VERTEX_FORMAT = 11
_SHOGUN2_WRITABLE_FORMATS = (
    rf.VF_STATIC,
    rf.VF_S2_STATIC_NO_UV2,
    rf.VF_S2_STATIC_FLOAT,
    rf.VF_S2_POSITION_UV,
    rf.VF_S2_BOW_WAVE,
    rf.VF_S2_GRASS,
    rf.VF_S2_TREE_V3,
    rf.VF_S2_TREE_LEGACY,
    rf.VF_S2_TREE_BILLBOARD,
    rf.VF_VEGETATION,
)
_ATTILA_MAT_REQUIRED_FMT: dict[int, int] = {
    rf.MAT_TREE: rf.VF_VEGETATION,
    rf.MAT_TREE_LEAF: rf.VF_VEGETATION,
    rf.MAT_TREE_BILLBOARD: rf.VF_POSITION_UV,
    rf.MAT_GRASS: rf.VF_GRASS,
}


class ExportError(Exception):
    """Raised when scene objects cannot be exported to .rigid_model_v2."""


def _extra_data(settings: metadata.MeshSettings) -> dict[str, Any]:
    if settings.extra_json:
        try:
            data = json.loads(settings.extra_json)
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    return {}


def _is_physics(settings: metadata.MeshSettings) -> bool:
    if settings.material_id == "AUTO":
        return False
    mid = _resolve_material_id(settings, rf.VF_STATIC)
    return mid in rf.PHYSICS_MATERIAL_IDS


def _resolve_material_id(settings: metadata.MeshSettings, fmt: int) -> int:
    if settings.material_id == "AUTO":
        if fmt == rf.VF_VEGETATION:
            return rf.MAT_TREE
        if fmt == rf.VF_GRASS:
            return rf.MAT_GRASS
        return rf.MAT_DEFAULT if fmt == rf.VF_STATIC else rf.MAT_WEIGHTED
    if settings.material_id == "OTHER":
        return int(settings.material_id_raw)
    return rf.MATERIAL_IDS.get(settings.material_id, rf.MAT_DEFAULT)


def _encode_dirs(vec: np.ndarray) -> np.ndarray:
    return np.clip(np.round((vec + 1.0) * 0.5 * 255.0), 0, 255).astype(np.uint8)


def _decode_dirs(b: np.ndarray) -> np.ndarray:
    return b.astype(np.float32) / 255.0 * 2.0 - 1.0


def _lods_for_root(backend: MaxSceneBackend, root: Any) -> list[tuple[dict[str, Any], list[Any]]]:
    rs = metadata.read_root_settings(backend, root)
    version = rs.version if rs is not None else 8
    children = scene_layout.lod_children(backend, root)
    if not children:
        return [
            (
                {
                    "level": 0,
                    "camera_distance": metadata.default_camera_distance(0, version, 1),
                    "quality_level": 0,
                },
                scene_layout.mesh_nodes_under_root(backend, root),
            )
        ]

    lods: list[tuple[dict[str, Any], list[Any]]] = []
    for i, (level, lod_node) in enumerate(children):
        ls = metadata.read_lod_settings(backend, lod_node)
        use_vals = bool(ls is not None and ls.lod_values_set)
        info = {
            "level": int(level),
            "camera_distance": (
                float(ls.camera_distance)
                if use_vals and ls is not None
                else metadata.default_camera_distance(i, version, len(children))
            ),
            "quality_level": int(ls.quality_level) if use_vals and ls is not None else 0,
        }
        lods.append((info, scene_layout.mesh_nodes_in_lod(backend, lod_node)))
    return lods


def gather_lods(
    backend: MaxSceneBackend,
    options: dict[str, Any],
) -> tuple[Any | None, list[tuple[dict[str, Any], list[Any]]]]:
    """Determine `(root_node_or_None, [(lod_info, [mesh_nodes])])` to export."""
    source = str(options.get("source", "AUTO"))
    sel = backend.get_selection()

    root = None
    for node in sel:
        candidate = scene_layout.find_root_of(backend, node)
        if candidate is not None:
            root = candidate
            break
    if root is None and source in ("AUTO", "ROOT"):
        roots = scene_layout.find_all_roots(backend)
        if len(roots) == 1:
            root = roots[0]

    lods: list[tuple[dict[str, Any], list[Any]]] = []
    if source in ("AUTO", "ROOT") and root is not None:
        lods = _lods_for_root(backend, root)

    if not lods:
        if source == "VISIBLE":
            objs = [
                n
                for n in backend.get_all_nodes()
                if backend.is_mesh_node(n) and not backend.is_node_hidden(n)
            ]
        else:
            objs = [n for n in sel if backend.is_mesh_node(n)]
            if not objs and source == "AUTO":
                objs = [
                    n
                    for n in backend.get_all_nodes()
                    if backend.is_mesh_node(n) and not backend.is_node_hidden(n)
                ]
        if objs:
            lods.append(
                (
                    {
                        "level": 0,
                        "camera_distance": metadata.default_camera_distance(0, count=1),
                        "quality_level": 0,
                    },
                    objs,
                )
            )
    return root, lods


def expand_auto_lods(
    lods: list[tuple[dict[str, Any], list[Any]]],
    count: int,
    overrides: list[metadata.LodOverrideData] | None = None,
) -> list[tuple[dict[str, Any], list[Any]]]:
    _, objs = lods[0]
    rows = list(overrides) if overrides else []
    n = len(rows) if rows else count
    out: list[tuple[dict[str, Any], list[Any]]] = []
    for i in range(n):
        row = rows[i] if rows else None
        info = {
            "level": i,
            "camera_distance": (
                float(row.camera_distance)
                if row
                else metadata.default_camera_distance(i, count=n)
            ),
            "quality_level": int(row.quality_level) if row else 0,
            "decimate_ratio": (
                1.0 if i == 0 else (float(row.decimate_ratio) if row else 0.5 ** i)
            ),
            "vertex_format_override": (
                row.vertex_format
                if row and row.vertex_format != "AUTO"
                else None
            ),
        }
        out.append((info, objs))
    return out


def _load_attach_points(
    backend: MaxSceneBackend,
    root: Any | None,
    objects: list[Any],
) -> list[rf.RmvAttachmentPoint]:
    if root is not None:
        rs = metadata.read_root_settings(backend, root)
        if rs is not None and rs.attach_points:
            return [
                rf.RmvAttachmentPoint(
                    name=ap.name,
                    bone_index=int(ap.bone_index),
                    matrix=tuple(float(v) for v in ap.matrix),
                )
                for ap in rs.attach_points
            ]
    for obj in objects:
        skin_data = backend.read_skin_weights(obj)
        if skin_data is not None:
            for bnode in skin_data[0]:
                skel_root = skeleton.find_skeleton_root_for_bone(backend, bnode)
                if skel_root is not None and not skeleton.is_cloth_skeleton(
                    backend, skel_root
                ):
                    return [
                        rf.RmvAttachmentPoint(
                            name=backend.get_node_name(b).removeprefix("bn_"),
                            bone_index=idx,
                            matrix=rf.IDENTITY_3X4,
                        )
                        for idx, b in skeleton.bone_index_pairs(backend, skel_root)
                    ]
    return []


def _resolve_bone_order(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
    attach_names: dict[str, int],
) -> tuple[dict[str, int], list[Any] | None, list[list[tuple[int, float]]] | None]:
    """Return `(name_to_game_idx, skin_bone_nodes, per_vertex_weights)`."""
    skin_data = backend.read_skin_weights(obj)
    if skin_data is None:
        return {}, None, None
    bone_nodes, per_vert = skin_data
    bone_order: dict[str, int] = {}
    for bnode in bone_nodes:
        skel = skeleton.find_skeleton_root_for_bone(backend, bnode)
        if skel is not None:
            for idx, sb in skeleton.bone_index_pairs(backend, skel):
                name = backend.get_node_name(sb)
                bone_order[name] = idx
                if name.startswith("bn_"):
                    bone_order.setdefault(name[3:], idx)
            break
    if not bone_order and _is_physics(settings):
        block_hex = _extra_data(settings).get("material_trailing", "")
        if block_hex:
            try:
                skel = rf.decode_cloth_skeleton(bytes.fromhex(block_hex))
                if skel is not None:
                    for k in range(len(skel.bones)):
                        bone_order.setdefault(skel.bone_name(k), k)
            except ValueError:
                pass
    return bone_order, bone_nodes, per_vert


def _resolve_skin_bone_map(
    backend: MaxSceneBackend,
    obj: Any,
    bone_nodes: list[Any],
    bone_order: dict[str, int],
    attach_names: dict[str, int],
    warnings: list[str],
) -> dict[int, int]:
    """Map local index in `bone_nodes` -> 0..255 game bone index."""
    obj_name = backend.get_node_name(obj)
    mapping: dict[int, int] = {}
    unmapped: list[str] = []
    for li, bnode in enumerate(bone_nodes):
        name = backend.get_node_name(bnode)
        stripped = name.removeprefix("bn_")
        meta = metadata.read_bone_metadata(backend, bnode)
        m = _BONE_PATTERN.match(name)
        if meta is not None and meta.bone_index >= 0:
            mapping[li] = int(meta.bone_index)
        elif name in attach_names:
            mapping[li] = attach_names[name]
        elif stripped in attach_names:
            mapping[li] = attach_names[stripped]
        elif m:
            mapping[li] = int(m.group(1))
        elif name in bone_order:
            mapping[li] = bone_order[name]
        elif stripped in bone_order:
            mapping[li] = bone_order[stripped]
        else:
            unmapped.append(name)

    if unmapped and mapping:
        warnings.append(
            f"{obj_name}: ignored skin bones with no matching index: "
            + ", ".join(unmapped[:8])
            + ("..." if len(unmapped) > 8 else "")
        )
    elif unmapped and not mapping:
        warnings.append(
            f"{obj_name}: none of its skin bones could be mapped to game bone indices "
            "- exporting as static"
        )
    for li in [k for k, v in mapping.items() if not 0 <= v <= 255]:
        del mapping[li]
    return mapping


def _gather_weights(
    nv: int,
    per_vert: list[list[tuple[int, float]]],
    bone_map: dict[int, int],
    k: int,
    obj_name: str,
    warnings: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.zeros((nv, k), dtype=np.uint8)
    weights = np.zeros((nv, k), dtype=np.float32)
    truncated = 0
    unweighted = 0
    for i in range(nv):
        raw = per_vert[i] if i < len(per_vert) else []
        infl = [(bone_map[bi], w) for bi, w in raw if bi in bone_map and w > 0.0]
        if not infl:
            unweighted += 1
            weights[i, 0] = 1.0
            continue
        infl.sort(key=lambda item: item[1], reverse=True)
        if len(infl) > k:
            truncated += 1
            infl = infl[:k]
        total = sum(w for _, w in infl)
        for slot, (bone_idx, w) in enumerate(infl):
            indices[i, slot] = bone_idx
            weights[i, slot] = w / total
    if truncated:
        warnings.append(
            f"{obj_name}: {truncated} vertices had more than {k} bone influences; "
            "lowest weights dropped and renormalized"
        )
    if unweighted:
        warnings.append(
            f"{obj_name}: {unweighted} vertices had no bone weights; assigned fully to bone 0"
        )
    return indices, weights


_S2_MAT_REQUIRED_FMT: dict[int, int] = {
    rf.MAT_S2_GRASS: rf.VF_S2_GRASS,
    rf.MAT_S2_TREE_BRANCH: rf.VF_S2_TREE_V3,
    rf.MAT_S2_TREE_LEAF: rf.VF_S2_TREE_V3,
    rf.MAT_S2_TREE_BRANCH_LEGACY: rf.VF_S2_TREE_LEGACY,
    rf.MAT_S2_TREE_LEAF_LEGACY: rf.VF_S2_TREE_LEGACY,
    rf.MAT_S2_TREE_DECAL: rf.VF_S2_TREE_LEGACY,
    rf.MAT_S2_TREE_BILLBOARD: rf.VF_S2_TREE_BILLBOARD,
}
_S2_FMT_DEFAULT_MAT: dict[int, int] = {
    rf.VF_S2_GRASS: rf.MAT_S2_GRASS,
    rf.VF_S2_TREE_V3: rf.MAT_S2_TREE_BRANCH,
    rf.VF_S2_TREE_LEGACY: rf.MAT_S2_TREE_BRANCH_LEGACY,
    rf.VF_S2_TREE_BILLBOARD: rf.MAT_S2_TREE_BILLBOARD,
}
_S2_FMT_ALLOWED_MATS: dict[int, tuple[int, ...]] = {
    rf.VF_S2_GRASS: (rf.MAT_S2_GRASS,),
    rf.VF_S2_TREE_V3: (rf.MAT_S2_TREE_BRANCH, rf.MAT_S2_TREE_LEAF),
    rf.VF_S2_TREE_LEGACY: (
        rf.MAT_S2_TREE_BRANCH_LEGACY,
        rf.MAT_S2_TREE_LEAF_LEGACY,
        rf.MAT_S2_TREE_DECAL,
    ),
    rf.VF_S2_TREE_BILLBOARD: (rf.MAT_S2_TREE_BILLBOARD,),
}


def _configured_s2_material_id(settings: metadata.MeshSettings) -> int | None:
    if settings.material_id == "OTHER":
        return int(settings.material_id_raw)
    if settings.material_id != "AUTO" and settings.material_id in rf.MATERIAL_IDS:
        return int(rf.MATERIAL_IDS[settings.material_id])
    return None


def _parse_s2_bone_matrices(
    extra: dict[str, Any],
) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    raw = extra.get("s2_bone_matrices")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    mats: list[tuple[float, ...]] = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) < 12:
            return None
        try:
            mats.append(tuple(float(v) for v in row[:12]))
        except (TypeError, ValueError):
            return None
    return mats[0], mats[1]


def _resolve_vertex_format(
    settings: metadata.MeshSettings,
    has_weights: bool,
    obj_name: str,
    warnings: list[str],
    format_override: str | None = None,
    version: int = 8,
) -> int:
    choice = format_override or settings.vertex_format
    if int(version) in rf.SHOGUN2_VERSIONS:
        cfg_mid = _configured_s2_material_id(settings)
        req_fmt = _S2_MAT_REQUIRED_FMT.get(cfg_mid) if cfg_mid is not None else None
        if choice == "AUTO":
            return req_fmt if req_fmt is not None else rf.VF_S2_STATIC_NO_UV2
        fmt = metadata.VERTEX_FORMAT_TO_INT.get(
            choice, req_fmt if req_fmt is not None else rf.VF_S2_STATIC_NO_UV2
        )
        if req_fmt is not None and fmt != req_fmt:
            if format_override is None:
                warnings.append(
                    f"{obj_name}: Shogun 2 material_type={cfg_mid} requires "
                    f"{rf.VERTEX_FORMAT_NAMES.get(req_fmt, req_fmt)}; exporting as "
                    f"{rf.VERTEX_FORMAT_NAMES.get(req_fmt, req_fmt)}"
                )
            return req_fmt
        if fmt not in _SHOGUN2_WRITABLE_FORMATS:
            warnings.append(
                f"{obj_name}: format {choice} is not supported in Shogun 2 RMV2 v{version}; "
                "exporting as Shogun 2 Static"
            )
            return rf.VF_S2_STATIC_NO_UV2
        return fmt

    if int(version) in (5, 6):
        cfg_mid = _configured_s2_material_id(settings)
        req_fmt = _ATTILA_MAT_REQUIRED_FMT.get(cfg_mid) if cfg_mid is not None else None
        if req_fmt is not None:
            if choice == "AUTO":
                return req_fmt
            fmt = metadata.VERTEX_FORMAT_TO_INT.get(choice, req_fmt)
            if fmt != req_fmt:
                if format_override is None:
                    warnings.append(
                        f"{obj_name}: Attila/Rome II material_id={cfg_mid} requires "
                        f"{rf.VERTEX_FORMAT_NAMES.get(req_fmt, req_fmt)}; exporting as "
                        f"{rf.VERTEX_FORMAT_NAMES.get(req_fmt, req_fmt)}"
                    )
                return req_fmt
            return fmt

    if choice not in metadata.VERTEX_FORMAT_TO_INT:
        choice = "AUTO"
    if choice != "AUTO":
        fmt = metadata.VERTEX_FORMAT_TO_INT[choice]
        if fmt in (rf.VF_WEIGHTED, rf.VF_CINEMATIC) and not has_weights:
            warnings.append(
                f"{obj_name}: {choice.lower()} format requested but no skin weights found; "
                "exporting as Static"
            )
            return rf.VF_STATIC
        return fmt
    return rf.VF_CINEMATIC if has_weights else rf.VF_STATIC


def _shogun2_material_from_settings(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
    fmt: int,
    version: int,
    extra: dict[str, Any],
    obj_name: str,
    warnings: list[str] | None = None,
) -> rf.Shogun2Material:
    if settings.material_id == "OTHER":
        mid = int(settings.material_id_raw)
    elif settings.material_id == "AUTO":
        mid = _S2_FMT_DEFAULT_MAT.get(fmt, 21)
    else:
        mid = rf.MATERIAL_IDS.get(settings.material_id, 21)

    allowed_mids = _S2_FMT_ALLOWED_MATS.get(fmt)
    if allowed_mids is not None and mid not in allowed_mids:
        target_mid = _S2_FMT_DEFAULT_MAT[fmt]
        if warnings is not None:
            warnings.append(
                f"{obj_name}: {rf.VERTEX_FORMAT_NAMES.get(fmt, fmt)} vertex format requires "
                f"material_type in {allowed_mids}; writing material_type={target_mid} instead of {mid}"
            )
        mid = target_mid

    clean_name = utils.strip_numeric_suffix(obj_name)
    model_name = (settings.model_name or clean_name)[:31]
    shader_name = settings.shader_name or "rigid_default"
    tex_paths = [slot.path for slot in settings.textures]

    if mid == rf.MAT_S2_GRASS or mid in rf.S2_TREE_MATERIAL_IDS:
        bone_matrices = (
            _parse_s2_bone_matrices(extra)
            if mid in rf.S2_TREE_MATRIX_MATERIAL_IDS
            else None
        )
        expected_size = (
            (rf._S2_STR32 if version >= 2 else 0)
            + rf._S2_STR256
            + (96 if mid in rf.S2_TREE_MATRIX_MATERIAL_IDS else 0)
        )
        raw_hex = extra.get("s2_raw")
        if raw_hex:
            try:
                raw_b = bytes.fromhex(str(raw_hex))
                if len(raw_b) == expected_size:
                    mat = rf.Shogun2Material.parse(raw_b, 0, mid, version, len(raw_b))
                    mat.vertex_format = fmt
                    if version >= 2:
                        mat.shader_name = shader_name
                    if mat.texture_paths:
                        mat.texture_paths[0] = tex_paths[0] if tex_paths else ""
                    if (
                        bone_matrices is not None
                        and mid in rf.S2_TREE_MATRIX_MATERIAL_IDS
                    ):
                        mat.bone_matrices = bone_matrices
                    return mat
            except (ValueError, rf.RmvFormatError):
                pass
        mat = rf.Shogun2Material.build(
            version=version,
            material_id=mid,
            shader_name=shader_name,
            texture_paths=tuple(tex_paths),
            bone_index=None,
            texture_slots=1,
            bone_matrices=bone_matrices,
        )
        mat.vertex_format = fmt
        return mat

    bone_idx = skeleton.resolve_matrix_index(backend, obj, settings)

    raw_hex = extra.get("s2_raw")
    if raw_hex:
        try:
            raw_b = bytes.fromhex(str(raw_hex))
            mat = rf.Shogun2Material.parse(raw_b, 0, mid, version, len(raw_b))
            if version < 2 or mat._offsets.get("shader_name") is not None:
                mat.vertex_format = fmt
                mat.model_name = model_name
                if version >= 2:
                    mat.shader_name = shader_name
                for i in range(min(len(mat.texture_paths), len(tex_paths))):
                    mat.texture_paths[i] = tex_paths[i]
                if mat.bone_index is not None:
                    mat.bone_index = int(bone_idx)
                return mat
        except (ValueError, rf.RmvFormatError):
            pass

    mat = rf.Shogun2Material.build(
        version=version,
        material_id=mid,
        model_name=model_name,
        shader_name=shader_name,
        texture_paths=tuple(tex_paths),
        bone_index=bone_idx,
        texture_slots=max(len(tex_paths), 2),
    )
    mat.vertex_format = fmt
    return mat


def _short_material_from_settings(
    kind: str,
    settings: metadata.MeshSettings,
    fmt: int,
    material_id: int,
    extra: dict[str, Any],
    obj_name: str,
) -> Any | None:
    if kind == "empty":
        return rf.EmptyMaterial(material_id=material_id, vertex_format=fmt)
    if kind == "decal" and material_id in rf._DECAL_IDS:
        path = next((slot.path for slot in settings.textures if slot.path), "")
        values = tuple(float(v) for v in extra.get("decal_values", ()))
        return rf.DecalMaterial(
            material_id=material_id, vertex_format=fmt, texture_path=path, values=values
        )
    if kind == "named" and material_id in rf._NAMED_MATERIAL_IDS:
        words = tuple(int(v) for v in extra.get("named_words", ()))
        return rf.NamedMaterial(
            material_id=material_id,
            vertex_format=fmt,
            model_name=(settings.model_name or obj_name),
            values=words or (0,) * 8,
        )
    if kind == "point_light" and material_id == rf.MAT_STATIC_POINT_LIGHT:
        return rf.PointLightMaterial(
            vertex_format=fmt, model_name=(settings.model_name or obj_name)
        )
    if kind == "terrain_tile" and material_id in rf._TERRAIN_TILE_IDS:
        words = tuple(int(v) for v in extra.get("terrain_words", ()))
        return rf.TerrainTileMaterial(
            material_id=material_id,
            vertex_format=fmt,
            model_name=(settings.model_name or obj_name),
            unknowns=words or (0, 0, 0, 0, 0, 0),
        )
    return None


def _material_from_settings(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
    fmt: int,
    scale: float,
    attach_points: list[rf.RmvAttachmentPoint],
    options: dict[str, Any],
    world_mat4: np.ndarray,
) -> Any:
    extra = _extra_data(settings)
    obj_name = utils.strip_numeric_suffix(backend.get_node_name(obj))

    kind = extra.get("material_kind")
    if kind:
        short = _short_material_from_settings(
            str(kind), settings, fmt, _resolve_material_id(settings, fmt), extra, obj_name
        )
        if isinstance(short, rf.PointLightMaterial):
            short.second_name = str(extra.get("second_name", ""))
            short.pivot = tuple(
                v * scale + 0.0 for v in math3d.max_to_game_v(world_mat4[:3, 3])
            )
        if short is not None:
            return short

    pivot_max = (0.0, 0.0, 0.0) if _is_physics(settings) else world_mat4[:3, 3]
    mat = rf.WeightedMaterial(
        material_id=_resolve_material_id(settings, fmt),
        vertex_format=fmt,
        model_name=(settings.model_name or obj_name)[:31],
        texture_directory=settings.texture_directory,
        filters=settings.filters,
        pivot=tuple(v * scale + 0.0 for v in math3d.max_to_game_v(pivot_max)),
        matrix_index=skeleton.resolve_matrix_index(backend, obj, settings),
        parent_matrix_index=int(settings.parent_matrix_index),
    )

    if "matrices" in extra:
        try:
            mat.matrices = tuple(
                tuple(float(v) for v in m) for m in extra["matrices"]
            )
        except (ValueError, TypeError):
            pass
    if "padding2" in extra:
        mat.padding2 = tuple(extra["padding2"])[:2]  # type: ignore[assignment]
    if "padding124" in extra:
        try:
            mat.padding124 = bytes.fromhex(extra["padding124"])
        except ValueError:
            pass

    mat.textures = [
        (slot.type_as_int(), slot.path) for slot in settings.textures if slot.path
    ]
    mat.string_params = [(int(i), str(v)) for i, v in extra.get("string_params", [])]
    mat.float_params = [(int(i), float(v)) for i, v in extra.get("float_params", [])]

    int_params = []
    if settings.alpha_mode != "NONE":
        alpha = (
            rf.ALPHA_MODE_TRANSPARENT
            if settings.alpha_mode == "TRANSPARENT"
            else rf.ALPHA_MODE_OPAQUE
        )
        if "alpha_raw" in extra and settings.alpha_mode == "TRANSPARENT":
            alpha = int(extra["alpha_raw"])
        int_params.append((rf.INT_PARAM_ALPHA, alpha))
    int_params += [
        (int(i), int(v))
        for i, v in extra.get("int_params", [])
        if int(i) != rf.INT_PARAM_ALPHA
    ]
    mat.int_params = int_params
    mat.vec4_params = [
        (int(i), tuple(float(x) for x in v)) for i, v in extra.get("vec4_params", [])
    ]
    if mat.material_id in rf.ATTILA_VEG_TREE_MATERIAL_IDS:
        present_vec4 = {idx for idx, _ in mat.vec4_params}
        missing = [
            (idx, metadata.DEFAULT_ATTILA_TINTS[idx - 1])
            for idx in (1, 2, 3)
            if idx not in present_vec4
        ]
        if missing:
            mat.vec4_params = missing + mat.vec4_params

    if options.get("write_attach_points", True):
        mat.attachment_points = list(attach_points)
    if "material_trailing" in extra:
        try:
            mat.trailing = bytes.fromhex(extra["material_trailing"])
        except ValueError:
            pass
    return mat


def _assemble_model(
    settings: metadata.MeshSettings,
    material: Any,
    mesh: rf.RmvMeshData,
) -> rf.RmvModel:
    extra = _extra_data(settings)
    shader_extra = b"\0" * 10
    shader_zero = b"\0" * 10
    try:
        if "shader_extra" in extra:
            shader_extra = bytes.fromhex(extra["shader_extra"])
        if "shader_zero" in extra:
            shader_zero = bytes.fromhex(extra["shader_zero"])
    except ValueError:
        pass

    section_tail = b""
    if "section_tail" in extra:
        try:
            section_tail = bytes.fromhex(extra["section_tail"])
        except ValueError:
            section_tail = b""

    declared_section = int(extra.get("declared_section_size") or 0)
    shader_name = settings.shader_name
    if not shader_name:
        if getattr(material, "material_id", None) in (
            rf.MAT_TREE,
            rf.MAT_TREE_LEAF,
            rf.MAT_GRASS,
        ):
            shader_name = "default_dry"
        else:
            shader_name = rf.DEFAULT_SHADER_NAME
    return rf.RmvModel(
        material=material,
        mesh=mesh,
        render_flag=int(settings.render_flag),
        shader_name=shader_name,
        shader_extra=shader_extra,
        shader_zero=shader_zero,
        section_tail=section_tail,
        indices_first=bool(extra.get("indices_first")),
        declared_section_size=declared_section or None,
    )


def _inverse_rigid(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.zeros((3, 4))
    out[:, :3] = rotation.T
    out[:, 3] = -rotation.T @ translation
    return out


def _keep_if_close(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    tolerance = 1e-4 * max(1.0, float(np.abs(old[:, 3]).max()))
    if np.allclose(new, old, rtol=0.0, atol=tolerance):
        return old
    return new.astype(np.float32)


def _find_cloth_skeleton_for_mesh(backend: MaxSceneBackend, mesh_node: Any) -> Any | None:
    skin_data = backend.read_skin_weights(mesh_node)
    if skin_data is not None:
        for bn in skin_data[0]:
            skel = skeleton.find_skeleton_root_for_bone(backend, bn)
            if skel is not None and skeleton.is_cloth_skeleton(backend, skel):
                return skel
    parent = backend.get_node_parent(mesh_node)
    if parent is not None and skeleton.is_cloth_skeleton(backend, parent):
        return parent
    return None


def _rebuild_physics_block(
    backend: MaxSceneBackend,
    obj: Any,
    material: Any,
    positions_game: np.ndarray,
    scale: float,
    world_mat4: np.ndarray,
    warnings: list[str],
) -> None:
    block = getattr(material, "trailing", b"")
    mid = material.material_id
    if not block:
        return
    obj_name = backend.get_node_name(obj)
    conv = math3d.GAME_TO_MAX_M3

    if mid == rf.MAT_WEIGHTED_CLOTH:
        original = rf.decode_cloth_skeleton(block)
        if original is None:
            return
        out = rf.ClothSkeleton(bones=original.bones.copy(), unknown=original.unknown)
        bones = out.bones
        skel_root = _find_cloth_skeleton_for_mesh(backend, obj)
        if skel_root is None:
            moved_r = conv.T @ world_mat4[:3, :3] @ conv
            moved_t = conv.T @ world_mat4[:3, 3] * scale
            if np.allclose(moved_r, np.eye(3), atol=1e-7) and np.allclose(moved_t, 0.0, atol=1e-7):
                return
            inv_bind = original.bones["inv_bind"].astype(np.float64)
            frames = np.tile(np.eye(4), (len(inv_bind), 1, 1))
            frames[:, :3, :] = inv_bind
            for k, frame in enumerate(np.linalg.inv(frames)):
                rot = moved_r @ frame[:3, :3]
                trans = moved_r @ frame[:3, 3] + moved_t
                bones["inv_bind"][k] = _inverse_rigid(rot, trans)
            material.trailing = out.write()
            return

        by_index = skeleton.bone_nodes_by_index(backend, skel_root)
        for k in range(len(bones)):
            bnode = by_index.get(k)
            if bnode is None:
                continue
            bm4 = backend.get_node_transform_mat4(bnode)
            loc, quat, _ = math3d.decompose_mat4(bm4)
            rot3 = math3d.quat_wxyz_to_mat3(quat)
            rotation = conv.T @ rot3 @ conv
            translation = conv.T @ loc * scale
            bones["inv_bind"][k] = _keep_if_close(
                _inverse_rigid(rotation, translation),
                original.bones["inv_bind"][k].astype(np.float64),
            )
            bones["name"][k] = np.void(
                rf.encode_cloth_bone_name(
                    backend.get_node_name(bnode), bytes(original.bones["name"][k])
                )
            )
        material.trailing = out.write()

    elif mid == rf.MAT_CLOTH:
        original_cloth = rf.decode_cloth(block)
        if original_cloth is None:
            return
        p = original_cloth.particle_count
        out_cloth = rf.ClothGraph(
            edges=original_cloth.edges.copy(),
            particle_words=original_cloth.particle_words.copy(),
            triangles=original_cloth.triangles.copy(),
        )
        if len(positions_game) < p:
            warnings.append(
                f"{obj_name}: cloth has {len(positions_game)} vertices vs {p} particles"
            )
            return
        pos = np.asarray(positions_game[:p], dtype=np.float64)
        ei = out_cloth.edges["i"].astype(np.int64)
        ej = out_cloth.edges["j"].astype(np.int64)
        measured = np.linalg.norm(pos[ei] - pos[ej], axis=1)
        tol = float(np.abs(pos).max(initial=1.0)) * 2.0 ** -9
        moved = np.abs(measured - out_cloth.edges["rest"]) > tol
        out_cloth.edges["rest"][moved] = measured[moved]
        material.trailing = out_cloth.write()

    elif mid == rf.MAT_COLLISION_SHAPE:
        sphere = rf.decode_sphere_collider(block)
        if sphere is None:
            return
        extra = _extra_data(metadata.read_mesh_settings(backend, obj))
        centre_local = extra.get("collider_centre")
        radius_local = extra.get("collider_radius")
        if centre_local is None or radius_local is None:
            return
        centre_max = (world_mat4[:3, :3] @ np.asarray(centre_local, dtype=np.float64)) + world_mat4[:3, 3]
        centre_g = np.array(math3d.max_to_game_v(centre_max), dtype=np.float64) * scale
        radius = (
            float(radius_local)
            * abs(float(np.linalg.det(world_mat4[:3, :3]))) ** (1.0 / 3.0)
            * scale
        )
        old_c = np.array(sphere.centre, dtype=np.float64)
        tol = 1e-5 * max(1.0, float(np.abs(old_c).max()))
        out_s = rf.SphereCollider(
            centre=sphere.centre, radius=sphere.radius, unknown=sphere.unknown
        )
        if not np.allclose(centre_g, old_c, rtol=0.0, atol=tol):
            out_s.centre = tuple(float(v) for v in centre_g)
        if abs(radius - sphere.radius) > 1e-5 * max(1.0, sphere.radius):
            out_s.radius = radius
        material.trailing = out_s.write()


def _build_index_only_model(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
    options: dict[str, Any],
    attach_points: list[rf.RmvAttachmentPoint],
) -> rf.RmvModel | None:
    extra = _extra_data(settings)
    try:
        indices = np.frombuffer(bytes.fromhex(extra["index_only"]), dtype="<u2").copy()
        lo, hi = (np.asarray(v, dtype=np.float64) for v in extra["index_only_bbox"])
        old_pivot = np.asarray(extra.get("index_only_pivot", (0, 0, 0)), dtype=np.float64)
    except (KeyError, ValueError, TypeError):
        return None
    scale = math3d.resolve_export_scale(
        backend,
        float(options.get("global_scale", 1.0)),
        bool(options.get("auto_unit_scale", True)),
    )
    fmt = int(extra.get("index_only_vertex_format", -1))
    world_mat4 = backend.get_node_transform_mat4(obj)
    material = _material_from_settings(
        backend, obj, settings, fmt, scale, attach_points, options, world_mat4
    )
    mesh = rf.RmvMeshData.empty(0, 0)
    mesh.indices = indices
    model = _assemble_model(settings, material, mesh)
    model.declared_vertex_count = int(extra.get("declared_vertex_count", 0))
    shift = np.asarray(getattr(material, "pivot", (0.0, 0.0, 0.0)), dtype=np.float64) - old_pivot
    if np.any(shift):
        lo, hi = lo + shift, hi + shift
    model.bbox_min = tuple(lo.tolist())
    model.bbox_max = tuple(hi.tolist())
    return model


def _build_rope_model(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
    options: dict[str, Any],
    attach_points: list[rf.RmvAttachmentPoint],
    warnings: list[str],
) -> rf.RmvModel | None:
    chain = backend.extract_rope_chain(obj)
    if chain is None:
        warnings.append(f"{backend.get_node_name(obj)}: invalid rope SplineShape; skipped")
        return None
    local_pos, _edges, world_mat4 = chain
    scale = math3d.resolve_export_scale(
        backend,
        float(options.get("global_scale", 1.0)),
        bool(options.get("auto_unit_scale", True)),
    )
    extra = _extra_data(settings)
    original = None
    try:
        original = rf.decode_rope(bytes.fromhex(extra.get("material_trailing", "")))
    except ValueError:
        pass

    pos_world = local_pos.astype(np.float64) @ world_mat4[:3, :3].T + world_mat4[:3, 3]
    positions_game = math3d.max_to_game_points(pos_world) * scale
    count = len(positions_game)
    extras = mesh_build.load_extra_attributes(
        backend, obj, {"rope_inv_mass": 1, "rope_u": 1}
    )
    inv_mass = (
        extras["rope_inv_mass"][:, 0]
        if "rope_inv_mass" in extras and len(extras["rope_inv_mass"]) == count
        else np.ones(count, dtype=np.float32)
    )
    segment = np.linalg.norm(np.diff(positions_game, axis=0), axis=1)
    u = (
        extras["rope_u"][:, 0]
        if "rope_u" in extras and len(extras["rope_u"]) == count
        else np.concatenate([[0.0], np.cumsum(segment)]).astype(np.float32)
    )

    nodes = np.zeros(count, rf._ROPE_NODE)
    nodes["position"] = positions_game.astype(np.float32)
    nodes["inv_mass"] = inv_mass
    nodes["u"] = u
    links = np.zeros(max(0, count - 1), rf._ROPE_LINK)
    if count > 1:
        links["i"] = np.arange(count - 1)
        links["j"] = np.arange(1, count)
        links["rest"] = segment

    graph = rf.RopeGraph(nodes=nodes, links=links)
    if original is not None:
        graph.start_attachment = original.start_attachment
        graph.end_attachment = original.end_attachment
        graph.radius = original.radius
        graph.unknown = original.unknown
        old_pos = original.nodes["position"]
        for k in range(min(count, len(old_pos))):
            if np.allclose(graph.nodes["position"][k], old_pos[k], rtol=0.0, atol=1e-5):
                graph.nodes["position"][k] = old_pos[k]
        for k in range(min(count - 1, len(original.links))):
            if (
                np.allclose(graph.nodes["position"][k], old_pos[k], rtol=0.0, atol=1e-5)
                and np.allclose(graph.nodes["position"][k + 1], old_pos[k + 1], rtol=0.0, atol=1e-5)
            ):
                graph.links["rest"][k] = original.links["rest"][k]

    fmt = int(extra.get("rope_vertex_format", _ROPE_VERTEX_FORMAT))
    material = _material_from_settings(
        backend, obj, settings, fmt, scale, attach_points, options, world_mat4
    )
    material.trailing = graph.write()
    model = _assemble_model(settings, material, rf.RmvMeshData.empty(0, 0))
    if original is not None and material.trailing == original.write() and "rope_bbox" in extra:
        model.bbox_min, model.bbox_max = (tuple(v) for v in extra["rope_bbox"])
    else:
        pos = graph.nodes["position"].astype(np.float64)
        model.bbox_min = tuple((pos.min(axis=0) - graph.radius).tolist())
        model.bbox_max = tuple((pos.max(axis=0) + graph.radius).tolist())
    return model


def _rope_falloff(positions: np.ndarray, from_start: bool) -> np.ndarray:
    segment = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    run = np.concatenate([[0.0], np.cumsum(segment)])
    along = run / run[-1] if run[-1] > 0.0 else np.linspace(0.0, 1.0, len(positions))
    return 1.0 - along if from_start else along


def _follow_cloths(
    backend: MaxSceneBackend,
    models: list[rf.RmvModel],
    sources: list[Any],
    warnings: list[str],
) -> None:
    for model, obj in zip(models, sources):
        mat = model.material
        if getattr(mat, "material_id", None) != rf.MAT_ROPE:
            continue
        rope = rf.decode_rope(getattr(mat, "trailing", b""))
        if rope is None:
            continue
        original = rope.write()
        extra = _extra_data(metadata.read_mesh_settings(backend, obj))
        offsets = extra.get("rope_attach_offsets", {})
        positions = rope.nodes["position"].astype(np.float64)
        pulled = False
        for (vertex, cloth), from_start in (
            (rope.start_attachment, True),
            (rope.end_attachment, False),
        ):
            if vertex < 0 or cloth < 0:
                continue
            end = "start" if from_start else "end"
            target_model = models[cloth] if cloth < len(models) else None
            if (
                target_model is None
                or getattr(target_model.material, "material_id", None) != rf.MAT_CLOTH
                or vertex >= target_model.mesh.vertex_count
            ):
                warnings.append(
                    f"{mat.model_name}: {end} attachment vertex {vertex} of mesh {cloth} is invalid"
                )
                continue
            target = target_model.mesh.positions[vertex].astype(np.float64) + np.asarray(
                offsets.get(end, (0.0, 0.0, 0.0)), dtype=np.float64
            )
            gap = target - positions[0 if from_start else -1]
            tol = max(0.02, float(np.abs(target).max()) * 2.0 ** -9)
            if float(np.linalg.norm(gap)) <= tol:
                continue
            positions += _rope_falloff(positions, from_start)[:, None] * gap
            pulled = True
        if pulled:
            rope.nodes["position"] = positions
            written = rope.nodes["position"].astype(np.float64)
            rope.links["rest"] = np.linalg.norm(
                written[rope.links["j"]] - written[rope.links["i"]], axis=1
            )
            model.bbox_min = tuple((written.min(axis=0) - rope.radius).tolist())
            model.bbox_max = tuple((written.max(axis=0) + rope.radius).tolist())
        if rope.write() != original:
            mat.trailing = rope.write()


def extract_mesh_arrays(
    backend: MaxSceneBackend,
    obj: Any,
    scale: float,
    *,
    decimate_ratio: float = 1.0,
    apply_modifiers: bool = True,
    bone_local_space: bool = False,
    include_world_translation: bool = False,
    reference_bone_node: Any | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any] | None:
    """Extract snapshot, tangent frame, and transformed game-space loop arrays for `obj`."""
    obj_name = backend.get_node_name(obj)
    snap = backend.extract_mesh_snapshot(
        obj,
        decimate_ratio=decimate_ratio,
        apply_modifiers=apply_modifiers,
    )
    if snap is None:
        if warnings is not None:
            warnings.append(f"{obj_name}: no exportable faces; skipped")
        return None

    positions = snap["positions"]
    loop_vidx = snap["loop_vidx"]
    tri_loops = snap["tri_loops"]
    normals = snap["normals"]
    uv0 = snap["uv0"]
    uv1 = snap["uv1"]
    colours = snap["colours"]
    world_mat4 = snap["world_mat4"]
    nv = len(positions)
    nl = len(loop_vidx)

    if uv0 is None:
        uv0 = np.zeros((nl, 2), dtype=np.float32)
        if warnings is not None:
            warnings.append(f"{obj_name}: no UV map; exporting zero UVs")
    has_colours = colours is not None
    if colours is None:
        colours = np.zeros((nl, 4), dtype=np.float32)
        colours[:, 3] = 1.0

    # Tangent frame in object space, transformed cleanly to preserve mirrored handedness
    tangents_obj, binormals_obj = math3d.compute_tangents_and_binormals(
        positions, uv0, normals, tri_loops, loop_vidx=loop_vidx
    )

    eval_mat = np.array(world_mat4, dtype=np.float64)
    if bone_local_space:
        bone_node = None
        parent = backend.get_node_parent(obj)
        if parent is not None and (
            backend.is_bone_node(parent) or metadata.read_node_kind(backend, parent) == "BONE"
        ):
            bone_node = parent
        elif reference_bone_node is not None:
            bone_node = reference_bone_node
        if bone_node is not None:
            bone_world = backend.get_node_transform_mat4(bone_node)
            eval_mat = np.linalg.inv(bone_world) @ eval_mat

    m3 = eval_mat[:3, :3]
    det = float(np.linalg.det(m3))
    if abs(det) < 1e-12:
        if warnings is not None:
            warnings.append(f"{obj_name}: degenerate (zero scale) transform; skipped")
        return None
    mirrored = det < 0.0
    if mirrored and warnings is not None:
        warnings.append(
            f"{obj_name}: negative scale (mirrored) transform; winding compensated automatically"
        )

    positions_rel = positions.astype(np.float64) @ m3.T
    if include_world_translation or bone_local_space:
        positions_rel = positions_rel + eval_mat[:3, 3]
    nmat = np.linalg.inv(m3).T
    normals_w = utils.normalize_rows(normals.astype(np.float64) @ nmat.T)
    tangents_w = utils.normalize_rows(
        tangents_obj.astype(np.float64) @ m3.T, fallback=(1.0, 0.0, 0.0)
    )
    binormals_w = utils.normalize_rows(
        binormals_obj.astype(np.float64) @ m3.T, fallback=(0.0, 1.0, 0.0)
    )

    return {
        "obj_name": obj_name,
        "world_mat4": world_mat4,
        "eval_mat": eval_mat,
        "mirrored": mirrored,
        "nv": nv,
        "nl": nl,
        "loop_vidx": loop_vidx,
        "tri_loops": tri_loops,
        "positions_game": math3d.max_to_game_points(positions_rel) * float(scale),
        "normals_g": math3d.max_to_game_points(normals_w),
        "tangents_g": math3d.max_to_game_points(tangents_w),
        "binormals_g": math3d.max_to_game_points(binormals_w),
        "uv0_g": utils.flip_uv_v(uv0),
        "uv1_g": (
            utils.flip_uv_v(uv1)
            if uv1 is not None
            else np.zeros((nl, 2), dtype=np.float32)
        ),
        "colours": colours,
        "has_colours": has_colours,
    }


def weld_loops(
    loop_vidx: np.ndarray,
    tri_loops: np.ndarray,
    normals_g: np.ndarray,
    tangents_g: np.ndarray,
    binormals_g: np.ndarray,
    uv0_g: np.ndarray,
    uv1_g: np.ndarray,
    colours: np.ndarray,
    mirrored: bool,
    *,
    quantize_half_uv: bool = True,
    max_vertices: int | None = 65536,
    obj_name: str = "",
) -> dict[str, Any]:
    """Weld matching per-loop attributes into unique exported vertices and winding-flipped tris."""
    nl = len(loop_vidx)
    if quantize_half_uv:
        n_q = _encode_dirs(normals_g)
        uv0_q = uv0_g.astype(np.float16).view(np.uint16)
        uv1_q = uv1_g.astype(np.float16).view(np.uint16)
        col_q = np.clip(np.round(colours * 255.0), 0, 255).astype(np.uint8)
        key_dtype = np.dtype(
            [
                ("vidx", ">i4"),
                ("n", "u1", (3,)),
                ("uv0", "<u2", (2,)),
                ("uv1", "<u2", (2,)),
                ("col", "u1", (4,)),
            ]
        )
        keys = np.zeros(nl, dtype=key_dtype)
        keys["vidx"] = loop_vidx
        keys["n"] = n_q
        keys["uv0"] = uv0_q
        keys["uv1"] = uv1_q
        keys["col"] = col_q
    else:
        n_f = np.asarray(normals_g, dtype=np.float32) + 0.0
        uv0_f = np.asarray(uv0_g, dtype=np.float32) + 0.0
        uv1_f = np.asarray(uv1_g, dtype=np.float32) + 0.0
        col_f = np.asarray(colours, dtype=np.float32) + 0.0
        key_dtype = np.dtype(
            [
                ("vidx", ">i4"),
                ("n", "<f4", (3,)),
                ("uv0", "<f4", (2,)),
                ("uv1", "<f4", (2,)),
                ("col", "<f4", (4,)),
            ]
        )
        keys = np.zeros(nl, dtype=key_dtype)
        keys["vidx"] = loop_vidx
        keys["n"] = n_f
        keys["uv0"] = uv0_f
        keys["uv1"] = uv1_f
        keys["col"] = col_f

    raw_view = keys.view(f"V{key_dtype.itemsize}").ravel()
    _, unique_idx, inverse = np.unique(raw_view, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    vcount = len(unique_idx)
    if max_vertices is not None and vcount > max_vertices:
        raise ExportError(
            f"{obj_name}: {vcount} unique vertices after splitting "
            f"(max {max_vertices} for 16-bit indices)"
        )

    src_vidx = loop_vidx[unique_idx]

    def _averaged(values: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
        out = np.zeros((vcount, 3), dtype=np.float64)
        np.add.at(out, inverse, values)
        normed = utils.normalize_rows(out, fallback=fallback)
        return _decode_dirs(_encode_dirs(normed)) if quantize_half_uv else normed.astype(np.float32)

    if quantize_half_uv:
        normals_out = _decode_dirs(n_q[unique_idx])
        uv0_out = uv0_q[unique_idx].view(np.float16).astype(np.float32)
        uv1_out = uv1_q[unique_idx].view(np.float16).astype(np.float32)
        colours_out = col_q[unique_idx].astype(np.float32) / 255.0
    else:
        normals_out = utils.normalize_rows(
            np.asarray(normals_g, dtype=np.float64)[unique_idx]
        ).astype(np.float32)
        uv0_out = np.asarray(uv0_g, dtype=np.float32)[unique_idx]
        uv1_out = np.asarray(uv1_g, dtype=np.float32)[unique_idx]
        colours_out = np.asarray(colours, dtype=np.float32)[unique_idx]

    tris = inverse[tri_loops.reshape(-1)].reshape(-1, 3)
    if not mirrored:
        tris = utils.reverse_winding(tris)

    return {
        "vcount": vcount,
        "src_vidx": src_vidx,
        "normals": normals_out,
        "tangents": _averaged(tangents_g, (1.0, 0.0, 0.0)),
        "binormals": _averaged(binormals_g, (0.0, 1.0, 0.0)),
        "uv0": uv0_out,
        "uv1": uv1_out,
        "colours": colours_out,
        "tris": tris,
    }


def resolve_bone_weights(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
    attach_names: dict[str, int],
    nv: int,
    warnings: list[str],
) -> tuple[bool, list[list[tuple[int, float]]] | None, dict[int, int]]:
    """Resolve `(has_weights, per_vert, bone_map)` from Skin modifier or pending weights."""
    bone_order, skin_bones, per_vert = _resolve_bone_order(
        backend, obj, settings, attach_names
    )
    bone_map: dict[int, int] = {}
    has_weights = False
    if skin_bones is not None and per_vert is not None:
        bone_map = _resolve_skin_bone_map(
            backend, obj, skin_bones, bone_order, attach_names, warnings
        )
        has_weights = bool(
            bone_map
            and any(
                bi in bone_map and w > 0.0
                for infl in per_vert
                for bi, w in infl
            )
        )
    else:
        pending = mesh_build.load_pending_weights(backend, obj)
        if pending is not None:
            p_idx, p_wgt = pending
            if len(p_idx) == nv and np.any(p_wgt > 0.0):
                per_vert = [
                    [
                        (int(bi), float(w))
                        for bi, w in zip(p_idx[v], p_wgt[v])
                        if w > 0.0
                    ]
                    for v in range(nv)
                ]
                bone_map = {
                    int(bi): int(bi)
                    for v_list in per_vert
                    for bi, _ in v_list
                    if 0 <= int(bi) <= 255
                }
                has_weights = bool(bone_map)
    return has_weights, per_vert, bone_map


def _reference_bone_for_mesh(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
) -> Any | None:
    matrix_idx = skeleton.resolve_matrix_index(backend, obj, settings)
    if matrix_idx < 0:
        return None
    root = scene_layout.find_root_of(backend, obj)
    skel = (
        skeleton.find_skeleton_under_root(backend, root)
        if root is not None
        else skeleton.find_context_skeleton(backend)
    )
    if skel is None:
        return None
    return skeleton.bone_nodes_by_index(backend, skel).get(matrix_idx)


def _build_s2_grass_mesh(
    extracted: dict[str, Any],
    obj_name: str,
) -> rf.RmvMeshData:
    """Build unshared per-triangle Shogun 2 grass geometry (`VF_S2_GRASS`, 28B).

    Each triangle emits 3 dedicated vertices (`index[k] == k`) so its own
    geometric `NORMAL1` (face normal) stays exact without cross-triangle
    welding. Unpainted meshes default `COLOR0` to white `(1, 1, 1, 1)` rather
    than black because `rigidgrasscommon.hlsl` multiplies albedo by `COLOR0.rgb`.
    """
    tri_loops = np.asarray(extracted["tri_loops"], dtype=np.int32).reshape(-1, 3)
    if not extracted["mirrored"]:
        tri_loops = utils.reverse_winding(tri_loops)
    flat_loops = tri_loops.ravel()
    vcount = len(flat_loops)
    if vcount > 65536:
        raise ExportError(
            f"{obj_name}: {vcount} Shogun 2 grass corner vertices exceeds "
            "the 16-bit index limit (65536)"
        )

    src_vidx = extracted["loop_vidx"][flat_loops]
    pos_g = np.asarray(extracted["positions_game"][src_vidx], dtype=np.float32)
    normals_g = utils.normalize_rows(
        np.asarray(extracted["normals_g"][flat_loops], dtype=np.float64),
        fallback=(0.0, 1.0, 0.0),
    ).astype(np.float32)
    uv0_g = np.asarray(extracted["uv0_g"][flat_loops], dtype=np.float32)
    if extracted.get("has_colours", True):
        colours_g = np.clip(
            np.asarray(extracted["colours"][flat_loops], dtype=np.float32), 0.0, 1.0
        )
    else:
        colours_g = np.ones((vcount, 4), dtype=np.float32)

    p_tri = pos_g.astype(np.float64).reshape(-1, 3, 3)
    fn_tri = utils.normalize_rows(
        np.cross(p_tri[:, 1] - p_tri[:, 0], p_tri[:, 2] - p_tri[:, 0]),
        fallback=(0.0, 1.0, 0.0),
    ).astype(np.float32)
    face_normals_g = np.repeat(fn_tri, 3, axis=0)

    mesh = rf.RmvMeshData.empty(vcount, 0)
    mesh.positions = pos_g
    mesh.normals = normals_g
    mesh.uv0 = uv0_g
    mesh.colours = colours_g
    mesh.extras["face_normal"] = face_normals_g
    mesh.indices = np.arange(vcount, dtype=np.uint16)
    return mesh


def _build_s2_tree_mesh(
    backend: MaxSceneBackend,
    obj: Any,
    extracted: dict[str, Any],
    material_id: int,
    obj_name: str,
) -> rf.RmvMeshData:
    """Build unshared Shogun 2 vegetation geometry (`VF_S2_TREE_V3` / `VF_S2_TREE_LEGACY`).

    Emits unshared per-triangle corners (`index[k] == k`) so duplicate
    back-to-back leaf cards (`CULL_BACK`) and shared outward spherical normals
    are preserved intact. Unpainted scratch meshes default RGBA to `(1, 1, 1, 0)`
    (neutral RGB tint with zero wind sway until Vertex Alpha channel -2 is painted).
    """
    tri_loops = np.asarray(extracted["tri_loops"], dtype=np.int32).reshape(-1, 3)
    if not extracted["mirrored"]:
        tri_loops = utils.reverse_winding(tri_loops)
    flat_loops = tri_loops.ravel()
    vcount = len(flat_loops)
    if vcount > 65536:
        raise ExportError(
            f"{obj_name}: {vcount} Shogun 2 vegetation corner vertices exceeds "
            "the 16-bit index limit (65536)"
        )

    src_vidx = extracted["loop_vidx"][flat_loops]
    pos_g = np.asarray(extracted["positions_game"][src_vidx], dtype=np.float32)
    normals_g = utils.normalize_rows(
        np.asarray(extracted["normals_g"][flat_loops], dtype=np.float64),
        fallback=(0.0, 1.0, 0.0),
    ).astype(np.float32)
    tangents_g = utils.normalize_rows(
        np.asarray(extracted["tangents_g"][flat_loops], dtype=np.float64),
        fallback=(1.0, 0.0, 0.0),
    ).astype(np.float32)
    binormals_g = utils.normalize_rows(
        np.asarray(extracted["binormals_g"][flat_loops], dtype=np.float64),
        fallback=(0.0, 1.0, 0.0),
    ).astype(np.float32)
    uv0_g = np.asarray(extracted["uv0_g"][flat_loops], dtype=np.float32)

    if extracted.get("has_colours", True):
        colours_g = np.clip(
            np.asarray(extracted["colours"][flat_loops], dtype=np.float32), 0.0, 1.0
        )
    else:
        colours_g = np.tile(
            np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32), (vcount, 1)
        )

    nv_src = int(extracted["nv"])
    wb_default_row = (
        np.array([0.0, 1.0, 2.0, 0.0], dtype=np.float32)
        if int(material_id) in (rf.MAT_S2_TREE_LEAF, rf.MAT_S2_TREE_LEAF_LEGACY)
        else np.array([1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    )
    wb_stored = mesh_build.load_extra_attributes(
        backend, obj, {"weights_and_bone": 4}
    ).get("weights_and_bone")
    if wb_stored is not None and len(wb_stored) == nv_src and nv_src > 0:
        wb_out = np.asarray(wb_stored[src_vidx], dtype=np.float32)
    elif (
        wb_stored is not None
        and len(wb_stored) > 0
        and np.allclose(wb_stored, wb_stored[0], atol=1e-4)
    ):
        wb_out = np.tile(np.asarray(wb_stored[0], dtype=np.float32), (vcount, 1))
    else:
        wb_out = np.tile(wb_default_row, (vcount, 1))

    mesh = rf.RmvMeshData.empty(vcount, 0)
    mesh.positions = pos_g
    mesh.normals = normals_g
    mesh.tangents = tangents_g
    mesh.binormals = binormals_g
    mesh.uv0 = uv0_g
    mesh.colours = colours_g
    mesh.extras["weights_and_bone"] = wb_out
    mesh.indices = np.arange(vcount, dtype=np.uint16)
    return mesh


def build_model(
    backend: MaxSceneBackend,
    obj: Any,
    options: dict[str, Any],
    attach_points: list[rf.RmvAttachmentPoint],
    attach_names: dict[str, int],
    warnings: list[str],
    decimate_ratio: float = 1.0,
    vertex_format_override: str | None = None,
) -> rf.RmvModel | None:
    obj_name = backend.get_node_name(obj)
    settings = metadata.read_mesh_settings(backend, obj)
    scale = math3d.resolve_export_scale(
        backend,
        float(options.get("global_scale", 1.0)),
        bool(options.get("auto_unit_scale", True)),
    )
    version = int(options.get("version", 8))
    is_shogun2 = version in rf.SHOGUN2_VERSIONS

    if not is_shogun2 and backend.is_rope_node(obj):
        return _build_rope_model(
            backend, obj, settings, options, attach_points, warnings
        )

    if not is_shogun2 and backend.get_mesh_vertex_count(obj) == 0:
        model = _build_index_only_model(backend, obj, settings, options, attach_points)
        if model is not None:
            return model

    ref_bone = _reference_bone_for_mesh(backend, obj, settings) if is_shogun2 else None
    is_bone_attached = is_shogun2 and (
        skeleton.is_rigid_bone_parented(backend, obj) or ref_bone is not None
    )
    extracted = extract_mesh_arrays(
        backend,
        obj,
        scale,
        decimate_ratio=decimate_ratio,
        apply_modifiers=bool(options.get("apply_modifiers", True)),
        bone_local_space=is_bone_attached,
        include_world_translation=(True if is_shogun2 else _is_physics(settings)),
        reference_bone_node=ref_bone,
        warnings=warnings,
    )
    if extracted is None:
        return None

    world_mat4 = extracted["world_mat4"]
    nv = int(extracted["nv"])
    has_weights, per_vert, bone_map = resolve_bone_weights(
        backend, obj, settings, attach_names, nv, warnings
    )
    if is_shogun2:
        has_weights = False

    fmt = _resolve_vertex_format(
        settings, has_weights, obj_name, warnings, vertex_format_override, version=version
    )
    k = {rf.VF_WEIGHTED: 2, rf.VF_CINEMATIC: 4}.get(fmt, 0)
    if k and per_vert is not None:
        vert_bone_idx, vert_bone_wgt = _gather_weights(
            nv, per_vert, bone_map, k, obj_name, warnings
        )
    else:
        vert_bone_idx = np.zeros((nv, 0), dtype=np.uint8)
        vert_bone_wgt = np.zeros((nv, 0), dtype=np.float32)

    if fmt == rf.VF_S2_GRASS:
        mesh = _build_s2_grass_mesh(extracted, obj_name)
    elif fmt == rf.VF_GRASS:
        mesh = _build_attila_grass_mesh(extracted, obj_name)
    elif fmt in (rf.VF_S2_TREE_V3, rf.VF_S2_TREE_LEGACY):
        resolved_mid = _configured_s2_material_id(settings) or _S2_FMT_DEFAULT_MAT.get(
            fmt, rf.MAT_S2_TREE_BRANCH
        )
        mesh = _build_s2_tree_mesh(backend, obj, extracted, resolved_mid, obj_name)
    else:
        if fmt == rf.VF_S2_TREE_BILLBOARD and not extracted.get("has_colours", True):
            weld_colours = np.zeros((int(extracted["nl"]), 4), dtype=np.float32)
        elif fmt == rf.VF_VEGETATION and not extracted.get("has_colours", True):
            weld_colours = np.tile(
                np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32),
                (int(extracted["nl"]), 1),
            )
        else:
            weld_colours = extracted["colours"]
        welded = weld_loops(
            extracted["loop_vidx"],
            extracted["tri_loops"],
            extracted["normals_g"],
            extracted["tangents_g"],
            extracted["binormals_g"],
            extracted["uv0_g"],
            extracted["uv1_g"],
            weld_colours,
            extracted["mirrored"],
            quantize_half_uv=fmt
            not in (
                rf.VF_S2_STATIC_FLOAT,
                rf.VF_GRASS,
                rf.VF_S2_TREE_BILLBOARD,
                rf.VF_VEGETATION,
            ),
            max_vertices=65536,
            obj_name=obj_name,
        )
        vcount = welded["vcount"]
        src_vidx = welded["src_vidx"]

        mesh = rf.RmvMeshData.empty(vcount, k)
        mesh.positions = extracted["positions_game"][src_vidx]
        mesh.normals = welded["normals"]
        mesh.tangents = welded["tangents"]
        mesh.binormals = welded["binormals"]
        mesh.uv0 = welded["uv0"]
        mesh.uv1 = welded["uv1"]
        mesh.colours = welded["colours"]

        layout = rf.extra_channels(fmt)
        if layout:
            loaded_extras = mesh_build.load_extra_attributes(backend, obj, layout)
            for key, values in loaded_extras.items():
                if len(values) == nv:
                    mesh.extras[key] = values[src_vidx]

        if fmt == rf.VF_VEGETATION:
            bone1_off = metadata.get_attila_bone1_offset(settings)
            mesh.vegetation_bone1_offset = (
                float(bone1_off[0]),
                float(bone1_off[1]),
                float(bone1_off[2]),
            )
            if "weights_and_bone" not in mesh.extras:
                wb_stored = mesh_build.load_extra_attributes(
                    backend, obj, {"weights_and_bone": 4}
                ).get("weights_and_bone")
                if (
                    wb_stored is not None
                    and len(wb_stored) > 0
                    and np.allclose(wb_stored, wb_stored[0], atol=1e-4)
                ):
                    wb_row = np.asarray(wb_stored[0], dtype=np.float32)
                else:
                    resolved_mid = _resolve_material_id(settings, fmt)
                    wb_row = (
                        np.array([0.0, 1.0, 2.0, 0.0], dtype=np.float32)
                        if resolved_mid == rf.MAT_TREE_LEAF
                        else np.array([1.0, 0.0, 1.0, 2.0], dtype=np.float32)
                    )
                mesh.extras["weights_and_bone"] = np.tile(wb_row, (vcount, 1))

        if k:
            mesh.bone_indices = vert_bone_idx[src_vidx]
            mesh.bone_weights = vert_bone_wgt[src_vidx]

        mesh.indices = welded["tris"].ravel().astype(np.uint16)

    if is_shogun2:
        material = _shogun2_material_from_settings(
            backend,
            obj,
            settings,
            fmt,
            version,
            _extra_data(settings),
            obj_name,
            warnings=warnings,
        )
        model = _assemble_model(settings, material, mesh)
        model.shader_name = material.shader_name
        return model

    material = _material_from_settings(
        backend, obj, settings, fmt, scale, attach_points, options, world_mat4
    )
    _rebuild_physics_block(
        backend, obj, material, mesh.positions, scale, world_mat4, warnings
    )
    return _assemble_model(settings, material, mesh)


def _build_attila_grass_mesh(
    extracted: dict[str, Any],
    obj_name: str,
) -> rf.RmvMeshData:
    """Build unshared per-triangle Attila / Rome II battle grass geometry (`VF_GRASS`, 28B).

    Matches CA's `rigidgrass` shader contract: every triangle owns 3 dedicated
    corners (`index[k] == k`) with an exact game-space `face_normal` (`NORMAL1`)
    and BGRA-swizzled lighting `normal` (`NORMAL0`) and `COLOR0`. Unpainted
    scratch meshes default to neutral white RGB with zero sway alpha `(1,1,1,0)`.
    """
    tri_loops = np.asarray(extracted["tri_loops"], dtype=np.int32).reshape(-1, 3)
    if not extracted["mirrored"]:
        tri_loops = utils.reverse_winding(tri_loops)
    flat_loops = tri_loops.ravel()
    vcount = len(flat_loops)
    if vcount > 65536:
        raise ExportError(
            f"{obj_name}: {vcount} Attila grass corner vertices exceeds "
            "the 16-bit index limit (65536)"
        )

    src_vidx = extracted["loop_vidx"][flat_loops]
    pos_g = np.asarray(extracted["positions_game"][src_vidx], dtype=np.float32)
    normals_g = utils.normalize_rows(
        np.asarray(extracted["normals_g"][flat_loops], dtype=np.float64),
        fallback=(0.0, 1.0, 0.0),
    ).astype(np.float32)
    uv0_g = np.asarray(extracted["uv0_g"][flat_loops], dtype=np.float32)
    if extracted.get("has_colours", True):
        colours_g = np.clip(
            np.asarray(extracted["colours"][flat_loops], dtype=np.float32), 0.0, 1.0
        )
    else:
        colours_g = np.tile(
            np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32), (vcount, 1)
        )

    p_tri = pos_g.astype(np.float64).reshape(-1, 3, 3)
    fn_tri = utils.normalize_rows(
        np.cross(p_tri[:, 1] - p_tri[:, 0], p_tri[:, 2] - p_tri[:, 0]),
        fallback=(0.0, 1.0, 0.0),
    ).astype(np.float32)
    face_normals_g = np.repeat(fn_tri, 3, axis=0)

    mesh = rf.RmvMeshData.empty(vcount, 0)
    mesh.positions = pos_g
    mesh.normals = normals_g
    mesh.uv0 = uv0_g
    mesh.colours = colours_g
    mesh.extras["face_normal"] = face_normals_g
    mesh.indices = np.arange(vcount, dtype=np.uint16)
    return mesh


def _compute_3d_bbox_game(
    backend: MaxSceneBackend,
    root: Any,
    export_scale: float,
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    """Compute game-space union `(bbox_min, bbox_max, 3d_mesh_nodes)` across non-billboard LODs."""
    lods = scene_layout.lod_children(backend, root)
    nodes_3d: list[Any] = []
    if lods:
        for _level, lod_node in lods:
            for m in scene_layout.mesh_nodes_in_lod(backend, lod_node):
                if not metadata.is_attila_billboard_settings(
                    metadata.read_mesh_settings(backend, m)
                ):
                    nodes_3d.append(m)
    else:
        for m in scene_layout.mesh_nodes_under_root(backend, root):
            if not metadata.is_attila_billboard_settings(
                metadata.read_mesh_settings(backend, m)
            ):
                nodes_3d.append(m)

    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []
    for node in nodes_3d:
        extracted = extract_mesh_arrays(
            backend,
            node,
            export_scale,
            include_world_translation=True,
        )
        if extracted is None or len(extracted["positions_game"]) == 0:
            continue
        pts = extracted["positions_game"]
        mins.append(pts.min(axis=0))
        maxs.append(pts.max(axis=0))
    if not mins:
        raise ExportError(
            "Cannot compute 3D bounds: no non-billboard mesh geometry found under this Model Root"
        )
    return np.min(mins, axis=0), np.max(maxs, axis=0), nodes_3d


def auto_generate_tech_cs2_vfx(
    backend: MaxSceneBackend,
    root: Any,
    *,
    auto_unit_scale: bool = True,
    global_scale: float = 1.0,
    spawn_helpers: bool = False,
) -> list[dict[str, Any]]:
    """Generate 2 default fire VFX emitters from the 3D bounds under `root` and store on `RootSettings`."""
    rs = metadata.read_root_settings(backend, root)
    if rs is None:
        raise ExportError("Selected node is not under a Total War Model Root.")
    exp_scale = math3d.resolve_export_scale(backend, global_scale, auto_unit_scale)
    imp_scale = math3d.resolve_import_scale(backend, global_scale, auto_unit_scale)
    bmin, bmax, _ = _compute_3d_bbox_game(backend, root, exp_scale)
    emitters = cp.default_fire_vfx_emitters(np.vstack([bmin, bmax]))
    rs.has_tech_cs2 = True
    rs.tech_cs2_vfx_emitters = [
        {"name": em.name, "matrix": [float(v) for v in em.matrix]}
        for em in emitters
    ]
    metadata.write_root_settings(backend, root, rs)
    if spawn_helpers:
        import_rmv2.spawn_tech_cs2_vfx_helpers(
            backend, root, scale=imp_scale, replace=True
        )
    return rs.tech_cs2_vfx_emitters


def create_attila_billboard_node(
    backend: MaxSceneBackend,
    root: Any,
    *,
    auto_unit_scale: bool = True,
    global_scale: float = 1.0,
) -> tuple[Any, dict[str, float]]:
    """Create or replace a vanilla-spec 4-vertex Attila distant billboard (`mat 89`) on the furthest LOD.

    Matches `FUN_11883540`: 4 vertices spanning `x in [-R, +R]`, `y in [0, H]`,
    `z = 0` with `u in [0.0, 0.25]` and `v in [0.0, 1.0]`, declared vertex
    format `7` (`VF_POSITION_UV` + `MAT_TREE_BILLBOARD`), and `shader="default"`.
    """
    rs = metadata.read_root_settings(backend, root)
    if rs is None:
        raise ExportError("Selected node is not under a Total War Model Root.")

    exp_scale = math3d.resolve_export_scale(backend, global_scale, auto_unit_scale)
    imp_scale = math3d.resolve_import_scale(backend, global_scale, auto_unit_scale)
    bmin, bmax, nodes_3d = _compute_3d_bbox_game(backend, root, exp_scale)

    radius = max(
        0.25,
        float(abs(bmin[0])),
        float(abs(bmax[0])),
        float(abs(bmin[2])),
        float(abs(bmax[2])),
    )
    height = max(0.5, float(bmax[1]))

    root_name = backend.get_node_name(root)
    lods = scene_layout.lod_children(backend, root, include_empty=True)

    target_lod = None
    existing_bb = None
    if lods:
        last_level, last_lod = lods[-1]
        last_meshes = scene_layout.mesh_nodes_in_lod(backend, last_lod)
        bb_meshes = [
            m
            for m in last_meshes
            if metadata.is_attila_billboard_settings(
                metadata.read_mesh_settings(backend, m)
            )
        ]
        if bb_meshes:
            target_lod = last_lod
            existing_bb = bb_meshes[0]
        elif not last_meshes:
            target_lod = last_lod
        else:
            new_level = int(last_level) + 1
            target_lod = scene_layout.new_lod(
                backend,
                root,
                f"{root_name}_lod{new_level}",
                level=new_level,
                camera_distance=metadata.default_camera_distance(
                    new_level, rs.version, new_level + 1
                ),
                quality_level=0,
                lod_values_set=True,
                scale=imp_scale,
            )
    else:
        target_lod = scene_layout.new_lod(
            backend,
            root,
            f"{root_name}_lod0",
            level=0,
            camera_distance=500.0,
            quality_level=0,
            lod_values_set=True,
            scale=imp_scale,
        )

    # Derive billboard diffuse path and copy tint colours from LOD0 vegetation mesh if present
    bb_tex_path = f"{root_name}_billboard_diffuse.dds"
    copied_tints: list[list[float]] | None = None
    for m in nodes_3d:
        ms = metadata.read_mesh_settings(backend, m)
        if copied_tints is None and metadata.is_attila_tint_settings(ms):
            copied_tints = metadata.get_attila_tint_colours(ms)
        for slot in ms.textures:
            if slot.type_as_int() == rf.TEXTURE_TYPE_DIFFUSE and slot.path:
                norm = slot.path.replace("\\", "/")
                tdir = os.path.dirname(norm)
                if tdir:
                    bb_tex_path = f"{tdir}/{root_name}_billboard_diffuse.dds"
                    break
        if "/" in bb_tex_path:
            break

    if existing_bb is not None:
        backend.delete_node(existing_bb)

    # Game-space vertices matching vanilla beech_a / acacia_a / stonea:
    # v0=(-R, H, 0), v1=(+R, 0, 0), v2=(-R, 0, 0), v3=(+R, H, 0)
    # Game UVs: (0.25, 0), (0, 1), (0.25, 1), (0, 0); game indices: [0,2,1, 0,1,3]
    pos_game = np.array(
        [
            [-radius, height, 0.0],
            [radius, 0.0, 0.0],
            [-radius, 0.0, 0.0],
            [radius, height, 0.0],
        ],
        dtype=np.float32,
    )
    uv_game = np.array(
        [
            [0.25, 0.0],
            [0.0, 1.0],
            [0.25, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    idx_game = np.array([0, 2, 1, 0, 1, 3], dtype=np.uint16)

    bb_mesh = rf.RmvMeshData.empty(4, 0)
    bb_mesh.positions = pos_game
    bb_mesh.uv0 = uv_game
    bb_mesh.indices = idx_game

    bb_settings = metadata.MeshSettings(
        model_name="generated_billboard",
        vertex_format="POSITION_UV",
        material_id="tree_billboard_material",
        material_id_raw=rf.MAT_TREE_BILLBOARD,
        alpha_mode="NONE",
        render_flag=0,
        shader_name=rf.DEFAULT_SHADER_NAME,
        textures=[metadata.TextureSlot.from_int(rf.TEXTURE_TYPE_DIFFUSE, bb_tex_path)],
        textures_initialized=True,
    )
    if copied_tints is not None:
        metadata.set_attila_tint_colours(bb_settings, copied_tints)

    lod_layer = backend.get_node_name(target_lod)
    node = mesh_build.build_mesh_node(
        backend=backend,
        name=f"{root_name}_billboard",
        mesh_data=bb_mesh,
        version=rs.version,
        scale=imp_scale,
        pivot_max=np.zeros(3, dtype=np.float64),
        settings=bb_settings,
        parent=target_lod,
        layer_name=lod_layer,
        skeleton_root=None,
        warnings=[],
        create_smoothing_groups=False,
        import_explicit_normals=False,
        import_as_editable_poly=False,
    )
    return node, {"radius": radius, "height": height}


def _export_lods(
    backend: MaxSceneBackend,
    root: Any | None,
    lods: list[tuple[dict[str, Any], list[Any]]],
    filepath: str,
    options: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    rs = metadata.read_root_settings(backend, root) if root is not None else None

    if options.get("auto_lods", False):
        best = min(lods, key=lambda item: item[0]["level"])
        overrides = rs.lod_overrides if rs is not None else None
        lods = expand_auto_lods(
            [best], max(2, int(options.get("auto_lod_count", 4))), overrides
        )

    default_ver = rs.version if rs is not None else 8
    raw_ver = options.get("version")
    version = int(default_ver if raw_ver is None else raw_ver)
    if version not in metadata.RMV2_VERSIONS:
        raise ExportError(
            f"Unsupported .rigid_model_v2 export version {version} "
            f"(supported: {metadata.RMV2_VERSIONS})."
        )

    skeleton_name = str(options.get("skeleton_name", ""))
    if not skeleton_name and rs is not None:
        skeleton_name = rs.skeleton_name

    all_objects = [o for _, objs in lods for o in objs]
    attach_points: list[rf.RmvAttachmentPoint] = []
    if options.get("write_attach_points", True):
        attach_points = _load_attach_points(backend, root, all_objects)
    attach_names = {ap.name: ap.bone_index for ap in attach_points}

    rmv = rf.RmvFile(version=version, skeleton_name=skeleton_name)
    built_cache: dict[tuple[int, float, str | None], rf.RmvModel | None] = {}
    any_skinned = False
    any_attila_tree = False

    for info, objs in lods:
        lod = rf.RmvLod(
            camera_distance=float(info["camera_distance"]),
            lod_level=int(info["level"]),
            quality_level=int(info["quality_level"]),
        )
        ratio = float(info.get("decimate_ratio", 1.0))
        fmt_override = info.get("vertex_format_override")
        sources: list[Any] = []

        for obj in objs:
            cache_key = (backend.get_node_handle(obj), ratio, fmt_override)
            if cache_key in built_cache:
                model = built_cache[cache_key]
            else:
                model = build_model(
                    backend,
                    obj,
                    dict(options, version=version),
                    attach_points,
                    attach_names,
                    warnings,
                    ratio,
                    fmt_override,
                )
                built_cache[cache_key] = model
            if model is None:
                continue
            if (
                model.material.vertex_format in (rf.VF_WEIGHTED, rf.VF_CINEMATIC)
                and model.material.material_id != rf.MAT_WEIGHTED_CLOTH
            ):
                any_skinned = True
            if model.material.material_id in rf.ATTILA_VEG_TREE_MATERIAL_IDS:
                any_attila_tree = True
            lod.models.append(model)
            sources.append(obj)

        if not lod.models:
            raise ExportError(f"LOD {info['level']}: no exportable meshes")
        _follow_cloths(backend, lod.models, sources, warnings)
        rmv.lods.append(lod)

    if version == 6 and any_attila_tree and not rmv.skeleton_name:
        rmv.skeleton_name = "tree"

    if any_skinned and not rmv.skeleton_name:
        warnings.append(
            "File contains skinned meshes but no skeleton name is set; "
            "the game needs it to animate the model"
        )

    blob = rf.save(rmv, high_precision=bool(options.get("high_precision", True)))
    with open(filepath, "wb") as handle:
        handle.write(blob)

    stats = {
        "lods": len(rmv.lods),
        "meshes": sum(len(lod.models) for lod in rmv.lods),
        "vertices": sum(m.mesh.vertex_count for lod in rmv.lods for m in lod.models),
        "triangles": sum(len(m.mesh.indices) // 3 for lod in rmv.lods for m in lod.models),
        "bytes": len(blob),
        "collision_bytes": 0,
        "tech_cs2_bytes": 0,
    }

    should_write_collision = (
        version in rf.SHOGUN2_VERSIONS
        and bool(options.get("write_tree_collision", True))
        and (
            bool(options.get("force_tree_collision", False))
            or (
                rs is not None
                and bool(rs.has_tree_collision)
                and not filepath.lower().endswith(".tree_mesh")
            )
        )
    )
    if should_write_collision:
        all_mins: list[tuple[float, float, float]] = []
        all_maxs: list[tuple[float, float, float]] = []
        for lod in rmv.lods:
            for model in lod.models:
                if model.mesh.vertex_count > 0:
                    bmin, bmax = model.computed_bbox()
                    all_mins.append(bmin)
                    all_maxs.append(bmax)
        if all_mins:
            union_min = tuple(float(v) for v in np.min(all_mins, axis=0))
            union_max = tuple(float(v) for v in np.max(all_maxs, axis=0))
        else:
            union_min = (0.0, 0.0, 0.0)
            union_max = (0.0, 0.0, 0.0)

        if (
            rs is not None
            and rs.has_tree_collision
            and all_mins
            and np.allclose(rs.tree_collision_bbox_min, union_min, atol=5e-3)
            and np.allclose(rs.tree_collision_bbox_max, union_max, atol=5e-3)
        ):
            col_bmin = tuple(float(v) for v in rs.tree_collision_bbox_min)
            col_bmax = tuple(float(v) for v in rs.tree_collision_bbox_max)
        else:
            col_bmin = union_min
            col_bmax = union_max

        col_center = (
            tuple(float(v) for v in rs.tree_collision_center[:3])
            if rs is not None
            else (0.0, 0.0, 0.0)
        )
        col_radius = float(rs.tree_collision_radius) if rs is not None else 0.25
        col_blob = rf.save_tree_collision(
            rf.TreeCollision(
                center=col_center,
                radius=col_radius,
                bbox_min=col_bmin,
                bbox_max=col_bmax,
            )
        )
        with open(f"{filepath}.collision", "wb") as col_handle:
            col_handle.write(col_blob)
        stats["collision_bytes"] = len(col_blob)

    should_write_tech_cs2 = (
        version in (5, 6)
        and bool(options.get("write_tech_cs2", True))
        and (
            bool(options.get("force_tech_cs2", False))
            or (rs is not None and bool(rs.has_tech_cs2))
        )
    )
    if should_write_tech_cs2:
        lod_3d_models: list[rf.RmvModel] = []
        for lod in reversed(rmv.lods):
            non_bb = [
                m
                for m in lod.models
                if m.material.material_id != rf.MAT_TREE_BILLBOARD
                and m.mesh.vertex_count > 0
                and len(m.mesh.indices) >= 3
            ]
            if non_bb:
                lod_3d_models = non_bb
                break
        if lod_3d_models:
            exp_scale = math3d.resolve_export_scale(
                backend,
                float(options.get("global_scale", 1.0)),
                bool(options.get("auto_unit_scale", True)),
            )
            emitters: list[cp.Cs2ParsedVfxEmitter] | None = (
                import_rmv2.read_tech_cs2_vfx_helpers(backend, root, exp_scale)
                if root is not None
                else []
            )
            if not emitters and rs is not None and rs.tech_cs2_vfx_emitters:
                emitters = [
                    cp.Cs2ParsedVfxEmitter(
                        name=str(em.get("name") or cp.DEFAULT_FIRE_VFX_NAME),
                        matrix=tuple(float(v) for v in em["matrix"][:16]),
                    )
                    for em in rs.tech_cs2_vfx_emitters
                    if isinstance(em.get("matrix"), (list, tuple))
                    and len(em["matrix"]) >= 16
                ]
            tech = cp.build_cs2_parsed_from_meshes(
                [(m.mesh.positions, m.mesh.indices) for m in lod_3d_models],
                emitters=emitters or None,
            )
            cs2_blob = cp.save_cs2_parsed(tech)
            cs2_path = cp.companion_cs2_parsed_path(filepath)
            with open(cs2_path, "wb") as cs2_handle:
                cs2_handle.write(cs2_blob)
            stats["tech_cs2_bytes"] = len(cs2_blob)
        else:
            warnings.append(
                "Skipped _tech.cs2.parsed: no non-billboard 3D LOD geometry found"
            )

    return stats, warnings


def export_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Export active RMV2 root / selection to `filepath`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    root, lods = gather_lods(backend, opts)
    if sum(len(objs) for _, objs in lods) == 0:
        raise ExportError(
            "Nothing to export: no mesh objects found in the selected model root / selection"
        )
    return _export_lods(backend, root, lods, filepath, opts)


def export_batch(
    backend: MaxSceneBackend | None,
    directory: str,
    options: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, dict[str, Any] | None, list[str]]], list[str]]:
    """Export every RMV2 root in the scene into `directory`."""
    if backend is None:
        backend = get_default_backend()
    roots = scene_layout.find_all_roots(backend)
    if not roots:
        raise ExportError("No RMV2 root helpers found in the scene to batch export")

    os.makedirs(directory, exist_ok=True)
    batch_opts = dict(options or {}, skeleton_name="")
    results: list[tuple[str, dict[str, Any] | None, list[str]]] = []
    all_warnings: list[str] = []

    for root in roots:
        root_name = backend.get_node_name(root)
        lods = _lods_for_root(backend, root)
        if sum(len(objs) for _, objs in lods) == 0:
            msg = f"{root_name}: skipped, no mesh objects"
            results.append((root_name, None, [msg]))
            all_warnings.append(msg)
            continue
        filepath = os.path.join(directory, root_name + ".rigid_model_v2")
        try:
            stats, warnings = _export_lods(backend, root, lods, filepath, batch_opts)
            results.append((root_name, stats, warnings))
            all_warnings.extend(warnings)
        except ExportError as exc:
            msg = f"{root_name}: {exc}"
            results.append((root_name, None, [msg]))
            all_warnings.append(msg)

    return results, all_warnings
