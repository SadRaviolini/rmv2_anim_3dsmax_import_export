"""Importer: .rigid_model_v2 (v0-v3, v5-v8) -> 3ds Max scene hierarchy, meshes, and materials."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from tw_formats import cs2_parsed as cp
from tw_formats import rmv2_format as rf

from . import materials as rmv2_materials
from . import math3d, mesh_build, metadata, scene_layout, skeleton
from .max_backend import MaxSceneBackend, get_default_backend


class Rmv2ImportError(Exception):
    """Raised when a .rigid_model_v2 file cannot be imported."""


_S2_TREE_ROLE: dict[int, str] = {
    rf.MAT_S2_TREE_BRANCH: "branch",
    rf.MAT_S2_TREE_BRANCH_LEGACY: "branch",
    rf.MAT_S2_TREE_LEAF: "leaf",
    rf.MAT_S2_TREE_LEAF_LEGACY: "leaf",
    rf.MAT_S2_TREE_BILLBOARD: "billboard",
    rf.MAT_S2_TREE_DECAL: "decal",
}

TECH_VFX_GROUP_KIND = "TECH_VFX_GROUP"
TECH_VFX_EMITTER_KIND = "TECH_VFX_EMITTER"


def _vfx_matrix_game_to_max_mat4(matrix: tuple[float, ...] | list[float], scale: float) -> np.ndarray:
    """Convert a row-major 4x4 game-space `_tech.cs2.parsed` VFX matrix to a 3ds Max world mat4."""
    m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    conv = math3d.GAME_TO_MAX_M3
    # Row-major v_row @ M => column-vector rotation is M[:3, :3].T
    rot_game = m[:3, :3].T
    rot_max = conv @ rot_game @ conv.T
    pos_max = np.array(math3d.game_to_max_v((m[3, 0], m[3, 1], m[3, 2])), dtype=np.float64) * float(scale)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot_max
    out[:3, 3] = pos_max
    return out


def _vfx_matrix_max_mat4_to_game(mat4: np.ndarray, export_scale: float) -> tuple[float, ...]:
    """Convert a 3ds Max world mat4 back into a row-major 4x4 game-space `_tech.cs2.parsed` VFX matrix."""
    m = np.asarray(mat4, dtype=np.float64)
    conv = math3d.GAME_TO_MAX_M3
    rot_col = conv.T @ m[:3, :3] @ conv
    # Normalize basis rows cleanly
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot_col.T
    tx, ty, tz = math3d.max_to_game_v(m[:3, 3])
    out[3, 0] = float(tx) * float(export_scale)
    out[3, 1] = float(ty) * float(export_scale)
    out[3, 2] = float(tz) * float(export_scale)
    out[3, 3] = 1.0
    return tuple(float(v) for v in out.ravel())


def find_tech_vfx_group(backend: MaxSceneBackend, root: Any) -> Any | None:
    """Find an existing `TECH_VFX_GROUP` helper child under `root`, if any."""
    if root is None:
        return None
    for child in backend.get_node_children(root):
        if metadata.read_node_kind(backend, child) == TECH_VFX_GROUP_KIND:
            return child
    return None


def read_tech_cs2_vfx_helpers(
    backend: MaxSceneBackend,
    root: Any | None,
    export_scale: float = 1.0,
) -> list[cp.Cs2ParsedVfxEmitter]:
    """Read live `TECH_VFX_EMITTER` Point helpers under `root`, or return `[]` if none exist."""
    group = find_tech_vfx_group(backend, root)
    if group is None:
        return []
    emitters: list[cp.Cs2ParsedVfxEmitter] = []
    for child in backend.get_node_children(group):
        raw = backend.get_app_data(child, metadata.APP_DATA_SLOT_META)
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(data, dict) or data.get("node_kind") != TECH_VFX_EMITTER_KIND:
            continue
        vfx_name = str(data.get("vfx_name") or cp.DEFAULT_FIRE_VFX_NAME)
        mat4 = backend.get_node_transform_mat4(child)
        emitters.append(
            cp.Cs2ParsedVfxEmitter(
                name=vfx_name,
                matrix=_vfx_matrix_max_mat4_to_game(mat4, export_scale),
            )
        )
    return emitters


def spawn_tech_cs2_vfx_helpers(
    backend: MaxSceneBackend,
    root: Any,
    *,
    scale: float = 1.0,
    layer_name: str | None = None,
    replace: bool = False,
) -> list[Any]:
    """Create (or reuse/replace) 3ds Max Point helpers for `RootSettings.tech_cs2_vfx_emitters`."""
    rs = metadata.read_root_settings(backend, root)
    if rs is None or not rs.tech_cs2_vfx_emitters:
        return []
    root_name = backend.get_node_name(root)
    parent_layer = layer_name or root_name
    vfx_layer = f"{parent_layer}_tech_vfx"
    group = find_tech_vfx_group(backend, root)
    if group is not None and not replace:
        existing = [
            c
            for c in backend.get_node_children(group)
            if metadata.read_node_kind(backend, c) == TECH_VFX_EMITTER_KIND
        ]
        if existing:
            return existing
    if group is not None and replace:
        for child in list(backend.get_node_children(group)):
            backend.delete_node(child)
    if group is None:
        group = backend.create_dummy(
            name=f"{root_name}_tech_vfx", parent=root, size=0.1 * float(scale)
        )
        backend.set_app_data(
            group,
            metadata.APP_DATA_SLOT_META,
            json.dumps({"node_kind": TECH_VFX_GROUP_KIND}),
        )
        backend.ensure_layer(vfx_layer, visible=True, parent_layer=parent_layer)
        backend.add_node_to_layer(vfx_layer, group)

    created: list[Any] = []
    for idx, entry in enumerate(rs.tech_cs2_vfx_emitters):
        vfx_name = str(entry.get("name") or cp.DEFAULT_FIRE_VFX_NAME)
        mat = entry.get("matrix") or cp.IDENTITY_4X4
        m4 = _vfx_matrix_game_to_max_mat4(mat, scale)
        pt = backend.create_point_helper(
            name=f"vfx_fire_{idx}",
            mat4=m4,
            parent=group,
            size=0.25 * float(scale),
        )
        backend.add_node_to_layer(vfx_layer, pt)
        backend.set_app_data(
            pt,
            metadata.APP_DATA_SLOT_META,
            json.dumps({"node_kind": TECH_VFX_EMITTER_KIND, "vfx_name": vfx_name}),
        )
        created.append(pt)
    return created


def _bytes_to_hex(raw: bytes) -> str:
    return bytes(raw).hex()


def _rope_graph(model: rf.RmvModel) -> rf.RopeGraph | None:
    material = model.material
    if (
        material.material_id != rf.MAT_ROPE
        or model.mesh.vertex_count
        or not getattr(material, "trailing", b"")
    ):
        return None
    return rf.decode_rope(material.trailing)


def _cloth_skeleton(model: rf.RmvModel) -> rf.ClothSkeleton | None:
    material = model.material
    if material.material_id != rf.MAT_WEIGHTED_CLOTH:
        return None
    return rf.decode_cloth_skeleton(getattr(material, "trailing", b""))


def _build_extra_json(material: Any, model: rf.RmvModel) -> str:
    """Preserve rarely-edited raw fields for lossless re-export."""
    extra: dict[str, Any] = {}
    if isinstance(material, rf.WeightedMaterial):
        identity = (rf.IDENTITY_3X4, rf.IDENTITY_3X4, rf.IDENTITY_3X4)
        matrices = tuple(tuple(float(v) for v in m) for m in material.matrices)
        if matrices != identity:
            extra["matrices"] = [list(m) for m in matrices]
        if tuple(material.padding2) != (0, 0):
            extra["padding2"] = list(material.padding2)
        if any(material.padding124):
            extra["padding124"] = _bytes_to_hex(material.padding124)
        if material.string_params:
            extra["string_params"] = [[i, v] for i, v in material.string_params]
        if material.float_params:
            extra["float_params"] = [[i, float(v)] for i, v in material.float_params]
        other_ints = [
            [i, v] for i, v in material.int_params if i != rf.INT_PARAM_ALPHA
        ]
        if other_ints:
            extra["int_params"] = other_ints
        alpha = material.get_int_param(rf.INT_PARAM_ALPHA)
        if alpha not in (None, rf.ALPHA_MODE_OPAQUE, rf.ALPHA_MODE_TRANSPARENT):
            extra["alpha_raw"] = int(alpha)
        if material.vec4_params:
            extra["vec4_params"] = [[i, list(v)] for i, v in material.vec4_params]
        if material.vertex_format == rf.VF_VEGETATION:
            bone1_off = getattr(model.mesh, "vegetation_bone1_offset", (0.0, 0.0, 0.0))
            if any(abs(float(v)) > 1e-6 for v in bone1_off):
                extra["attila_bone1_offset"] = [float(v) for v in bone1_off[:3]]
    elif isinstance(material, rf.Shogun2Material):
        extra["material_kind"] = "shogun2"
        extra["s2_raw"] = _bytes_to_hex(material.raw)
        extra["s2_bone_index_present"] = material.bone_index is not None
        extra["s2_texture_slots"] = len(material.texture_paths)
        if material.bone_matrices is not None:
            extra["s2_bone_matrices"] = [
                [float(v) for v in m] for m in material.bone_matrices
            ]
    elif isinstance(material, rf.DecalMaterial):
        extra["material_kind"] = "decal"
        extra["decal_values"] = [float(v) for v in material.values]
    elif isinstance(material, rf.TerrainTileMaterial):
        extra["material_kind"] = "terrain_tile"
        extra["terrain_words"] = [int(v) for v in material.unknowns]
    elif isinstance(material, rf.NamedMaterial):
        extra["material_kind"] = "named"
        extra["named_words"] = [int(v) for v in material.values]
    elif isinstance(material, rf.PointLightMaterial):
        extra["material_kind"] = "point_light"
        if material.second_name:
            extra["second_name"] = material.second_name
    elif isinstance(material, rf.EmptyMaterial):
        extra["material_kind"] = "empty"

    if getattr(material, "trailing", b""):
        extra["material_trailing"] = _bytes_to_hex(material.trailing)
    if _rope_graph(model) is not None:
        extra["rope_vertex_format"] = int(material.vertex_format)
        extra["rope_bbox"] = [list(model.bbox_min), list(model.bbox_max)]
    if model.section_tail:
        extra["section_tail"] = _bytes_to_hex(model.section_tail)
    if model.indices_first:
        extra["indices_first"] = True
        extra["declared_section_size"] = int(model.declared_section_size or 0)
    if model.declared_vertex_count is not None:
        extra["declared_vertex_count"] = int(model.declared_vertex_count)
    if (
        not model.mesh.vertex_count
        and len(model.mesh.indices)
        and _rope_graph(model) is None
    ):
        extra["index_only"] = _bytes_to_hex(model.mesh.indices.astype("<u2").tobytes())
        extra["index_only_bbox"] = [
            list(map(float, model.bbox_min)),
            list(map(float, model.bbox_max)),
        ]
        extra["index_only_pivot"] = [float(v) for v in material.pivot]
        extra["index_only_vertex_format"] = int(material.vertex_format)
    if any(model.shader_extra):
        extra["shader_extra"] = _bytes_to_hex(model.shader_extra)
    if any(model.shader_zero):
        extra["shader_zero"] = _bytes_to_hex(model.shader_zero)
    return json.dumps(extra) if extra else ""


def _build_mesh_settings(model: rf.RmvModel, material: Any) -> metadata.MeshSettings:
    mat_name = rf.MATERIAL_NAMES.get(material.material_id)
    alpha = material.get_int_param(rf.INT_PARAM_ALPHA) if hasattr(material, "get_int_param") else None
    if alpha is None:
        alpha_mode = "NONE"
    else:
        alpha_mode = "OPAQUE" if alpha == 0 else "TRANSPARENT"

    textures = [
        metadata.TextureSlot.from_int(ttype, path)
        for ttype, path in getattr(material, "textures", [])
    ]
    shader_name = (
        str(getattr(material, "shader_name", "") or model.shader_name).rstrip("\0")
    )
    return metadata.MeshSettings(
        model_name=str(material.model_name)[:31],
        vertex_format=metadata.VERTEX_FORMAT_FROM_INT.get(material.vertex_format, "AUTO"),
        material_id=mat_name if mat_name is not None else "OTHER",
        material_id_raw=int(material.material_id),
        alpha_mode=alpha_mode,
        render_flag=int(model.render_flag),
        shader_name=shader_name,
        texture_directory=str(getattr(material, "texture_directory", "")),
        filters=str(getattr(material, "filters", "")),
        matrix_index=int(getattr(material, "matrix_index", -1)),
        parent_matrix_index=int(getattr(material, "parent_matrix_index", -1)),
        textures=textures,
        textures_initialized=True,
        extra_json=_build_extra_json(material, model),
    )


def _store_collider(backend: MaxSceneBackend, node: Any, material: Any, scale: float, pivot_max: np.ndarray) -> None:
    if material.material_id != rf.MAT_COLLISION_SHAPE:
        return
    sphere = rf.decode_sphere_collider(getattr(material, "trailing", b""))
    if sphere is None:
        return
    settings = metadata.read_mesh_settings(backend, node)
    extra = json.loads(settings.extra_json) if settings.extra_json else {}
    centre = np.array(math3d.game_to_max_v(sphere.centre), dtype=np.float64) * float(scale)
    extra["collider_centre"] = (centre - pivot_max).tolist()
    extra["collider_radius"] = float(sphere.radius) * float(scale)
    settings.extra_json = json.dumps(extra)
    metadata.write_mesh_settings(backend, node, settings)


def _build_cloth_skeleton(
    backend: MaxSceneBackend,
    name: str,
    skel: rf.ClothSkeleton,
    scale: float,
    parent_lod: Any | None,
    layer_name: str | None,
) -> Any:
    """Create a 3ds Max bone hierarchy for a weighted cloth's own skeleton."""
    conv = math3d.GAME_TO_MAX_M3
    inv_bind = skel.bones["inv_bind"].astype(np.float64)
    frames = np.tile(np.eye(4), (len(inv_bind), 1, 1))
    frames[:, :3, :] = inv_bind
    bone_frames = np.linalg.inv(frames)

    world_mats = []
    for frame in bone_frames:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = conv @ frame[:3, :3] @ conv.T
        m[:3, 3] = (conv @ frame[:3, 3]) * float(scale)
        world_mats.append(m)

    heads = np.array([m[:3, 3] for m in world_mats])
    length = 0.1 * float(scale)
    if len(heads) > 1:
        gaps = np.linalg.norm(heads[:, None] - heads[None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        nearest = float(np.median(gaps.min(axis=1)))
        if np.isfinite(nearest) and nearest > 1e-4 * float(scale):
            length = nearest * 0.5

    skel_root = backend.create_dummy(
        name=name, parent=parent_lod, size=0.05 * float(scale)
    )
    if layer_name:
        backend.add_node_to_layer(layer_name, skel_root)
    metadata.write_skeleton_settings(
        backend,
        skel_root,
        metadata.SkeletonSettings(
            is_rmv2_skeleton=True,
            is_cloth_skeleton=True,
            skeleton_name=name,
        ),
    )
    for k, m4 in enumerate(world_mats):
        bname = skel.bone_name(k) or f"bone_{k}"
        bnode = backend.create_bone(bname, m4, length, parent=skel_root)
        if layer_name:
            backend.add_node_to_layer(layer_name, bnode)
        metadata.write_bone_metadata(
            backend, bnode, metadata.BoneMetadata(bone_index=k, original_name=bname)
        )
    return skel_root


def _cloth_drives(
    skel: rf.ClothSkeleton,
    cloth: rf.ClothGraph,
    cloth_positions: np.ndarray,
    tolerance: float = 0.02,
) -> bool:
    inv_bind = skel.bones["inv_bind"].astype(np.float64)
    frames = np.tile(np.eye(4), (len(inv_bind), 1, 1))
    frames[:, :3, :] = inv_bind
    origins = np.linalg.inv(frames)[:, :3, 3]
    particles = skel.bones["particle"].astype(np.int64)
    if (
        len(particles) != cloth.particle_count
        or cloth.particle_count > len(cloth_positions)
        or (len(particles) and int(particles.max()) >= cloth.particle_count)
    ):
        return False
    gaps = np.linalg.norm(origins - cloth_positions[particles], axis=1)
    return bool(gaps.max() <= tolerance) if len(gaps) else False


def _bind_cloths(backend: MaxSceneBackend, cloths: list, weighted: list) -> None:
    graphs = [rf.decode_cloth(getattr(m.material, "trailing", b"")) for m, _ in cloths]
    taken: set[int] = set()
    for skel, skel_root in weighted:
        if skel_root is None:
            continue
        for k, ((cloth_model, cloth_node), graph) in enumerate(zip(cloths, graphs)):
            if k in taken or graph is None:
                continue
            if _cloth_drives(skel, graph, cloth_model.mesh.positions):
                backend.set_node_parent(cloth_node, skel_root, keep_world=True)
                taken.add(k)
                break


def _record_rope_attach_offsets(
    backend: MaxSceneBackend,
    rope_node: Any,
    rope: rf.RopeGraph,
    models: list[rf.RmvModel],
) -> None:
    positions = rope.nodes["position"].astype(np.float64)
    offsets: dict[str, list[float]] = {}
    for (vertex, cloth), from_start in (
        (rope.start_attachment, True),
        (rope.end_attachment, False),
    ):
        if vertex < 0 or cloth < 0 or cloth >= len(models):
            continue
        cloth_model = models[cloth]
        if (
            getattr(cloth_model.material, "material_id", None) != rf.MAT_CLOTH
            or vertex >= cloth_model.mesh.vertex_count
        ):
            continue
        end = "start" if from_start else "end"
        particle = cloth_model.mesh.positions[vertex].astype(np.float64)
        offsets[end] = (positions[0 if from_start else -1] - particle).tolist()
    if offsets:
        settings = metadata.read_mesh_settings(backend, rope_node)
        extra = json.loads(settings.extra_json) if settings.extra_json else {}
        extra["rope_attach_offsets"] = offsets
        settings.extra_json = json.dumps(extra)
        metadata.write_mesh_settings(backend, rope_node, settings)


def _collect_attach_points(rmv: rf.RmvFile) -> list[rf.RmvAttachmentPoint]:
    for lod in rmv.lods:
        for model in lod.models:
            aps = getattr(model.material, "attachment_points", None)
            if aps:
                return list(aps)
    return []


def _lod_role_counts(models: list[rf.RmvModel]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m in models:
        if not getattr(m.material, "model_name", ""):
            role = _S2_TREE_ROLE.get(int(m.material.material_id))
            if role:
                counts[role] = counts.get(role, 0) + 1
    return counts


def _rmv2_sub_material_entry(
    model: rf.RmvModel,
    settings: metadata.MeshSettings,
    sub_name: str,
    fallback_dir: str,
) -> rmv2_materials.SubMaterialEntry:
    material = model.material
    mat_textures = [(int(t), p) for t, p in getattr(material, "textures", [])]
    preview_tex, preview_alpha = rmv2_materials.preview_textures_and_alpha(
        material.material_id, mat_textures, settings.alpha_mode
    )
    key = rmv2_materials.make_sub_material_key(
        material_id=int(material.material_id),
        vertex_format=int(model.mesh.raw_format),
        shader_name=settings.shader_name,
        raw_alpha_mode=settings.alpha_mode,
        preview_alpha_mode=preview_alpha,
        render_flag=int(settings.render_flag),
        raw_textures=mat_textures,
        preview_textures=preview_tex,
        part_name=sub_name,
    )
    return rmv2_materials.SubMaterialEntry(
        key=key,
        name=sub_name,
        preview_textures=preview_tex,
        preview_alpha=preview_alpha,
        fallback_dir=fallback_dir,
    )


def _combinable_rmv2_entries(
    lod: rf.RmvLod,
) -> list[tuple[int, rf.RmvModel]]:
    return [
        (idx, model)
        for idx, model in enumerate(lod.models)
        if _cloth_skeleton(model) is None
        and _rope_graph(model) is None
        and model.mesh.vertex_count > 0
        and len(model.mesh.indices) >= 3
    ]


def _combined_sub_name(
    model: rf.RmvModel,
    orig_plan: dict[str, Any] | None,
    combined_name: str,
    sub_idx: int,
    role_counts: dict[str, int],
) -> str:
    material = model.material
    role = _S2_TREE_ROLE.get(int(material.material_id))
    mat_slot_fallback = sub_idx + 1
    if orig_plan is not None and orig_plan["use_piece_naming"]:
        return str(orig_plan["name"])
    if (material.model_name or "").strip():
        return material.model_name.strip()
    if role:
        return (
            f"{combined_name}_{role}_{mat_slot_fallback}"
            if role_counts.get(role, 0) > 1
            else f"{combined_name}_{role}"
        )
    return f"{combined_name}_mat{mat_slot_fallback}"


def _collect_rmv2_combined_lod_specs(
    lods: list[rf.RmvLod],
    stem: str,
    fallback_dir: str,
) -> list[tuple[str, list[rmv2_materials.SubMaterialEntry]]]:
    specs: list[tuple[str, list[rmv2_materials.SubMaterialEntry]]] = []
    for lod_index, lod in enumerate(lods):
        combined_name = scene_layout.combined_lod_name(stem, lod_index, len(lods))
        combinable_entries = _combinable_rmv2_entries(lod)
        if not combinable_entries:
            specs.append((combined_name, []))
            continue
        role_counts = _lod_role_counts(lod.models)
        raw_names = [
            (getattr(m.material, "model_name", "") or "").strip() for m in lod.models
        ]
        piece_plans = scene_layout.plan_building_piece_lod(
            raw_names, stem, lod_index=lod_index, lod_count=len(lods)
        )
        entries: list[rmv2_materials.SubMaterialEntry] = []
        for sub_idx, (orig_idx, model) in enumerate(combinable_entries):
            settings = _build_mesh_settings(model, model.material)
            sub_name = _combined_sub_name(
                model, piece_plans[orig_idx], combined_name, sub_idx, role_counts
            )
            entries.append(
                _rmv2_sub_material_entry(model, settings, sub_name, fallback_dir)
            )
        specs.append((combined_name, entries))
    return specs


def _collect_rmv2_piece_group_specs(
    lods: list[rf.RmvLod],
    stem: str,
    fallback_dir: str,
) -> dict[str, list[tuple[int, str, list[rmv2_materials.SubMaterialEntry]]]]:
    """Collect building-piece multi-sub group entries across LODs keyed by LOD-free group key."""
    groups_by_base: dict[
        str, list[tuple[int, str, list[rmv2_materials.SubMaterialEntry]]]
    ] = {}
    for lod_index, lod in enumerate(lods):
        raw_names = [
            (getattr(m.material, "model_name", "") or "").strip() for m in lod.models
        ]
        piece_plans = scene_layout.plan_building_piece_lod(
            raw_names, stem, lod_index=lod_index, lod_count=len(lods)
        )
        grouped_models: dict[str, list[tuple[int, rf.RmvModel, dict[str, Any]]]] = {}
        for mesh_index, model in enumerate(lod.models):
            plan = piece_plans[mesh_index]
            if (
                plan is None
                or int(plan["group_size"]) <= 1
                or _cloth_skeleton(model) is not None
                or _rope_graph(model) is not None
                or model.mesh.vertex_count <= 0
            ):
                continue
            grouped_models.setdefault(plan["group_key"], []).append(
                (mesh_index, model, plan)
            )
        for members in grouped_models.values():
            if len(members) <= 1:
                continue
            group_base_name = str(members[0][2]["group_base_name"])
            base_group_key = (
                rmv2_materials.strip_lod_tokens(group_base_name).lower()
                or group_base_name.lower()
            )
            entries: list[rmv2_materials.SubMaterialEntry] = []
            for _idx, grp_model, grp_plan in members:
                grp_settings = _build_mesh_settings(grp_model, grp_model.material)
                entries.append(
                    _rmv2_sub_material_entry(
                        grp_model, grp_settings, str(grp_plan["name"]), fallback_dir
                    )
                )
            groups_by_base.setdefault(base_group_key, []).append(
                (lod_index, group_base_name, entries)
            )
    return groups_by_base


def _import_single_rmv2(
    backend: MaxSceneBackend,
    filepath: str,
    opts: dict[str, Any],
    *,
    target_layer: str | None = None,
    preloaded_rmv: rf.RmvFile | None = None,
    combined_assignments: list[rmv2_materials.LodMaterialAssignment] | None = None,
    piece_group_assignments: dict[tuple[str, int], rmv2_materials.LodMaterialAssignment]
    | None = None,
    single_mat_cache: dict[rmv2_materials.SubMaterialKey, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import one `.rigid_model_v2` file inside an active backend undo block."""
    warnings: list[str] = []

    if preloaded_rmv is not None:
        rmv = preloaded_rmv
    else:
        with open(filepath, "rb") as handle:
            data = handle.read()
        try:
            rmv = rf.load(data)
        except rf.RmvFormatError as exc:
            raise Rmv2ImportError(str(exc)) from exc

    if rmv.version not in metadata.RMV2_VERSIONS:
        raise Rmv2ImportError(
            f"Unsupported .rigid_model_v2 version {rmv.version} "
            f"(supported: {metadata.RMV2_VERSIONS})."
        )

    stem = os.path.splitext(os.path.basename(filepath))[0]
    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    create_helpers = bool(opts.get("create_helpers", True))
    combine_lods = (not create_helpers) and bool(opts.get("combine_lod_subobjects", False))
    explicit_layer = (target_layer or "").strip() or None

    skel_root = None
    if opts.get("attach_skeleton", True):
        skel_root = skeleton.find_context_skeleton(backend)

    skel_settings = (
        metadata.read_skeleton_settings(backend, skel_root)
        if skel_root is not None
        else None
    )
    skel_is_building = (
        skel_settings is not None
        and skel_settings.skeleton_name.strip().lower() == "building"
    )
    is_shogun2 = rmv.version in rf.SHOGUN2_VERSIONS
    attach_by_matrix_index = (
        skel_root is not None
        and (
            is_shogun2
            or (
                skel_is_building
                and rmv.skeleton_name.strip().lower() in ("", "building")
            )
        )
    )

    attach_points = _collect_attach_points(rmv)

    tree_collision: rf.TreeCollision | None = None
    collision_path = f"{filepath}.collision"
    if os.path.isfile(collision_path):
        try:
            with open(collision_path, "rb") as col_handle:
                tree_collision = rf.load_tree_collision(col_handle.read())
        except (rf.RmvFormatError, OSError) as exc:
            warnings.append(
                f"Failed to read companion collision '{os.path.basename(collision_path)}': {exc}"
            )

    tech_cs2: cp.Cs2ParsedTechFile | None = None
    tree_meta: cp.TreeMetadataEntry | None = None
    if rmv.version in (5, 6):
        cs2_path = cp.companion_cs2_parsed_path(filepath)
        if os.path.isfile(cs2_path):
            try:
                with open(cs2_path, "rb") as cs2_handle:
                    tech_cs2 = cp.load_cs2_parsed(cs2_handle.read())
            except (cp.Cs2ParsedError, OSError) as exc:
                warnings.append(
                    f"Failed to read companion '{os.path.basename(cs2_path)}': {exc}"
                )
        try:
            tree_meta = cp.find_tree_metadata_entry(filepath)
        except OSError:
            tree_meta = None

    if create_helpers:
        root_layer_name = explicit_layer or stem
        root = scene_layout.new_root(
            backend,
            stem,
            skeleton_name=rmv.skeleton_name,
            version=rmv.version,
            scale=scale,
        )
        if explicit_layer and explicit_layer != stem:
            backend.ensure_layer(root_layer_name, visible=True)
            backend.add_node_to_layer(root_layer_name, root)
        if skel_root is not None:
            scene_layout.adopt_skeleton(backend, root, skel_root)
            if explicit_layer and explicit_layer != stem:
                backend.add_node_to_layer(root_layer_name, skel_root)

        root_settings = metadata.RootSettings(
            is_rmv2_root=True,
            container="RMV2",
            version=int(rmv.version),
            skeleton_name=rmv.skeleton_name,
            attach_points=[
                metadata.AttachPointData(
                    name=ap.name,
                    bone_index=int(ap.bone_index),
                    matrix=[float(v) for v in ap.matrix],
                )
                for ap in attach_points
            ],
            lod_overrides=metadata.default_lod_overrides(
                rmv.version,
                rigged=(
                    skel_root is not None
                    and not skel_is_building
                    and not is_shogun2
                ),
            ),
            has_tree_collision=tree_collision is not None,
            tree_collision_center=(
                [float(v) for v in tree_collision.center]
                if tree_collision is not None
                else [0.0, 0.0, 0.0]
            ),
            tree_collision_radius=(
                float(tree_collision.radius)
                if tree_collision is not None
                else 0.25
            ),
            tree_collision_bbox_min=(
                [float(v) for v in tree_collision.bbox_min]
                if tree_collision is not None
                else [0.0, 0.0, 0.0]
            ),
            tree_collision_bbox_max=(
                [float(v) for v in tree_collision.bbox_max]
                if tree_collision is not None
                else [0.0, 0.0, 0.0]
            ),
            has_tech_cs2=tech_cs2 is not None,
            tech_cs2_vfx_emitters=(
                [
                    {"name": em.name, "matrix": [float(v) for v in em.matrix]}
                    for em in tech_cs2.emitters
                ]
                if tech_cs2 is not None
                else []
            ),
            tree_meta_coll_center=(
                [float(tree_meta.coll_x), float(tree_meta.coll_y), float(tree_meta.coll_z)]
                if tree_meta is not None
                else [0.0, 0.0, 0.0]
            ),
            tree_meta_coll_height=(
                float(tree_meta.coll_height) if tree_meta is not None else 0.0
            ),
            tree_meta_coll_radius=(
                float(tree_meta.coll_radius) if tree_meta is not None else 0.0
            ),
            tree_meta_burnable=(
                bool(tree_meta.burnable) if tree_meta is not None else True
            ),
        )
        metadata.write_root_settings(backend, root, root_settings)
    else:
        root = None
        root_layer_name = explicit_layer or ""
        if explicit_layer:
            backend.ensure_layer(explicit_layer, visible=True)

    bone_nodes_by_idx = (
        skeleton.bone_nodes_by_index(backend, skel_root)
        if skel_root is not None
        else {}
    )

    lods = rmv.lods
    if opts.get("import_lods", "ALL") == "FIRST":
        lods = lods[:1]

    created_nodes: list[Any] = []
    stats: dict[str, Any] = {
        "lods": 0,
        "meshes": 0,
        "vertices": 0,
        "triangles": 0,
        "collision": tree_collision is not None,
        "tech_cs2": tech_cs2 is not None,
        "tech_cs2_vfx": len(tech_cs2.emitters) if tech_cs2 is not None else 0,
        "nodes": created_nodes,
    }
    lod_pairs: list[tuple[int, Any]] = []
    lod_mesh_groups: list[tuple[int, list[Any]]] = []
    create_smoothing_groups = bool(opts.get("create_smoothing_groups", True))
    import_explicit_normals = bool(opts.get("import_explicit_normals", True))
    import_as_editable_poly = bool(opts.get("import_as_editable_poly", False))
    build_mats = bool(opts.get("build_materials", True))
    texture_root = str(opts.get("texture_root", ""))
    fallback_dir = os.path.dirname(filepath)
    mat_cache: dict[rmv2_materials.SubMaterialKey, Any] = (
        single_mat_cache if single_mat_cache is not None else {}
    )
    shared_scope_multi_lod = len(lods) > 1 or single_mat_cache is not None

    if combine_lods and combined_assignments is None:
        combined_specs = _collect_rmv2_combined_lod_specs(lods, stem, fallback_dir)
        combined_assignments = rmv2_materials.plan_lod_materials(
            backend=backend,
            lod_entries=combined_specs,
            shared_base_name=rmv2_materials.strip_lod_tokens(stem) or stem,
            build_materials=build_mats,
            texture_root=texture_root,
            default_fallback_dir=fallback_dir,
        )

    if (not combine_lods) and piece_group_assignments is None:
        piece_group_assignments = {}
        piece_specs_by_base = _collect_rmv2_piece_group_specs(lods, stem, fallback_dir)
        for base_group_key, lod_group_list in piece_specs_by_base.items():
            planned_list = rmv2_materials.plan_lod_materials(
                backend=backend,
                lod_entries=[
                    (grp_base_name, entries)
                    for _li, grp_base_name, entries in lod_group_list
                ],
                shared_base_name=(
                    rmv2_materials.strip_lod_tokens(lod_group_list[0][1])
                    or lod_group_list[0][1]
                ),
                build_materials=build_mats,
                texture_root=texture_root,
                default_fallback_dir=fallback_dir,
            )
            for (li, _grp_base_name, _entries), asgn in zip(lod_group_list, planned_list):
                piece_group_assignments[(base_group_key, li)] = asgn

    def _import_individual_model(
        lod_index: int,
        mesh_index: int,
        model: rf.RmvModel,
        *,
        parent_node: Any | None,
        node_layer: str | None,
        lod_nodes: list[Any],
        cloths: list[tuple[rf.RmvModel, Any]],
        weighted: list[tuple[rf.ClothSkeleton, Any]],
        ropes: list[tuple[rf.RopeGraph, Any]],
        role_counts: dict[str, int] | None = None,
        piece_plan: dict[str, Any] | None = None,
        shared_material: Any | None = None,
        mat_id_override: int | None = None,
    ) -> None:
        material = model.material
        mesh_data = model.mesh
        if piece_plan is not None and piece_plan.get("use_piece_naming"):
            name = str(piece_plan["name"])
        else:
            role = _S2_TREE_ROLE.get(int(material.material_id))
            if material.model_name:
                name = material.model_name
            elif role:
                dup = bool(role_counts and role_counts.get(role, 0) > 1)
                name = f"{stem}_{role}_{mesh_index}" if dup else f"{stem}_{role}"
            else:
                name = f"{stem}_mesh{mesh_index}"
            if len(lods) > 1:
                name = f"{name}_lod{lod_index}"

        pivot_max = (
            np.array(math3d.game_to_max_v(material.pivot), dtype=np.float64) * scale
        )
        settings = _build_mesh_settings(model, material)
        nf = len(mesh_data.indices) // 3
        resolved_mat_id = (
            int(mat_id_override)
            if mat_id_override is not None
            else (int(piece_plan["mat_id"]) if piece_plan is not None else None)
        )
        face_mat_ids = (
            np.full((nf,), resolved_mat_id, dtype=np.int32)
            if (
                resolved_mat_id is not None
                and piece_plan is not None
                and int(piece_plan.get("group_size", 1)) > 1
                and nf > 0
            )
            else None
        )

        cloth_skel = _cloth_skeleton(model)
        if cloth_skel is not None:
            c_skel_root = _build_cloth_skeleton(
                backend, f"{name}_skeleton", cloth_skel, scale, parent_node, node_layer
            )
            node = mesh_build.build_mesh_node(
                backend=backend,
                name=name,
                mesh_data=mesh_data,
                version=rmv.version,
                scale=scale,
                pivot_max=pivot_max,
                settings=settings,
                parent=parent_node,
                layer_name=node_layer,
                skeleton_root=c_skel_root,
                warnings=warnings,
                create_smoothing_groups=create_smoothing_groups,
                import_explicit_normals=import_explicit_normals,
                import_as_editable_poly=import_as_editable_poly,
                face_mat_ids=face_mat_ids,
            )
            weighted.append((cloth_skel, c_skel_root))
        elif (rope := _rope_graph(model)) is not None:
            rope_pos = math3d.game_to_max_points(rope.nodes["position"]) * scale
            rope_edges = np.stack([rope.links["i"], rope.links["j"]], axis=1)
            world_mat4 = math3d.compose_mat4([1.0, 0.0, 0.0, 0.0], pivot_max)
            node = backend.create_rope_node(
                name=name,
                positions=rope_pos,
                edges=rope_edges,
                radius=float(rope.radius) * scale,
                world_mat4=world_mat4,
                parent=parent_node,
            )
            if node_layer:
                backend.add_node_to_layer(node_layer, node)
            metadata.write_mesh_settings(backend, node, settings)
            mesh_build.store_extra_attributes(
                backend,
                node,
                {
                    "rope_inv_mass": rope.nodes["inv_mass"][:, None],
                    "rope_u": rope.nodes["u"][:, None],
                },
            )
            ropes.append((rope, node))
        elif not mesh_data.vertex_count:
            world_mat4 = math3d.compose_mat4([1.0, 0.0, 0.0, 0.0], pivot_max)
            node = backend.create_mesh_node(
                name=name,
                positions=np.zeros((0, 3), dtype=np.float32),
                tris=np.zeros((0, 3), dtype=np.int32),
                import_as_editable_poly=import_as_editable_poly,
                world_mat4=world_mat4,
                parent=parent_node,
            )
            if node_layer:
                backend.add_node_to_layer(node_layer, node)
            metadata.write_mesh_settings(backend, node, settings)
        else:
            node = mesh_build.build_mesh_node(
                backend=backend,
                name=name,
                mesh_data=mesh_data,
                version=rmv.version,
                scale=scale,
                pivot_max=pivot_max,
                settings=settings,
                parent=parent_node,
                layer_name=node_layer,
                skeleton_root=None if attach_by_matrix_index else skel_root,
                warnings=warnings,
                create_smoothing_groups=create_smoothing_groups,
                import_explicit_normals=import_explicit_normals,
                import_as_editable_poly=import_as_editable_poly,
                face_mat_ids=face_mat_ids,
            )
            if model.material.material_id == rf.MAT_CLOTH:
                cloths.append((model, node))
            if (
                attach_by_matrix_index
                and int(getattr(material, "matrix_index", -1)) >= 0
                and not (
                    mesh_data.bone_indices.size
                    and np.any(mesh_data.bone_weights > 0.0)
                )
            ):
                bnode = bone_nodes_by_idx.get(int(material.matrix_index))
                if bnode is not None:
                    skeleton.attach_rigid_to_bone(backend, node, bnode)

        _store_collider(backend, node, material, scale, pivot_max)

        if build_mats:
            if shared_material is not None:
                backend.assign_material(node, shared_material)
            else:
                entry = _rmv2_sub_material_entry(model, settings, name, fallback_dir)
                pbr = mat_cache.get(entry.key)
                if pbr is None:
                    mat_name = (
                        rmv2_materials.strip_lod_tokens(name)
                        if shared_scope_multi_lod
                        else name
                    )
                    pbr = rmv2_materials.build_material(
                        backend=backend,
                        name=mat_name,
                        textures=entry.preview_textures,
                        alpha_mode=entry.preview_alpha,
                        texture_root=texture_root,
                        fallback_dir=fallback_dir,
                    )
                    mat_cache[entry.key] = pbr
                backend.assign_material(node, pbr)

        lod_nodes.append(node)
        created_nodes.append(node)
        stats["meshes"] += 1
        stats["vertices"] += int(mesh_data.vertex_count)
        stats["triangles"] += len(mesh_data.indices) // 3

    for lod_index, lod in enumerate(lods):
        lod_level = int(lod.lod_level if rmv.version >= 7 else lod_index)
        if create_helpers:
            lod_name = f"{root_layer_name}_lod{lod_index}"
            lod_node = scene_layout.new_lod(
                backend,
                root,
                lod_name,
                level=lod_level,
                camera_distance=float(lod.camera_distance),
                quality_level=int(lod.quality_level),
                lod_values_set=True,
                scale=scale,
            )
            if explicit_layer and explicit_layer != stem:
                backend.ensure_layer(lod_name, visible=True, parent_layer=root_layer_name)
                backend.add_node_to_layer(lod_name, lod_node)
            lod_pairs.append((lod_level, lod_node))
            node_layer: str | None = lod_name
        else:
            lod_node = None
            node_layer = explicit_layer

        stats["lods"] += 1
        lod_nodes: list[Any] = []
        cloths: list[tuple[rf.RmvModel, Any]] = []
        weighted: list[tuple[rf.ClothSkeleton, Any]] = []
        ropes: list[tuple[rf.RopeGraph, Any]] = []
        role_counts = _lod_role_counts(lod.models)
        raw_names = [
            (getattr(m.material, "model_name", "") or "").strip() for m in lod.models
        ]
        piece_plans = scene_layout.plan_building_piece_lod(
            raw_names, stem, lod_index=lod_index, lod_count=len(lods)
        )

        if combine_lods:
            combinable_entries = _combinable_rmv2_entries(lod)
            combinable_idx_set = {idx for idx, _ in combinable_entries}
            special_entries = [
                (idx, model)
                for idx, model in enumerate(lod.models)
                if idx not in combinable_idx_set
            ]

            combined_name = scene_layout.combined_lod_name(stem, lod_index, len(lods))
            if combinable_entries:
                assert combined_assignments is not None
                asgn = combined_assignments[lod_index]
                parts: list[tuple[rf.RmvMeshData, np.ndarray, metadata.MeshSettings, int]] = []
                for sub_idx, (_orig_idx, model) in enumerate(combinable_entries):
                    mat_id = (
                        asgn.mat_ids[sub_idx]
                        if sub_idx < len(asgn.mat_ids)
                        else (sub_idx + 1)
                    )
                    material = model.material
                    pivot_max = (
                        np.array(math3d.game_to_max_v(material.pivot), dtype=np.float64)
                        * scale
                    )
                    settings = _build_mesh_settings(model, material)
                    parts.append((model.mesh, pivot_max, settings, mat_id))

                node = mesh_build.build_combined_mesh_node(
                    backend=backend,
                    name=combined_name,
                    parts=parts,
                    version=rmv.version,
                    scale=scale,
                    parent=None,
                    layer_name=node_layer,
                    skeleton_root=None if attach_by_matrix_index else skel_root,
                    warnings=warnings,
                    create_smoothing_groups=create_smoothing_groups,
                    import_explicit_normals=import_explicit_normals,
                    import_as_editable_poly=import_as_editable_poly,
                )
                if len(combinable_entries) == 1:
                    only_model = combinable_entries[0][1]
                    only_mat = only_model.material
                    only_pivot = parts[0][1]
                    if only_mat.material_id == rf.MAT_CLOTH:
                        cloths.append((only_model, node))
                    if (
                        attach_by_matrix_index
                        and int(getattr(only_mat, "matrix_index", -1)) >= 0
                        and not (
                            only_model.mesh.bone_indices.size
                            and np.any(only_model.mesh.bone_weights > 0.0)
                        )
                    ):
                        bnode = bone_nodes_by_idx.get(int(only_mat.matrix_index))
                        if bnode is not None:
                            skeleton.attach_rigid_to_bone(backend, node, bnode)
                    _store_collider(backend, node, only_mat, scale, only_pivot)

                if build_mats and asgn.material is not None:
                    backend.assign_material(node, asgn.material)

                lod_nodes.append(node)
                created_nodes.append(node)
                stats["meshes"] += 1
                stats["vertices"] += sum(int(m.mesh.vertex_count) for _, m in combinable_entries)
                stats["triangles"] += sum(len(m.mesh.indices) // 3 for _, m in combinable_entries)

            for mesh_index, model in special_entries:
                _import_individual_model(
                    lod_index,
                    mesh_index,
                    model,
                    parent_node=None,
                    node_layer=node_layer,
                    lod_nodes=lod_nodes,
                    cloths=cloths,
                    weighted=weighted,
                    ropes=ropes,
                    role_counts=role_counts,
                    piece_plan=piece_plans[mesh_index],
                )
        else:
            grouped_member_pos: dict[int, tuple[Any | None, int | None]] = {}
            grouped_models: dict[str, list[tuple[int, dict[str, Any]]]] = {}
            for mesh_index, model in enumerate(lod.models):
                plan = piece_plans[mesh_index]
                if (
                    plan is None
                    or int(plan["group_size"]) <= 1
                    or _cloth_skeleton(model) is not None
                    or _rope_graph(model) is not None
                    or model.mesh.vertex_count <= 0
                ):
                    continue
                grouped_models.setdefault(plan["group_key"], []).append(
                    (mesh_index, plan)
                )
            assert piece_group_assignments is not None
            for members in grouped_models.values():
                if len(members) <= 1:
                    continue
                group_base_name = str(members[0][1]["group_base_name"])
                base_group_key = (
                    rmv2_materials.strip_lod_tokens(group_base_name).lower()
                    or group_base_name.lower()
                )
                grp_asgn = piece_group_assignments.get((base_group_key, lod_index))
                if grp_asgn is not None:
                    for pos, (m_idx, _plan) in enumerate(members):
                        mid = (
                            grp_asgn.mat_ids[pos]
                            if pos < len(grp_asgn.mat_ids)
                            else None
                        )
                        grouped_member_pos[m_idx] = (grp_asgn.material, mid)

            for mesh_index, model in enumerate(lod.models):
                plan = piece_plans[mesh_index]
                shared_mat, mat_id_ovr = grouped_member_pos.get(
                    mesh_index, (None, None)
                )
                _import_individual_model(
                    lod_index,
                    mesh_index,
                    model,
                    parent_node=lod_node,
                    node_layer=node_layer,
                    lod_nodes=lod_nodes,
                    cloths=cloths,
                    weighted=weighted,
                    ropes=ropes,
                    role_counts=role_counts,
                    piece_plan=plan,
                    shared_material=shared_mat,
                    mat_id_override=mat_id_ovr,
                )

        _bind_cloths(backend, cloths, weighted)
        for rope, rope_node in ropes:
            _record_rope_attach_offsets(backend, rope_node, rope, lod.models)
        lod_mesh_groups.append((lod_level, lod_nodes))

    if create_helpers:
        scene_layout.show_only_most_detailed_lod(backend, lod_pairs)

        if opts.get("create_attach_empties", False) and attach_points:
            ap_group_name = f"{root_layer_name}_attach"
            ap_group = backend.create_dummy(
                name=ap_group_name, parent=root, size=0.05 * scale
            )
            backend.ensure_layer(ap_group_name, visible=True, parent_layer=root_layer_name)
            backend.add_node_to_layer(ap_group_name, ap_group)
            for ap in attach_points:
                ap_m4 = math3d.attach_matrix_game_to_max_mat4(ap.matrix, scale=scale)
                pt = backend.create_point_helper(
                    name=f"ap_{ap.name}", mat4=ap_m4, parent=ap_group, size=0.05 * scale
                )
                backend.add_node_to_layer(ap_group_name, pt)
                metadata.write_bone_metadata(
                    backend,
                    pt,
                    metadata.BoneMetadata(
                        bone_index=int(ap.bone_index), original_name=ap.name
                    ),
                )
        if opts.get("import_tech_cs2_vfx", False) and tech_cs2 is not None and tech_cs2.emitters:
            spawn_tech_cs2_vfx_helpers(
                backend, root, scale=scale, layer_name=root_layer_name
            )
    else:
        scene_layout.show_only_most_detailed_lod_nodes(backend, lod_mesh_groups)

    return root, stats, warnings


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import one `.rigid_model_v2` (v0-v3, v5-v8) file into 3ds Max.

    Returns `(root_node_or_None, stats, warnings)`.
    """
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    stem = os.path.splitext(os.path.basename(filepath))[0]
    with backend.undo_block(f"Import Total War RMV2 ({stem})"):
        return _import_single_rmv2(backend, filepath, opts)


def import_files(
    backend: MaxSceneBackend | None,
    filepaths: list[str] | tuple[str, ...],
    options: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any], list[str]]:
    """Import one or more `.rigid_model_v2` files into 3ds Max.

    When multiple files are imported, each file is placed onto its own layer
    named after its filename stem (with LOD sub-layers nested when Helper
    hierarchy creation is enabled). Companion `_lodNN` files sharing the same
    object / destruct-level base name share a single material plan so
    identical material & vertex types across LODs reuse one material.
    """
    if backend is None:
        backend = get_default_backend()
    paths = [str(p).strip() for p in filepaths if str(p).strip()]
    if not paths:
        raise Rmv2ImportError("No .rigid_model_v2 file paths provided.")

    opts = dict(options or {})
    if len(paths) == 1:
        root, stats, warns = import_file(backend, paths[0], opts)
        roots = [root] if root is not None else []
        out_stats = dict(stats)
        out_stats["files"] = 1
        return roots, out_stats, warns

    all_roots: list[Any] = []
    all_nodes: list[Any] = []
    all_warnings: list[str] = []
    agg_stats: dict[str, Any] = {
        "files": len(paths),
        "lods": 0,
        "meshes": 0,
        "vertices": 0,
        "triangles": 0,
        "collision": False,
        "tech_cs2": False,
        "tech_cs2_vfx": 0,
        "nodes": all_nodes,
    }
    used_layers: dict[str, int] = {}

    create_helpers = bool(opts.get("create_helpers", True))
    combine_lods = (not create_helpers) and bool(
        opts.get("combine_lod_subobjects", False)
    )
    build_mats = bool(opts.get("build_materials", True))
    texture_root = str(opts.get("texture_root", ""))
    first_only = opts.get("import_lods", "ALL") == "FIRST"

    # Identify multi-file `_lodNN` sibling families (e.g. same building destruct level)
    family_members: dict[tuple[str, str], list[int]] = {}
    for idx, fp in enumerate(paths):
        fkey = rmv2_materials.lod_family_key(fp)
        if fkey is not None:
            family_members.setdefault(fkey, []).append(idx)

    preloaded: dict[int, rf.RmvFile] = {}
    file_combined_plans: dict[int, list[rmv2_materials.LodMaterialAssignment]] = {}
    file_piece_plans: dict[
        int, dict[tuple[str, int], rmv2_materials.LodMaterialAssignment]
    ] = {}
    family_single_caches: dict[tuple[str, str], dict[rmv2_materials.SubMaterialKey, Any]] = {}

    with backend.undo_block(f"Import {len(paths)} Total War RMV2 files"):
        for fkey, member_indices in family_members.items():
            if len(member_indices) < 2:
                continue
            family_single_caches[fkey] = {}
            fam_base_name = rmv2_materials.lod_family_base_name(paths[member_indices[0]])
            fam_fallback = os.path.dirname(paths[member_indices[0]])
            for idx in member_indices:
                fp = paths[idx]
                with open(fp, "rb") as handle:
                    data = handle.read()
                try:
                    preloaded[idx] = rf.load(data)
                except rf.RmvFormatError as exc:
                    raise Rmv2ImportError(f"{os.path.basename(fp)}: {exc}") from exc

            if combine_lods:
                flat_specs: list[tuple[str, list[rmv2_materials.SubMaterialEntry]]] = []
                slices: list[tuple[int, int, int]] = []
                for idx in member_indices:
                    rmv = preloaded[idx]
                    lods = rmv.lods[:1] if first_only else rmv.lods
                    stem = os.path.splitext(os.path.basename(paths[idx]))[0]
                    specs = _collect_rmv2_combined_lod_specs(
                        lods, stem, os.path.dirname(paths[idx])
                    )
                    start = len(flat_specs)
                    flat_specs.extend(specs)
                    slices.append((idx, start, len(flat_specs)))
                planned = rmv2_materials.plan_lod_materials(
                    backend=backend,
                    lod_entries=flat_specs,
                    shared_base_name=fam_base_name,
                    build_materials=build_mats,
                    texture_root=texture_root,
                    default_fallback_dir=fam_fallback,
                )
                for idx, start, end in slices:
                    file_combined_plans[idx] = planned[start:end]
            else:
                fam_piece_groups: dict[
                    str,
                    list[tuple[int, int, str, list[rmv2_materials.SubMaterialEntry]]],
                ] = {}
                for idx in member_indices:
                    file_piece_plans[idx] = {}
                    rmv = preloaded[idx]
                    lods = rmv.lods[:1] if first_only else rmv.lods
                    stem = os.path.splitext(os.path.basename(paths[idx]))[0]
                    per_file = _collect_rmv2_piece_group_specs(
                        lods, stem, os.path.dirname(paths[idx])
                    )
                    for base_gkey, items in per_file.items():
                        for li, grp_base_name, entries in items:
                            fam_piece_groups.setdefault(base_gkey, []).append(
                                (idx, li, grp_base_name, entries)
                            )
                for base_gkey, group_items in fam_piece_groups.items():
                    planned = rmv2_materials.plan_lod_materials(
                        backend=backend,
                        lod_entries=[
                            (gname, entries)
                            for _idx, _li, gname, entries in group_items
                        ],
                        shared_base_name=(
                            rmv2_materials.strip_lod_tokens(group_items[0][2])
                            or group_items[0][2]
                        ),
                        build_materials=build_mats,
                        texture_root=texture_root,
                        default_fallback_dir=fam_fallback,
                    )
                    for (idx, li, _gname, _entries), asgn in zip(group_items, planned):
                        file_piece_plans[idx][(base_gkey, li)] = asgn

        for idx, fp in enumerate(paths):
            base_stem = os.path.splitext(os.path.basename(fp))[0] or "model"
            count = used_layers.get(base_stem, 0) + 1
            used_layers[base_stem] = count
            file_layer = base_stem if count == 1 else f"{base_stem}_{count}"
            fkey = rmv2_materials.lod_family_key(fp)

            root, stats, warns = _import_single_rmv2(
                backend,
                fp,
                opts,
                target_layer=file_layer,
                preloaded_rmv=preloaded.get(idx),
                combined_assignments=file_combined_plans.get(idx),
                piece_group_assignments=file_piece_plans.get(idx),
                single_mat_cache=(
                    family_single_caches.get(fkey) if fkey is not None else None
                ),
            )
            if root is not None:
                all_roots.append(root)
            all_nodes.extend(stats.get("nodes", []))
            agg_stats["lods"] += int(stats.get("lods", 0))
            agg_stats["meshes"] += int(stats.get("meshes", 0))
            agg_stats["vertices"] += int(stats.get("vertices", 0))
            agg_stats["triangles"] += int(stats.get("triangles", 0))
            agg_stats["collision"] = bool(agg_stats["collision"]) or bool(
                stats.get("collision", False)
            )
            agg_stats["tech_cs2"] = bool(agg_stats["tech_cs2"]) or bool(
                stats.get("tech_cs2", False)
            )
            agg_stats["tech_cs2_vfx"] += int(stats.get("tech_cs2_vfx", 0))
            for w in warns:
                all_warnings.append(f"{os.path.basename(fp)}: {w}")

    return all_roots, agg_stats, all_warnings
