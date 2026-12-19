"""Importer: .animatable_rigid_model & .rigid_model (v0-v5) -> 3ds Max scene."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from tw_formats import arm_format as armf
from tw_formats import rmv2_format as rf
from tw_formats import utils

from . import materials as rmv2_materials
from . import math3d, mesh_build, metadata, scene_layout, skeleton
from .max_backend import MaxSceneBackend, get_default_backend

ARM_TEXTURE_SLOT_IDS: tuple[int, ...] = (
    rf.TEXTURE_TYPE_DIFFUSE,
    rf.TEXTURE_TYPE_NORMAL,
    12,  # Gloss
    rf.TEXTURE_TYPE_AMBIENT_OCCLUSION,
)


class ArmImportError(Exception):
    """Raised when an ARM / Rigid Model file cannot be imported."""


def _arm_textures_and_settings(
    arm_mesh: armf.ArmMesh,
    *,
    name: str,
    layer_name: str | None = None,
    is_first: bool = False,
    bounding_box: tuple[float, ...] | None = None,
) -> tuple[list[metadata.TextureSlot], metadata.MeshSettings, list[tuple[int, str]]]:
    textures = [
        metadata.TextureSlot.from_int(
            ARM_TEXTURE_SLOT_IDS[i],
            arm_mesh.textures[i] if i < len(arm_mesh.textures) else "",
        )
        for i in range(len(ARM_TEXTURE_SLOT_IDS))
    ]
    extra: dict[str, Any] = {
        "arm_version": int(arm_mesh.version),
        "arm_texture_flags": [int(f) for f in arm_mesh.texture_flags],
    }
    if is_first and bounding_box is not None:
        extra["arm_has_bbox"] = True
        extra["arm_bbox"] = [float(v) for v in bounding_box]

    settings = metadata.MeshSettings(
        model_name=name[:31],
        vertex_format="AUTO",
        material_id="AUTO",
        alpha_mode="NONE",
        render_flag=0,
        shader_name="",
        matrix_index=int(arm_mesh.bone_index) if arm_mesh.bone_index is not None else -1,
        parent_matrix_index=-1,
        textures=textures,
        textures_initialized=True,
        shader_params=metadata.params_from_tw(arm_mesh.float_params, arm_mesh.vec4_params),
        shader_params_initialized=True,
        assigned_lod_name=layer_name or "",
        extra_json=json.dumps(extra),
    )
    mat_textures = [(slot.type_as_int(), slot.path) for slot in textures if slot.path]
    return textures, settings, mat_textures


def _arm_arrays_for_max(
    arm_mesh: armf.ArmMesh,
    *,
    name: str,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    n = int(arm_mesh.vertex_count)
    tris = np.asarray(arm_mesh.indices, dtype=np.int64)
    usable = (len(tris) // 3) * 3
    tris = tris[:usable].reshape(-1, 3)

    if n > 0 and len(tris) and int(tris.max()) >= n:
        raise ArmImportError(
            f"{name}: index {int(tris.max())} out of range for {n} vertices"
        )

    pos_max = math3d.game_to_max_points(arm_mesh.positions) * float(scale)
    tris_max = utils.reverse_winding(tris)
    uv0 = utils.flip_uv_v(arm_mesh.uv0) if n > 0 else None
    uv1 = utils.flip_uv_v(arm_mesh.uv1) if n > 0 and arm_mesh.version >= 3 else None
    colours = (
        np.clip(armf.argb_to_rgba(arm_mesh.colours), 0.0, 1.0)
        if n > 0 and arm_mesh.version >= 1
        else None
    )
    normals = mesh_build.prepare_max_normals(arm_mesh.normals) if n > 0 else None
    return pos_max, tris_max, uv0, uv1, colours, normals


def _arm_sub_material_entry(
    arm_mesh: armf.ArmMesh,
    mat_textures: list[tuple[int, str]],
    sub_name: str,
    fallback_dir: str,
) -> rmv2_materials.SubMaterialEntry:
    key = rmv2_materials.make_sub_material_key(
        material_id=None,
        vertex_format=f"ARM_v{int(arm_mesh.version)}",
        shader_name="",
        raw_alpha_mode="OPAQUE",
        preview_alpha_mode="OPAQUE",
        render_flag=0,
        raw_textures=mat_textures,
        preview_textures=mat_textures,
        texture_flags=arm_mesh.texture_flags,
        part_name=sub_name,
    )
    return rmv2_materials.SubMaterialEntry(
        key=key,
        name=sub_name,
        preview_textures=mat_textures,
        preview_alpha="OPAQUE",
        fallback_dir=fallback_dir,
    )


def _collect_arm_combined_spec(
    arm: armf.ArmFile,
    stem: str,
    fallback_dir: str,
) -> tuple[str, list[rmv2_materials.SubMaterialEntry]]:
    piece_plans = scene_layout.plan_building_piece_lod(
        [""] * len(arm.meshes), stem, lod_index=0, lod_count=1
    )
    combinable_entries = [
        (idx, am)
        for idx, am in enumerate(arm.meshes)
        if am.vertex_count > 0 and len(am.indices) >= 3
    ]
    combined_name = scene_layout.combined_lod_name(stem, 0, 1)
    entries: list[rmv2_materials.SubMaterialEntry] = []
    for sub_idx, (orig_idx, arm_mesh) in enumerate(combinable_entries):
        plan = piece_plans[orig_idx]
        sub_name = (
            str(plan["name"])
            if plan is not None
            else f"{combined_name}_mat{sub_idx + 1}"
        )
        _tex, _settings, mat_textures = _arm_textures_and_settings(
            arm_mesh,
            name=sub_name,
            layer_name=None,
            is_first=(orig_idx == 0),
            bounding_box=arm.bounding_box,
        )
        entries.append(
            _arm_sub_material_entry(arm_mesh, mat_textures, sub_name, fallback_dir)
        )
    return combined_name, entries


def _collect_arm_piece_spec(
    arm: armf.ArmFile,
    stem: str,
    fallback_dir: str,
) -> tuple[str, list[rmv2_materials.SubMaterialEntry]] | None:
    piece_plans = scene_layout.plan_building_piece_lod(
        [""] * len(arm.meshes), stem, lod_index=0, lod_count=1
    )
    if (
        not piece_plans
        or piece_plans[0] is None
        or int(piece_plans[0]["group_size"]) <= 1
    ):
        return None
    entries: list[rmv2_materials.SubMaterialEntry] = []
    for idx, arm_mesh in enumerate(arm.meshes):
        plan = piece_plans[idx]
        assert plan is not None
        sub_name = str(plan["name"])
        _tex, _settings, mat_textures = _arm_textures_and_settings(
            arm_mesh,
            name=sub_name,
            layer_name=None,
            is_first=(idx == 0),
            bounding_box=arm.bounding_box,
        )
        entries.append(
            _arm_sub_material_entry(arm_mesh, mat_textures, sub_name, fallback_dir)
        )
    return str(piece_plans[0]["group_base_name"]), entries


def build_arm_mesh_node(
    backend: MaxSceneBackend,
    arm_mesh: armf.ArmMesh,
    *,
    name: str,
    scale: float,
    parent: Any | None,
    layer_name: str | None,
    container: str = "ARM",
    is_first: bool = False,
    bounding_box: tuple[float, ...] | None = None,
    options: dict[str, Any] | None = None,
    bone_nodes: dict[int, Any] | None = None,
    face_mat_ids: np.ndarray | None = None,
    assigned_material: Any | None = None,
    fallback_dir: str = "",
    single_mat_cache: dict[rmv2_materials.SubMaterialKey, Any] | None = None,
) -> Any:
    """Create a 3ds Max Editable_Mesh (or Editable_Poly) for one decoded `ArmMesh`."""
    del container
    opts = dict(options or {})
    pos_max, tris_max, uv0, uv1, colours, normals = _arm_arrays_for_max(
        arm_mesh, name=name, scale=scale
    )

    create_sgs = bool(opts.get("create_smoothing_groups", True))
    explicit_normals = bool(opts.get("import_explicit_normals", True))
    sg_arr = (
        None
        if create_sgs
        else np.zeros((len(tris_max),), dtype=np.uint32)
    )

    world_mat4 = np.eye(4, dtype=np.float64)
    node = backend.create_mesh_node(
        name=name,
        positions=pos_max,
        tris=tris_max,
        uv0=uv0,
        uv1=uv1,
        colours=colours,
        normals=normals,
        smoothing_groups=sg_arr,
        apply_explicit_normals=explicit_normals,
        import_as_editable_poly=bool(opts.get("import_as_editable_poly", False)),
        face_mat_ids=face_mat_ids,
        world_mat4=world_mat4,
        parent=parent,
    )
    if layer_name:
        backend.add_node_to_layer(layer_name, node)

    _textures, settings, mat_textures = _arm_textures_and_settings(
        arm_mesh,
        name=name,
        layer_name=layer_name,
        is_first=is_first,
        bounding_box=bounding_box,
    )
    metadata.write_mesh_settings(backend, node, settings)

    if (
        arm_mesh.bone_index is not None
        and bone_nodes
        and int(arm_mesh.bone_index) in bone_nodes
    ):
        skeleton.attach_rigid_to_bone(backend, node, bone_nodes[int(arm_mesh.bone_index)])

    if opts.get("build_materials", True):
        if assigned_material is not None:
            backend.assign_material(node, assigned_material)
        else:
            pbr = None
            entry_key = None
            if single_mat_cache is not None:
                entry = _arm_sub_material_entry(
                    arm_mesh, mat_textures, name, fallback_dir
                )
                entry_key = entry.key
                pbr = single_mat_cache.get(entry_key)
            if pbr is None:
                mat_name = (
                    rmv2_materials.strip_lod_tokens(name)
                    if single_mat_cache is not None
                    else name
                )
                pbr = rmv2_materials.build_material(
                    backend=backend,
                    name=mat_name,
                    textures=mat_textures,
                    alpha_mode="OPAQUE",
                    texture_root=str(opts.get("texture_root", "")),
                    fallback_dir=fallback_dir,
                )
                if single_mat_cache is not None and entry_key is not None:
                    single_mat_cache[entry_key] = pbr
            backend.assign_material(node, pbr)

    return node


def _import_single_arm(
    backend: MaxSceneBackend,
    arm: armf.ArmFile,
    stem: str,
    options: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    *,
    is_rigid: bool | None = None,
    target_layer: str | None = None,
    fallback_dir: str = "",
    combined_assignment: rmv2_materials.LodMaterialAssignment | None = None,
    piece_assignment: rmv2_materials.LodMaterialAssignment | None = None,
    single_mat_cache: dict[rmv2_materials.SubMaterialKey, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    opts = dict(options or {})
    warn_list = warnings if warnings is not None else []
    create_helpers = bool(opts.get("create_helpers", True))
    combine_lods = (not create_helpers) and bool(
        opts.get("combine_lod_subobjects", False)
    )
    build_mats = bool(opts.get("build_materials", True))
    texture_root = str(opts.get("texture_root", ""))
    explicit_layer = (target_layer or "").strip() or None
    root_layer_name = explicit_layer or stem

    if is_rigid is None:
        is_rigid = arm.bounding_box is not None or (
            bool(arm.meshes) and all(m.bone_index is None for m in arm.meshes)
        )
    container = "RIGID" if is_rigid else "ARM"

    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    skel_root = None
    if not is_rigid and opts.get("attach_skeleton", True):
        skel_root = skeleton.find_context_skeleton(backend)

    if create_helpers:
        root = scene_layout.new_root(backend, root_layer_name, version=8, scale=scale)
        rs = metadata.read_root_settings(backend, root) or metadata.RootSettings()
        rs.container = container
        rs.arm_version = int(arm.version)
        if skel_root is not None:
            scene_layout.adopt_skeleton(backend, root, skel_root)
            ss = metadata.read_skeleton_settings(backend, skel_root)
            if ss is not None and ss.skeleton_name:
                rs.skeleton_name = ss.skeleton_name
        metadata.write_root_settings(backend, root, rs)

        lod_name = f"{root_layer_name}_lod0"
        lod_node = scene_layout.new_lod(backend, root, lod_name, level=0, scale=scale)
        node_layer: str | None = lod_name
    else:
        root = None
        lod_node = None
        node_layer = explicit_layer
        if explicit_layer:
            backend.ensure_layer(explicit_layer, visible=True)

    bone_nodes = (
        skeleton.bone_nodes_by_index(backend, skel_root)
        if skel_root is not None
        else {}
    )

    piece_plans = scene_layout.plan_building_piece_lod(
        [""] * len(arm.meshes), stem, lod_index=0, lod_count=1
    )

    created_nodes: list[Any] = []
    total_verts = 0
    total_tris = 0
    meshes_created = 0

    if combine_lods and arm.meshes:
        combinable_entries = [
            (idx, am)
            for idx, am in enumerate(arm.meshes)
            if am.vertex_count > 0 and len(am.indices) >= 3
        ]
        combinable_idx_set = {idx for idx, _ in combinable_entries}
        special_entries = [
            (idx, am)
            for idx, am in enumerate(arm.meshes)
            if idx not in combinable_idx_set
        ]
        combined_name = scene_layout.combined_lod_name(stem, 0, 1)

        if combinable_entries:
            asgn = combined_assignment
            if asgn is None:
                c_name, c_entries = _collect_arm_combined_spec(arm, stem, fallback_dir)
                asgn = rmv2_materials.plan_lod_materials(
                    backend=backend,
                    lod_entries=[(c_name, c_entries)],
                    shared_base_name=rmv2_materials.strip_lod_tokens(stem) or stem,
                    build_materials=build_mats,
                    texture_root=texture_root,
                    default_fallback_dir=fallback_dir,
                )[0]

            parts: list[dict[str, Any]] = []
            for sub_idx, (orig_idx, arm_mesh) in enumerate(combinable_entries):
                mat_id = (
                    asgn.mat_ids[sub_idx]
                    if sub_idx < len(asgn.mat_ids)
                    else (sub_idx + 1)
                )
                plan = piece_plans[orig_idx]
                sub_name = (
                    str(plan["name"])
                    if plan is not None
                    else f"{combined_name}_mat{sub_idx + 1}"
                )
                pos_max, tris_max, uv0, uv1, colours, normals = _arm_arrays_for_max(
                    arm_mesh, name=sub_name, scale=scale
                )
                if (
                    len(arm.meshes) > 1
                    and arm_mesh.bone_index is not None
                    and int(arm_mesh.bone_index) in bone_nodes
                ):
                    bone_world = backend.get_node_transform_mat4(
                        bone_nodes[int(arm_mesh.bone_index)]
                    )
                    pos_max = (
                        pos_max.astype(np.float64) @ bone_world[:3, :3].T
                        + bone_world[:3, 3]
                    ).astype(np.float32)
                    if normals is not None:
                        normals = utils.normalize_rows(
                            normals.astype(np.float64) @ bone_world[:3, :3].T
                        ).astype(np.float32)

                _tex, settings, _mat_textures = _arm_textures_and_settings(
                    arm_mesh,
                    name=sub_name,
                    layer_name=node_layer,
                    is_first=(orig_idx == 0),
                    bounding_box=arm.bounding_box,
                )
                parts.append(
                    {
                        "positions": pos_max,
                        "tris": tris_max,
                        "uv0": uv0,
                        "uv1": uv1,
                        "colours": colours,
                        "normals": normals,
                        "settings": settings,
                        "mat_id": mat_id,
                    }
                )
                total_verts += int(arm_mesh.vertex_count)
                total_tris += len(tris_max)

            node = mesh_build.build_combined_arrays_node(
                backend,
                combined_name,
                parts,
                parent=None,
                layer_name=node_layer,
                create_smoothing_groups=bool(opts.get("create_smoothing_groups", True)),
                import_explicit_normals=bool(opts.get("import_explicit_normals", True)),
                import_as_editable_poly=bool(opts.get("import_as_editable_poly", False)),
            )
            if (
                len(arm.meshes) == 1
                and arm.meshes[0].bone_index is not None
                and int(arm.meshes[0].bone_index) in bone_nodes
            ):
                skeleton.attach_rigid_to_bone(
                    backend, node, bone_nodes[int(arm.meshes[0].bone_index)]
                )
            if build_mats and asgn.material is not None:
                backend.assign_material(node, asgn.material)

            created_nodes.append(node)
            meshes_created += 1

        for orig_idx, arm_mesh in special_entries:
            plan = piece_plans[orig_idx]
            part_name = str(plan["name"]) if plan is not None else f"{stem}_{orig_idx}"
            node = build_arm_mesh_node(
                backend,
                arm_mesh,
                name=part_name,
                scale=scale,
                parent=None,
                layer_name=node_layer,
                container=container,
                is_first=(orig_idx == 0),
                bounding_box=arm.bounding_box,
                options=opts,
                bone_nodes=bone_nodes,
                fallback_dir=fallback_dir,
                single_mat_cache=single_mat_cache,
            )
            created_nodes.append(node)
            total_verts += int(arm_mesh.vertex_count)
            total_tris += len(arm_mesh.indices) // 3
            meshes_created += 1
    else:
        shared_multi_mat: Any | None = None
        piece_mat_ids: list[int] | None = None
        if piece_assignment is not None:
            shared_multi_mat = piece_assignment.material
            piece_mat_ids = piece_assignment.mat_ids
        elif (
            piece_plans
            and piece_plans[0] is not None
            and int(piece_plans[0]["group_size"]) > 1
        ):
            p_spec = _collect_arm_piece_spec(arm, stem, fallback_dir)
            if p_spec is not None:
                p_asgn = rmv2_materials.plan_lod_materials(
                    backend=backend,
                    lod_entries=[p_spec],
                    shared_base_name=(
                        rmv2_materials.strip_lod_tokens(p_spec[0]) or p_spec[0]
                    ),
                    build_materials=build_mats,
                    texture_root=texture_root,
                    default_fallback_dir=fallback_dir,
                )[0]
                shared_multi_mat = p_asgn.material
                piece_mat_ids = p_asgn.mat_ids

        for idx, arm_mesh in enumerate(arm.meshes):
            plan = piece_plans[idx]
            part_name = str(plan["name"]) if plan is not None else f"{stem}_{idx}"
            nf = len(arm_mesh.indices) // 3
            resolved_mid = (
                piece_mat_ids[idx]
                if (piece_mat_ids is not None and idx < len(piece_mat_ids))
                else (int(plan["mat_id"]) if plan is not None else None)
            )
            face_mat_ids = (
                np.full((nf,), resolved_mid, dtype=np.int32)
                if (
                    resolved_mid is not None
                    and plan is not None
                    and int(plan["group_size"]) > 1
                    and nf > 0
                )
                else None
            )
            node = build_arm_mesh_node(
                backend,
                arm_mesh,
                name=part_name,
                scale=scale,
                parent=lod_node,
                layer_name=node_layer,
                container=container,
                is_first=(idx == 0),
                bounding_box=arm.bounding_box,
                options=opts,
                bone_nodes=bone_nodes,
                face_mat_ids=face_mat_ids,
                assigned_material=shared_multi_mat,
                fallback_dir=fallback_dir,
                single_mat_cache=single_mat_cache,
            )
            created_nodes.append(node)
            total_verts += int(arm_mesh.vertex_count)
            total_tris += nf
            meshes_created += 1

    stats = {
        "meshes": meshes_created,
        "vertices": total_verts,
        "triangles": total_tris,
        "version": int(arm.version),
        "container": container,
        "nodes": created_nodes,
    }
    return root, stats, warn_list


def import_arm_file(
    backend: MaxSceneBackend | None,
    arm: armf.ArmFile,
    stem: str,
    options: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    *,
    is_rigid: bool | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import an already-decoded `ArmFile` into 3ds Max. Returns `(root_node, stats, warnings)`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warn_list = warnings if warnings is not None else []
    label = "RIGID" if is_rigid else "ARM"
    with backend.undo_block(f"Import Total War {label} ({stem})"):
        return _import_single_arm(
            backend,
            arm,
            stem,
            opts,
            warn_list,
            is_rigid=is_rigid,
        )


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import `.animatable_rigid_model` or `.rigid_model` into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    with open(filepath, "rb") as handle:
        data = handle.read()
    try:
        arm = armf.load(data, allow_trailing=False)
    except armf.ArmFormatError as exc:
        raise ArmImportError(str(exc)) from exc

    stem = os.path.splitext(os.path.basename(filepath))[0]
    ext = os.path.splitext(filepath)[1].lower()
    is_rigid: bool | None = True if ext == ".rigid_model" else None
    with backend.undo_block(f"Import Total War ARM ({stem})"):
        return _import_single_arm(
            backend,
            arm,
            stem,
            opts,
            warnings,
            is_rigid=is_rigid,
            fallback_dir=os.path.dirname(filepath),
        )


def import_files(
    backend: MaxSceneBackend | None,
    filepaths: list[str] | tuple[str, ...],
    options: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any], list[str]]:
    """Import one or more `.animatable_rigid_model` / `.rigid_model` files into 3ds Max.

    Companion `_lodNN` files sharing the same building piece / destruct-level
    stem share a single material plan so LODs with matching material & vertex
    types reuse one Multi/Sub-Object (or standalone) material.
    """
    if backend is None:
        backend = get_default_backend()
    paths = [str(p).strip() for p in filepaths if str(p).strip()]
    if not paths:
        raise ArmImportError("No .animatable_rigid_model or .rigid_model file paths provided.")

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
        "meshes": 0,
        "vertices": 0,
        "triangles": 0,
        "nodes": all_nodes,
    }
    used_layers: dict[str, int] = {}

    create_helpers = bool(opts.get("create_helpers", True))
    combine_lods = (not create_helpers) and bool(
        opts.get("combine_lod_subobjects", False)
    )
    build_mats = bool(opts.get("build_materials", True))
    texture_root = str(opts.get("texture_root", ""))

    family_members: dict[tuple[str, str], list[int]] = {}
    for idx, fp in enumerate(paths):
        fkey = rmv2_materials.lod_family_key(fp)
        if fkey is not None:
            family_members.setdefault(fkey, []).append(idx)

    loaded_arms: list[armf.ArmFile] = []
    for fp in paths:
        with open(fp, "rb") as handle:
            data = handle.read()
        try:
            loaded_arms.append(armf.load(data, allow_trailing=False))
        except armf.ArmFormatError as exc:
            raise ArmImportError(f"{os.path.basename(fp)}: {exc}") from exc

    file_combined_plan: dict[int, rmv2_materials.LodMaterialAssignment] = {}
    file_piece_plan: dict[int, rmv2_materials.LodMaterialAssignment] = {}
    family_single_caches: dict[tuple[str, str], dict[rmv2_materials.SubMaterialKey, Any]] = {}

    with backend.undo_block(f"Import {len(paths)} Total War ARM/Rigid files"):
        for fkey, member_indices in family_members.items():
            if len(member_indices) < 2:
                continue
            family_single_caches[fkey] = {}
            fam_base = rmv2_materials.lod_family_base_name(paths[member_indices[0]])
            fam_fallback = os.path.dirname(paths[member_indices[0]])

            if combine_lods:
                lod_specs = [
                    _collect_arm_combined_spec(
                        loaded_arms[idx],
                        os.path.splitext(os.path.basename(paths[idx]))[0] or "arm_model",
                        os.path.dirname(paths[idx]),
                    )
                    for idx in member_indices
                ]
                planned = rmv2_materials.plan_lod_materials(
                    backend=backend,
                    lod_entries=lod_specs,
                    shared_base_name=fam_base,
                    build_materials=build_mats,
                    texture_root=texture_root,
                    default_fallback_dir=fam_fallback,
                )
                for idx, asgn in zip(member_indices, planned):
                    file_combined_plan[idx] = asgn
            else:
                piece_items: list[
                    tuple[int, tuple[str, list[rmv2_materials.SubMaterialEntry]]]
                ] = []
                for idx in member_indices:
                    stem_i = (
                        os.path.splitext(os.path.basename(paths[idx]))[0] or "arm_model"
                    )
                    pspec = _collect_arm_piece_spec(
                        loaded_arms[idx], stem_i, os.path.dirname(paths[idx])
                    )
                    if pspec is not None:
                        piece_items.append((idx, pspec))
                if piece_items:
                    planned = rmv2_materials.plan_lod_materials(
                        backend=backend,
                        lod_entries=[spec for _i, spec in piece_items],
                        shared_base_name=fam_base,
                        build_materials=build_mats,
                        texture_root=texture_root,
                        default_fallback_dir=fam_fallback,
                    )
                    for (idx, _spec), asgn in zip(piece_items, planned):
                        file_piece_plan[idx] = asgn

        for idx, (fp, arm) in enumerate(zip(paths, loaded_arms)):
            base_stem = os.path.splitext(os.path.basename(fp))[0] or "arm_model"
            count = used_layers.get(base_stem, 0) + 1
            used_layers[base_stem] = count
            file_layer = base_stem if count == 1 else f"{base_stem}_{count}"
            fkey = rmv2_materials.lod_family_key(fp)

            ext = os.path.splitext(fp)[1].lower()
            is_rigid: bool | None = True if ext == ".rigid_model" else None
            warns: list[str] = []
            root, stats, _ = _import_single_arm(
                backend,
                arm,
                base_stem,
                opts,
                warns,
                is_rigid=is_rigid,
                target_layer=file_layer,
                fallback_dir=os.path.dirname(fp),
                combined_assignment=file_combined_plan.get(idx),
                piece_assignment=file_piece_plan.get(idx),
                single_mat_cache=(
                    family_single_caches.get(fkey) if fkey is not None else None
                ),
            )
            if root is not None:
                all_roots.append(root)
            all_nodes.extend(stats.get("nodes", []))
            agg_stats["meshes"] += int(stats.get("meshes", 0))
            agg_stats["vertices"] += int(stats.get("vertices", 0))
            agg_stats["triangles"] += int(stats.get("triangles", 0))
            for w in warns:
                all_warnings.append(f"{os.path.basename(fp)}: {w}")

    return all_roots, agg_stats, all_warnings

