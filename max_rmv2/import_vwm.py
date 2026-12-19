"""Importer: .variant_weighted_mesh (Empire / Napoleon / Shogun 2, v0/v1) -> 3ds Max."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np

from tw_formats import utils
from tw_formats import vwm_format as vwmf

from . import (
    import_anim,
    import_arm,
    math3d,
    mesh_build,
    metadata,
    scene_layout,
    skeleton,
)
from . import materials as rmv2_materials
from .max_backend import MaxSceneBackend, get_default_backend

_LOD_FILE_RE = re.compile(r"^(.*?)_lod(\d+)$", re.IGNORECASE)


class VwmImportError(Exception):
    """Raised when a .variant_weighted_mesh file cannot be imported."""


def discover_lod_files(filepath: str) -> list[tuple[int, str]]:
    """Find companion `_lodN.variant_weighted_mesh` files in the same directory."""
    directory = os.path.dirname(os.path.abspath(filepath))
    base, ext = os.path.splitext(os.path.basename(filepath))
    m = _LOD_FILE_RE.match(base)
    stem = m.group(1) if m else base
    stem_lower = stem.lower()

    found: dict[int, str] = {}
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        entries = []

    for fname in entries:
        fbase, fext = os.path.splitext(fname)
        if fext.lower() != ext.lower():
            continue
        fl = fbase.lower()
        lm = _LOD_FILE_RE.match(fl)
        if lm and lm.group(1) == stem_lower:
            level = int(lm.group(2))
            found[level] = os.path.join(directory, fname)
        elif not lm and fl == stem_lower and 0 not in found:
            found[0] = os.path.join(directory, fname)

    if not found:
        return [(0, filepath)]
    return sorted(found.items(), key=lambda pair: pair[0])


def _root_stem_for_filepath(filepath: str) -> str:
    base = os.path.splitext(os.path.basename(filepath))[0]
    m = _LOD_FILE_RE.match(base)
    return m.group(1) if m else base


def _skinned_part_data(
    vwm: vwmf.VwmFile,
    part: vwmf.VwmPart,
    part_idx: int,
    *,
    name: str,
    scale: float,
    lod_name: str | None,
    frames: dict[int, np.ndarray],
    warnings: list[str],
) -> dict[str, Any]:
    n = int(part.vertex_count)
    pos_g, norm_g, placed = vwmf.skin(part, frames)
    if n > 0 and not bool(placed.all()):
        missing = sorted({int(b) for b in part.bones_used() if int(b) not in frames})
        warnings.append(
            f"{name}: missing bind frame(s) for bone(s) {missing[:6]}; "
            "affected vertices remain unposed"
        )

    tris = np.asarray(part.indices, dtype=np.int64)
    usable = (len(tris) // 3) * 3
    tris = tris[:usable].reshape(-1, 3)
    if n > 0 and len(tris) and int(tris.max()) >= n:
        raise VwmImportError(
            f"{name}: index {int(tris.max())} out of range for {n} vertices"
        )

    pos_max = math3d.game_to_max_points(pos_g) * float(scale)
    tris_max = utils.reverse_winding(tris)
    uv0 = utils.flip_uv_v(part.uv) if n > 0 else None
    colours = (
        np.clip(part.colours, 0.0, 1.0)
        if n > 0 and vwm.has_colour
        else None
    )
    normals = mesh_build.prepare_max_normals(norm_g) if n > 0 else None

    extra: dict[str, Any] = {
        "vwm_has_names": bool(vwm.has_names),
        "vwm_has_tangent_frame": bool(vwm.has_tangent_frame),
        "vwm_has_colour": bool(vwm.has_colour),
        "vwm_has_attachment_section": bool(vwm.has_attachment_section),
        "vwm_part_index": int(part_idx),
    }
    if vwm.attachments_raw is not None:
        extra["vwm_attachments_raw"] = bytes(vwm.attachments_raw).hex()

    ms = metadata.MeshSettings(
        model_name=(part.name or name)[:31],
        vertex_format="AUTO",
        material_id="AUTO",
        alpha_mode="NONE",
        assigned_lod_name=lod_name or "",
        extra_json=json.dumps(extra),
    )

    b_idx = None
    b_wgt = None
    if n > 0 and len(part.influence_bones):
        b_idx, b_wgt = vwmf.influence_table(part)

    return {
        "positions": pos_max,
        "tris": tris_max,
        "uv0": uv0,
        "uv1": None,
        "colours": colours,
        "normals": normals,
        "settings": ms,
        "bone_indices": b_idx,
        "bone_weights": b_wgt,
        "vertex_count": n,
        "tri_count": len(tris_max),
    }


def _import_skinned_part(
    backend: MaxSceneBackend,
    vwm: vwmf.VwmFile,
    part: vwmf.VwmPart,
    part_idx: int,
    *,
    name: str,
    scale: float,
    lod_node: Any | None,
    lod_name: str | None,
    skel_root: Any,
    frames: dict[int, np.ndarray],
    warnings: list[str],
    create_smoothing_groups: bool = True,
    import_explicit_normals: bool = True,
    import_as_editable_poly: bool = False,
) -> tuple[Any, int, int]:
    pdata = _skinned_part_data(
        vwm,
        part,
        part_idx,
        name=name,
        scale=scale,
        lod_name=lod_name,
        frames=frames,
        warnings=warnings,
    )
    sg_arr = (
        None
        if create_smoothing_groups
        else np.zeros((len(pdata["tris"]),), dtype=np.uint32)
    )
    node = backend.create_mesh_node(
        name=name,
        positions=pdata["positions"],
        tris=pdata["tris"],
        uv0=pdata["uv0"],
        uv1=None,
        colours=pdata["colours"],
        normals=pdata["normals"],
        smoothing_groups=sg_arr,
        apply_explicit_normals=bool(import_explicit_normals),
        import_as_editable_poly=import_as_editable_poly,
        world_mat4=np.eye(4, dtype=np.float64),
        parent=lod_node,
    )
    if lod_name:
        backend.add_node_to_layer(lod_name, node)

    metadata.write_mesh_settings(backend, node, pdata["settings"])

    if (
        pdata["bone_indices"] is not None
        and pdata["bone_weights"] is not None
        and not skeleton.attach_mesh_to_skeleton(
            backend, node, skel_root, pdata["bone_indices"], pdata["bone_weights"]
        )
    ):
        mesh_build.store_pending_weights(
            backend, node, pdata["bone_indices"], pdata["bone_weights"]
        )

    return node, pdata["vertex_count"], pdata["tri_count"]


def _import_single_vwm(
    backend: MaxSceneBackend,
    filepath: str,
    opts: dict[str, Any],
    *,
    target_layer: str | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    warnings: list[str] = []

    import_lods_mode = str(opts.get("import_lods", "ALL")).upper()
    if import_lods_mode == "SINGLE":
        m = _LOD_FILE_RE.match(os.path.splitext(os.path.basename(filepath))[0])
        lod_files = [(int(m.group(2)) if m else 0, filepath)]
    else:
        lod_files = discover_lod_files(filepath)

    loaded_lods: list[tuple[int, vwmf.VwmFile]] = []
    for level, path in lod_files:
        with open(path, "rb") as handle:
            data = handle.read()
        try:
            loaded_lods.append((level, vwmf.load(data)))
        except vwmf.VwmFormatError as exc:
            raise VwmImportError(f"{os.path.basename(path)}: {exc}") from exc

    any_skinned_parts = any(vwm.parts for _, vwm in loaded_lods)
    skel_root = skeleton.find_context_skeleton(backend)
    skel_path = str(opts.get("skeleton_path", "") or "").strip()
    if skel_root is None and skel_path:
        skel_root, _, skel_warnings = import_anim.import_file(
            backend,
            skel_path,
            {
                "mode": "SKELETON",
                "attach_meshes": False,
                "global_scale": float(opts.get("global_scale", 1.0)),
                "auto_unit_scale": bool(opts.get("auto_unit_scale", True)),
            },
        )
        warnings.extend(skel_warnings)

    if any_skinned_parts and skel_root is None:
        raise VwmImportError(
            "A skeleton (.anim) is required to import skinned .variant_weighted_mesh parts; "
            "import/select a skeleton or specify skeleton_path."
        )

    stem = _root_stem_for_filepath(filepath)
    explicit_layer = (target_layer or "").strip() or None
    root_layer_name = explicit_layer or stem
    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    create_helpers = bool(opts.get("create_helpers", True))
    combine_lods = (not create_helpers) and bool(
        opts.get("combine_lod_subobjects", False)
    )
    created_nodes: list[Any] = []
    lod_mesh_groups: list[tuple[int, list[Any]]] = []

    frames = (
        skeleton.bind_frames_in_game_space(
            backend, skel_root, scene_to_game_scale=1.0 / scale
        )
        if skel_root is not None
        else {}
    )
    bone_nodes = (
        skeleton.bone_nodes_by_index(backend, skel_root)
        if skel_root is not None
        else {}
    )

    first_vwm = loaded_lods[0][1]
    if create_helpers:
        root = scene_layout.find_root_by_name(backend, root_layer_name)
        if root is None:
            root = scene_layout.new_root(
                backend, root_layer_name, version=8, scale=scale
            )
        rs = metadata.read_root_settings(backend, root) or metadata.RootSettings()
        rs.container = "VWM"
        rs.vwm_version = int(first_vwm.version)
        if skel_root is not None:
            scene_layout.adopt_skeleton(backend, root, skel_root)
            ss = metadata.read_skeleton_settings(backend, skel_root)
            if ss is not None and ss.skeleton_name:
                rs.skeleton_name = ss.skeleton_name
        if first_vwm.version >= 1:
            rs.shader_params = metadata.params_from_tw(
                first_vwm.float_params, first_vwm.vec4_params
            )
            rs.shader_params_initialized = True
        metadata.write_root_settings(backend, root, rs)
    else:
        root = None
        if explicit_layer:
            backend.ensure_layer(explicit_layer, visible=True)

    lod_pairs: list[tuple[int, Any]] = []
    part_nodes_by_lod: list[tuple[int, list[Any]]] = []
    total_meshes = 0
    total_verts = 0
    total_tris = 0
    hide_variants = bool(opts.get("hide_variants", True))
    create_smoothing_groups = bool(opts.get("create_smoothing_groups", True))
    import_explicit_normals = bool(opts.get("import_explicit_normals", True))
    import_as_editable_poly = bool(opts.get("import_as_editable_poly", False))
    build_mats = bool(opts.get("build_materials", True))
    texture_root = str(opts.get("texture_root", ""))
    fallback_dir = os.path.dirname(filepath)

    combined_assignments: list[rmv2_materials.LodMaterialAssignment] | None = None
    if combine_lods:
        vwm_lod_specs: list[tuple[str, list[rmv2_materials.SubMaterialEntry]]] = []
        for lod_idx, (_level, vwm) in enumerate(loaded_lods):
            combined_name = scene_layout.combined_lod_name(
                stem, lod_idx, len(loaded_lods)
            )
            entries: list[rmv2_materials.SubMaterialEntry] = []
            sub_idx = 0
            for part in vwm.parts:
                sub_idx += 1
                pname = part.name or f"{combined_name}_mat{sub_idx}"
                key = rmv2_materials.make_sub_material_key(
                    material_id=None,
                    vertex_format=f"VWM_v{int(vwm.version)}_skinned",
                    shader_name="",
                    raw_alpha_mode="OPAQUE",
                    preview_alpha_mode="OPAQUE",
                    render_flag=0,
                    raw_textures=(),
                    preview_textures=(),
                    part_name=pname,
                )
                entries.append(
                    rmv2_materials.SubMaterialEntry(
                        key=key,
                        name=pname,
                        preview_textures=[],
                        preview_alpha="OPAQUE",
                        fallback_dir=fallback_dir,
                    )
                )
            for a_idx, att in enumerate(vwm.attachments):
                sub_idx += 1
                aname = att.name or f"{combined_name}_attach{a_idx}"
                _tex, _att_settings, mat_textures = (
                    import_arm._arm_textures_and_settings(
                        att.mesh, name=aname, layer_name=None
                    )
                )
                key = rmv2_materials.make_sub_material_key(
                    material_id=None,
                    vertex_format=f"VWM_v{int(vwm.version)}_attach_v{int(att.mesh.version)}",
                    shader_name="",
                    raw_alpha_mode="OPAQUE",
                    preview_alpha_mode="OPAQUE",
                    render_flag=0,
                    raw_textures=mat_textures,
                    preview_textures=mat_textures,
                    texture_flags=att.mesh.texture_flags,
                    part_name=aname,
                )
                entries.append(
                    rmv2_materials.SubMaterialEntry(
                        key=key,
                        name=aname,
                        preview_textures=mat_textures,
                        preview_alpha="OPAQUE",
                        fallback_dir=fallback_dir,
                    )
                )
            vwm_lod_specs.append((combined_name, entries))

        combined_assignments = rmv2_materials.plan_lod_materials(
            backend=backend,
            lod_entries=vwm_lod_specs,
            shared_base_name=stem,
            build_materials=build_mats,
            texture_root=texture_root,
            default_fallback_dir=fallback_dir,
        )

    att_mat_cache: dict[rmv2_materials.SubMaterialKey, Any] | None = (
        {} if len(loaded_lods) > 1 else None
    )

    for lod_idx, (level, vwm) in enumerate(loaded_lods):
        if create_helpers:
            lod_name: str | None = f"{root_layer_name}_lod{level}"
            lod_node = scene_layout.find_or_new_lod(
                backend, root, lod_name, level=level, scale=scale
            )
            lod_pairs.append((level, lod_node))
            node_layer: str | None = lod_name
        else:
            lod_node = None
            node_layer = explicit_layer

        part_nodes: list[Any] = []
        lod_all_nodes: list[Any] = []

        if combine_lods:
            assert combined_assignments is not None
            asgn = combined_assignments[lod_idx]
            combined_name = scene_layout.combined_lod_name(
                stem, lod_idx, len(loaded_lods)
            )
            combined_parts: list[dict[str, Any]] = []
            sub_idx = 0

            for p_idx, part in enumerate(vwm.parts):
                mat_id = (
                    asgn.mat_ids[sub_idx]
                    if sub_idx < len(asgn.mat_ids)
                    else (sub_idx + 1)
                )
                sub_idx += 1
                pname = part.name or f"{combined_name}_mat{sub_idx}"
                pdata = _skinned_part_data(
                    vwm,
                    part,
                    p_idx,
                    name=pname,
                    scale=scale,
                    lod_name=node_layer,
                    frames=frames,
                    warnings=warnings,
                )
                pdata["mat_id"] = mat_id
                combined_parts.append(pdata)
                total_verts += pdata["vertex_count"]
                total_tris += pdata["tri_count"]

            for a_idx, att in enumerate(vwm.attachments):
                mat_id = (
                    asgn.mat_ids[sub_idx]
                    if sub_idx < len(asgn.mat_ids)
                    else (sub_idx + 1)
                )
                sub_idx += 1
                aname = att.name or f"{combined_name}_attach{a_idx}"
                att_mesh = att.mesh
                att_mesh.bone_index = int(att.bone)
                pos_max, tris_max, uv0, uv1, colours, normals = (
                    import_arm._arm_arrays_for_max(att_mesh, name=aname, scale=scale)
                )
                if (
                    opts.get("attach_skeleton", True)
                    and int(att.bone) in bone_nodes
                ):
                    bone_world = backend.get_node_transform_mat4(
                        bone_nodes[int(att.bone)]
                    )
                    pos_max = (
                        pos_max.astype(np.float64) @ bone_world[:3, :3].T
                        + bone_world[:3, 3]
                    ).astype(np.float32)
                    if normals is not None:
                        normals = utils.normalize_rows(
                            normals.astype(np.float64) @ bone_world[:3, :3].T
                        ).astype(np.float32)

                _tex, att_settings, _mat_textures = (
                    import_arm._arm_textures_and_settings(
                        att_mesh, name=aname, layer_name=node_layer
                    )
                )
                n_att = len(pos_max)
                att_bi = None
                att_bw = None
                if (
                    n_att > 0
                    and skel_root is not None
                    and opts.get("attach_skeleton", True)
                    and int(att.bone) in bone_nodes
                ):
                    att_bi = np.full((n_att, 1), int(att.bone), dtype=np.int32)
                    att_bw = np.ones((n_att, 1), dtype=np.float32)

                combined_parts.append(
                    {
                        "positions": pos_max,
                        "tris": tris_max,
                        "uv0": uv0,
                        "uv1": uv1,
                        "colours": colours,
                        "normals": normals,
                        "settings": att_settings,
                        "mat_id": mat_id,
                        "bone_indices": att_bi,
                        "bone_weights": att_bw,
                    }
                )
                total_verts += n_att
                total_tris += len(tris_max)

            if combined_parts:
                node = mesh_build.build_combined_arrays_node(
                    backend,
                    combined_name,
                    combined_parts,
                    parent=None,
                    layer_name=node_layer,
                    skeleton_root=skel_root,
                    create_smoothing_groups=create_smoothing_groups,
                    import_explicit_normals=import_explicit_normals,
                    import_as_editable_poly=import_as_editable_poly,
                )
                if build_mats and asgn.material is not None:
                    backend.assign_material(node, asgn.material)
                lod_all_nodes.append(node)
                created_nodes.append(node)
                total_meshes += 1
        else:
            for p_idx, part in enumerate(vwm.parts):
                pname = part.name or f"{stem}_part{p_idx}"
                if len(loaded_lods) > 1:
                    pname = f"{pname}_lod{level}"
                node, vc, tc = _import_skinned_part(
                    backend,
                    vwm,
                    part,
                    p_idx,
                    name=pname,
                    scale=scale,
                    lod_node=lod_node,
                    lod_name=node_layer,
                    skel_root=skel_root,
                    frames=frames,
                    warnings=warnings,
                    create_smoothing_groups=create_smoothing_groups,
                    import_explicit_normals=import_explicit_normals,
                    import_as_editable_poly=import_as_editable_poly,
                )
                part_nodes.append(node)
                lod_all_nodes.append(node)
                created_nodes.append(node)
                total_meshes += 1
                total_verts += vc
                total_tris += tc

            for a_idx, att in enumerate(vwm.attachments):
                aname = att.name or f"{stem}_attach{a_idx}"
                if len(loaded_lods) > 1:
                    aname = f"{aname}_lod{level}"
                att_mesh = att.mesh
                att_mesh.bone_index = int(att.bone)
                att_node = import_arm.build_arm_mesh_node(
                    backend,
                    att_mesh,
                    name=aname,
                    scale=scale,
                    parent=lod_node,
                    layer_name=node_layer,
                    container="VWM",
                    is_first=False,
                    bounding_box=None,
                    options=opts,
                    bone_nodes=bone_nodes if opts.get("attach_skeleton", True) else None,
                    fallback_dir=fallback_dir,
                    single_mat_cache=att_mat_cache,
                )
                lod_all_nodes.append(att_node)
                created_nodes.append(att_node)
                total_meshes += 1
                total_verts += int(att_mesh.vertex_count)
                total_tris += len(att_mesh.indices) // 3

        part_nodes_by_lod.append((level, part_nodes))
        lod_mesh_groups.append((level, lod_all_nodes))

    if create_helpers:
        scene_layout.show_only_most_detailed_lod(backend, lod_pairs)
    else:
        scene_layout.show_only_most_detailed_lod_nodes(backend, lod_mesh_groups)
    if hide_variants and not combine_lods:
        for _lvl, part_nodes in part_nodes_by_lod:
            if len(part_nodes) > 1:
                scene_layout.show_only_first(backend, part_nodes)

    stats = {
        "lods": len(lod_pairs) if create_helpers else len(lod_mesh_groups),
        "meshes": total_meshes,
        "vertices": total_verts,
        "triangles": total_tris,
        "version": int(first_vwm.version),
        "nodes": created_nodes,
    }
    return root, stats, warnings


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import `.variant_weighted_mesh` (optionally merging `_lodN` companion files)."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    stem = _root_stem_for_filepath(filepath)
    with backend.undo_block(f"Import Total War VWM ({stem})"):
        return _import_single_vwm(backend, filepath, opts)


def import_files(
    backend: MaxSceneBackend | None,
    filepaths: list[str] | tuple[str, ...],
    options: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any], list[str]]:
    """Import one or more `.variant_weighted_mesh` units into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    raw_paths = [str(p).strip() for p in filepaths if str(p).strip()]
    if not raw_paths:
        raise VwmImportError("No .variant_weighted_mesh file paths provided.")

    opts = dict(options or {})
    import_lods_mode = str(opts.get("import_lods", "ALL")).upper()
    if import_lods_mode == "SINGLE":
        paths = raw_paths
    else:
        paths = []
        seen_units: set[tuple[str, str]] = set()
        for fp in raw_paths:
            key = (
                os.path.dirname(os.path.abspath(fp)).lower(),
                _root_stem_for_filepath(fp).lower(),
            )
            if key not in seen_units:
                seen_units.add(key)
                paths.append(fp)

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
        "nodes": all_nodes,
    }
    used_layers: dict[str, int] = {}

    with backend.undo_block(f"Import {len(paths)} Total War VWM files"):
        for fp in paths:
            base_stem = _root_stem_for_filepath(fp) or "vwm_model"
            count = used_layers.get(base_stem, 0) + 1
            used_layers[base_stem] = count
            file_layer = base_stem if count == 1 else f"{base_stem}_{count}"

            root, stats, warns = _import_single_vwm(
                backend, fp, opts, target_layer=file_layer
            )
            if root is not None:
                all_roots.append(root)
            all_nodes.extend(stats.get("nodes", []))
            agg_stats["lods"] += int(stats.get("lods", 0))
            agg_stats["meshes"] += int(stats.get("meshes", 0))
            agg_stats["vertices"] += int(stats.get("vertices", 0))
            agg_stats["triangles"] += int(stats.get("triangles", 0))
            for w in warns:
                all_warnings.append(f"{os.path.basename(fp)}: {w}")

    return all_roots, agg_stats, all_warnings

