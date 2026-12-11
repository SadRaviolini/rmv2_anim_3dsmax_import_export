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
    import_as_editable_poly: bool = False,
) -> tuple[Any, int, int]:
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

    node = backend.create_mesh_node(
        name=name,
        positions=pos_max,
        tris=tris_max,
        uv0=uv0,
        uv1=None,
        colours=colours,
        normals=normals,
        import_as_editable_poly=import_as_editable_poly,
        world_mat4=np.eye(4, dtype=np.float64),
        parent=lod_node,
    )
    if lod_name:
        backend.add_node_to_layer(lod_name, node)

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
    metadata.write_mesh_settings(backend, node, ms)

    if n > 0 and len(part.influence_bones):
        b_idx, b_wgt = vwmf.influence_table(part)
        if not skeleton.attach_mesh_to_skeleton(backend, node, skel_root, b_idx, b_wgt):
            mesh_build.store_pending_weights(backend, node, b_idx, b_wgt)

    return node, n, len(tris)


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import `.variant_weighted_mesh` (optionally merging `_lodN` companion files)."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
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
    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    create_helpers = bool(opts.get("create_helpers", True))
    created_nodes: list[Any] = []
    lod_mesh_groups: list[tuple[int, list[Any]]] = []

    with backend.undo_block(f"Import Total War VWM ({stem})"):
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
            root = scene_layout.find_root_by_name(backend, stem)
            if root is None:
                root = scene_layout.new_root(backend, stem, version=8, scale=scale)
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

        lod_pairs: list[tuple[int, Any]] = []
        part_nodes_by_lod: list[tuple[int, list[Any]]] = []
        total_meshes = 0
        total_verts = 0
        total_tris = 0
        hide_variants = bool(opts.get("hide_variants", True))
        import_as_editable_poly = bool(opts.get("import_as_editable_poly", False))

        for level, vwm in loaded_lods:
            if create_helpers:
                lod_name: str | None = f"{stem}_lod{level}"
                lod_node = scene_layout.find_or_new_lod(
                    backend, root, lod_name, level=level, scale=scale
                )
                lod_pairs.append((level, lod_node))
            else:
                lod_name = None
                lod_node = None

            part_nodes: list[Any] = []
            lod_all_nodes: list[Any] = []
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
                    lod_name=lod_name,
                    skel_root=skel_root,
                    frames=frames,
                    warnings=warnings,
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
                    layer_name=lod_name,
                    container="VWM",
                    is_first=False,
                    bounding_box=None,
                    options=opts,
                    bone_nodes=bone_nodes if opts.get("attach_skeleton", True) else None,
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
        if hide_variants:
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
