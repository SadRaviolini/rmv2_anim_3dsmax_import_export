"""Importer: .variant_part_mesh (Shogun 2, v0/v2/v3) -> 3ds Max scene."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from tw_formats import utils
from tw_formats import vmpf_format as vf

from . import import_anim, math3d, mesh_build, metadata, scene_layout, skeleton
from .max_backend import MaxSceneBackend, get_default_backend


class VmpfImportError(Exception):
    """Raised when a .variant_part_mesh file cannot be imported."""


def _import_part_mesh(
    backend: MaxSceneBackend,
    vmpf: vf.VmpfFile,
    part: vf.VmpfPart,
    *,
    name: str,
    scale: float,
    lod_node: Any | None,
    lod_name: str | None,
    skel_root: Any | None,
    bone_nodes: dict[int, Any],
    frames: dict[int, np.ndarray],
    attach_skeleton: bool,
    extra: dict[str, Any],
    warnings: list[str],
    import_as_editable_poly: bool = False,
) -> tuple[Any, int, int]:
    channels = vf.decode_vertices(vmpf, part)
    n = int(part.vertex_count)

    tris = np.asarray(part.indices, dtype=np.int64)
    usable = (len(tris) // 3) * 3
    tris = tris[:usable].reshape(-1, 3)
    if n > 0 and len(tris) and int(tris.max()) >= n:
        raise VmpfImportError(
            f"{name}: index {int(tris.max())} out of range for {n} vertices"
        )

    bone_indices = None
    bone_weights = None
    if vmpf.is_skinned:
        pos_g, norm_g, placed = vf.skin(channels, frames)
        if not bool(placed.all()):
            missing_bones = sorted(
                {
                    int(b)
                    for b in np.concatenate([channels["bone0"], channels["bone1"]])
                    if int(b) not in frames
                }
            )
            warnings.append(
                f"{name}: missing bind frame(s) for bone(s) {missing_bones[:6]}; "
                "affected vertices remain unposed"
            )
        w0 = np.asarray(channels["weight0"], dtype=np.float32)
        b_idx = np.zeros((n, 2), dtype=np.int32)
        b_wgt = np.zeros((n, 2), dtype=np.float32)
        b_idx[:, 0] = channels["bone0"]
        b_idx[:, 1] = channels["bone1"]
        b_wgt[:, 0] = w0
        b_wgt[:, 1] = np.where(w0 < 1.0, 1.0 - w0, 0.0)
        bone_indices = b_idx
        bone_weights = b_wgt
        vfmt_str = metadata.VMPF_SKINNED
    else:
        pos_g = channels["position0"]
        norm_g = channels["normal0"]
        if "position_w" in channels and n > 0:
            extra["vmpf_position_w"] = float(np.median(channels["position_w"]))
        vfmt_str = metadata.VMPF_RIGID

    pos_max = math3d.game_to_max_points(pos_g) * float(scale)
    tris_max = utils.reverse_winding(tris)
    uv0 = utils.flip_uv_v(channels["uv"]) if n > 0 else None
    uv1 = (
        utils.flip_uv_v(channels["uv1"])
        if n > 0 and "uv1" in channels and np.any(channels["uv1"] != 0.0)
        else None
    )
    colours = (
        np.clip(channels["colour"], 0.0, 1.0)
        if n > 0 and "colour" in channels
        else None
    )
    normals = mesh_build.prepare_max_normals(norm_g) if n > 0 else None

    node = backend.create_mesh_node(
        name=name,
        positions=pos_max,
        tris=tris_max,
        uv0=uv0,
        uv1=uv1,
        colours=colours,
        normals=normals,
        import_as_editable_poly=import_as_editable_poly,
        world_mat4=np.eye(4, dtype=np.float64),
        parent=lod_node,
    )
    if lod_name:
        backend.add_node_to_layer(lod_name, node)

    part_mat_names = (
        list(part.material_names)
        if vmpf.vertex_format == vf.VF_RIGID_NAMED
        else []
    )
    bone_idx = (
        int(part.bone_index)
        if vmpf.vertex_format == vf.VF_RIGID_NAMED
        else -1
    )
    ms = metadata.MeshSettings(
        model_name=(part.name or name)[:31],
        vertex_format=vfmt_str,
        material_id="AUTO",
        alpha_mode="NONE",
        render_flag=0,
        shader_name="",
        matrix_index=bone_idx,
        material_names=part_mat_names,
        assigned_lod_name=lod_name or "",
        extra_json=json.dumps(extra) if extra else "",
    )
    metadata.write_mesh_settings(backend, node, ms)

    if bone_indices is not None and bone_weights is not None and n > 0:
        if skel_root is not None:
            bound = skeleton.attach_mesh_to_skeleton(
                backend, node, skel_root, bone_indices, bone_weights
            )
            if not bound:
                mesh_build.store_pending_weights(
                    backend, node, bone_indices, bone_weights
                )
        else:
            mesh_build.store_pending_weights(
                backend, node, bone_indices, bone_weights
            )
    elif (
        attach_skeleton
        and vmpf.vertex_format == vf.VF_RIGID_NAMED
        and bone_idx >= 0
        and bone_idx in bone_nodes
    ):
        backend.set_node_parent(node, bone_nodes[bone_idx], keep_world=True)

    return node, n, len(tris)


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import one `.variant_part_mesh` (v0, v2, v3) file into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    with open(filepath, "rb") as handle:
        data = handle.read()
    try:
        vmpf = vf.load(data)
    except vf.VmpfError as exc:
        raise VmpfImportError(str(exc)) from exc

    stem = os.path.splitext(os.path.basename(filepath))[0]
    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    skel_path = str(opts.get("skeleton_path", "") or "").strip()
    attach_skeleton = bool(opts.get("attach_skeleton", True))
    skel_root = skeleton.find_context_skeleton(backend) if attach_skeleton else None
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

    create_helpers = bool(opts.get("create_helpers", True))
    created_nodes: list[Any] = []
    lod_mesh_groups: list[tuple[int, list[Any]]] = []

    with backend.undo_block(f"Import Total War VMPF ({stem})"):
        frames: dict[int, np.ndarray] = {}
        if vmpf.is_skinned and vmpf.parts:
            if skel_root is not None:
                frames = skeleton.bind_frames_in_game_space(
                    backend, skel_root, scene_to_game_scale=1.0 / scale
                )
            else:
                ch0 = vf.decode_vertices(vmpf, vmpf.parts[0])
                frames = vf.bind_frames_from_geometry(ch0)
                if frames:
                    err = vf.bind_frame_error(ch0, frames)
                    if err > 0.05:
                        warnings.append(
                            f"Bind pose recovered from geometry has error {err:.3f}; "
                            "select or provide a matching .anim skeleton for accurate skinning"
                        )
                else:
                    warnings.append(
                        "No skeleton found and geometry lacked multi-bone vertices; "
                        "parts may remain unposed until bound to a skeleton"
                    )

        root_extra: dict[str, Any] = {}
        if vmpf.attachment is not None:
            aname, amatrix, abone = vmpf.attachment
            root_extra["vmpf_attachment"] = [str(aname), [float(x) for x in amatrix], int(abone)]
        if vmpf.trailer_extra:
            root_extra["vmpf_trailer_extra"] = bytes(vmpf.trailer_extra).hex()
        if vmpf.trailer_raw is not None:
            root_extra["vmpf_trailer_raw"] = bytes(vmpf.trailer_raw).hex()
        if vmpf.declared_totals is not None:
            root_extra["vmpf_declared_totals"] = [int(v) for v in vmpf.declared_totals]

        if create_helpers:
            root = scene_layout.new_root(
                backend,
                stem,
                skeleton_name=vmpf.skeleton_name,
                version=8,
                scale=scale,
            )
            rs = metadata.RootSettings(
                is_rmv2_root=True,
                container="VMPF",
                vmpf_version=int(vmpf.version),
                skeleton_name=vmpf.skeleton_name,
                lod_overrides=metadata.default_lod_overrides(
                    int(vmpf.version), rigged=vmpf.is_skinned, container="VMPF"
                ),
                shader_params=metadata.params_from_tw(vmpf.float_params, vmpf.vec4_params),
                shader_params_initialized=True,
                material_names=list(vmpf.material_names),
                has_attachment=bool(vmpf.attachment is not None),
            )
            metadata.write_root_settings(backend, root, rs)
            if skel_root is not None:
                scene_layout.adopt_skeleton(backend, root, skel_root)
        else:
            root = None

        bone_nodes = (
            skeleton.bone_nodes_by_index(backend, skel_root)
            if skel_root is not None
            else {}
        )

        is_library = vmpf.vertex_format == vf.VF_RIGID_NAMED
        lod_pairs: list[tuple[int, Any]] = []
        total_verts = 0
        total_tris = 0

        import_as_editable_poly = bool(opts.get("import_as_editable_poly", False))

        if is_library:
            if create_helpers:
                lod_name: str | None = f"{stem}_lod0"
                lod_node = scene_layout.new_lod(backend, root, lod_name, level=0, scale=scale)
                lod_pairs.append((0, lod_node))
            else:
                lod_name = None
                lod_node = None
            lod_nodes: list[Any] = []
            for idx, part in enumerate(vmpf.parts):
                part_name = part.name or f"{stem}_{idx}"
                extra = dict(root_extra) if idx == 0 else {}
                node, vc, tc = _import_part_mesh(
                    backend,
                    vmpf,
                    part,
                    name=part_name,
                    scale=scale,
                    lod_node=lod_node,
                    lod_name=lod_name,
                    skel_root=skel_root,
                    bone_nodes=bone_nodes,
                    frames=frames,
                    attach_skeleton=attach_skeleton,
                    extra=extra,
                    warnings=warnings,
                    import_as_editable_poly=import_as_editable_poly,
                )
                created_nodes.append(node)
                lod_nodes.append(node)
                total_verts += vc
                total_tris += tc
            lod_mesh_groups.append((0, lod_nodes))
        else:
            for lod_idx, part in enumerate(vmpf.parts):
                if create_helpers:
                    lod_name = f"{stem}_lod{lod_idx}"
                    lod_node = scene_layout.new_lod(
                        backend, root, lod_name, level=lod_idx, scale=scale
                    )
                    lod_pairs.append((lod_idx, lod_node))
                else:
                    lod_name = None
                    lod_node = None
                part_name = f"{stem}_lod{lod_idx}" if len(vmpf.parts) > 1 else stem
                extra = dict(root_extra) if lod_idx == 0 else {}
                node, vc, tc = _import_part_mesh(
                    backend,
                    vmpf,
                    part,
                    name=part_name,
                    scale=scale,
                    lod_node=lod_node,
                    lod_name=lod_name,
                    skel_root=skel_root,
                    bone_nodes=bone_nodes,
                    frames=frames,
                    attach_skeleton=attach_skeleton,
                    extra=extra,
                    warnings=warnings,
                    import_as_editable_poly=import_as_editable_poly,
                )
                created_nodes.append(node)
                lod_mesh_groups.append((lod_idx, [node]))
                total_verts += vc
                total_tris += tc

        if create_helpers:
            scene_layout.show_only_most_detailed_lod(backend, lod_pairs)
        else:
            scene_layout.show_only_most_detailed_lod_nodes(backend, lod_mesh_groups)

    stats = {
        "lods": len(lod_pairs) if create_helpers else len(lod_mesh_groups),
        "meshes": len(vmpf.parts),
        "vertices": total_verts,
        "triangles": total_tris,
        "version": int(vmpf.version),
        "vertex_format": int(vmpf.vertex_format),
        "nodes": created_nodes,
    }
    return root, stats, warnings
