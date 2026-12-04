"""Exporter: 3ds Max scene -> .variant_weighted_mesh (v0/v1)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from tw_formats import arm_format as armf
from tw_formats import utils
from tw_formats import vwm_format as vwmf

from . import export_arm, export_rmv2, math3d, metadata, scene_layout, skeleton
from .max_backend import MaxSceneBackend, get_default_backend


class VwmExportError(Exception):
    """Raised when scene objects cannot be exported to .variant_weighted_mesh."""


def _part_name_for_node(backend: MaxSceneBackend, obj: Any, settings: metadata.MeshSettings) -> str:
    raw = settings.model_name.strip() or backend.get_node_name(obj)
    return scene_layout.LOD_SUFFIX.sub("", raw)


def _build_vwm_for_objects(
    backend: MaxSceneBackend,
    root: Any | None,
    objs: list[Any],
    version: int,
    scale: float,
    options: dict[str, Any],
    warnings: list[str],
) -> tuple[vwmf.VwmFile, int, int]:
    rs = metadata.read_root_settings(backend, root) if root is not None else None
    skel_root = (
        skeleton.find_skeleton_under_root(backend, root)
        if root is not None
        else skeleton.find_context_skeleton(backend)
    )

    if version >= 1:
        if options.get("float_params") is not None or options.get("vec4_params") is not None:
            float_params = list(options.get("float_params") or [])
            vec4_params = list(options.get("vec4_params") or [])
        elif rs is not None and (rs.shader_params_initialized or rs.shader_params):
            float_params, vec4_params = metadata.params_to_tw(rs.shader_params)
        else:
            float_params, vec4_params = armf.default_params()
    else:
        float_params, vec4_params = [], []

    vwm = vwmf.VwmFile(
        version=int(version),
        float_params=float_params,
        vec4_params=vec4_params,
    )

    # Separate skinned parts from rigid attachments
    skinned_objs: list[tuple[Any, metadata.MeshSettings, list[list[tuple[int, float]]] | None, dict[int, int]]] = []
    attach_objs: list[tuple[Any, metadata.MeshSettings]] = []

    for obj in objs:
        settings = metadata.read_mesh_settings(backend, obj)
        nv_probe = backend.get_mesh_vertex_count(obj)
        has_weights, per_vert, bone_map = export_rmv2.resolve_bone_weights(
            backend, obj, settings, {}, nv_probe, []
        )
        if has_weights and per_vert is not None:
            skinned_objs.append((obj, settings, per_vert, bone_map))
        else:
            attach_objs.append((obj, settings))

    if skinned_objs and skel_root is None:
        raise VwmExportError(
            "Skinned .variant_weighted_mesh parts require a skeleton to transform vertices "
            "into bone-local space; select or adopt a skeleton first."
        )

    frames = (
        skeleton.bind_frames_in_game_space(
            backend, skel_root, scene_to_game_scale=scale
        )
        if skel_root is not None
        else {}
    )
    inv_frames = {idx: np.linalg.inv(m) for idx, m in frames.items()}
    fallback_bone = min(inv_frames) if inv_frames else 0

    total_verts = 0
    total_tris = 0

    for obj, settings, per_vert, bone_map in skinned_objs:
        obj_name = backend.get_node_name(obj)
        extracted = export_rmv2.extract_mesh_arrays(
            backend,
            obj,
            scale,
            apply_modifiers=True,
            bone_local_space=False,
            include_world_translation=True,
            warnings=warnings,
        )
        if extracted is None:
            continue

        welded = export_rmv2.weld_loops(
            extracted["loop_vidx"],
            extracted["tri_loops"],
            extracted["normals_g"],
            extracted["tangents_g"],
            extracted["binormals_g"],
            extracted["uv0_g"],
            extracted["uv1_g"],
            extracted["colours"],
            extracted["mirrored"],
            quantize_half_uv=False,
            max_vertices=None,
            obj_name=obj_name,
        )
        vcount = int(welded["vcount"])
        src_vidx = welded["src_vidx"]
        pos_g = extracted["positions_game"][src_vidx].astype(np.float64)
        norm_g = welded["normals"].astype(np.float64)
        tan_g = welded["tangents"].astype(np.float64)
        bin_g = welded["binormals"].astype(np.float64)

        counts: list[int] = []
        flat_bones: list[int] = []
        flat_pos: list[np.ndarray] = []
        flat_norm: list[np.ndarray] = []
        flat_wgt: list[float] = []
        out_tan = np.zeros((vcount, 3), dtype=np.float32)
        out_bin = np.zeros((vcount, 3), dtype=np.float32)
        missing_bones: set[int] = set()

        for v in range(vcount):
            raw_v = int(src_vidx[v])
            raw_infl = per_vert[raw_v] if per_vert and raw_v < len(per_vert) else []
            infl = [(bone_map[bi], float(w)) for bi, w in raw_infl if bi in bone_map and w > 0.0]
            if not infl:
                infl = [(fallback_bone, 1.0)]
            infl.sort(key=lambda item: item[1], reverse=True)
            if len(infl) > vwmf.MAX_INFLUENCES:
                infl = infl[: vwmf.MAX_INFLUENCES]
            total_w = sum(w for _, w in infl) or 1.0
            infl = [(b, w / total_w) for b, w in infl]

            counts.append(len(infl))
            p_world = pos_g[v]
            n_world = norm_g[v]
            for b, w in infl:
                if b not in inv_frames:
                    missing_bones.add(b)
                    inv_m = np.eye(4, dtype=np.float64)
                else:
                    inv_m = inv_frames[b]
                inv_r = inv_m[:3, :3]
                p_loc = inv_r @ p_world + inv_m[:3, 3]
                n_loc = utils.normalize_rows((inv_r @ n_world)[None, :])[0]
                flat_bones.append(int(b))
                flat_pos.append(p_loc.astype(np.float32))
                flat_norm.append(n_loc.astype(np.float32))
                flat_wgt.append(float(w))

            primary_b = infl[0][0]
            inv_r0 = inv_frames.get(primary_b, np.eye(4, dtype=np.float64))[:3, :3]
            out_tan[v] = (inv_r0 @ tan_g[v]).astype(np.float32)
            out_bin[v] = (inv_r0 @ bin_g[v]).astype(np.float32)

        if missing_bones:
            warnings.append(
                f"{obj_name}: skeleton missing bone(s) {sorted(missing_bones)[:6]} "
                "used by VWM weights"
            )

        packed = vwmf.build_influences(counts, flat_bones, flat_pos, flat_norm, flat_wgt)
        tris = welded["tris"].ravel().astype(np.uint32)
        part = vwmf.VwmPart(
            name=_part_name_for_node(backend, obj, settings),
            uv=welded["uv0"].astype(np.float32),
            tangents=out_tan,
            binormals=out_bin,
            colours=welded["colours"].astype(np.float32),
            influence_counts=packed["influence_counts"],
            influence_bones=packed["influence_bones"],
            influence_positions=packed["influence_positions"],
            influence_normals=packed["influence_normals"],
            influence_weights=packed["influence_weights"],
            indices=tris,
        )
        vwm.parts.append(part)
        total_verts += vcount
        total_tris += len(tris) // 3

    for obj, settings in attach_objs:
        att_ver = armf.NO_HEADER_VERSION if version == 0 else 5
        bone_idx = max(0, skeleton.resolve_matrix_index(backend, obj, settings))
        arm_mesh = export_arm.build_arm_mesh(
            backend,
            obj,
            att_ver,
            scale,
            is_rigid=False,
            bone_index=bone_idx,
            use_bone_world=True,
            reference_skeleton=skel_root,
            warnings=warnings,
        )
        if arm_mesh is None:
            continue
        arm_mesh.bone_index = None
        vwm.attachments.append(
            vwmf.VwmAttachment(
                name=_part_name_for_node(backend, obj, settings),
                bone=int(bone_idx),
                mesh=arm_mesh,
            )
        )
        total_verts += int(arm_mesh.vertex_count)
        total_tris += len(arm_mesh.indices) // 3

    if not vwm.parts and not vwm.attachments:
        raise VwmExportError("No exportable skinned parts or rigid attachments found")

    return vwm, total_verts, total_tris


def export_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Export scene root / selection to `.variant_weighted_mesh`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    root, lods = export_rmv2.gather_lods(backend, opts)
    if sum(len(objs) for _, objs in lods) == 0:
        raise VwmExportError("Nothing to export: no mesh objects selected or found")

    rs = metadata.read_root_settings(backend, root) if root is not None else None
    default_ver = rs.vwm_version if rs is not None else 1
    raw_ver = opts.get("version")
    version = int(default_ver if raw_ver is None else raw_ver)
    if version not in metadata.VWM_VERSIONS:
        raise VwmExportError(
            f"Unsupported .variant_weighted_mesh version {version} (supported: {metadata.VWM_VERSIONS})."
        )

    scale = math3d.resolve_export_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    split_lods = bool(opts.get("split_lods", False)) and len(lods) > 1
    files_written: list[str] = []
    total_parts = 0
    total_attachments = 0
    total_verts = 0
    total_tris = 0
    total_bytes = 0

    if split_lods:
        base, ext = os.path.splitext(filepath)
        base_stem = scene_layout.LOD_SUFFIX.sub("", base)
        targets = [(info["level"], objs, f"{base_stem}_lod{info['level']}{ext}") for info, objs in lods]
    else:
        targets = [(lods[0][0]["level"], lods[0][1], filepath)]

    for _lvl, objs, out_path in targets:
        vwm, vc, tc = _build_vwm_for_objects(
            backend, root, objs, version, scale, opts, warnings
        )
        blob = vwmf.save(vwm)
        with open(out_path, "wb") as handle:
            handle.write(blob)
        files_written.append(out_path)
        total_parts += len(vwm.parts)
        total_attachments += len(vwm.attachments)
        total_verts += vc
        total_tris += tc
        total_bytes += len(blob)

    stats = {
        "files": len(files_written),
        "parts": total_parts,
        "attachments": total_attachments,
        "vertices": total_verts,
        "triangles": total_tris,
        "bytes": total_bytes,
        "version": int(version),
    }
    return stats, warnings
