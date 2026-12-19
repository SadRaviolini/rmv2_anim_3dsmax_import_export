"""Exporter: 3ds Max scene -> .variant_part_mesh (Shogun 2, v0/v2/v3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from tw_formats import arm_format as armf
from tw_formats import utils
from tw_formats import vmpf_format as vf

from . import export_rmv2, math3d, mesh_build, metadata, skeleton
from .max_backend import MaxSceneBackend, get_default_backend


class VmpfExportError(Exception):
    """Raised when scene objects cannot be exported to .variant_part_mesh."""


def _encode_skinned_vertices(
    version: int,
    positions_g: np.ndarray,
    normals_g: np.ndarray,
    tangents_g: np.ndarray,
    binormals_g: np.ndarray,
    uv0_g: np.ndarray,
    per_vert: list[list[tuple[int, float]]],
    bone_map: dict[int, int],
    src_vidx: np.ndarray,
    frames: dict[int, np.ndarray],
    obj_name: str,
    warnings: list[str],
) -> np.ndarray:
    n = len(src_vidx)
    stride = 40 if int(version) == 0 else 48
    raw = np.zeros((n, stride), dtype=np.uint8)
    if n == 0:
        return raw

    inv_frames = {idx: np.linalg.inv(mat) for idx, mat in frames.items()}
    fallback_bone = min(inv_frames) if inv_frames else 0

    b0 = np.zeros(n, dtype=np.int32)
    b1 = np.zeros(n, dtype=np.int32)
    w0 = np.ones(n, dtype=np.float32)
    second_mask = np.zeros(n, dtype=bool)
    p0_loc = np.zeros((n, 3), dtype=np.float32)
    p1_loc = np.zeros((n, 3), dtype=np.float32)
    n0_loc = np.zeros((n, 3), dtype=np.float32)
    n1_loc = np.zeros((n, 3), dtype=np.float32)
    t0_loc = np.zeros((n, 3), dtype=np.float32)
    t1_loc = np.zeros((n, 3), dtype=np.float32)
    bn0_loc = np.zeros((n, 3), dtype=np.float32)
    bn1_loc = np.zeros((n, 3), dtype=np.float32)

    missing_bones: set[int] = set()
    truncated = 0

    for i in range(n):
        rv = int(src_vidx[i])
        raw_infl = per_vert[rv] if rv < len(per_vert) else []
        infl = [(bone_map[bi], float(w)) for bi, w in raw_infl if bi in bone_map and w > 0.0]
        if not infl:
            infl = [(fallback_bone, 1.0)]
        infl.sort(key=lambda item: item[1], reverse=True)
        if len(infl) > 2:
            truncated += 1
            infl = infl[:2]
        tot = sum(w for _, w in infl) or 1.0
        infl = [(b, w / tot) for b, w in infl]

        bone_a, weight_a = infl[0]
        b0[i] = int(bone_a)
        inv_a = inv_frames.get(bone_a)
        if inv_a is None:
            missing_bones.add(bone_a)
            inv_a = np.eye(4, dtype=np.float64)
        ra = inv_a[:3, :3]
        p0_loc[i] = (ra @ positions_g[i] + inv_a[:3, 3]).astype(np.float32)
        n0_loc[i] = (ra @ normals_g[i]).astype(np.float32)
        t0_loc[i] = (ra @ tangents_g[i]).astype(np.float32)
        bn0_loc[i] = (ra @ binormals_g[i]).astype(np.float32)

        if len(infl) > 1 and infl[1][1] > (1.0 / 510.0):
            bone_b, _ = infl[1]
            b1[i] = int(bone_b)
            w0[i] = float(weight_a)
            second_mask[i] = True
            inv_b = inv_frames.get(bone_b)
            if inv_b is None:
                missing_bones.add(bone_b)
                inv_b = np.eye(4, dtype=np.float64)
            rb = inv_b[:3, :3]
            p1_loc[i] = (rb @ positions_g[i] + inv_b[:3, 3]).astype(np.float32)
            n1_loc[i] = (rb @ normals_g[i]).astype(np.float32)
            t1_loc[i] = (rb @ tangents_g[i]).astype(np.float32)
            bn1_loc[i] = (rb @ binormals_g[i]).astype(np.float32)
        else:
            b1[i] = 0
            w0[i] = 1.0

    if truncated:
        warnings.append(
            f"{obj_name}: {truncated} vertices had >2 influences; clamped to top 2 for VMPF"
        )
    if missing_bones:
        warnings.append(
            f"{obj_name}: skeleton missing bone(s) {sorted(missing_bones)[:6]} for VMPF skinning"
        )

    n0_loc = utils.normalize_rows(n0_loc, fallback=(0.0, 1.0, 0.0))
    t0_loc = utils.normalize_rows(t0_loc, fallback=(1.0, 0.0, 0.0))
    bn0_loc = utils.normalize_rows(bn0_loc, fallback=(0.0, 1.0, 0.0))
    if second_mask.any():
        n1_loc[second_mask] = utils.normalize_rows(n1_loc[second_mask], fallback=(0.0, 1.0, 0.0))
        t1_loc[second_mask] = utils.normalize_rows(t1_loc[second_mask], fallback=(1.0, 0.0, 0.0))
        bn1_loc[second_mask] = utils.normalize_rows(bn1_loc[second_mask], fallback=(0.0, 1.0, 0.0))

    halfs = raw.view(np.float16).reshape(n, -1)
    halfs[:, 0:3] = p0_loc.astype(np.float16)
    halfs[:, 3] = uv0_g[:, 0].astype(np.float16)
    halfs[:, 4:7] = p1_loc.astype(np.float16)
    halfs[:, 7] = uv0_g[:, 1].astype(np.float16)
    halfs[:, 8] = np.float16(0.0)
    halfs[:, 9] = np.float16(0.0)
    halfs[:, 10] = np.float16(1.0)
    halfs[:, 11] = np.float16(1.0)

    raw[:, 24:27] = vf.encode_direction(n0_loc)
    raw[:, 27] = np.clip(b0, 0, 255).astype(np.uint8)
    if second_mask.any():
        raw[second_mask, 28:31] = vf.encode_direction(n1_loc[second_mask])
    raw[:, 31] = np.clip(b1, 0, 255).astype(np.uint8)
    raw[:, 32:35] = vf.encode_direction(t0_loc)
    raw[:, 35] = np.clip(np.round(w0 * 255.0), 0, 255).astype(np.uint8)
    raw[:, 36:39] = vf.encode_direction(bn0_loc)
    raw[:, 39] = 0

    if stride >= 48 and second_mask.any():
        raw[second_mask, 40:43] = vf.encode_direction(t1_loc[second_mask])
        raw[second_mask, 43] = 0
        raw[second_mask, 44:47] = vf.encode_direction(bn1_loc[second_mask])
        raw[second_mask, 47] = 0

    return raw


def export_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Export scene root / selection to `.variant_part_mesh` (v0, v2, v3)."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    root, lods = export_rmv2.gather_lods(backend, opts)
    if sum(len(objs) for _, objs in lods) == 0:
        raise VmpfExportError("Nothing to export: no mesh objects selected or found")

    rs = metadata.read_root_settings(backend, root) if root is not None else None
    default_ver = rs.vmpf_version if rs is not None else 3
    raw_ver = opts.get("version")
    version = int(default_ver if raw_ver is None else raw_ver)
    if version not in metadata.VMPF_VERSIONS:
        raise VmpfExportError(
            f"Unsupported .variant_part_mesh version {version} (supported: {metadata.VMPF_VERSIONS})."
        )

    skel_root = (
        skeleton.find_skeleton_under_root(backend, root)
        if root is not None
        else skeleton.find_context_skeleton(backend)
    )
    lod0_objs = lods[0][1]
    lod0_settings = [metadata.read_mesh_settings(backend, o) for o in lod0_objs]

    # Classify container vertex format mode (VF_SKINNED vs VF_RIGID vs VF_RIGID_NAMED)
    def _wants_skinned(obj: Any, ms: metadata.MeshSettings) -> bool:
        if ms.vertex_format == metadata.VMPF_SKINNED:
            return True
        if ms.vertex_format == metadata.VMPF_RIGID:
            return False
        has_w, _, _ = export_rmv2.resolve_bone_weights(
            backend, obj, ms, {}, backend.get_mesh_vertex_count(obj), []
        )
        return has_w

    if "rigid" in opts:
        is_skinned = not bool(opts["rigid"])
    else:
        is_skinned = any(_wants_skinned(o, ms) for o, ms in zip(lod0_objs, lod0_settings))
    if "library" in opts:
        is_library = bool(opts["library"]) and not is_skinned
    else:
        is_library = (not is_skinned) and (
            len(lod0_objs) > 1
            or any(
                bool(ms.material_names) or ms.matrix_index >= 0 or skeleton.is_rigid_bone_parented(backend, o)
                for o, ms in zip(lod0_objs, lod0_settings)
            )
        )

    if opts.get("auto_lods", False) and not is_library:
        best = min(lods, key=lambda item: item[0]["level"])
        overrides = rs.lod_overrides if rs is not None else None
        lods = export_rmv2.expand_auto_lods(
            [best], max(2, int(opts.get("auto_lod_count", 4))), overrides
        )

    if is_skinned and skel_root is None:
        raise VmpfExportError(
            "Skinned .variant_part_mesh export requires a skeleton to convert vertices into "
            "bone-local space; import/select the reference .anim skeleton or set meshes to VMPF_RIGID."
        )

    scale = math3d.resolve_export_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )
    frames = (
        skeleton.bind_frames_in_game_space(
            backend, skel_root, scene_to_game_scale=scale
        )
        if is_skinned and skel_root is not None
        else {}
    )

    vformat = (
        vf.VF_SKINNED
        if is_skinned
        else (vf.VF_RIGID_NAMED if is_library else vf.VF_RIGID)
    )
    skel_name = ""
    if is_skinned or is_library:
        skel_name = (
            str(opts.get("skeleton_name", ""))
            or (rs.skeleton_name if rs is not None else "")
        )

    if rs is not None and (rs.shader_params_initialized or rs.shader_params):
        float_params, vec4_params = metadata.params_to_tw(rs.shader_params)
    else:
        float_params, vec4_params = armf.default_params()

    mat_names = list(rs.material_names) if rs is not None else []
    vmpf = vf.VmpfFile(
        version=version,
        vertex_format=vformat,
        skeleton_name=skel_name,
        material_names=mat_names,
        float_params=float_params,
        vec4_params=vec4_params,
    )

    # Recover optional trailer/attachment metadata from LOD0's first mesh
    first_extra = export_rmv2._extra_data(lod0_settings[0]) if lod0_settings else {}
    if "vmpf_attachment" in first_extra and (rs is None or rs.has_attachment):
        aname, amatrix, abone = first_extra["vmpf_attachment"]
        vmpf.attachment = (str(aname), tuple(float(v) for v in amatrix), int(abone))
    if "vmpf_trailer_extra" in first_extra:
        try:
            vmpf.trailer_extra = bytes.fromhex(first_extra["vmpf_trailer_extra"])
        except ValueError:
            pass

    if is_library:
        target_pairs = [(o, 1.0) for o in lod0_objs]
    else:
        target_pairs = []
        for info, objs in lods:
            if not objs:
                continue
            if len(objs) > 1:
                warnings.append(
                    f"LOD {info['level']}: VMPF non-library mode writes 1 part per LOD; "
                    f"using '{backend.get_node_name(objs[0])}'"
                )
            target_pairs.append((objs[0], float(info.get("decimate_ratio", 1.0))))

    for obj, ratio in target_pairs:
        obj_name = backend.get_node_name(obj)
        ms = metadata.read_mesh_settings(backend, obj)
        extra = export_rmv2._extra_data(ms)
        extracted = export_rmv2.extract_mesh_arrays(
            backend,
            obj,
            scale,
            decimate_ratio=ratio,
            apply_modifiers=True,
            bone_local_space=False,
            include_world_translation=True,
            warnings=warnings,
        )
        if extracted is None:
            continue

        weld_colours = (
            extracted["colours"]
            if extracted.get("has_colours", True)
            else np.ones((int(extracted["nl"]), 4), dtype=np.float32)
        )
        welded = export_rmv2.weld_loops(
            extracted["loop_vidx"],
            extracted["tri_loops"],
            extracted["normals_g"],
            extracted["tangents_g"],
            extracted["binormals_g"],
            extracted["uv0_g"],
            extracted["uv1_g"],
            weld_colours,
            extracted["mirrored"],
            quantize_half_uv=is_skinned,
            max_vertices=65536,
            obj_name=obj_name,
        )
        src_vidx = welded["src_vidx"]
        pos_g = extracted["positions_game"][src_vidx]

        if is_skinned:
            nv = int(extracted["nv"])
            has_w, per_vert, bone_map = export_rmv2.resolve_bone_weights(
                backend, obj, ms, {}, nv, warnings
            )
            if not has_w or per_vert is None:
                pending = mesh_build.load_pending_weights(backend, obj)
                if pending is None:
                    raise VmpfExportError(
                        f"{obj_name}: VMPF skinned part has no bone weights"
                    )
                p_idx, p_wgt = pending
                per_vert = [
                    [(int(bi), float(w)) for bi, w in zip(p_idx[v], p_wgt[v]) if w > 0.0]
                    for v in range(nv)
                ]
                bone_map = {
                    int(bi): int(bi)
                    for v_list in per_vert
                    for bi, _ in v_list
                    if 0 <= int(bi) <= 255
                }
            verts = _encode_skinned_vertices(
                version,
                pos_g,
                welded["normals"],
                welded["tangents"],
                welded["binormals"],
                welded["uv0"],
                per_vert,
                bone_map,
                src_vidx,
                frames,
                obj_name,
                warnings,
            )
        else:
            pos_w = float(extra.get("vmpf_position_w", 0.0))
            verts = vf.encode_rigid_vertices(
                pos_g,
                welded["normals"],
                welded["tangents"],
                welded["binormals"],
                welded["uv0"],
                welded["uv1"],
                welded["colours"],
                position_w=pos_w,
            )

        part = vf.VmpfPart(
            vertices=verts,
            indices=welded["tris"].ravel().astype(np.uint16),
            name=(ms.model_name or obj_name) if is_library else "",
            material_names=list(ms.material_names)[:3] if is_library else [],
            bone_index=(
                int(skeleton.resolve_matrix_index(backend, obj, ms))
                if is_library
                else -1
            ),
        )
        vmpf.parts.append(part)

    if not vmpf.parts:
        raise VmpfExportError("No exportable VMPF parts found")

    blob = vf.save(vmpf)
    with open(filepath, "wb") as handle:
        handle.write(blob)

    stats = {
        "parts": len(vmpf.parts),
        "vertices": sum(p.vertex_count for p in vmpf.parts),
        "triangles": sum(len(p.indices) // 3 for p in vmpf.parts),
        "version": int(vmpf.version),
        "vertex_format": int(vmpf.vertex_format),
        "bytes": len(blob),
    }
    return stats, warnings
