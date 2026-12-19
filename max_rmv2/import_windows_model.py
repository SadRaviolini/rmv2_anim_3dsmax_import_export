"""Importer: .windows_model (Empire / Napoleon / Shogun 2) -> 3ds Max scene."""

from __future__ import annotations

import json
import os
from typing import Any

from tw_formats import windows_model_format as wmf

from . import import_arm, math3d, mesh_build, metadata, scene_layout
from . import materials as rmv2_materials
from .max_backend import MaxSceneBackend, get_default_backend


class WindowsModelImportError(Exception):
    """Raised when a .windows_model file cannot be imported."""


def _store_windows_part_name(
    backend: MaxSceneBackend,
    node: Any,
    part_name: str,
) -> None:
    """Persist the exact `.windows_model` part name in MeshSettings metadata."""
    settings = metadata.read_mesh_settings(backend, node)
    extra: dict[str, Any] = {}
    if settings.extra_json:
        try:
            loaded = json.loads(settings.extra_json)
            if isinstance(loaded, dict):
                extra = loaded
        except ValueError:
            pass
    extra["windows_part_name"] = part_name
    settings.model_name = part_name[:31]
    settings.extra_json = json.dumps(extra)
    metadata.write_mesh_settings(backend, node, settings)


def _collect_windows_combined_spec(
    wm: wmf.WindowsModelFile,
    stem: str,
    fallback_dir: str,
) -> tuple[str, list[rmv2_materials.SubMaterialEntry]]:
    combinable_entries = [
        (idx, part)
        for idx, part in enumerate(wm.parts)
        if part.mesh.vertex_count > 0 and len(part.mesh.indices) >= 3
    ]
    combined_name = scene_layout.combined_lod_name(stem, 0, 1)
    entries: list[rmv2_materials.SubMaterialEntry] = []
    for orig_idx, part in combinable_entries:
        sub_name = part.name or f"{combined_name}_part{orig_idx}"
        _tex, _settings, mat_textures = import_arm._arm_textures_and_settings(
            part.mesh,
            name=sub_name,
            layer_name=None,
            is_first=(orig_idx == 0),
            bounding_box=wm.bounding_box,
        )
        entries.append(
            import_arm._arm_sub_material_entry(
                part.mesh, mat_textures, sub_name, fallback_dir
            )
        )
    return combined_name, entries


def _import_single_windows_model(
    backend: MaxSceneBackend,
    wm: wmf.WindowsModelFile,
    stem: str,
    options: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    *,
    target_layer: str | None = None,
    fallback_dir: str = "",
    combined_assignment: rmv2_materials.LodMaterialAssignment | None = None,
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
    create_smoothing_groups = bool(opts.get("create_smoothing_groups", True))
    import_explicit_normals = bool(opts.get("import_explicit_normals", True))
    import_as_editable_poly = bool(opts.get("import_as_editable_poly", False))

    explicit_layer = (target_layer or "").strip() or None
    root_layer_name = explicit_layer or stem

    scale = math3d.resolve_import_scale(
        backend,
        float(opts.get("global_scale", 1.0)),
        bool(opts.get("auto_unit_scale", True)),
    )

    if create_helpers:
        root = scene_layout.new_root(backend, root_layer_name, version=8, scale=scale)
        rs = metadata.read_root_settings(backend, root) or metadata.RootSettings()
        rs.container = "WINDOWS"
        rs.arm_version = int(wm.version)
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

    mat_cache: dict[rmv2_materials.SubMaterialKey, Any] = (
        single_mat_cache if single_mat_cache is not None else {}
    )
    created_nodes: list[Any] = []
    total_verts = 0
    total_tris = 0
    meshes_created = 0

    if combine_lods and wm.parts:
        combinable_entries = [
            (idx, part)
            for idx, part in enumerate(wm.parts)
            if part.mesh.vertex_count > 0 and len(part.mesh.indices) >= 3
        ]
        combinable_idx_set = {idx for idx, _ in combinable_entries}
        special_entries = [
            (idx, part)
            for idx, part in enumerate(wm.parts)
            if idx not in combinable_idx_set
        ]
        combined_name = scene_layout.combined_lod_name(stem, 0, 1)

        if combinable_entries:
            asgn = combined_assignment
            if asgn is None:
                c_name, c_entries = _collect_windows_combined_spec(
                    wm, stem, fallback_dir
                )
                asgn = rmv2_materials.plan_lod_materials(
                    backend=backend,
                    lod_entries=[(c_name, c_entries)],
                    shared_base_name=rmv2_materials.strip_lod_tokens(stem) or stem,
                    build_materials=build_mats,
                    texture_root=texture_root,
                    default_fallback_dir=fallback_dir,
                )[0]

            parts_data: list[dict[str, Any]] = []
            for sub_idx, (orig_idx, part) in enumerate(combinable_entries):
                mat_id = (
                    asgn.mat_ids[sub_idx]
                    if sub_idx < len(asgn.mat_ids)
                    else (sub_idx + 1)
                )
                sub_name = part.name or f"{combined_name}_part{orig_idx}"
                pos_max, tris_max, uv0, uv1, colours, normals = (
                    import_arm._arm_arrays_for_max(
                        part.mesh, name=sub_name, scale=scale
                    )
                )
                _tex, settings, _mat_textures = import_arm._arm_textures_and_settings(
                    part.mesh,
                    name=sub_name,
                    layer_name=node_layer,
                    is_first=(orig_idx == 0),
                    bounding_box=wm.bounding_box,
                )
                parts_data.append(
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
                total_verts += int(part.mesh.vertex_count)
                total_tris += len(tris_max)

            node = mesh_build.build_combined_arrays_node(
                backend,
                combined_name,
                parts_data,
                parent=None,
                layer_name=node_layer,
                create_smoothing_groups=create_smoothing_groups,
                import_explicit_normals=import_explicit_normals,
                import_as_editable_poly=import_as_editable_poly,
            )
            if build_mats and asgn.material is not None:
                backend.assign_material(node, asgn.material)

            created_nodes.append(node)
            meshes_created += 1

        for orig_idx, part in special_entries:
            part_name = part.name or f"{stem}_{orig_idx}"
            node = import_arm.build_arm_mesh_node(
                backend,
                part.mesh,
                name=part_name,
                scale=scale,
                parent=None,
                layer_name=node_layer,
                container="WINDOWS",
                is_first=(orig_idx == 0),
                bounding_box=wm.bounding_box,
                options=opts,
                bone_nodes=None,
                fallback_dir=fallback_dir,
                single_mat_cache=mat_cache,
            )
            _store_windows_part_name(backend, node, part_name)
            created_nodes.append(node)
            total_verts += int(part.mesh.vertex_count)
            total_tris += len(part.mesh.indices) // 3
            meshes_created += 1
    else:
        for idx, part in enumerate(wm.parts):
            part_name = part.name or f"{stem}_{idx}"
            nf = len(part.mesh.indices) // 3
            node = import_arm.build_arm_mesh_node(
                backend,
                part.mesh,
                name=part_name,
                scale=scale,
                parent=lod_node,
                layer_name=node_layer,
                container="WINDOWS",
                is_first=(idx == 0),
                bounding_box=wm.bounding_box,
                options=opts,
                bone_nodes=None,
                fallback_dir=fallback_dir,
                single_mat_cache=mat_cache,
            )
            _store_windows_part_name(backend, node, part_name)
            created_nodes.append(node)
            total_verts += int(part.mesh.vertex_count)
            total_tris += nf
            meshes_created += 1

    stats = {
        "meshes": meshes_created,
        "parts": len(wm.parts),
        "vertices": total_verts,
        "triangles": total_tris,
        "version": int(wm.version),
        "container": "WINDOWS",
        "nodes": created_nodes,
    }
    return root, stats, warn_list


def import_windows_model_file(
    backend: MaxSceneBackend | None,
    wm: wmf.WindowsModelFile,
    stem: str,
    options: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import an already-decoded `WindowsModelFile` into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warn_list = warnings if warnings is not None else []
    with backend.undo_block(f"Import Total War Windows Model ({stem})"):
        return _import_single_windows_model(backend, wm, stem, opts, warn_list)


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import one `.windows_model` file into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    with open(filepath, "rb") as handle:
        data = handle.read()
    try:
        wm = wmf.load(data)
    except wmf.WindowsModelError as exc:
        raise WindowsModelImportError(str(exc)) from exc

    stem = os.path.splitext(os.path.basename(filepath))[0]
    with backend.undo_block(f"Import Total War Windows Model ({stem})"):
        return _import_single_windows_model(
            backend,
            wm,
            stem,
            opts,
            warnings,
            fallback_dir=os.path.dirname(filepath),
        )


def import_files(
    backend: MaxSceneBackend | None,
    filepaths: list[str] | tuple[str, ...],
    options: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any], list[str]]:
    """Import one or more `.windows_model` files into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    paths = [str(p).strip() for p in filepaths if str(p).strip()]
    if not paths:
        raise WindowsModelImportError("No .windows_model file paths provided.")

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
        "parts": 0,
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

    loaded_wms: list[wmf.WindowsModelFile] = []
    for fp in paths:
        with open(fp, "rb") as handle:
            data = handle.read()
        try:
            loaded_wms.append(wmf.load(data))
        except wmf.WindowsModelError as exc:
            raise WindowsModelImportError(
                f"{os.path.basename(fp)}: {exc}"
            ) from exc

    file_combined_plan: dict[int, rmv2_materials.LodMaterialAssignment] = {}
    family_single_caches: dict[tuple[str, str], dict[rmv2_materials.SubMaterialKey, Any]] = {}

    with backend.undo_block(f"Import {len(paths)} Total War Windows Model files"):
        for fkey, member_indices in family_members.items():
            if len(member_indices) < 2:
                continue
            family_single_caches[fkey] = {}
            if combine_lods:
                fam_base = rmv2_materials.lod_family_base_name(paths[member_indices[0]])
                fam_fallback = os.path.dirname(paths[member_indices[0]])
                lod_specs = [
                    _collect_windows_combined_spec(
                        loaded_wms[idx],
                        os.path.splitext(os.path.basename(paths[idx]))[0]
                        or "windows_model",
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

        for idx, (fp, wm) in enumerate(zip(paths, loaded_wms)):
            base_stem = os.path.splitext(os.path.basename(fp))[0] or "windows_model"
            count = used_layers.get(base_stem, 0) + 1
            used_layers[base_stem] = count
            file_layer = base_stem if count == 1 else f"{base_stem}_{count}"
            fkey = rmv2_materials.lod_family_key(fp)

            warns: list[str] = []
            root, stats, _ = _import_single_windows_model(
                backend,
                wm,
                base_stem,
                opts,
                warns,
                target_layer=file_layer,
                fallback_dir=os.path.dirname(fp),
                combined_assignment=file_combined_plan.get(idx),
                single_mat_cache=(
                    family_single_caches.get(fkey) if fkey is not None else None
                ),
            )
            if root is not None:
                all_roots.append(root)
            all_nodes.extend(stats.get("nodes", []))
            agg_stats["meshes"] += int(stats.get("meshes", 0))
            agg_stats["parts"] += int(stats.get("parts", 0))
            agg_stats["vertices"] += int(stats.get("vertices", 0))
            agg_stats["triangles"] += int(stats.get("triangles", 0))
            for w in warns:
                all_warnings.append(f"{os.path.basename(fp)}: {w}")

    return all_roots, agg_stats, all_warnings
