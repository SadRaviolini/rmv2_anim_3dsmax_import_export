"""Importer: .rigid_model_animation (ARM + embedded headerless .anim) -> 3ds Max."""

from __future__ import annotations

import os
from typing import Any

from tw_formats import anim_format as af
from tw_formats import arm_format as armf

from . import import_anim, import_arm
from . import materials as rmv2_materials
from .max_backend import MaxSceneBackend, get_default_backend


class RmaImportError(Exception):
    """Raised when a .rigid_model_animation file cannot be imported."""


def _add_subtree_to_layer(
    backend: MaxSceneBackend, layer_name: str, node: Any
) -> None:
    backend.add_node_to_layer(layer_name, node)
    for child in backend.get_node_children(node):
        _add_subtree_to_layer(backend, layer_name, child)


def _import_single_rma(
    backend: MaxSceneBackend,
    filepath: str,
    opts: dict[str, Any],
    *,
    target_layer: str | None = None,
    preloaded_arm: armf.ArmFile | None = None,
    combined_assignment: rmv2_materials.LodMaterialAssignment | None = None,
    piece_assignment: rmv2_materials.LodMaterialAssignment | None = None,
    single_mat_cache: dict[rmv2_materials.SubMaterialKey, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    warnings: list[str] = []

    if preloaded_arm is not None:
        arm = preloaded_arm
    else:
        with open(filepath, "rb") as handle:
            data = handle.read()
        try:
            arm = armf.load(data, allow_trailing=True)
        except armf.ArmFormatError as exc:
            raise RmaImportError(str(exc)) from exc

    stem = os.path.splitext(os.path.basename(filepath))[0]
    anim_stats: dict[str, Any] = {}
    skel_root = None

    if arm.trailing and opts.get("import_skeleton", True):
        try:
            anim = af.load(arm.trailing)
        except af.AnimFormatError as exc:
            raise RmaImportError(f"Embedded animation could not be decoded: {exc}") from exc
        anim_opts = {
            "mode": "SKELETON",
            "import_animation": True,
            "attach_meshes": False,
            "global_scale": float(opts.get("global_scale", 1.0)),
            "auto_unit_scale": bool(opts.get("auto_unit_scale", True)),
        }
        backend.set_selection([])
        skel_root, anim_stats, anim_warnings = import_anim.import_anim_data(
            backend, anim, f"{stem}_skeleton", anim_opts, warnings
        )
        del anim_warnings
        backend.set_selection([skel_root])
        if target_layer:
            backend.ensure_layer(target_layer, visible=True)
            _add_subtree_to_layer(backend, target_layer, skel_root)
    elif not arm.trailing:
        warnings.append("File carries no trailing animation clip; importing meshes only")

    arm_opts = dict(
        opts,
        attach_skeleton=(skel_root is not None or not opts.get("import_skeleton", True)),
    )
    root, arm_stats, _ = import_arm._import_single_arm(
        backend,
        arm,
        stem,
        arm_opts,
        warnings,
        is_rigid=False,
        target_layer=target_layer,
        fallback_dir=os.path.dirname(filepath),
        combined_assignment=combined_assignment,
        piece_assignment=piece_assignment,
        single_mat_cache=single_mat_cache,
    )

    stats = {
        "meshes": int(arm_stats.get("meshes", 0)),
        "vertices": int(arm_stats.get("vertices", 0)),
        "triangles": int(arm_stats.get("triangles", 0)),
        "bones": int(anim_stats.get("bones", 0)),
        "frames": int(anim_stats.get("frames", 0)),
        "version": int(arm.version),
        "nodes": list(arm_stats.get("nodes", [])),
    }
    return root, stats, warnings


def import_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], list[str]]:
    """Import one `.rigid_model_animation` file (embedded skeleton/clip + ARM meshes)."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    stem = os.path.splitext(os.path.basename(filepath))[0]
    with backend.undo_block(f"Import Total War RMA ({stem})"):
        return _import_single_rma(backend, filepath, opts)


def import_files(
    backend: MaxSceneBackend | None,
    filepaths: list[str] | tuple[str, ...],
    options: dict[str, Any] | None = None,
) -> tuple[list[Any], dict[str, Any], list[str]]:
    """Import one or more `.rigid_model_animation` files into 3ds Max."""
    if backend is None:
        backend = get_default_backend()
    paths = [str(p).strip() for p in filepaths if str(p).strip()]
    if not paths:
        raise RmaImportError("No .rigid_model_animation file paths provided.")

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
        "bones": 0,
        "frames": 0,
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

    preloaded: dict[int, armf.ArmFile] = {}
    file_combined_plan: dict[int, rmv2_materials.LodMaterialAssignment] = {}
    file_piece_plan: dict[int, rmv2_materials.LodMaterialAssignment] = {}
    family_single_caches: dict[tuple[str, str], dict[rmv2_materials.SubMaterialKey, Any]] = {}

    with backend.undo_block(f"Import {len(paths)} Total War RMA files"):
        for fkey, member_indices in family_members.items():
            if len(member_indices) < 2:
                continue
            family_single_caches[fkey] = {}
            fam_base = rmv2_materials.lod_family_base_name(paths[member_indices[0]])
            fam_fallback = os.path.dirname(paths[member_indices[0]])
            for idx in member_indices:
                fp = paths[idx]
                with open(fp, "rb") as handle:
                    data = handle.read()
                try:
                    preloaded[idx] = armf.load(data, allow_trailing=True)
                except armf.ArmFormatError as exc:
                    raise RmaImportError(f"{os.path.basename(fp)}: {exc}") from exc

            if combine_lods:
                lod_specs = [
                    import_arm._collect_arm_combined_spec(
                        preloaded[idx],
                        os.path.splitext(os.path.basename(paths[idx]))[0] or "rma_model",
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
                        os.path.splitext(os.path.basename(paths[idx]))[0] or "rma_model"
                    )
                    pspec = import_arm._collect_arm_piece_spec(
                        preloaded[idx], stem_i, os.path.dirname(paths[idx])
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

        for idx, fp in enumerate(paths):
            backend.set_selection([])
            base_stem = os.path.splitext(os.path.basename(fp))[0] or "rma_model"
            count = used_layers.get(base_stem, 0) + 1
            used_layers[base_stem] = count
            file_layer = base_stem if count == 1 else f"{base_stem}_{count}"
            fkey = rmv2_materials.lod_family_key(fp)

            root, stats, warns = _import_single_rma(
                backend,
                fp,
                opts,
                target_layer=file_layer,
                preloaded_arm=preloaded.get(idx),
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
            agg_stats["bones"] += int(stats.get("bones", 0))
            agg_stats["frames"] = max(
                int(agg_stats["frames"]), int(stats.get("frames", 0))
            )
            for w in warns:
                all_warnings.append(f"{os.path.basename(fp)}: {w}")

    return all_roots, agg_stats, all_warnings

