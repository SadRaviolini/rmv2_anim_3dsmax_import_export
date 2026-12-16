"""Importer: .rigid_model_animation (ARM + embedded headerless .anim) -> 3ds Max."""

from __future__ import annotations

import os
from typing import Any

from tw_formats import anim_format as af
from tw_formats import arm_format as armf

from . import import_anim, import_arm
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
) -> tuple[Any, dict[str, Any], list[str]]:
    warnings: list[str] = []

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

    with backend.undo_block(f"Import {len(paths)} Total War RMA files"):
        for fp in paths:
            backend.set_selection([])
            base_stem = os.path.splitext(os.path.basename(fp))[0] or "rma_model"
            count = used_layers.get(base_stem, 0) + 1
            used_layers[base_stem] = count
            file_layer = base_stem if count == 1 else f"{base_stem}_{count}"

            root, stats, warns = _import_single_rma(
                backend, fp, opts, target_layer=file_layer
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

