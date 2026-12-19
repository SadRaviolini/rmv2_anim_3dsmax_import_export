"""Exporter: 3ds Max scene -> .windows_model (Empire / Napoleon / Shogun 2)."""

from __future__ import annotations

from typing import Any

from tw_formats import windows_model_format as wmf

from . import export_arm, export_rmv2, math3d, metadata
from .max_backend import MaxSceneBackend, get_default_backend


class WindowsModelExportError(Exception):
    """Raised when scene objects cannot be exported to .windows_model."""


def _part_name_for_node(
    backend: MaxSceneBackend,
    obj: Any,
    settings: metadata.MeshSettings,
) -> str:
    extra = export_rmv2._extra_data(settings)
    explicit = str(extra.get("windows_part_name", "") or "").strip()
    if explicit:
        return explicit
    if settings.model_name.strip():
        return settings.model_name.strip()
    return backend.get_node_name(obj).strip() or "windowa01_mat_0"


def build_windows_model_file(
    backend: MaxSceneBackend,
    root: Any | None,
    objs: list[Any],
    options: dict[str, Any],
    warnings: list[str],
) -> tuple[wmf.WindowsModelFile, dict[str, Any]]:
    """Build a `WindowsModelFile` from 3ds Max mesh nodes `objs`."""
    rs = metadata.read_root_settings(backend, root) if root is not None else None
    default_ver = rs.arm_version if rs is not None else 5
    raw_ver = options.get("version")
    version = int(default_ver if raw_ver is None else raw_ver)
    if version not in wmf.SUPPORTED_VERSIONS:
        raise WindowsModelExportError(
            f"Unsupported .windows_model version {version} "
            f"(supported: {wmf.SUPPORTED_VERSIONS})."
        )

    scale = math3d.resolve_export_scale(
        backend,
        float(options.get("global_scale", 1.0)),
        bool(options.get("auto_unit_scale", True)),
    )

    parts: list[wmf.WindowsModelPart] = []
    seen_names: set[str] = set()
    for obj in objs:
        settings = metadata.read_mesh_settings(backend, obj)
        arm_mesh = export_arm.build_arm_mesh(
            backend,
            obj,
            version,
            scale,
            is_rigid=True,
            use_bone_world=False,
            reference_skeleton=None,
            warnings=warnings,
        )
        if arm_mesh is None:
            continue
        arm_mesh.bone_index = None
        part_name = _part_name_for_node(backend, obj, settings)
        if part_name in seen_names:
            warnings.append(
                f"Duplicate .windows_model part name '{part_name}'; "
                "give each window/door sub-object a unique name (e.g. windowa01_mat_0)"
            )
        seen_names.add(part_name)
        parts.append(wmf.WindowsModelPart(name=part_name, mesh=arm_mesh))

    if not parts:
        raise WindowsModelExportError("No exportable mesh geometry found")

    wm = wmf.WindowsModelFile(parts=parts)
    if options.get("use_custom_bbox") and options.get("custom_bbox"):
        bbox = tuple(float(v) for v in options["custom_bbox"][:6])
        if len(bbox) == 6:
            wm.bounding_box = bbox
    if wm.bounding_box is None:
        wm.bounding_box = wm.computed_bounding_box()

    stats = {
        "parts": len(parts),
        "meshes": len(parts),
        "vertices": sum(p.mesh.vertex_count for p in parts),
        "triangles": sum(len(p.mesh.indices) // 3 for p in parts),
        "version": int(version),
    }
    return wm, stats


def export_file(
    backend: MaxSceneBackend | None,
    filepath: str,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Export scene root / selection to `.windows_model`."""
    if backend is None:
        backend = get_default_backend()
    opts = dict(options or {})
    warnings: list[str] = []

    root, lods = export_rmv2.gather_lods(backend, opts)
    objs = [o for _, grp in lods[:1] for o in grp]
    if not objs:
        objs = [o for _, grp in lods for o in grp]
    if not objs:
        raise WindowsModelExportError(
            "Nothing to export: no mesh objects selected or found in root"
        )

    wm, stats = build_windows_model_file(backend, root, objs, opts, warnings)
    blob = wmf.save(wm)
    with open(filepath, "wb") as handle:
        handle.write(blob)

    stats["bytes"] = len(blob)
    return stats, warnings
