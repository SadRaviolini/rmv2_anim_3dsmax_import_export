"""Scene hierarchy and layer management for Total War models in 3ds Max."""

from __future__ import annotations

import re
from typing import Any

from . import metadata
from .max_backend import MaxSceneBackend

LOD_NAME_PATTERN = re.compile(r"lod\s*_?(\d+)", re.IGNORECASE)
LOD_SUFFIX = re.compile(r"_lod\d+$", re.IGNORECASE)
_VARIANT_SUFFIX = re.compile(r"[\s_.]*\d+$")


def new_root(
    backend: MaxSceneBackend,
    name: str,
    skeleton_name: str = "",
    version: int = 8,
    scale: float = 1.0,
) -> Any:
    """Create a root Dummy helper node for one .rigid_model_v2 model."""
    node = backend.create_dummy(name=name, size=0.15 * float(scale))
    settings = metadata.RootSettings(
        is_rmv2_root=True,
        version=int(version),
        skeleton_name=skeleton_name,
    )
    metadata.write_root_settings(backend, node, settings)
    backend.ensure_layer(name, visible=True)
    backend.add_node_to_layer(name, node)
    return node


def new_lod(
    backend: MaxSceneBackend,
    root: Any,
    name: str,
    level: int,
    camera_distance: float = 100.0,
    quality_level: int = 0,
    lod_values_set: bool = True,
    scale: float = 1.0,
) -> Any:
    """Create a LOD Dummy helper parented under `root` and assigned to its own layer."""
    node = backend.create_dummy(name=name, parent=root, size=0.1 * float(scale))
    settings = metadata.LodSettings(
        is_rmv2_lod=True,
        lod_level=int(level),
        camera_distance=float(camera_distance),
        quality_level=int(quality_level),
        lod_values_set=bool(lod_values_set),
    )
    metadata.write_lod_settings(backend, node, settings)
    backend.ensure_layer(name, visible=True, parent_layer=backend.get_node_name(root))
    backend.add_node_to_layer(name, node)
    return node


def find_root_of(backend: MaxSceneBackend, node: Any) -> Any | None:
    """Walk up parents from `node` to find the enclosing RMV2 root, or None."""
    cur = node
    seen: set[int] = set()
    while cur is not None:
        handle = backend.get_node_handle(cur)
        if handle in seen:
            break
        seen.add(handle)
        if metadata.read_node_kind(backend, cur) == "ROOT":
            return cur
        cur = backend.get_node_parent(cur)
    return None


def find_all_roots(backend: MaxSceneBackend) -> list[Any]:
    """Return all RMV2 root nodes in the scene, sorted by name."""
    roots = [
        node
        for node in backend.get_all_nodes()
        if metadata.read_node_kind(backend, node) == "ROOT"
    ]
    roots.sort(key=lambda n: backend.get_node_name(n))
    return roots


def _descendant_meshes(backend: MaxSceneBackend, parent: Any, seen: set[int]) -> list[Any]:
    out: list[Any] = []
    for child in backend.get_node_children(parent):
        kind = metadata.read_node_kind(backend, child)
        if kind in ("ROOT", "LOD"):
            continue
        if backend.is_mesh_node(child):
            h = backend.get_node_handle(child)
            if h not in seen:
                seen.add(h)
                out.append(child)
        out.extend(_descendant_meshes(backend, child, seen))
    return out


def mesh_nodes_in_lod(backend: MaxSceneBackend, lod_node: Any) -> list[Any]:
    """Collect mesh/rope nodes belonging to `lod_node` (including rigid bone-parented pieces)."""
    seen: set[int] = set()
    out = _descendant_meshes(backend, lod_node, seen)
    root = find_root_of(backend, lod_node)
    if root is not None:
        lod_name = backend.get_node_name(lod_node)
        for child in backend.get_node_children(root):
            if metadata.read_node_kind(backend, child) == "SKELETON":
                ss = metadata.read_skeleton_settings(backend, child)
                if ss is not None and ss.is_cloth_skeleton:
                    continue
                for m in _descendant_meshes(backend, child, set()):
                    mh = backend.get_node_handle(m)
                    if mh in seen:
                        continue
                    ms = metadata.read_mesh_settings(backend, m)
                    if ms.assigned_lod_name == lod_name:
                        seen.add(mh)
                        out.append(m)
    return out


def mesh_nodes_under_root(backend: MaxSceneBackend, root_node: Any) -> list[Any]:
    """Collect all mesh/rope nodes anywhere under `root_node` (including all LODs and bones)."""
    out: list[Any] = []
    seen: set[int] = set()

    def _walk(parent: Any) -> None:
        for child in backend.get_node_children(parent):
            if metadata.read_node_kind(backend, child) == "ROOT":
                continue
            if backend.is_mesh_node(child):
                h = backend.get_node_handle(child)
                if h not in seen:
                    seen.add(h)
                    out.append(child)
            _walk(child)

    _walk(root_node)
    return out


def lod_children(
    backend: MaxSceneBackend,
    root: Any,
    include_empty: bool = False,
) -> list[tuple[int, Any]]:
    """Return `[(lod_level, lod_node)]` under `root`, sorted by level then name."""
    lods: list[tuple[int, Any]] = []
    for child in backend.get_node_children(root):
        kind = metadata.read_node_kind(backend, child)
        if kind in ("ROOT", "SKELETON"):
            continue
        if kind == "LOD":
            ls = metadata.read_lod_settings(backend, child)
            level = ls.lod_level if ls is not None else 0
            if not level:
                m = LOD_NAME_PATTERN.search(backend.get_node_name(child))
                if m:
                    level = int(m.group(1))
            if include_empty or mesh_nodes_in_lod(backend, child):
                lods.append((level, child))
            continue
        # Hand-made LOD Dummy without metadata
        if not backend.is_mesh_node(child) and not backend.is_bone_node(child):
            meshes = mesh_nodes_in_lod(backend, child)
            if include_empty or meshes:
                m = LOD_NAME_PATTERN.search(backend.get_node_name(child))
                level = int(m.group(1)) if m else 0
                lods.append((level, child))
    lods.sort(key=lambda pair: (pair[0], backend.get_node_name(pair[1])))
    return lods


def show_only_most_detailed_lod(backend: MaxSceneBackend, lod_pairs: list[tuple[int, Any]]) -> None:
    """Show only the lowest-level (most detailed) LOD and hide coarser ones."""
    if len(lod_pairs) < 2:
        return
    finest = min(level for level, _ in lod_pairs)
    for level, lod_node in lod_pairs:
        hidden = level != finest
        backend.set_node_hidden(lod_node, hidden)
        backend.set_layer_visible(backend.get_node_name(lod_node), not hidden)
        for mesh in mesh_nodes_in_lod(backend, lod_node):
            backend.set_node_hidden(mesh, hidden)


def show_only_most_detailed_lod_nodes(
    backend: MaxSceneBackend,
    lod_mesh_groups: list[tuple[int, list[Any]]],
) -> None:
    """Hide all nodes in coarser LODs without altering any scene layer visibility."""
    if len(lod_mesh_groups) < 2:
        return
    finest = min(level for level, _ in lod_mesh_groups)
    for level, nodes in lod_mesh_groups:
        hidden = level != finest
        for mesh in nodes:
            backend.set_node_hidden(mesh, hidden)


def adopt_skeleton(backend: MaxSceneBackend, root: Any, skeleton_root: Any) -> None:
    """Attach `skeleton_root` under `root` while preserving world transforms."""
    if skeleton_root is None or root is None:
        return
    if backend.get_node_parent(skeleton_root) is not root:
        backend.set_node_parent(skeleton_root, root, keep_world=True)
    backend.add_node_to_layer(backend.get_node_name(root), skeleton_root)


def find_root_by_name(backend: MaxSceneBackend, name: str) -> Any | None:
    """Return an existing RMV2/legacy root node whose name matches `name` (case-insensitive)."""
    target = name.strip().lower()
    if not target:
        return None
    for root in find_all_roots(backend):
        if backend.get_node_name(root).strip().lower() == target:
            return root
    return None


def find_or_new_lod(
    backend: MaxSceneBackend,
    root: Any,
    name: str,
    level: int,
    camera_distance: float = 100.0,
    quality_level: int = 0,
    lod_values_set: bool = True,
    scale: float = 1.0,
) -> Any:
    """Reuse an existing LOD child under `root` at `level` or `name`, or create a new one."""
    target_name = name.strip().lower()
    for existing_level, lod_node in lod_children(backend, root, include_empty=True):
        if existing_level == int(level) or (
            target_name and backend.get_node_name(lod_node).strip().lower() == target_name
        ):
            return lod_node
    return new_lod(
        backend,
        root,
        name,
        level=level,
        camera_distance=camera_distance,
        quality_level=quality_level,
        lod_values_set=lod_values_set,
        scale=scale,
    )


def show_only_first(backend: MaxSceneBackend, nodes: list[Any]) -> None:
    """For variant parts sharing a stem (e.g. `torso_01`, `torso_02`), show only the first."""
    groups: dict[str, list[Any]] = {}
    for node in nodes:
        raw = backend.get_node_name(node)
        no_lod = LOD_SUFFIX.sub("", raw)
        stem = _VARIANT_SUFFIX.sub("", no_lod).lower() or no_lod.lower()
        groups.setdefault(stem, []).append(node)
    for group in groups.values():
        group.sort(key=lambda n: backend.get_node_name(n))
        for idx, node in enumerate(group):
            backend.set_node_hidden(node, idx > 0)

