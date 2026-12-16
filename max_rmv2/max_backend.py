"""Abstract 3ds Max scene backend + live `pymxs` implementation.

All node indices, face indices, vertex indices, and bone indices at the
`MaxSceneBackend` boundary are 0-based (NumPy/Python convention).  Only
`LiveMaxBackend` translates to/from 3ds Max's 1-based MAXScript indexing and
row-vector `Matrix3` layout.

`pymxs` is imported lazily inside `LiveMaxBackend.__init__` so the rest of
`max_rmv2` imports and tests cleanly on Linux without 3ds Max.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from . import math3d, smoothing

_LOG = logging.getLogger(__name__)

# Offset AppData chunk IDs away from low numbers (0, 1, 2) commonly used by
# unrelated MAXScripts while staying well inside signed 32-bit int range.
_APPDATA_BASE_ID = 5457200


class MaxSceneBackend(ABC):
    """Protocol between Total War import/export logic and 3ds Max (or mock)."""

    @contextmanager
    @abstractmethod
    def undo_block(self, label: str) -> Iterator[None]:
        """Execute scene mutations inside a named undo context."""

    @abstractmethod
    def redraw(self) -> None:
        """Refresh viewports."""

    # --- Node & hierarchy queries -------------------------------------------

    @abstractmethod
    def get_selection(self) -> list[Any]:
        """Currently selected scene nodes."""

    @abstractmethod
    def set_selection(self, nodes: list[Any]) -> None:
        """Replace current selection."""

    @abstractmethod
    def get_all_nodes(self) -> list[Any]:
        """All nodes in the scene."""

    @abstractmethod
    def get_node_handle(self, node: Any) -> int:
        """Unique integer handle for a scene node."""

    @abstractmethod
    def get_node_name(self, node: Any) -> str:
        """Node name."""

    @abstractmethod
    def set_node_name(self, node: Any, name: str) -> None:
        """Rename node."""

    @abstractmethod
    def get_node_parent(self, node: Any) -> Any | None:
        """Parent node or None if at scene root."""

    @abstractmethod
    def set_node_parent(self, node: Any, parent: Any | None, keep_world: bool = True) -> None:
        """Reparent node (preserving world transform when `keep_world` is True)."""

    @abstractmethod
    def get_node_children(self, node: Any) -> list[Any]:
        """Direct children of `node`."""

    @abstractmethod
    def get_node_transform_mat4(self, node: Any) -> np.ndarray:
        """World transform as 4x4 float64 column-vector matrix."""

    @abstractmethod
    def set_node_transform_mat4(self, node: Any, mat4: np.ndarray) -> None:
        """Assign world transform from 4x4 column-vector matrix."""

    @abstractmethod
    def set_node_hidden(self, node: Any, hidden: bool) -> None:
        """Show/hide node in viewport."""

    @abstractmethod
    def is_node_hidden(self, node: Any) -> bool:
        """Whether node is hidden."""

    @abstractmethod
    def is_mesh_node(self, node: Any) -> bool:
        """True for editable meshes/polys and renderable rope splines treated as models."""

    @abstractmethod
    def is_bone_node(self, node: Any) -> bool:
        """True for 3ds Max bone nodes."""

    @abstractmethod
    def is_rope_node(self, node: Any) -> bool:
        """True for rope SplineShape nodes."""

    @abstractmethod
    def delete_node(self, node: Any) -> None:
        """Delete a scene node."""

    # --- AppData metadata ---------------------------------------------------

    @abstractmethod
    def get_app_data(self, node: Any, slot: int) -> str | None:
        """Read UTF-8/string AppData chunk from `node`."""

    @abstractmethod
    def set_app_data(self, node: Any, slot: int, value: str) -> None:
        """Write string AppData chunk onto `node`."""

    # --- Scene layers -------------------------------------------------------

    @abstractmethod
    def ensure_layer(
        self,
        name: str,
        visible: bool = True,
        parent_layer: str | None = None,
    ) -> Any:
        """Get or create a layer by name, optionally nested under `parent_layer`."""

    @abstractmethod
    def get_active_layer_name(self) -> str:
        """Return the name of the currently active 3ds Max layer (empty if unavailable)."""

    @abstractmethod
    def add_node_to_layer(self, layer_name: str, node: Any) -> None:
        """Assign `node` to `layer_name`."""

    @abstractmethod
    def set_layer_visible(self, layer_name: str, visible: bool) -> None:
        """Set layer visibility (`on` property)."""

    # --- Helpers & bones ----------------------------------------------------

    @abstractmethod
    def create_dummy(
        self,
        name: str,
        mat4: np.ndarray | None = None,
        parent: Any | None = None,
        size: float = 0.1,
    ) -> Any:
        """Create a Dummy helper node."""

    @abstractmethod
    def create_point_helper(
        self,
        name: str,
        mat4: np.ndarray | None = None,
        parent: Any | None = None,
        size: float = 0.05,
    ) -> Any:
        """Create a Point helper node (axis tripod)."""

    @abstractmethod
    def create_bone(
        self,
        name: str,
        world_mat4: np.ndarray,
        length: float,
        parent: Any | None = None,
    ) -> Any:
        """Create a 3ds Max Bone aligned to `world_mat4`."""

    # --- Mesh & rope creation / extraction ----------------------------------

    @abstractmethod
    def create_mesh_node(
        self,
        name: str,
        positions: np.ndarray,
        tris: np.ndarray,
        uv0: np.ndarray | None = None,
        uv1: np.ndarray | None = None,
        colours: np.ndarray | None = None,
        normals: np.ndarray | None = None,
        smoothing_groups: np.ndarray | None = None,
        apply_explicit_normals: bool = True,
        normals_per_loop: bool = False,
        import_as_editable_poly: bool = False,
        face_mat_ids: np.ndarray | None = None,
        world_mat4: np.ndarray | None = None,
        parent: Any | None = None,
    ) -> Any:
        """Create an Editable_Mesh (or Editable_Poly) node with topology, UVs, colours, SGs, Material IDs, and explicit normals."""

    @abstractmethod
    def extract_mesh_snapshot(
        self,
        node: Any,
        decimate_ratio: float = 1.0,
        apply_modifiers: bool = True,
    ) -> dict[str, Any] | None:
        """Extract evaluated triangulated mesh snapshot with 0-based indices.

        Returns dict with:
            positions: (V, 3) float32 local-space vertex positions
            tris:      (T, 3) int32 vertex index triangles
            loop_vidx: (3T,) int32 per-loop vertex index
            tri_loops: (3T,) int32 linear loop indices [0..3T-1]
            normals:   (3T, 3) float32 local-space loop normals
            uv0:       (3T, 2) float32 | None
            uv1:       (3T, 2) float32 | None
            colours:   (3T, 4) float32 | None
            world_mat4:(4, 4) float64
            local_mat4:(4, 4) float64
        or None if the mesh has zero faces.
        """

    @abstractmethod
    def get_mesh_vertex_count(self, node: Any) -> int:
        """Number of vertices in `node`."""

    @abstractmethod
    def create_rope_node(
        self,
        name: str,
        positions: np.ndarray,
        edges: np.ndarray,
        radius: float,
        world_mat4: np.ndarray | None = None,
        parent: Any | None = None,
    ) -> Any:
        """Create a SplineShape rope node with 12-sided renderable preview tube."""

    @abstractmethod
    def extract_rope_chain(self, node: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (positions (N, 3), edges (E, 2), world_mat4 (4, 4)) for a rope SplineShape."""

    # --- Skinning -----------------------------------------------------------

    @abstractmethod
    def apply_skin_weights(
        self,
        mesh_node: Any,
        bone_nodes: list[Any],
        bone_indices: np.ndarray,
        bone_weights: np.ndarray,
    ) -> None:
        """Attach a Skin modifier and assign per-vertex weights (0-based indices into `bone_nodes`)."""

    @abstractmethod
    def read_skin_weights(
        self,
        mesh_node: Any,
    ) -> tuple[list[Any], list[list[tuple[int, float]]]] | None:
        """Return (bone_nodes, per_vertex_weights) where indices index `bone_nodes`, or None."""

    # --- Animation ----------------------------------------------------------

    @abstractmethod
    def get_frame_rate(self) -> float:
        """Scene FPS."""

    @abstractmethod
    def set_frame_rate(self, fps: float) -> None:
        """Set scene FPS."""

    @abstractmethod
    def get_animation_range(self) -> tuple[int, int]:
        """(start_frame, end_frame)."""

    @abstractmethod
    def set_animation_range(self, start: int, end: int) -> None:
        """Set timeline animation range."""

    @abstractmethod
    def get_current_frame(self) -> int:
        """Current slider frame."""

    @abstractmethod
    def set_current_frame(self, frame: int) -> None:
        """Set slider frame."""

    @abstractmethod
    def configure_linear_controllers(self, bone_node: Any) -> None:
        """Assign Linear_Position and Linear_Rotation controllers to a bone."""

    @abstractmethod
    def key_bone_world_transforms(
        self,
        bones_ordered: list[Any],
        world_mat4_by_frame: dict[int, list[np.ndarray]],
    ) -> None:
        """Key world transforms for `bones_ordered` (parent-before-child) at each frame."""

    @abstractmethod
    def sample_bone_world_transforms(
        self,
        bones_ordered: list[Any],
        frame_start: int,
        frame_end: int,
    ) -> np.ndarray:
        """Sample `(F, B, 4, 4)` float64 world transforms for `bones_ordered` across `[frame_start, frame_end]`."""

    # --- Materials ----------------------------------------------------------

    @abstractmethod
    def create_pbr_material(
        self,
        name: str,
        base_color_path: str | None = None,
        normal_path: str | None = None,
        material_map_path: str | None = None,
        gloss_path: str | None = None,
        specular_path: str | None = None,
        mask_path: str | None = None,
        alpha_mode: str = "OPAQUE",
    ) -> Any:
        """Create a 3ds Max PhysicalMaterial preview."""

    @abstractmethod
    def create_standard_material(
        self,
        name: str,
        base_color_path: str | None = None,
        normal_path: str | None = None,
        material_map_path: str | None = None,
        gloss_path: str | None = None,
        specular_path: str | None = None,
        mask_path: str | None = None,
        alpha_mode: str = "OPAQUE",
    ) -> Any:
        """Create a 3ds Max Standard (Legacy) preview material (Scanline)."""

    @abstractmethod
    def create_multi_sub_material(
        self,
        name: str,
        sub_materials: list[Any],
        sub_names: list[str] | None = None,
        material_ids: list[int] | None = None,
    ) -> Any:
        """Create a 3ds Max Multi/Sub-Object (Multimaterial) container."""

    @abstractmethod
    def get_active_renderer_name(self) -> str:
        """Return the active 3ds Max renderer class name (e.g. ``Default_Scanline_Renderer`` or ``Arnold``)."""

    def is_scanline_renderer(self) -> bool:
        """Return True when the active 3ds Max renderer is a Scanline renderer."""
        return "scanline" in self.get_active_renderer_name().lower()

    @abstractmethod
    def assign_material(self, mesh_node: Any, material: Any) -> None:
        """Assign material to mesh node."""

    # --- Scene units --------------------------------------------------------

    @abstractmethod
    def get_system_unit_info(self) -> tuple[str, float]:
        """Return `(unit_type, unit_scale)` matching 3ds Max `units.SystemType` / `SystemScale`."""

    def get_meters_to_scene_units(self) -> float:
        """Return how many scene units correspond to 1 game metre."""
        unit_type, unit_scale = self.get_system_unit_info()
        return math3d.meters_to_unit_factor(unit_type, unit_scale)

    def get_scene_units_to_meters(self) -> float:
        """Return how many game metres correspond to 1 scene unit."""
        unit_type, unit_scale = self.get_system_unit_info()
        return math3d.unit_to_meters_factor(unit_type, unit_scale)


class LiveMaxBackend(MaxSceneBackend):
    """Production backend driving Autodesk 3ds Max 2026 via `pymxs`."""

    def __init__(self) -> None:
        try:
            import pymxs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "pymxs is not available — LiveMaxBackend must run inside Autodesk 3ds Max 2026"
            ) from exc
        self._pymxs = pymxs
        self._rt = pymxs.runtime

    def _to_matrix3(self, mat4: np.ndarray):
        rt = self._rt
        r1, r2, r3, r4 = math3d.mat4_to_max_rows(mat4)
        return rt.Matrix3(rt.Point3(*r1), rt.Point3(*r2), rt.Point3(*r3), rt.Point3(*r4))

    def _from_matrix3(self, tm) -> np.ndarray:
        return math3d.max_rows_to_mat4(
            (float(tm.row1.x), float(tm.row1.y), float(tm.row1.z)),
            (float(tm.row2.x), float(tm.row2.y), float(tm.row2.z)),
            (float(tm.row3.x), float(tm.row3.y), float(tm.row3.z)),
            (float(tm.row4.x), float(tm.row4.y), float(tm.row4.z)),
        )

    @contextmanager
    def undo_block(self, label: str) -> Iterator[None]:
        with self._pymxs.undo(True, label):
            yield

    def redraw(self) -> None:
        self._rt.redrawViews()

    def get_selection(self) -> list[Any]:
        return list(self._rt.selection)

    def set_selection(self, nodes: list[Any]) -> None:
        if not nodes:
            self._rt.clearSelection()
        else:
            self._rt.select(nodes)

    def get_all_nodes(self) -> list[Any]:
        return list(self._rt.objects)

    def get_node_handle(self, node: Any) -> int:
        return int(node.inode.handle)

    def get_node_name(self, node: Any) -> str:
        return str(node.name)

    def set_node_name(self, node: Any, name: str) -> None:
        node.name = str(name)

    def get_node_parent(self, node: Any) -> Any | None:
        return node.parent

    def set_node_parent(self, node: Any, parent: Any | None, keep_world: bool = True) -> None:
        world = self.get_node_transform_mat4(node) if keep_world else None
        node.parent = parent
        if world is not None:
            self.set_node_transform_mat4(node, world)

    def get_node_children(self, node: Any) -> list[Any]:
        return list(node.children)

    def get_node_transform_mat4(self, node: Any) -> np.ndarray:
        return self._from_matrix3(node.transform)

    def set_node_transform_mat4(self, node: Any, mat4: np.ndarray) -> None:
        node.transform = self._to_matrix3(mat4)

    def set_node_hidden(self, node: Any, hidden: bool) -> None:
        node.isHidden = bool(hidden)

    def is_node_hidden(self, node: Any) -> bool:
        return bool(node.isHidden)

    def is_mesh_node(self, node: Any) -> bool:
        rt = self._rt
        if node is None:
            return False
        if self.is_bone_node(node):
            return False
        return bool(rt.superClassOf(node) == rt.GeometryClass or self.is_rope_node(node))

    def is_bone_node(self, node: Any) -> bool:
        rt = self._rt
        if node is None:
            return False
        return bool(rt.classOf(node) == rt.BoneGeometry)

    def is_rope_node(self, node: Any) -> bool:
        rt = self._rt
        if node is None:
            return False
        return bool(rt.superClassOf(node) == rt.shape)

    def delete_node(self, node: Any) -> None:
        self._rt.delete(node)

    def get_app_data(self, node: Any, slot: int) -> str | None:
        val = self._rt.getAppData(node, _APPDATA_BASE_ID + int(slot))
        if val is None:
            return None
        return str(val)

    def set_app_data(self, node: Any, slot: int, value: str) -> None:
        self._rt.setAppData(node, _APPDATA_BASE_ID + int(slot), str(value))

    def ensure_layer(
        self,
        name: str,
        visible: bool = True,
        parent_layer: str | None = None,
    ) -> Any:
        lm = self._rt.LayerManager
        layer = lm.getLayerFromName(name)
        if layer is None:
            layer = lm.newLayerFromName(name)
        if layer is not None:
            layer.on = bool(visible)
            if parent_layer and str(parent_layer).strip() and str(parent_layer).strip() != name:
                p_name = str(parent_layer).strip()
                p_layer = lm.getLayerFromName(p_name)
                if p_layer is None:
                    p_layer = lm.newLayerFromName(p_name)
                if p_layer is not None:
                    try:
                        layer.setParent(p_layer)
                    except (RuntimeError, AttributeError):
                        pass
        return layer

    def get_active_layer_name(self) -> str:
        try:
            lm = getattr(self._rt, "LayerManager", None)
            if lm is None:
                return ""
            cur = getattr(lm, "current", None)
            if cur is None:
                return ""
            return str(getattr(cur, "name", "") or "")
        except (RuntimeError, AttributeError, ValueError, TypeError):
            return ""

    def add_node_to_layer(self, layer_name: str, node: Any) -> None:
        layer = self.ensure_layer(layer_name)
        if layer is not None:
            layer.addNode(node)

    def set_layer_visible(self, layer_name: str, visible: bool) -> None:
        layer = self._rt.LayerManager.getLayerFromName(layer_name)
        if layer is not None:
            layer.on = bool(visible)

    def create_dummy(
        self,
        name: str,
        mat4: np.ndarray | None = None,
        parent: Any | None = None,
        size: float = 0.1,
    ) -> Any:
        rt = self._rt
        node = rt.Dummy(name=name, boxsize=rt.Point3(size, size, size))
        if parent is not None:
            node.parent = parent
        if mat4 is not None:
            self.set_node_transform_mat4(node, mat4)
        return node

    def create_point_helper(
        self,
        name: str,
        mat4: np.ndarray | None = None,
        parent: Any | None = None,
        size: float = 0.05,
    ) -> Any:
        rt = self._rt
        node = rt.Point(name=name, size=float(size), axistripod=True, cross=False)
        if parent is not None:
            node.parent = parent
        if mat4 is not None:
            self.set_node_transform_mat4(node, mat4)
        return node

    def create_bone(
        self,
        name: str,
        world_mat4: np.ndarray,
        length: float,
        parent: Any | None = None,
    ) -> Any:
        rt = self._rt
        start = world_mat4[:3, 3]
        x_dir = world_mat4[:3, 0]
        z_dir = world_mat4[:3, 2]
        end = start + x_dir * max(float(length), 1e-3)
        bone = rt.BoneSys.createBone(
            rt.Point3(float(start[0]), float(start[1]), float(start[2])),
            rt.Point3(float(end[0]), float(end[1]), float(end[2])),
            rt.Point3(float(z_dir[0]), float(z_dir[1]), float(z_dir[2])),
        )
        bone.name = name
        bone.length = max(float(length), 1e-3)
        bone.width = max(float(length) * 0.15, 0.01)
        bone.height = max(float(length) * 0.15, 0.01)
        if parent is not None:
            bone.parent = parent
        self.set_node_transform_mat4(bone, world_mat4)
        return bone

    def create_mesh_node(
        self,
        name: str,
        positions: np.ndarray,
        tris: np.ndarray,
        uv0: np.ndarray | None = None,
        uv1: np.ndarray | None = None,
        colours: np.ndarray | None = None,
        normals: np.ndarray | None = None,
        smoothing_groups: np.ndarray | None = None,
        apply_explicit_normals: bool = True,
        normals_per_loop: bool = False,
        import_as_editable_poly: bool = False,
        face_mat_ids: np.ndarray | None = None,
        world_mat4: np.ndarray | None = None,
        parent: Any | None = None,
    ) -> Any:
        rt = self._rt
        pos = np.asarray(positions, dtype=np.float32)
        faces = np.asarray(tris, dtype=np.int32).reshape(-1, 3)

        verts_mxs = [rt.Point3(float(p[0]), float(p[1]), float(p[2])) for p in pos]
        faces_mxs = [rt.Point3(int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1) for f in faces]
        node = rt.mesh(vertices=verts_mxs, faces=faces_mxs, name=name)

        # Ensure map channel slots up to 2 (0: RGB, 1: UV0, 2: UV1)
        nv = len(pos)
        nf = len(faces)
        rt.meshop.setNumMaps(node, 3, keep=False)

        def _set_uv_channel(channel: int, per_vertex_uv: np.ndarray) -> None:
            rt.meshop.setMapSupport(node, channel, True)
            rt.meshop.setNumMapVerts(node, channel, nv, keep=False)
            rt.meshop.setNumMapFaces(node, channel, nf, keep=False)
            for vi in range(nv):
                u, v = float(per_vertex_uv[vi, 0]), float(per_vertex_uv[vi, 1])
                rt.meshop.setMapVert(node, channel, vi + 1, rt.Point3(u, v, 0.0))
            for fi in range(nf):
                f = faces[fi]
                rt.meshop.setMapFace(
                    node, channel, fi + 1,
                    rt.Point3(int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1),
                )

        if uv0 is not None and nv > 0:
            _set_uv_channel(1, np.asarray(uv0, dtype=np.float32))
        if uv1 is not None and nv > 0:
            _set_uv_channel(2, np.asarray(uv1, dtype=np.float32))

        if colours is not None and nv > 0:
            col = np.clip(np.asarray(colours, dtype=np.float32), 0.0, 1.0)
            rt.meshop.setMapSupport(node, 0, True)
            rt.meshop.setNumMapVerts(node, 0, nv, keep=False)
            rt.meshop.setNumMapFaces(node, 0, nf, keep=False)
            for vi in range(nv):
                rt.meshop.setMapVert(
                    node, 0, vi + 1,
                    rt.Point3(float(col[vi, 0]), float(col[vi, 1]), float(col[vi, 2])),
                )
            for fi in range(nf):
                f = faces[fi]
                rt.meshop.setMapFace(
                    node, 0, fi + 1,
                    rt.Point3(int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1),
                )
            # Vertex alpha channel (-2)
            rt.meshop.setMapSupport(node, -2, True)
            rt.meshop.setNumMapVerts(node, -2, nv, keep=False)
            rt.meshop.setNumMapFaces(node, -2, nf, keep=False)
            for vi in range(nv):
                a = float(col[vi, 3])
                rt.meshop.setMapVert(node, -2, vi + 1, rt.Point3(a, a, a))
            for fi in range(nf):
                f = faces[fi]
                rt.meshop.setMapFace(
                    node, -2, fi + 1,
                    rt.Point3(int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1),
                )

        # Apply computed 32-bit 3ds Max smoothing groups and Material IDs before baking explicit normals
        if nf > 0:
            if smoothing_groups is not None and len(smoothing_groups) == nf:
                sg_arr = np.asarray(smoothing_groups, dtype=np.uint32).reshape(-1)
            else:
                sg_arr = smoothing.compute_smoothing_groups(
                    pos,
                    faces,
                    normals,
                    normals_per_loop=normals_per_loop,
                )
            set_sg = rt.setFaceSmoothGroup
            to_int32 = smoothing.sg_uint32_to_max_int32
            for fi in range(nf):
                set_sg(node, fi + 1, to_int32(int(sg_arr[fi])))
            if face_mat_ids is not None and len(face_mat_ids) == nf:
                mat_id_arr = np.asarray(face_mat_ids, dtype=np.int32).reshape(-1)
                set_mat_id = rt.setFaceMatID
                for fi in range(nf):
                    set_mat_id(node, fi + 1, max(1, int(mat_id_arr[fi])))
        rt.update(node)

        if apply_explicit_normals and normals is not None and nf > 0:
            self._apply_explicit_normals(
                node,
                faces,
                normals,
                nv=nv,
                normals_per_loop=normals_per_loop,
            )

        if import_as_editable_poly:
            rt.convertToPoly(node)
            rt.update(node)

        if parent is not None:
            node.parent = parent
        if world_mat4 is not None:
            self.set_node_transform_mat4(node, world_mat4)
        return node

    def _apply_set_normal_fallback(
        self,
        node: Any,
        faces: np.ndarray,
        unit_nrm: np.ndarray,
        valid_mask: np.ndarray,
        *,
        nv: int,
        is_per_loop: bool,
    ) -> None:
        """Fallback explicit normal write via ``rt.setNormal`` for headless/batch sessions."""
        rt = self._rt
        set_vtx_nrm = rt.setNormal
        pt3 = rt.Point3
        if not is_per_loop:
            for vi in range(nv):
                if valid_mask[vi]:
                    vec = unit_nrm[vi]
                    set_vtx_nrm(
                        node,
                        vi + 1,
                        pt3(float(vec[0]), float(vec[1]), float(vec[2])),
                    )
        else:
            nf = len(faces)
            acc = np.zeros((nv, 3), dtype=np.float64)
            counts = np.zeros((nv,), dtype=np.int32)
            for fi in range(nf):
                for ci in range(3):
                    li = fi * 3 + ci
                    if valid_mask[li]:
                        vi = int(faces[fi, ci])
                        acc[vi] += unit_nrm[li]
                        counts[vi] += 1
            for vi in range(nv):
                if counts[vi] > 0:
                    vec = acc[vi]
                    nlen = float(np.linalg.norm(vec))
                    if nlen > 1e-6:
                        vec = vec / nlen
                        set_vtx_nrm(
                            node,
                            vi + 1,
                            pt3(float(vec[0]), float(vec[1]), float(vec[2])),
                        )
        rt.update(node)

    def _apply_explicit_normals(
        self,
        node: Any,
        faces: np.ndarray,
        normals: np.ndarray,
        *,
        nv: int,
        normals_per_loop: bool = False,
    ) -> None:
        """Bake sanitized explicit normals onto ``node`` using ``Edit_Normals``."""
        rt = self._rt
        nf = len(faces)
        if nf <= 0:
            return
        nrm = np.asarray(normals, dtype=np.float32)
        if nrm.ndim != 2 or nrm.shape[1] != 3 or len(nrm) == 0:
            return

        if normals_per_loop and nrm.shape[0] == nf * 3:
            is_per_loop = True
        elif nrm.shape[0] == nv:
            is_per_loop = False
        elif nrm.shape[0] == nf * 3:
            is_per_loop = True
        else:
            return

        finite = np.isfinite(nrm).all(axis=1)
        safe = np.where(finite[:, None], nrm.astype(np.float64), 0.0)
        lens = np.linalg.norm(safe, axis=1)
        valid_mask = finite & (lens > 1e-6)
        if not np.any(valid_mask):
            return
        denom = np.where(valid_mask, lens, 1.0)[:, None]
        unit_nrm = np.where(valid_mask[:, None], safe / denom, 0.0).astype(np.float32)
        all_valid = bool(np.all(valid_mask))

        prev_sel = list(rt.selection)
        prev_mode = (
            rt.getCommandPanelTaskMode() if hasattr(rt, "getCommandPanelTaskMode") else None
        )
        en = None
        try:
            if hasattr(rt, "setCommandPanelTaskMode"):
                try:
                    rt.setCommandPanelTaskMode(rt.Name("modify"))
                except (RuntimeError, AttributeError):
                    pass
            rt.select(node)
            en = rt.Edit_Normals()
            try:
                rt.modPanel.addModToSelection(en)
            except (RuntimeError, AttributeError):
                rt.addModifier(node, en)
                rt.modPanel.setCurrentObject(en)

            num_normals = int(en.GetNumNormals(node=node))
            if num_normals <= 0:
                en.RebuildNormals(node=node)
                num_normals = int(en.GetNumNormals(node=node))

            if num_normals <= 0:
                try:
                    rt.deleteModifier(node, en)
                except (RuntimeError, AttributeError):
                    pass
                self._apply_set_normal_fallback(
                    node, faces, unit_nrm, valid_mask, nv=nv, is_per_loop=is_per_loop
                )
                return

            if is_per_loop:
                all_nids = rt.execute(f"#{{1..{num_normals}}}")
                en.Break(selection=all_nids, node=node)
                num_normals = int(en.GetNumNormals(node=node))

            if all_valid and num_normals > 0:
                all_nids = rt.execute(f"#{{1..{num_normals}}}")
                en.Specify(selection=all_nids, node=node)
                en.MakeExplicit(selection=all_nids, node=node)

            get_nid = en.GetNormalID
            set_spec = en.SetFaceNormalSpecified
            set_exp = en.SetNormalExplicit
            set_nrm = en.SetNormal
            pt3 = rt.Point3

            written_nids: set[int] = set()
            for fi in range(nf):
                f1 = fi + 1
                for ci in range(3):
                    c1 = ci + 1
                    idx = fi * 3 + ci if is_per_loop else int(faces[fi, ci])
                    if not valid_mask[idx]:
                        set_spec(f1, c1, specified=False, node=node)
                        continue
                    set_spec(f1, c1, specified=True, node=node)
                    nid = int(get_nid(f1, c1, node=node))
                    if nid > 0 and nid not in written_nids:
                        vec = unit_nrm[idx]
                        set_nrm(
                            nid,
                            pt3(float(vec[0]), float(vec[1]), float(vec[2])),
                            node=node,
                        )
                        set_exp(nid, explicit=True, node=node)
                        written_nids.add(nid)

            try:
                rt.collapseStack(node)
            except (RuntimeError, AttributeError):
                rt.convertToMesh(node)
            rt.update(node)
        finally:
            if prev_mode is not None and hasattr(rt, "setCommandPanelTaskMode"):
                try:
                    rt.setCommandPanelTaskMode(prev_mode)
                except (RuntimeError, AttributeError):
                    pass
            self.set_selection(prev_sel)

    def extract_mesh_snapshot(
        self,
        node: Any,
        decimate_ratio: float = 1.0,
        apply_modifiers: bool = True,
    ) -> dict[str, Any] | None:
        rt = self._rt
        world_mat4 = self.get_node_transform_mat4(node)
        parent = node.parent
        if parent is not None:
            local_mat4 = np.linalg.inv(self.get_node_transform_mat4(parent)) @ world_mat4
        else:
            local_mat4 = world_mat4.copy()

        disabled_skins = []
        temp_opt = None
        if apply_modifiers or decimate_ratio < 1.0:
            for mod in list(node.modifiers):
                if rt.classOf(mod) == rt.Skin and mod.enabled:
                    mod.enabled = False
                    disabled_skins.append(mod)
        if decimate_ratio < 1.0:
            temp_opt = rt.ProOptimizer()
            temp_opt.VertexPercent = max(1.0, float(decimate_ratio) * 100.0)
            temp_opt.KeepUV = True
            temp_opt.KeepNormals = True
            temp_opt.KeepVC = True
            rt.addModifier(node, temp_opt)
            temp_opt.Calculate = True

        snap = None
        tmp_node = None
        try:
            snap = rt.snapshotAsMesh(node)
            nv = int(rt.getNumVerts(snap))
            nf = int(rt.getNumFaces(snap))
            if nf == 0 or nv == 0:
                return None

            positions = np.empty((nv, 3), dtype=np.float32)
            for vi in range(nv):
                p = rt.getVert(snap, vi + 1)
                positions[vi] = (float(p.x), float(p.y), float(p.z))

            tris = np.empty((nf, 3), dtype=np.int32)
            for fi in range(nf):
                f = rt.getFace(snap, fi + 1)
                tris[fi] = (int(f.x) - 1, int(f.y) - 1, int(f.z) - 1)

            loop_vidx = tris.ravel().astype(np.int32)
            tri_loops = np.arange(nf * 3, dtype=np.int32)

            def _read_map(channel: int, dims: int) -> np.ndarray | None:
                if not rt.meshop.getMapSupport(snap, channel):
                    return None
                nmv = int(rt.meshop.getNumMapVerts(snap, channel))
                if nmv <= 0:
                    return None
                mverts = np.empty((nmv, dims), dtype=np.float32)
                for mvi in range(nmv):
                    mv = rt.meshop.getMapVert(snap, channel, mvi + 1)
                    if dims == 2:
                        mverts[mvi] = (float(mv.x), float(mv.y))
                    else:
                        mverts[mvi] = (float(mv.x), float(mv.y), float(mv.z))
                out = np.empty((nf * 3, dims), dtype=np.float32)
                for fi in range(nf):
                    mf = rt.meshop.getMapFace(snap, channel, fi + 1)
                    out[fi * 3 + 0] = mverts[int(mf.x) - 1]
                    out[fi * 3 + 1] = mverts[int(mf.y) - 1]
                    out[fi * 3 + 2] = mverts[int(mf.z) - 1]
                return out

            uv0 = _read_map(1, 2)
            uv1 = _read_map(2, 2)
            rgb = _read_map(0, 3)
            alpha_map = _read_map(-2, 3)
            colours = None
            if rgb is not None or alpha_map is not None:
                colours = np.ones((nf * 3, 4), dtype=np.float32)
                if rgb is not None:
                    colours[:, :3] = np.clip(rgb, 0.0, 1.0)
                if alpha_map is not None:
                    colours[:, 3] = np.clip(alpha_map[:, 0], 0.0, 1.0)

            # Read explicit/corner normals via temporary mesh copy + Edit_Normals
            normals = np.zeros((nf * 3, 3), dtype=np.float32)
            prev_sel = list(rt.selection)
            prev_mode = (
                rt.getCommandPanelTaskMode() if hasattr(rt, "getCommandPanelTaskMode") else None
            )
            try:
                tmp_node = rt.Editable_Mesh()
                tmp_node.mesh = snap
                if hasattr(rt, "setCommandPanelTaskMode"):
                    try:
                        rt.setCommandPanelTaskMode(rt.Name("modify"))
                    except (RuntimeError, AttributeError):
                        pass
                rt.select(tmp_node)
                en = rt.Edit_Normals()
                try:
                    rt.modPanel.addModToSelection(en)
                except (RuntimeError, AttributeError):
                    rt.addModifier(tmp_node, en)
                    rt.modPanel.setCurrentObject(en)

                num_normals = int(en.GetNumNormals(node=tmp_node))
                if num_normals <= 0:
                    en.RebuildNormals(node=tmp_node)
                    num_normals = int(en.GetNumNormals(node=tmp_node))
                if num_normals <= 0:
                    raise RuntimeError("Edit_Normals produced 0 normals")

                get_nid = en.GetNormalID
                get_nrm = en.GetNormal
                get_vtx_nrm = rt.getNormal
                for fi in range(nf):
                    f1 = fi + 1
                    for ci in range(3):
                        nid = int(get_nid(f1, ci + 1, node=tmp_node))
                        vec = get_nrm(nid, node=tmp_node) if nid > 0 else None
                        if vec is None:
                            vec = get_vtx_nrm(snap, int(tris[fi, ci]) + 1)
                        normals[fi * 3 + ci] = (float(vec.x), float(vec.y), float(vec.z))
            except (RuntimeError, AttributeError, ValueError):
                # Fallback to per-vertex normals on snap
                get_vtx_nrm = rt.getNormal
                for fi in range(nf):
                    for ci in range(3):
                        vec = get_vtx_nrm(snap, int(tris[fi, ci]) + 1)
                        normals[fi * 3 + ci] = (float(vec.x), float(vec.y), float(vec.z))
            finally:
                if tmp_node is not None and rt.isValidNode(tmp_node):
                    rt.delete(tmp_node)
                if prev_mode is not None and hasattr(rt, "setCommandPanelTaskMode"):
                    try:
                        rt.setCommandPanelTaskMode(prev_mode)
                    except (RuntimeError, AttributeError):
                        pass
                self.set_selection(prev_sel)

            return {
                "positions": positions,
                "tris": tris,
                "loop_vidx": loop_vidx,
                "tri_loops": tri_loops,
                "normals": normals,
                "uv0": uv0,
                "uv1": uv1,
                "colours": colours,
                "world_mat4": world_mat4,
                "local_mat4": local_mat4,
            }
        finally:
            if snap is not None:
                rt.delete(snap)
            if temp_opt is not None:
                rt.deleteModifier(node, temp_opt)
            for mod in disabled_skins:
                mod.enabled = True

    def get_mesh_vertex_count(self, node: Any) -> int:
        rt = self._rt
        if self.is_rope_node(node):
            return int(rt.numKnots(node, 1)) if int(rt.numSplines(node)) > 0 else 0
        snap = rt.snapshotAsMesh(node)
        try:
            return int(rt.getNumVerts(snap))
        finally:
            rt.delete(snap)

    def create_rope_node(
        self,
        name: str,
        positions: np.ndarray,
        edges: np.ndarray,
        radius: float,
        world_mat4: np.ndarray | None = None,
        parent: Any | None = None,
    ) -> Any:
        rt = self._rt
        pos = np.asarray(positions, dtype=np.float32)
        sp = rt.SplineShape(name=name)
        idx = int(rt.addNewSpline(sp))
        for p in pos:
            rt.addKnot(
                sp, idx, rt.Name("corner"), rt.Name("line"),
                rt.Point3(float(p[0]), float(p[1]), float(p[2])),
            )
        rt.updateShape(sp)
        sp.render_renderable = True
        sp.render_displayRenderMesh = True
        sp.render_thickness = max(float(radius) * 2.0, 1e-4)
        sp.render_sides = 12
        if parent is not None:
            sp.parent = parent
        if world_mat4 is not None:
            self.set_node_transform_mat4(sp, world_mat4)
        return sp

    def extract_rope_chain(self, node: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        rt = self._rt
        if not self.is_rope_node(node) or int(rt.numSplines(node)) == 0:
            return None
        nk = int(rt.numKnots(node, 1))
        if nk < 2:
            return None
        world_mat4 = self.get_node_transform_mat4(node)
        inv_world = np.linalg.inv(world_mat4)
        pos = np.empty((nk, 3), dtype=np.float32)
        for ki in range(nk):
            pt = rt.getKnotPoint(node, 1, ki + 1)
            local_pt = (inv_world @ np.array([float(pt.x), float(pt.y), float(pt.z), 1.0]))[:3]
            pos[ki] = local_pt.astype(np.float32)
        edges = np.column_stack(
            [np.arange(0, nk - 1, dtype=np.int32), np.arange(1, nk, dtype=np.int32)]
        )
        return pos, edges, world_mat4

    def apply_skin_weights(
        self,
        mesh_node: Any,
        bone_nodes: list[Any],
        bone_indices: np.ndarray,
        bone_weights: np.ndarray,
    ) -> None:
        rt = self._rt
        if not bone_nodes:
            return
        idx_arr = np.asarray(bone_indices, dtype=np.int32)
        wgt_arr = np.asarray(bone_weights, dtype=np.float32)
        prev_sel = list(rt.selection)
        skin = None
        for mod in list(mesh_node.modifiers):
            if rt.classOf(mod) == rt.Skin:
                skin = mod
                break
        if skin is None:
            skin = rt.Skin()
            rt.addModifier(mesh_node, skin)
        skin.bone_Limit = max(int(idx_arr.shape[1]) if idx_arr.ndim == 2 else 4, 4)

        try:
            rt.select(mesh_node)
            rt.setCommandPanelTaskMode(rt.Name("modify"))
            rt.modPanel.setCurrentObject(skin)
            existing_count = int(rt.skinOps.GetNumberBones(skin))
            existing_names = {
                str(rt.skinOps.GetBoneName(skin, i, 0)): i
                for i in range(1, existing_count + 1)
            }
            local_to_skin_id: dict[int, int] = {}
            pending_adds = [
                (local_i, bnode)
                for local_i, bnode in enumerate(bone_nodes)
                if self.get_node_name(bnode) not in existing_names
            ]
            for pos_idx, (local_i, bnode) in enumerate(pending_adds):
                upd = 1 if pos_idx == len(pending_adds) - 1 else 0
                rt.skinOps.addBone(skin, bnode, upd)
            nb = int(rt.skinOps.GetNumberBones(skin))
            skin_name_map = {
                str(rt.skinOps.GetBoneName(skin, i, 0)): i
                for i in range(1, nb + 1)
            }
            for local_i, bnode in enumerate(bone_nodes):
                bname = self.get_node_name(bnode)
                if bname in skin_name_map:
                    local_to_skin_id[local_i] = skin_name_map[bname]

            nv = min(len(idx_arr), self.get_mesh_vertex_count(mesh_node))
            for vi in range(nv):
                per_vert: dict[int, float] = {}
                for b_local, w in zip(idx_arr[vi], wgt_arr[vi]):
                    wf = float(w)
                    bi = int(b_local)
                    if wf > 0.0 and bi in local_to_skin_id:
                        sid = local_to_skin_id[bi]
                        per_vert[sid] = per_vert.get(sid, 0.0) + wf
                if not per_vert:
                    continue
                b_ids = rt.Array(*[int(k) for k in per_vert])
                w_vals = rt.Array(*[float(v) for v in per_vert.values()])
                rt.skinOps.ReplaceVertexWeights(skin, vi + 1, b_ids, w_vals)
        finally:
            self.set_selection(prev_sel)

    def read_skin_weights(
        self,
        mesh_node: Any,
    ) -> tuple[list[Any], list[list[tuple[int, float]]]] | None:
        rt = self._rt
        skin = None
        for mod in list(mesh_node.modifiers):
            if rt.classOf(mod) == rt.Skin:
                skin = mod
                break
        if skin is None:
            return None

        prev_sel = list(rt.selection)
        try:
            rt.select(mesh_node)
            rt.setCommandPanelTaskMode(rt.Name("modify"))
            rt.modPanel.setCurrentObject(skin)
            nb = int(rt.skinOps.GetNumberBones(skin))
            bone_nodes: list[Any] = []
            skin_id_to_local: dict[int, int] = {}
            for sid in range(1, nb + 1):
                bnode = None
                if hasattr(rt.skinOps, "GetBoneNode"):
                    bnode = rt.skinOps.GetBoneNode(skin, sid)
                if bnode is None:
                    bname = str(rt.skinOps.GetBoneName(skin, sid, 0))
                    bnode = rt.getNodeByName(bname)
                if bnode is not None:
                    skin_id_to_local[sid] = len(bone_nodes)
                    bone_nodes.append(bnode)

            nv = int(rt.skinOps.GetNumberVertices(skin))
            weights_out: list[list[tuple[int, float]]] = []
            for vi in range(nv):
                wc = int(rt.skinOps.GetVertexWeightCount(skin, vi + 1))
                infl: list[tuple[int, float]] = []
                for wi in range(1, wc + 1):
                    sid = int(rt.skinOps.GetVertexWeightBoneID(skin, vi + 1, wi))
                    wval = float(rt.skinOps.GetVertexWeight(skin, vi + 1, wi))
                    if wval > 0.0 and sid in skin_id_to_local:
                        infl.append((skin_id_to_local[sid], wval))
                weights_out.append(infl)
            return bone_nodes, weights_out
        finally:
            self.set_selection(prev_sel)

    def get_frame_rate(self) -> float:
        return float(self._rt.frameRate)

    def set_frame_rate(self, fps: float) -> None:
        if fps > 0:
            self._rt.frameRate = max(1, round(fps))

    def get_animation_range(self) -> tuple[int, int]:
        iv = self._rt.animationRange
        return int(iv.start.frame), int(iv.end.frame)

    def set_animation_range(self, start: int, end: int) -> None:
        rt = self._rt
        rt.animationRange = rt.interval(int(start), max(int(start), int(end)))

    def get_current_frame(self) -> int:
        return int(self._rt.sliderTime.frame)

    def set_current_frame(self, frame: int) -> None:
        self._rt.sliderTime = int(frame)

    def configure_linear_controllers(self, bone_node: Any) -> None:
        rt = self._rt
        bone_node.pos.controller = rt.Linear_Position()
        bone_node.rotation.controller = rt.Linear_Rotation()

    def key_bone_world_transforms(
        self,
        bones_ordered: list[Any],
        world_mat4_by_frame: dict[int, list[np.ndarray]],
    ) -> None:
        pymxs = self._pymxs
        with pymxs.animate(True):
            for frame, matrices in sorted(world_mat4_by_frame.items()):
                with pymxs.attime(int(frame)):
                    for bone, mat4 in zip(bones_ordered, matrices):
                        self.set_node_transform_mat4(bone, mat4)

    def sample_bone_world_transforms(
        self,
        bones_ordered: list[Any],
        frame_start: int,
        frame_end: int,
    ) -> np.ndarray:
        pymxs = self._pymxs
        num_frames = frame_end - frame_start + 1
        num_bones = len(bones_ordered)
        out = np.zeros((num_frames, num_bones, 4, 4), dtype=np.float64)
        for fi, frame in enumerate(range(frame_start, frame_end + 1)):
            with pymxs.attime(int(frame)):
                for bi, bone in enumerate(bones_ordered):
                    out[fi, bi] = self.get_node_transform_mat4(bone)
        return out

    def _make_bitmap(self, path: str | None) -> Any | None:
        if not path:
            return None
        try:
            return self._rt.BitmapTexture(filename=str(path))
        except (RuntimeError, OSError, ValueError):
            return None

    def get_active_renderer_name(self) -> str:
        rt = self._rt
        try:
            renderers = getattr(rt, "renderers", None)
            cur = None
            if renderers is not None:
                cur = getattr(renderers, "current", None)
                if cur is None:
                    cur = getattr(renderers, "production", None)
            if cur is None:
                return ""
            try:
                return str(rt.classOf(cur))
            except (RuntimeError, AttributeError, ValueError, TypeError):
                return str(cur)
        except (RuntimeError, AttributeError, ValueError, TypeError):
            return ""

    def create_pbr_material(
        self,
        name: str,
        base_color_path: str | None = None,
        normal_path: str | None = None,
        material_map_path: str | None = None,
        gloss_path: str | None = None,
        specular_path: str | None = None,
        mask_path: str | None = None,
        alpha_mode: str = "OPAQUE",
    ) -> Any:
        _ = mask_path
        rt = self._rt
        mat = rt.PhysicalMaterial(name=name)

        base_tex = self._make_bitmap(base_color_path)
        if base_tex is not None:
            mat.base_color_map = base_tex
            if alpha_mode == "TRANSPARENT":
                alpha_tex = self._make_bitmap(base_color_path)
                if alpha_tex is not None:
                    alpha_tex.monoOutput = 1  # Alpha channel
                    mat.cutout_map = alpha_tex

        if normal_path:
            n_tex = self._make_bitmap(normal_path)
            if n_tex is not None:
                nb = rt.Normal_Bump(normal_map=n_tex)
                mat.bump_map = nb
                mat.bump_map_amt = 1.0

        if material_map_path:
            # MaterialMap stores metalness in R, roughness in G
            m_tex = self._make_bitmap(material_map_path)
            r_tex = self._make_bitmap(material_map_path)
            if m_tex is not None:
                mat.metalness_map = m_tex
            if r_tex is not None:
                mat.roughness_map = r_tex
        elif gloss_path:
            g_tex = self._make_bitmap(gloss_path)
            if g_tex is not None:
                mat.roughness_map = g_tex
                mat.roughness_inv = True

        if specular_path and hasattr(mat, "refl_color_map"):
            s_tex = self._make_bitmap(specular_path)
            if s_tex is not None:
                mat.refl_color_map = s_tex

        try:
            rt.showTextureMap(mat, True)
        except (RuntimeError, AttributeError) as exc:
            _LOG.debug("showTextureMap ignored: %s", exc)
        return mat

    def create_standard_material(
        self,
        name: str,
        base_color_path: str | None = None,
        normal_path: str | None = None,
        material_map_path: str | None = None,
        gloss_path: str | None = None,
        specular_path: str | None = None,
        mask_path: str | None = None,
        alpha_mode: str = "OPAQUE",
    ) -> Any:
        _ = material_map_path, mask_path
        rt = self._rt
        std_cls = (
            getattr(rt, "Standardmaterial", None)
            or getattr(rt, "StandardMaterial", None)
            or rt.Standard
        )
        mat = std_cls(name=name)

        base_tex = self._make_bitmap(base_color_path)
        if base_tex is not None:
            mat.diffuseMap = base_tex
            mat.diffuseMapEnable = True
            if alpha_mode == "TRANSPARENT":
                alpha_tex = self._make_bitmap(base_color_path)
                if alpha_tex is not None:
                    alpha_tex.monoOutput = 1  # Alpha channel
                    alpha_tex.rgbOutput = 0
                    mat.opacityMap = alpha_tex
                    mat.opacityMapEnable = True
                    mat.twoSided = True

        if normal_path:
            n_tex = self._make_bitmap(normal_path)
            if n_tex is not None:
                nb = rt.Normal_Bump(normal_map=n_tex)
                mat.bumpMap = nb
                mat.bumpMapEnable = True
                mat.bumpMapAmount = 100.0

        if specular_path:
            s_tex = self._make_bitmap(specular_path)
            if s_tex is not None:
                mat.specularMap = s_tex
                mat.specularMapEnable = True

        if gloss_path:
            g_tex = self._make_bitmap(gloss_path)
            if g_tex is not None:
                mat.glossinessMap = g_tex
                mat.glossinessMapEnable = True

        try:
            mat.showInViewport = True
        except (RuntimeError, AttributeError):
            pass
        try:
            rt.showTextureMap(mat, True)
        except (RuntimeError, AttributeError) as exc:
            _LOG.debug("showTextureMap ignored: %s", exc)
        return mat

    def create_multi_sub_material(
        self,
        name: str,
        sub_materials: list[Any],
        sub_names: list[str] | None = None,
        material_ids: list[int] | None = None,
    ) -> Any:
        rt = self._rt
        n = max(1, len(sub_materials))
        multi_cls = (
            getattr(rt, "Multimaterial", None)
            or getattr(rt, "MultiMaterial", None)
        )
        if multi_cls is None:
            raise RuntimeError("Multimaterial class is unavailable in MAXScript runtime")
        mat = multi_cls(numsubs=n, name=name)
        mat.numsubs = n
        for i, sub_mat in enumerate(sub_materials):
            mat.materialList[i] = sub_mat
            if sub_names is not None and i < len(sub_names):
                mat.names[i] = str(sub_names[i])
            mid = (
                int(material_ids[i])
                if (material_ids is not None and i < len(material_ids))
                else (i + 1)
            )
            mat.materialIDList[i] = mid
            if hasattr(mat, "mapEnabled"):
                try:
                    mat.mapEnabled[i] = True
                except (RuntimeError, AttributeError, IndexError, TypeError):
                    pass
        try:
            rt.showTextureMap(mat, True)
        except (RuntimeError, AttributeError) as exc:
            _LOG.debug("showTextureMap ignored on Multimaterial: %s", exc)
        return mat

    def assign_material(self, mesh_node: Any, material: Any) -> None:
        mesh_node.material = material

    def get_system_unit_info(self) -> tuple[str, float]:
        rt = self._rt
        try:
            raw_type = str(rt.units.SystemType).strip().lstrip("#").lower()
            raw_scale = float(rt.units.SystemScale)
            if raw_scale <= 0.0:
                raw_scale = 1.0
            math3d.unit_to_meters_factor(raw_type, raw_scale)
            return raw_type, raw_scale
        except (RuntimeError, AttributeError, ValueError, TypeError) as exc:
            _LOG.debug("Failed to query 3ds Max system units (%s); defaulting to meters", exc)
            return "meters", 1.0


def get_default_backend() -> LiveMaxBackend:
    """Return a LiveMaxBackend connected to the active 3ds Max session."""
    return LiveMaxBackend()
