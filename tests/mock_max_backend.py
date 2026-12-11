"""In-memory MockMaxBackend implementing MaxSceneBackend for fast Linux testing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from max_rmv2 import math3d, smoothing
from max_rmv2.max_backend import MaxSceneBackend


@dataclass
class MockNode:
    handle: int
    name: str
    kind: str  # "DUMMY" | "POINT" | "BONE" | "MESH" | "ROPE"
    parent: MockNode | None = None
    children: list[MockNode] = field(default_factory=list)
    local_mat4: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    hidden: bool = False
    app_data: dict[int, str] = field(default_factory=dict)
    layer_name: str = ""
    material: Any = None
    size: float = 0.1
    bone_length: float = 0.1
    linear_controllers: bool = False
    keys: dict[int, np.ndarray] = field(default_factory=dict)

    # Mesh data
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int32))
    uv0: np.ndarray | None = None
    uv1: np.ndarray | None = None
    colours: np.ndarray | None = None
    normals: np.ndarray | None = None
    smoothing_groups: np.ndarray | None = None
    explicit_normals_applied: bool = False
    normals_per_loop: bool = False
    mesh_type: str = "EDITABLE_MESH"
    face_mat_ids: np.ndarray | None = None

    # Rope data
    rope_positions: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float32)
    )
    rope_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int32))
    rope_radius: float = 0.01

    # Skin data: (bone_nodes, per_vertex_[(local_bone_idx, weight)])
    skin: tuple[list[MockNode], list[list[tuple[int, float]]]] | None = None


class MockMaxBackend(MaxSceneBackend):
    """Pure-Python/NumPy mock 3ds Max scene graph implementing all MaxSceneBackend ops."""

    def __init__(
        self,
        system_unit_type: str = "meters",
        system_unit_scale: float = 1.0,
        renderer_name: str = "Arnold",
    ) -> None:
        self._next_handle = 1
        self._nodes: list[MockNode] = []
        self._selection: list[MockNode] = []
        self.active_layer_name: str = "0"
        self.layers: dict[str, dict[str, Any]] = {
            "0": {"name": "0", "visible": True, "parent": None, "nodes": []}
        }
        self.created_materials: list[dict[str, Any]] = []
        self.frame_rate: float = 20.0
        self.anim_range: tuple[int, int] = (0, 100)
        self.current_frame: int = 0
        self.redraw_count: int = 0
        self.system_unit_type: str = str(system_unit_type)
        self.system_unit_scale: float = float(system_unit_scale)
        self.renderer_name: str = str(renderer_name)

    def get_active_renderer_name(self) -> str:
        return self.renderer_name

    def get_system_unit_info(self) -> tuple[str, float]:
        return self.system_unit_type, float(self.system_unit_scale)

    def _new_handle(self) -> int:
        h = self._next_handle
        self._next_handle += 1
        return h

    def _attach_node(
        self,
        node: MockNode,
        parent: MockNode | None,
        world_mat4: np.ndarray | None,
    ) -> None:
        self._nodes.append(node)
        if self.active_layer_name:
            self.add_node_to_layer(self.active_layer_name, node)
        if parent is not None:
            node.parent = parent
            parent.children.append(node)
        if world_mat4 is not None:
            self.set_node_transform_mat4(node, world_mat4)

    @contextmanager
    def undo_block(self, label: str) -> Iterator[None]:
        _ = label
        yield

    def redraw(self) -> None:
        self.redraw_count += 1

    # --- Node & hierarchy queries -------------------------------------------

    def get_selection(self) -> list[Any]:
        return list(self._selection)

    def set_selection(self, nodes: list[Any]) -> None:
        self._selection = list(nodes)

    def get_all_nodes(self) -> list[Any]:
        return list(self._nodes)

    def get_node_handle(self, node: Any) -> int:
        return int(node.handle)

    def get_node_name(self, node: Any) -> str:
        return str(node.name)

    def set_node_name(self, node: Any, name: str) -> None:
        node.name = str(name)

    def get_node_parent(self, node: Any) -> Any | None:
        return node.parent

    def set_node_parent(
        self, node: Any, parent: Any | None, keep_world: bool = True
    ) -> None:
        world = self.get_node_transform_mat4(node) if keep_world else None
        if node.parent is not None and node in node.parent.children:
            node.parent.children.remove(node)
        node.parent = parent
        if parent is not None and node not in parent.children:
            parent.children.append(node)
        if world is not None:
            self.set_node_transform_mat4(node, world)

    def get_node_children(self, node: Any) -> list[Any]:
        return list(node.children)

    def get_node_transform_mat4(self, node: Any) -> np.ndarray:
        if node.parent is None:
            return node.local_mat4.copy()
        return self.get_node_transform_mat4(node.parent) @ node.local_mat4

    def set_node_transform_mat4(self, node: Any, mat4: np.ndarray) -> None:
        # Exercise 3ds Max row-vector round-trip on every transform write
        rows = math3d.mat4_to_max_rows(mat4)
        world = math3d.max_rows_to_mat4(*rows)
        if node.parent is not None:
            parent_world = self.get_node_transform_mat4(node.parent)
            node.local_mat4 = np.linalg.inv(parent_world) @ world
        else:
            node.local_mat4 = world

    def set_node_hidden(self, node: Any, hidden: bool) -> None:
        node.hidden = bool(hidden)

    def is_node_hidden(self, node: Any) -> bool:
        return bool(node.hidden)

    def is_mesh_node(self, node: Any) -> bool:
        return isinstance(node, MockNode) and node.kind in ("MESH", "ROPE")

    def is_bone_node(self, node: Any) -> bool:
        return isinstance(node, MockNode) and node.kind == "BONE"

    def is_rope_node(self, node: Any) -> bool:
        return isinstance(node, MockNode) and node.kind == "ROPE"

    def delete_node(self, node: Any) -> None:
        if node.parent is not None and node in node.parent.children:
            node.parent.children.remove(node)
        for child in list(node.children):
            child.parent = None
        if node in self._nodes:
            self._nodes.remove(node)
        if node in self._selection:
            self._selection.remove(node)
        for layer in self.layers.values():
            if node in layer["nodes"]:
                layer["nodes"].remove(node)

    # --- AppData metadata ---------------------------------------------------

    def get_app_data(self, node: Any, slot: int) -> str | None:
        val = node.app_data.get(int(slot))
        return val if val else None

    def set_app_data(self, node: Any, slot: int, value: str) -> None:
        node.app_data[int(slot)] = str(value)

    # --- Scene layers -------------------------------------------------------

    def ensure_layer(
        self,
        name: str,
        visible: bool = True,
        parent_layer: str | None = None,
    ) -> Any:
        parent_name = str(parent_layer).strip() if parent_layer else None
        if parent_name == name:
            parent_name = None
        if parent_name and parent_name not in self.layers:
            self.ensure_layer(parent_name, visible=True)
        layer = self.layers.get(name)
        if layer is None:
            layer = {"name": name, "visible": bool(visible), "parent": parent_name, "nodes": []}
            self.layers[name] = layer
        else:
            layer["visible"] = bool(visible)
            if parent_name is not None:
                layer["parent"] = parent_name
        return layer

    def get_active_layer_name(self) -> str:
        return self.active_layer_name

    def set_active_layer(self, name: str) -> None:
        layer_name = str(name)
        if layer_name and layer_name not in self.layers:
            self.ensure_layer(layer_name, visible=True)
        self.active_layer_name = layer_name

    def add_node_to_layer(self, layer_name: str, node: Any) -> None:
        layer = self.layers.get(layer_name)
        if layer is None:
            layer = self.ensure_layer(layer_name, visible=True)
        for other in self.layers.values():
            if node in other["nodes"]:
                other["nodes"].remove(node)
        layer["nodes"].append(node)
        node.layer_name = layer_name

    def set_layer_visible(self, layer_name: str, visible: bool) -> None:
        layer = self.layers.get(layer_name)
        if layer is not None:
            layer["visible"] = bool(visible)

    # --- Helpers & bones ----------------------------------------------------

    def create_dummy(
        self,
        name: str,
        mat4: np.ndarray | None = None,
        parent: Any | None = None,
        size: float = 0.1,
    ) -> Any:
        node = MockNode(handle=self._new_handle(), name=name, kind="DUMMY", size=float(size))
        self._attach_node(node, parent, mat4)
        return node

    def create_point_helper(
        self,
        name: str,
        mat4: np.ndarray | None = None,
        parent: Any | None = None,
        size: float = 0.05,
    ) -> Any:
        node = MockNode(handle=self._new_handle(), name=name, kind="POINT", size=float(size))
        self._attach_node(node, parent, mat4)
        return node

    def create_bone(
        self,
        name: str,
        world_mat4: np.ndarray,
        length: float,
        parent: Any | None = None,
    ) -> Any:
        node = MockNode(
            handle=self._new_handle(),
            name=name,
            kind="BONE",
            bone_length=max(float(length), 1e-3),
        )
        self._attach_node(node, parent, world_mat4)
        return node

    # --- Mesh & rope creation / extraction ----------------------------------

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
        pos = np.asarray(positions, dtype=np.float32).reshape(-1, 3).copy()
        faces = np.asarray(tris, dtype=np.int32).reshape(-1, 3).copy()
        nv = len(pos)
        nf = len(faces)

        if nf == 0:
            sg_arr = np.zeros((0,), dtype=np.uint32)
        elif smoothing_groups is not None and len(smoothing_groups) == nf:
            sg_arr = np.asarray(smoothing_groups, dtype=np.uint32).reshape(-1).copy()
        else:
            sg_arr = smoothing.compute_smoothing_groups(
                pos,
                faces,
                normals,
                normals_per_loop=normals_per_loop,
            )

        if nf == 0:
            mat_id_arr = np.zeros((0,), dtype=np.int32)
        elif face_mat_ids is not None and len(face_mat_ids) == nf:
            mat_id_arr = np.asarray(face_mat_ids, dtype=np.int32).reshape(-1).copy()
        else:
            mat_id_arr = np.ones((nf,), dtype=np.int32)

        stored_nrm: np.ndarray | None = None
        explicit_applied = False
        is_per_loop = bool(normals_per_loop)
        if apply_explicit_normals and normals is not None and nf > 0:
            nrm = np.asarray(normals, dtype=np.float32)
            if nrm.ndim == 2 and nrm.shape[1] == 3 and len(nrm) > 0:
                if normals_per_loop and nrm.shape[0] == nf * 3:
                    is_per_loop = True
                elif nrm.shape[0] == nv:
                    is_per_loop = False
                elif nrm.shape[0] == nf * 3:
                    is_per_loop = True
                else:
                    nrm = np.zeros((0, 3), dtype=np.float32)
                if len(nrm) > 0:
                    finite = np.isfinite(nrm).all(axis=1)
                    safe = np.where(finite[:, None], nrm.astype(np.float64), 0.0)
                    lens = np.linalg.norm(safe, axis=1)
                    valid = finite & (lens > 1e-6)
                    if np.any(valid):
                        denom = np.where(valid, lens, 1.0)[:, None]
                        stored_nrm = np.where(
                            valid[:, None], safe / denom, 0.0
                        ).astype(np.float32)
                        explicit_applied = True

        node = MockNode(
            handle=self._new_handle(),
            name=name,
            kind="MESH",
            positions=pos,
            tris=faces,
            uv0=np.asarray(uv0, dtype=np.float32).copy() if uv0 is not None else None,
            uv1=np.asarray(uv1, dtype=np.float32).copy() if uv1 is not None else None,
            colours=np.asarray(colours, dtype=np.float32).copy()
            if colours is not None
            else None,
            normals=stored_nrm,
            smoothing_groups=sg_arr,
            explicit_normals_applied=explicit_applied,
            normals_per_loop=is_per_loop,
            mesh_type="EDITABLE_POLY" if import_as_editable_poly else "EDITABLE_MESH",
            face_mat_ids=mat_id_arr,
        )
        self._attach_node(node, parent, world_mat4)
        return node

    @staticmethod
    def _compute_sg_normals(
        pos: np.ndarray,
        faces: np.ndarray,
        smoothing_groups: np.ndarray | None,
    ) -> np.ndarray:
        p = pos.astype(np.float64)
        nf = len(faces)
        if nf == 0:
            return np.zeros((0, 3), dtype=np.float32)
        p0 = p[faces[:, 0]]
        p1 = p[faces[:, 1]]
        p2 = p[faces[:, 2]]
        fn_raw = np.cross(p1 - p0, p2 - p0)
        fn_lens = np.linalg.norm(fn_raw, axis=1)
        fn_valid = fn_lens > 1e-12
        face_normals = np.where(
            fn_valid[:, None],
            fn_raw / np.where(fn_valid, fn_lens, 1.0)[:, None],
            np.array([0.0, 0.0, 1.0]),
        )

        if smoothing_groups is None or len(smoothing_groups) != nf:
            v_nrm = np.zeros_like(p)
            for c in range(3):
                np.add.at(v_nrm, faces[:, c], fn_raw)
            v_lens = np.linalg.norm(v_nrm, axis=1)
            v_unit = np.where(
                (v_lens > 1e-12)[:, None],
                v_nrm / np.where(v_lens > 1e-12, v_lens, 1.0)[:, None],
                np.array([0.0, 0.0, 1.0]),
            )
            return v_unit[faces.ravel()].astype(np.float32)

        vert_faces: dict[int, list[int]] = {}
        for fi in range(nf):
            for c in range(3):
                vert_faces.setdefault(int(faces[fi, c]), []).append(fi)

        out = np.empty((nf * 3, 3), dtype=np.float32)
        for fi in range(nf):
            sg_f = int(smoothing_groups[fi])
            for c in range(3):
                if sg_f == 0:
                    out[fi * 3 + c] = face_normals[fi].astype(np.float32)
                    continue
                vi = int(faces[fi, c])
                acc = np.zeros((3,), dtype=np.float64)
                for gi in vert_faces.get(vi, (fi,)):
                    if int(smoothing_groups[gi]) & sg_f:
                        acc += fn_raw[gi]
                alen = float(np.linalg.norm(acc))
                if alen > 1e-12:
                    out[fi * 3 + c] = (acc / alen).astype(np.float32)
                else:
                    out[fi * 3 + c] = face_normals[fi].astype(np.float32)
        return out

    @staticmethod
    def _expand_channel(
        arr: np.ndarray | None,
        loop_vidx: np.ndarray,
        nv: int,
        nl: int,
        *,
        per_loop: bool = False,
    ) -> np.ndarray | None:
        if arr is None or len(arr) == 0:
            return None
        if per_loop and len(arr) == nl:
            return arr.astype(np.float32).copy()
        if len(arr) == nv:
            return arr[loop_vidx].astype(np.float32)
        if len(arr) == nl:
            return arr.astype(np.float32).copy()
        return arr[loop_vidx].astype(np.float32)

    def extract_mesh_snapshot(
        self,
        node: Any,
        decimate_ratio: float = 1.0,
        apply_modifiers: bool = True,
    ) -> dict[str, Any] | None:
        _ = apply_modifiers
        if not isinstance(node, MockNode) or len(node.tris) == 0 or len(node.positions) == 0:
            return None

        world_mat4 = self.get_node_transform_mat4(node)
        local_mat4 = node.local_mat4.copy()

        pos = node.positions.astype(np.float32).copy()
        faces = node.tris.astype(np.int32).copy()
        orig_nv = len(pos)
        orig_nf = len(faces)
        orig_loop_vidx = faces.ravel().astype(np.int32)
        orig_nl = len(orig_loop_vidx)

        uv0_l = self._expand_channel(node.uv0, orig_loop_vidx, orig_nv, orig_nl)
        uv1_l = self._expand_channel(node.uv1, orig_loop_vidx, orig_nv, orig_nl)
        col_l = self._expand_channel(node.colours, orig_loop_vidx, orig_nv, orig_nl)

        sg_fallback = self._compute_sg_normals(pos, faces, node.smoothing_groups)
        if node.normals is not None and node.explicit_normals_applied and len(node.normals) > 0:
            nrm_l = self._expand_channel(
                node.normals,
                orig_loop_vidx,
                orig_nv,
                orig_nl,
                per_loop=node.normals_per_loop,
            )
            assert nrm_l is not None
            lens = np.linalg.norm(nrm_l.astype(np.float64), axis=1)
            deg_mask = lens <= 1e-6
            if np.any(deg_mask):
                nrm_l = nrm_l.copy()
                nrm_l[deg_mask] = sg_fallback[deg_mask]
        else:
            nrm_l = sg_fallback
        assert nrm_l is not None

        if decimate_ratio < 1.0 and orig_nf > 1:
            keep_n = max(1, min(orig_nf, round(orig_nf * float(decimate_ratio))))
            sel_faces = np.linspace(0, orig_nf - 1, num=keep_n, dtype=np.int32)
            sel_faces = np.unique(sel_faces)
            sel_loops = (sel_faces[:, None] * 3 + np.arange(3)[None, :]).ravel()
            sub_faces = faces[sel_faces]
            used_verts, inv = np.unique(sub_faces.ravel(), return_inverse=True)
            pos = pos[used_verts]
            faces = inv.reshape(-1, 3).astype(np.int32)
            loop_vidx = faces.ravel().astype(np.int32)
            tri_loops = np.arange(len(loop_vidx), dtype=np.int32)
            nrm_l = nrm_l[sel_loops]
            uv0_l = uv0_l[sel_loops] if uv0_l is not None else None
            uv1_l = uv1_l[sel_loops] if uv1_l is not None else None
            col_l = col_l[sel_loops] if col_l is not None else None
        else:
            loop_vidx = orig_loop_vidx
            tri_loops = np.arange(orig_nl, dtype=np.int32)

        return {
            "positions": pos,
            "tris": faces,
            "loop_vidx": loop_vidx,
            "tri_loops": tri_loops,
            "normals": nrm_l,
            "uv0": uv0_l,
            "uv1": uv1_l,
            "colours": col_l,
            "world_mat4": world_mat4,
            "local_mat4": local_mat4,
        }

    def get_mesh_vertex_count(self, node: Any) -> int:
        if isinstance(node, MockNode) and node.kind == "ROPE":
            return len(node.rope_positions)
        return len(node.positions)

    def create_rope_node(
        self,
        name: str,
        positions: np.ndarray,
        edges: np.ndarray,
        radius: float,
        world_mat4: np.ndarray | None = None,
        parent: Any | None = None,
    ) -> Any:
        node = MockNode(
            handle=self._new_handle(),
            name=name,
            kind="ROPE",
            rope_positions=np.asarray(positions, dtype=np.float32).reshape(-1, 3).copy(),
            rope_edges=np.asarray(edges, dtype=np.int32).reshape(-1, 2).copy(),
            rope_radius=float(radius),
        )
        self._attach_node(node, parent, world_mat4)
        return node

    def extract_rope_chain(
        self, node: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not isinstance(node, MockNode) or node.kind != "ROPE":
            return None
        if len(node.rope_positions) < 2:
            return None
        return (
            node.rope_positions.copy(),
            node.rope_edges.copy(),
            self.get_node_transform_mat4(node),
        )

    # --- Skinning -----------------------------------------------------------

    def apply_skin_weights(
        self,
        mesh_node: Any,
        bone_nodes: list[Any],
        bone_indices: np.ndarray,
        bone_weights: np.ndarray,
    ) -> None:
        idx_arr = np.asarray(bone_indices, dtype=np.int32)
        wgt_arr = np.asarray(bone_weights, dtype=np.float32)
        nv = len(idx_arr)
        per_vert: list[list[tuple[int, float]]] = []
        for vi in range(nv):
            merged: dict[int, float] = {}
            for b_local, w in zip(idx_arr[vi], wgt_arr[vi]):
                wf = float(w)
                bi = int(b_local)
                if wf > 0.0 and 0 <= bi < len(bone_nodes):
                    merged[bi] = merged.get(bi, 0.0) + wf
            per_vert.append(list(merged.items()))
        mesh_node.skin = (list(bone_nodes), per_vert)

    def read_skin_weights(
        self,
        mesh_node: Any,
    ) -> tuple[list[Any], list[list[tuple[int, float]]]] | None:
        if not isinstance(mesh_node, MockNode) or mesh_node.skin is None:
            return None
        bones, weights = mesh_node.skin
        return list(bones), [list(row) for row in weights]

    # --- Animation ----------------------------------------------------------

    def get_frame_rate(self) -> float:
        return float(self.frame_rate)

    def set_frame_rate(self, fps: float) -> None:
        if fps > 0:
            self.frame_rate = float(fps)

    def get_animation_range(self) -> tuple[int, int]:
        return int(self.anim_range[0]), int(self.anim_range[1])

    def set_animation_range(self, start: int, end: int) -> None:
        self.anim_range = (int(start), max(int(start), int(end)))

    def get_current_frame(self) -> int:
        return int(self.current_frame)

    def set_current_frame(self, frame: int) -> None:
        self.current_frame = int(frame)

    def configure_linear_controllers(self, bone_node: Any) -> None:
        bone_node.linear_controllers = True

    def _eval_local_at_frame(self, node: MockNode, frame: int) -> np.ndarray:
        if not node.keys:
            return node.local_mat4
        if frame in node.keys:
            return node.keys[frame]
        frames = sorted(node.keys)
        if frame <= frames[0]:
            return node.keys[frames[0]]
        if frame >= frames[-1]:
            return node.keys[frames[-1]]
        # Linear translation + shortest-arc NLERP for Linear controllers
        prev_f = max(k for k in frames if k < frame)
        next_f = min(k for k in frames if k > frame)
        alpha = (frame - prev_f) / float(next_f - prev_f)
        t0, q0, _ = math3d.decompose_mat4(node.keys[prev_f])
        t1, q1, _ = math3d.decompose_mat4(node.keys[next_f])
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        q = q0 * (1.0 - alpha) + q1 * alpha
        nrm = float(np.linalg.norm(q))
        if nrm > 1e-12:
            q /= nrm
        return math3d.compose_mat4(q, t0 * (1.0 - alpha) + t1 * alpha)

    def _eval_world_at_frame(
        self,
        node: MockNode,
        frame: int,
        world_cache: dict[int, np.ndarray] | None = None,
    ) -> np.ndarray:
        if world_cache is not None and node.handle in world_cache:
            return world_cache[node.handle]
        local = self._eval_local_at_frame(node, frame)
        if node.parent is None:
            return local
        return self._eval_world_at_frame(node.parent, frame, world_cache) @ local

    def key_bone_world_transforms(
        self,
        bones_ordered: list[Any],
        world_mat4_by_frame: dict[int, list[np.ndarray]],
    ) -> None:
        for frame, matrices in sorted(world_mat4_by_frame.items()):
            f = int(frame)
            world_cache: dict[int, np.ndarray] = {}
            for bone, w4 in zip(bones_ordered, matrices):
                rows = math3d.mat4_to_max_rows(w4)
                world = math3d.max_rows_to_mat4(*rows)
                if bone.parent is not None:
                    parent_w = self._eval_world_at_frame(bone.parent, f, world_cache)
                    local = np.linalg.inv(parent_w) @ world
                else:
                    local = world
                bone.keys[f] = local
                world_cache[bone.handle] = world

    def sample_bone_world_transforms(
        self,
        bones_ordered: list[Any],
        frame_start: int,
        frame_end: int,
    ) -> np.ndarray:
        num_frames = frame_end - frame_start + 1
        num_bones = len(bones_ordered)
        out = np.zeros((num_frames, num_bones, 4, 4), dtype=np.float64)
        for fi, frame in enumerate(range(frame_start, frame_end + 1)):
            for bi, bone in enumerate(bones_ordered):
                out[fi, bi] = self._eval_world_at_frame(bone, frame)
        return out

    # --- Materials ----------------------------------------------------------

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
        mat = {
            "material_type": "PHYSICAL",
            "name": name,
            "base_color_path": base_color_path,
            "normal_path": normal_path,
            "material_map_path": material_map_path,
            "gloss_path": gloss_path,
            "specular_path": specular_path,
            "mask_path": mask_path,
            "alpha_mode": alpha_mode,
        }
        self.created_materials.append(mat)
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
        mat = {
            "material_type": "STANDARD",
            "name": name,
            "base_color_path": base_color_path,
            "normal_path": normal_path,
            "material_map_path": material_map_path,
            "gloss_path": gloss_path,
            "specular_path": specular_path,
            "mask_path": mask_path,
            "alpha_mode": alpha_mode,
        }
        self.created_materials.append(mat)
        return mat

    def create_multi_sub_material(
        self,
        name: str,
        sub_materials: list[Any],
        sub_names: list[str] | None = None,
        material_ids: list[int] | None = None,
    ) -> Any:
        n = len(sub_materials)
        resolved_names = [
            str(sub_names[i]) if sub_names and i < len(sub_names) else f"SubMat_{i + 1}"
            for i in range(n)
        ]
        resolved_ids = [
            int(material_ids[i]) if material_ids and i < len(material_ids) else (i + 1)
            for i in range(n)
        ]
        mat = {
            "material_type": "MULTI_SUB",
            "name": name,
            "numsubs": n,
            "sub_materials": list(sub_materials),
            "sub_names": resolved_names,
            "material_ids": resolved_ids,
        }
        self.created_materials.append(mat)
        return mat

    def assign_material(self, mesh_node: Any, material: Any) -> None:
        mesh_node.material = material
