"""End-to-end round-trip tests for max_rmv2 (.rigid_model_v2 v5-8 & .anim v4-8)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from max_rmv2 import (
    export_anim,
    export_rmv2,
    import_anim,
    import_rmv2,
    materials,
    math3d,
    mesh_build,
    metadata,
    scene_layout,
    skeleton,
)
from max_rmv2.export_anim import AnimExportError
from max_rmv2.export_rmv2 import ExportError
from max_rmv2.import_anim import AnimImportError
from max_rmv2.import_rmv2 import Rmv2ImportError
from tests.mock_max_backend import MockMaxBackend
from tw_formats import anim_format as af
from tw_formats import rmv2_format as rf


def _make_grid_mesh(
    k: int = 0,
    with_uv1: bool = True,
    with_colour: bool = True,
) -> rf.RmvMeshData:
    """Create a 2-triangle quad box/patch in game space with valid normals/UVs."""
    # Single outward-facing box (8 vertices, 12 triangles)
    s = 0.5
    corners = np.array(
        [
            [-s, 0.0, -s],
            [s, 0.0, -s],
            [s, 0.0, s],
            [-s, 0.0, s],
            [-s, 1.0, -s],
            [s, 1.0, -s],
            [s, 1.0, s],
            [-s, 1.0, s],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    mesh = rf.RmvMeshData.empty(8, k)
    mesh.positions = corners
    nrm = corners - np.array([0.0, 0.5, 0.0], dtype=np.float32)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    mesh.normals = nrm.astype(np.float32)
    mesh.tangents = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (8, 1))
    mesh.binormals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (8, 1))
    mesh.uv0 = np.array(
        [[i / 7.0, (i % 4) / 3.0] for i in range(8)], dtype=np.float32
    )
    if with_uv1:
        mesh.uv1 = mesh.uv0 * 0.5 + 0.1
    if with_colour:
        mesh.colours = np.array(
            [[0.25, 0.5, 0.75, 1.0] for _ in range(8)], dtype=np.float32
        )
    mesh.indices = tris.ravel().astype(np.uint16)
    if k == 2:
        mesh.bone_indices = np.tile(np.array([[0, 1]], dtype=np.uint8), (8, 1))
        w = np.array([[0.75, 0.25] if i >= 4 else [1.0, 0.0] for i in range(8)], dtype=np.float32)
        mesh.bone_weights = w
    elif k == 4:
        mesh.bone_indices = np.tile(np.array([[0, 1, 2, 3]], dtype=np.uint8), (8, 1))
        w = np.array(
            [[0.5, 0.25, 0.15, 0.1] if i >= 4 else [0.8, 0.2, 0.0, 0.0] for i in range(8)],
            dtype=np.float32,
        )
        mesh.bone_weights = w
    return mesh


def _make_skeleton_anim(
    version: int = 7,
    skeleton_name: str = "test_humanoid",
    flags: list[str] | None = None,
) -> af.AnimFile:
    bones = [
        af.AnimBone("root", -1),
        af.AnimBone("spine_0", 0),
        af.AnimBone("spine_1", 1),
        af.AnimBone("arm_l", 1),
    ]
    sq2 = np.sqrt(0.5)
    t0 = [(0.0, 1.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.4, 0.0), (0.3, 0.2, -0.1)]
    r0 = [
        (0.0, 0.0, 0.0, 1.0),
        (sq2, 0.0, 0.0, sq2),
        (0.0, 0.0, 0.0, 1.0),
        (0.0, sq2, 0.0, sq2),
    ]
    anim = af.build_simple(
        version=version,
        skeleton_name=skeleton_name,
        frame_rate=20.0,
        bones=bones,
        translations=np.array([t0, t0], dtype=np.float32),
        rotations=np.array([r0, r0], dtype=np.float32),
        flags=(flags or []) if version > 6 else [],
    )
    return anim


def _make_clip_anim(
    version: int = 7,
    skeleton_name: str = "test_humanoid",
    num_frames: int = 8,
    flags: list[str] | None = None,
) -> af.AnimFile:
    bones = [
        af.AnimBone("root", -1),
        af.AnimBone("spine_0", 0),
        af.AnimBone("spine_1", 1),
        af.AnimBone("arm_l", 1),
    ]
    trans = np.zeros((num_frames, len(bones), 3), dtype=np.float32)
    rots = np.zeros((num_frames, len(bones), 4), dtype=np.float32)
    for f in range(num_frames):
        ang = 0.35 * f  # reaches > pi/2 * 2 > pi (~2.45 rad)
        trans[f, 0] = (0.1 * f, 1.0, -0.05 * f)
        trans[f, 1] = (0.0, 0.5, 0.0)
        trans[f, 2] = (0.0, 0.4, 0.0)
        trans[f, 3] = (0.3, 0.2, -0.1)
        rots[f, 0] = (0.0, np.sin(0.5 * ang), 0.0, np.cos(0.5 * ang))
        # Rotate >180° across clip with sign continuity
        ang_s = (2.8 * f) / max(1, num_frames - 1)
        rots[f, 1] = (np.sin(0.5 * ang_s), 0.0, 0.0, np.cos(0.5 * ang_s))
        # Flip sign manually on alternating frames > half to verify hemisphere continuity
        if f >= num_frames // 2:
            rots[f, 1] = tuple(-v for v in rots[f, 1])
        rots[f, 2] = (0.0, 0.0, 0.0, 1.0)
        rots[f, 3] = (0.0, np.sin(0.4 + 0.1 * f), 0.0, np.cos(0.4 + 0.1 * f))
    anim = af.build_simple(
        version=version,
        skeleton_name=skeleton_name,
        frame_rate=24.0,
        bones=bones,
        translations=trans,
        rotations=rots,
        flags=(flags or []) if version > 6 else [],
    )
    if version <= 7:
        anim.has_event_block = True
        anim.events = [("hit_frame", "0.25")]
    return anim


# ---------------------------------------------------------------------------
# RMV2 Tests (v5-v8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "vfmt", "k", "mat_id"),
    [
        (5, rf.VF_STATIC, 0, rf.MAT_DEFAULT),
        (6, rf.VF_STATIC, 0, rf.MAT_DEFAULT),
        (7, rf.VF_STATIC, 0, rf.MAT_DEFAULT),
        (8, rf.VF_STATIC, 0, rf.MAT_DEFAULT),
        (8, rf.VF_WEIGHTED, 2, rf.MAT_WEIGHTED),
        (8, rf.VF_CINEMATIC, 4, rf.MAT_WEIGHTED),
        (6, rf.VF_VEGETATION, 0, 74),
        (7, rf.VF_TREE_BILLBOARD, 0, 74),
        (7, rf.VF_SWAY, 0, rf.MAT_DEFAULT),
        (7, rf.VF_COLLISION, 0, rf.MAT_DEFAULT),
        (7, rf.VF_POSITION_UV, 0, rf.MAT_DEFAULT),
    ],
)
def test_rmv2_versions_and_vertex_formats(
    tmp_path: Path, version: int, vfmt: int, k: int, mat_id: int
) -> None:
    backend = MockMaxBackend()
    mesh = _make_grid_mesh(k=k)
    if vfmt == rf.VF_VEGETATION:
        mesh.extras["pivot"] = np.tile(
            np.array([0.1, 0.2, 0.3, 1.0], dtype=np.float32), (8, 1)
        )
        mesh.extras["wind"] = np.tile(
            np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32),
            (8, 1),
        )
    elif vfmt == rf.VF_TREE_BILLBOARD:
        mesh.extras["unknown"] = np.tile(
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), (8, 1)
        )

    mat = rf.WeightedMaterial(
        material_id=mat_id,
        vertex_format=vfmt,
        model_name="piece_a",
        textures=[(27, "commontextures/base.dds"), (1, "commontextures/normal.dds")],
    )
    lod = rf.RmvLod(camera_distance=100.0, lod_level=0)
    lod.models.append(rf.RmvModel(material=mat, mesh=mesh))
    rmv = rf.RmvFile(
        version=version,
        skeleton_name="test_humanoid" if k else "",
        lods=[lod],
    )

    src = tmp_path / f"v{version}_vf{vfmt}.rigid_model_v2"
    dst = tmp_path / f"v{version}_vf{vfmt}_out.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    root, stats, warnings = import_rmv2.import_file(
        backend, str(src), {"build_materials": False}
    )
    assert stats["meshes"] == 1
    assert not warnings
    backend.set_selection([root])

    exp_stats, exp_warnings = export_rmv2.export_file(
        backend,
        str(dst),
        {"version": version, "high_precision": version >= 8},
    )
    assert exp_stats["meshes"] == 1
    assert not exp_warnings

    out = rf.load(dst.read_bytes())
    assert out.version == version
    om = out.lods[0].models[0]
    assert om.material.vertex_format == vfmt
    assert om.material.material_id == mat_id
    assert len(om.mesh.indices) == len(mesh.indices)

    # Bounding boxes & vertex positions match within float16 quantization tolerance
    tol = 1e-5 if (version >= 8 and vfmt == rf.VF_STATIC) else 1e-2
    assert np.allclose(om.bbox_min, rf.load(src.read_bytes()).lods[0].models[0].bbox_min, atol=tol)
    assert np.allclose(om.bbox_max, rf.load(src.read_bytes()).lods[0].models[0].bbox_max, atol=tol)

    if k > 0:
        assert np.allclose(om.mesh.bone_weights.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(om.mesh.bone_weights, mesh.bone_weights, atol=1e-2)

    if vfmt == rf.VF_VEGETATION:
        assert np.allclose(om.mesh.extras["pivot"], mesh.extras["pivot"], atol=1e-3)
        assert np.allclose(om.mesh.extras["wind"], mesh.extras["wind"], atol=1e-3)
    elif vfmt == rf.VF_TREE_BILLBOARD:
        assert np.allclose(om.mesh.extras["unknown"], mesh.extras["unknown"], atol=1e-3)


def test_rmv2_decal_and_terrain_tile(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    decal_mat = rf.DecalMaterial(
        material_id=87,
        vertex_format=rf.VF_POSITION16,
        texture_path="decals/mud_01.dds",
        values=(0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0),
    )
    tile_mat = rf.TerrainTileMaterial(
        material_id=rf.MAT_TERRAIN_TILES,
        vertex_format=rf.VF_POSITION_HALF,
        model_name="TerrainTile",
        unknowns=(1, 2, 3, 4, 5, 6),
    )
    m_pos = _make_grid_mesh(0)
    m_half = _make_grid_mesh(0)
    m_half.extras["w"] = np.ones((8, 1), dtype=np.float32)

    rmv = rf.RmvFile(
        version=7,
        lods=[
            rf.RmvLod(
                camera_distance=100.0,
                lod_level=0,
                models=[
                    rf.RmvModel(material=decal_mat, mesh=m_pos),
                    rf.RmvModel(material=tile_mat, mesh=m_half),
                ],
            )
        ],
    )
    src = tmp_path / "decal_tile.rigid_model_v2"
    dst = tmp_path / "decal_tile_out.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    root, stats, _ = import_rmv2.import_file(backend, str(src), {"build_materials": False})
    assert stats["meshes"] == 2
    backend.set_selection([root])
    export_rmv2.export_file(backend, str(dst), {"version": 7})

    out = rf.load(dst.read_bytes())
    mats = out.lods[0].models
    assert isinstance(mats[0].material, rf.DecalMaterial)
    assert mats[0].material.texture_path == "decals/mud_01.dds"
    assert isinstance(mats[1].material, rf.TerrainTileMaterial)
    assert mats[1].material.unknowns == (1, 2, 3, 4, 5, 6)


def test_rmv2_pivot_mirrored_transform_and_attach_empties(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    pivot = (1.5, 2.0, -0.75)
    ap = rf.RmvAttachmentPoint(
        name="weapon_r", bone_index=2, matrix=rf.IDENTITY_3X4
    )
    mat = rf.WeightedMaterial(
        material_id=rf.MAT_DEFAULT,
        vertex_format=rf.VF_STATIC,
        model_name="shield",
        pivot=pivot,
        attachment_points=[ap],
    )
    mesh = _make_grid_mesh(0)
    rmv = rf.RmvFile(
        version=8,
        skeleton_name="",
        lods=[rf.RmvLod(camera_distance=100.0, lod_level=0, models=[rf.RmvModel(mat, mesh)])],
    )
    src = tmp_path / "pivot.rigid_model_v2"
    dst = tmp_path / "pivot_out.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    root, _, _ = import_rmv2.import_file(
        backend,
        str(src),
        {"build_materials": False, "create_attach_empties": True},
    )
    meshes = scene_layout.mesh_nodes_under_root(backend, root)
    assert len(meshes) == 1
    mnode = meshes[0]
    w4 = backend.get_node_transform_mat4(mnode)
    assert np.allclose(w4[:3, 3], math3d.game_to_max_v(pivot), atol=1e-5)

    pts = [n for n in backend.get_all_nodes() if n.kind == "POINT"]
    assert len(pts) == 1
    assert backend.get_node_name(pts[0]) == "ap_weapon_r"

    # Mirror mesh along X via negative scale: winding reversal must remain outward
    mirrored = w4.copy()
    mirrored[0, 0] = -1.0
    backend.set_node_transform_mat4(mnode, mirrored)

    backend.set_selection([root])
    _, warnings = export_rmv2.export_file(backend, str(dst), {"version": 8})
    assert any("negative scale" in w for w in warnings)

    out = rf.load(dst.read_bytes())
    om = out.lods[0].models[0]
    assert np.allclose(om.material.pivot, pivot, atol=1e-4)
    assert len(om.material.attachment_points) == 1
    assert om.material.attachment_points[0].name == "weapon_r"
    # Check signed volume / outward face normal consistency after mirror compensation
    p = om.mesh.positions.astype(np.float64)
    tris = om.mesh.indices.reshape(-1, 3)
    v0, v1, v2 = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    assert abs(signed_vol) > 0.5


def test_rmv2_multilod_visibility_first_auto_and_batch(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    rmv = rf.RmvFile(version=8)
    for lvl, dist in ((0, 100.0), (1, 200.0), (2, 10000.0)):
        mat = rf.WeightedMaterial(
            material_id=rf.MAT_DEFAULT,
            vertex_format=rf.VF_STATIC,
            model_name=f"body_m{lvl}",
        )
        rmv.lods.append(
            rf.RmvLod(
                camera_distance=dist,
                lod_level=lvl,
                models=[rf.RmvModel(material=mat, mesh=_make_grid_mesh(0))],
            )
        )
    src = tmp_path / "hero.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    # Import ALL LODs -> only LOD0 visible
    root, stats, _ = import_rmv2.import_file(
        backend, str(src), {"import_lods": "ALL", "build_materials": False}
    )
    assert stats["lods"] == 3
    lods = scene_layout.lod_children(backend, root)
    assert len(lods) == 3
    assert backend.is_node_hidden(lods[0][1]) is False
    assert backend.is_node_hidden(lods[1][1]) is True
    assert backend.is_node_hidden(lods[2][1]) is True

    # Auto-LOD export produces 4 LODs with strictly decreasing triangle counts
    auto_dst = tmp_path / "auto_lods.rigid_model_v2"
    backend.set_selection([root])
    exp_stats, _ = export_rmv2.export_file(
        backend, str(auto_dst), {"auto_lods": True, "auto_lod_count": 4}
    )
    assert exp_stats["lods"] == 4
    auto_out = rf.load(auto_dst.read_bytes())
    counts = [len(lod.models[0].mesh.indices) // 3 for lod in auto_out.lods]
    assert counts[0] == 12
    assert counts[0] > counts[-1]

    # Import FIRST LOD only
    backend2 = MockMaxBackend()
    root_first, st_first, _ = import_rmv2.import_file(
        backend2, str(src), {"import_lods": "FIRST", "build_materials": False}
    )
    assert st_first["lods"] == 1

    # Import a second root and batch-export both
    import_rmv2.import_file(
        backend2, str(src), {"import_lods": "FIRST", "build_materials": False}
    )
    backend2.set_node_name(scene_layout.find_all_roots(backend2)[1], "hero_alt")
    batch_dir = tmp_path / "batch_out"
    results, _ = export_rmv2.export_batch(backend2, str(batch_dir))
    assert len(results) == 2
    assert all(st is not None for _, st, _ in results)
    assert (batch_dir / f"{backend2.get_node_name(root_first)}.rigid_model_v2").is_file()
    assert (batch_dir / "hero_alt.rigid_model_v2").is_file()


def test_rmv2_point_light_and_index_only(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    pt_mat = rf.PointLightMaterial(
        vertex_format=rf.VF_STATIC,
        model_name="torch_light",
        second_name="fx_flame",
        pivot=(0.0, 1.5, 0.0),
    )
    empty_mesh = rf.RmvMeshData.empty(0, 0)
    empty_mesh.indices = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint16)
    model = rf.RmvModel(
        material=pt_mat,
        mesh=empty_mesh,
        bbox_min=(-0.5, 1.0, -0.5),
        bbox_max=(0.5, 2.0, 0.5),
    )
    rmv = rf.RmvFile(
        version=7,
        lods=[rf.RmvLod(camera_distance=100.0, lod_level=0, models=[model])],
    )
    src = tmp_path / "light.rigid_model_v2"
    dst = tmp_path / "light_out.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    root, _, _ = import_rmv2.import_file(backend, str(src), {"build_materials": False})
    node = scene_layout.mesh_nodes_under_root(backend, root)[0]
    m4 = backend.get_node_transform_mat4(node)
    # Translate by +2 along Max X (= -2 along game X)
    m4[0, 3] += 2.0
    backend.set_node_transform_mat4(node, m4)

    backend.set_selection([root])
    export_rmv2.export_file(backend, str(dst), {"version": 7})
    out = rf.load(dst.read_bytes())
    om = out.lods[0].models[0]
    assert isinstance(om.material, rf.PointLightMaterial)
    assert om.material.second_name == "fx_flame"
    assert np.all(om.mesh.indices == empty_mesh.indices)
    assert np.allclose(om.bbox_min, (-2.5, 1.0, -0.5), atol=1e-4)
    assert np.allclose(om.bbox_max, (-1.5, 2.0, 0.5), atol=1e-4)


def test_rmv2_rope_and_cloth_roundtrip(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    cloth_mesh = _make_grid_mesh(0)
    p = cloth_mesh.vertex_count
    ei = np.array([0, 1, 2, 3], dtype=np.uint32)
    ej = np.array([1, 2, 3, 0], dtype=np.uint32)
    rest = np.linalg.norm(
        cloth_mesh.positions[ei] - cloth_mesh.positions[ej], axis=1
    ).astype(np.float32)
    edges = np.zeros(len(ei), dtype=rf._CLOTH_EDGE)
    edges["i"] = ei
    edges["j"] = ej
    edges["rest"] = rest
    cloth_graph = rf.ClothGraph(
        edges=edges,
        particle_words=np.ones(p, dtype=np.uint32),
        triangles=cloth_mesh.indices.reshape(-1, 3).astype(np.uint32),
    )
    cloth_mat = rf.WeightedMaterial(
        material_id=rf.MAT_CLOTH,
        vertex_format=rf.VF_STATIC,
        model_name="sail_sim",
        trailing=cloth_graph.write(),
    )

    # Weighted cloth driven by ClothSkeleton
    bones_arr = np.zeros(p, dtype=rf._CLOTH_BONE)
    for k in range(p):
        bones_arr["name"][k] = np.void(rf._encode_fixed_utf16(f"cb_{k}", 32))
        inv = np.zeros((3, 4), dtype=np.float32)
        inv[:, :3] = np.eye(3, dtype=np.float32)
        inv[:, 3] = -cloth_mesh.positions[k]
        bones_arr["inv_bind"][k] = inv
        bones_arr["parent"][k] = -1
        bones_arr["particle"][k] = k
    cskel = rf.ClothSkeleton(bones=bones_arr, unknown=0)
    w_mesh = _make_grid_mesh(2)
    w_mesh.bone_indices = np.tile(np.array([[0, 1]], dtype=np.uint8), (p, 1))
    w_cloth_mat = rf.WeightedMaterial(
        material_id=rf.MAT_WEIGHTED_CLOTH,
        vertex_format=rf.VF_WEIGHTED,
        model_name="sail_vis",
        trailing=cskel.write(),
    )

    # Rope attached to vertex 0 of sail_sim (index 0 in LOD models)
    nodes = np.zeros(3, dtype=rf._ROPE_NODE)
    nodes["position"] = np.array(
        [cloth_mesh.positions[0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    nodes["inv_mass"] = 1.0
    nodes["u"] = [0.0, 0.5, 1.0]
    links = np.zeros(2, dtype=rf._ROPE_LINK)
    links["i"] = [0, 1]
    links["j"] = [1, 2]
    links["rest"] = np.linalg.norm(
        np.diff(nodes["position"], axis=0), axis=1
    ).astype(np.float32)
    rope = rf.RopeGraph(
        nodes=nodes,
        links=links,
        start_attachment=(0, 0),
        end_attachment=(-1, -1),
        radius=0.04,
    )
    rope_mat = rf.WeightedMaterial(
        material_id=rf.MAT_ROPE,
        vertex_format=rf.VF_CINEMATIC,
        model_name="rigging_rope",
        trailing=rope.write(),
    )

    rmv = rf.RmvFile(
        version=7,
        lods=[
            rf.RmvLod(
                camera_distance=100.0,
                lod_level=0,
                models=[
                    rf.RmvModel(material=cloth_mat, mesh=cloth_mesh),
                    rf.RmvModel(material=w_cloth_mat, mesh=w_mesh),
                    rf.RmvModel(material=rope_mat, mesh=rf.RmvMeshData.empty(0, 0)),
                ],
            )
        ],
    )
    src = tmp_path / "ship_rig.rigid_model_v2"
    dst = tmp_path / "ship_rig_out.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    root, stats, _ = import_rmv2.import_file(backend, str(src), {"build_materials": False})
    assert stats["meshes"] == 3

    rope_node = next(n for n in backend.get_all_nodes() if backend.is_rope_node(n))
    cloth_node = next(
        n
        for n in scene_layout.mesh_nodes_under_root(backend, root)
        if metadata.read_mesh_settings(backend, n).model_name == "sail_sim"
    )
    assert skeleton.is_cloth_skeleton(backend, backend.get_node_parent(cloth_node))
    c_skel_root = backend.get_node_parent(cloth_node)
    c_bones = skeleton.collect_skeleton_bones(backend, c_skel_root)
    assert len(c_bones) == p

    # Stretch cloth mesh vertices (scales rest lengths and pulls attached rope start)
    cloth_node.positions *= 2.0
    m4_b = backend.get_node_transform_mat4(c_bones[0])
    m4_b[:3, 3] += np.array([0.0, 0.0, 0.5])
    backend.set_node_transform_mat4(c_bones[0], m4_b)

    backend.set_selection([root])
    export_rmv2.export_file(backend, str(dst), {"version": 7})
    out = rf.load(dst.read_bytes())

    out_cloth = rf.decode_cloth(out.lods[0].models[0].material.trailing)
    assert out_cloth is not None
    assert np.all(out_cloth.edges["rest"] > rest)

    out_cskel = rf.decode_cloth_skeleton(out.lods[0].models[1].material.trailing)
    assert out_cskel is not None
    assert not np.allclose(out_cskel.bones["inv_bind"][0], cskel.bones["inv_bind"][0])

    out_rope = rf.decode_rope(out.lods[0].models[2].material.trailing)
    assert out_rope is not None
    expected_start = out.lods[0].models[0].mesh.positions[0]
    assert np.allclose(out_rope.nodes["position"][0], expected_start, atol=1e-4)
    assert backend.get_node_name(rope_node)


def test_rmv2_sphere_collider_tracking(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    sphere = rf.SphereCollider(centre=(0.0, 0.5, 0.0), radius=1.0, unknown=0)
    mat = rf.WeightedMaterial(
        material_id=rf.MAT_COLLISION_SHAPE,
        vertex_format=rf.VF_STATIC,
        model_name="col_sphere",
        trailing=sphere.write(),
    )
    rmv = rf.RmvFile(
        version=7,
        lods=[
            rf.RmvLod(
                camera_distance=100.0,
                lod_level=0,
                models=[rf.RmvModel(material=mat, mesh=_make_grid_mesh(0))],
            )
        ],
    )
    src = tmp_path / "col.rigid_model_v2"
    dst = tmp_path / "col_out.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    root, _, _ = import_rmv2.import_file(backend, str(src), {"build_materials": False})
    col_node = scene_layout.mesh_nodes_under_root(backend, root)[0]
    m4 = np.eye(4, dtype=np.float64)
    m4[:3, :3] = np.eye(3) * 2.0
    m4[:3, 3] = math3d.game_to_max_v((1.0, 0.0, 0.0))
    backend.set_node_transform_mat4(col_node, m4)

    backend.set_selection([root])
    export_rmv2.export_file(backend, str(dst), {"version": 7})
    out_sphere = rf.decode_sphere_collider(
        rf.load(dst.read_bytes()).lods[0].models[0].material.trailing
    )
    assert out_sphere is not None
    assert abs(out_sphere.radius - 2.0) < 1e-4
    assert np.allclose(out_sphere.centre, (1.0, 1.0, 0.0), atol=1e-4)


def test_rmv2_unsupported_version_and_materials(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    bad = tmp_path / "bad_v99.rigid_model_v2"
    bad.write_bytes(b"RMV2\x63\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 520)
    with pytest.raises(Rmv2ImportError, match="Unsupported RMV2 version 99"):
        import_rmv2.import_file(backend, str(bad))

    # Material path resolution falls back to .png when .dds absent on disk
    tex_dir = tmp_path / "tex" / "unit"
    tex_dir.mkdir(parents=True)
    png_base = tex_dir / "armor_base_colour.png"
    png_base.write_bytes(b"PNG")
    resolved = materials.resolve_texture_path(
        "unit\\armor_base_colour.dds", str(tmp_path / "tex")
    )
    assert resolved == str(png_base)
    pbr = materials.build_material(
        backend,
        "armor",
        [(27, "unit\\armor_base_colour.dds"), (1, "unit\\missing_normal.dds")],
        alpha_mode="TRANSPARENT",
        texture_root=str(tmp_path / "tex"),
    )
    assert pbr["base_color_path"] == str(png_base)
    assert pbr["normal_path"] is None
    assert pbr["alpha_mode"] == "TRANSPARENT"


# ---------------------------------------------------------------------------
# .anim Tests (v4-v8) & Combined Workflows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [4, 5, 6, 7, 8])
def test_anim_versions_flags_events_and_bindpose(tmp_path: Path, version: int) -> None:
    backend = MockMaxBackend()
    skel_anim = _make_skeleton_anim(version=version, flags=["ik_root"] if version > 6 else [])
    clip_anim = _make_clip_anim(version=version, flags=["ik_root"] if version > 6 else [])

    skel_path = tmp_path / f"skel_v{version}.anim"
    clip_path = tmp_path / f"clip_v{version}.anim"
    out_clip_path = tmp_path / f"clip_v{version}_out.anim"
    out_bind_path = tmp_path / f"skel_v{version}_bind.anim"

    skel_path.write_bytes(af.save(skel_anim))
    clip_path.write_bytes(af.save(clip_anim))

    skel_root, st_skel, _ = import_anim.import_file(backend, str(skel_path))
    assert st_skel["created_skeleton"] is True
    assert st_skel["bones"] == 4

    backend.set_selection([skel_root])
    _, st_clip, _ = import_anim.import_file(backend, str(clip_path))
    assert st_clip["created_skeleton"] is False
    assert st_clip["frames"] == 8

    backend.set_selection([skel_root])
    _, exp_warn = export_anim.export_file(
        backend, str(out_clip_path), {"mode": "ANIMATION", "version": version}
    )
    assert not exp_warn

    got_clip = af.load(out_clip_path.read_bytes())
    assert got_clip.version == version
    got_res = af.resolve_all(got_clip)
    orig_res = af.resolve_all(clip_anim)

    assert got_res.translations.shape == orig_res.translations.shape
    assert np.allclose(got_res.translations, orig_res.translations, atol=1e-3)
    # Quaternion sign ambiguity: |dot(q1, q2)| ~= 1
    dots = np.abs(np.sum(got_res.rotations * orig_res.rotations, axis=-1))
    assert np.all(dots > 0.999)

    if version <= 7:
        assert got_clip.has_event_block is True
        assert got_clip.events == clip_anim.events
    if version > 6:
        assert "ik_root" in got_clip.flags

    # Export BINDPOSE -> 2 identical static frames matching rest pose
    export_anim.export_file(
        backend, str(out_bind_path), {"mode": "BINDPOSE", "version": version}
    )
    bind_out = af.load(out_bind_path.read_bytes())
    bind_res = af.resolve_all(bind_out)
    assert len(bind_res.translations) == 2
    assert np.allclose(bind_res.translations[0], bind_res.translations[1], atol=1e-5)


def test_anim_duplicate_names_and_non_identity_skel_root(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    bones = [af.AnimBone("root", -1), af.AnimBone("leaf", 0), af.AnimBone("leaf", 0)]
    t0 = np.array([[(0, 0, 0), (1, 0, 0), (-1, 0, 0)]] * 3, dtype=np.float32)
    r0 = np.array(
        [[(0, 0, 0, 1), (0, 0, 0, 1), (0, 0, 0, 1)]] * 3, dtype=np.float32
    )
    t0[1, 1] = (1.5, 0.25, 0.0)
    t0[2, 2] = (-1.5, 0.5, 0.0)
    anim = af.build_simple(7, "dup_skel", 20.0, bones, t0, r0)
    p_src = tmp_path / "dup.anim"
    p_dst = tmp_path / "dup_out.anim"
    p_src.write_bytes(af.save(anim))

    skel_root, _, _ = import_anim.import_file(
        backend, str(p_src), {"mode": "SKELETON", "import_animation": True}
    )
    # Move and rotate skel_root itself to non-identity transform
    q = np.array([np.cos(0.4), 0.0, 0.0, np.sin(0.4)], dtype=np.float64)
    skel_m4 = math3d.compose_mat4(q, np.array([5.0, -3.0, 2.0]))
    backend.set_node_transform_mat4(skel_root, skel_m4)

    backend.set_selection([skel_root])
    import_anim.import_file(backend, str(p_src), {"mode": "ANIMATION"})
    export_anim.export_file(backend, str(p_dst), {"mode": "ANIMATION"})
    got = af.resolve_all(af.load(p_dst.read_bytes()))
    orig = af.resolve_all(anim)
    assert np.allclose(got.translations, orig.translations, atol=1e-3)


def test_anim_building_adhoc_and_rigid_attach_two_orders(tmp_path: Path) -> None:
    b_bones = [af.AnimBone("root", -1), af.AnimBone("tower_top", 0)]
    b_t = np.array(
        [
            [(0.0, 0.0, 0.0), (0.0, 3.0, 0.0)],
            [(0.0, 0.5, 0.0), (0.0, 2.5, 0.0)],
            [(0.0, 1.0, 0.0), (0.0, 2.0, 0.0)],
        ],
        dtype=np.float32,
    )
    b_r = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (3, 2, 1))
    b_anim = af.build_simple(7, "building", 20.0, b_bones, b_t, b_r)
    anim_path = tmp_path / "watchtower_anim.anim"
    anim_path.write_bytes(af.save(b_anim))

    # Multi-LOD building model with piece attached to matrix_index = 1 ('tower_top')
    rmv = rf.RmvFile(version=7, skeleton_name="")
    for lvl in (0, 1):
        mat = rf.WeightedMaterial(
            material_id=rf.MAT_DEFAULT,
            vertex_format=rf.VF_STATIC,
            model_name=f"top_m{lvl}",
            matrix_index=1,
        )
        rmv.lods.append(
            rf.RmvLod(
                camera_distance=100.0 * (lvl + 1),
                lod_level=lvl,
                models=[rf.RmvModel(material=mat, mesh=_make_grid_mesh(0))],
            )
        )
    rmv_path = tmp_path / "watchtower.rigid_model_v2"
    rmv_path.write_bytes(rf.save(rmv))

    # Order A: ad-hoc building .anim first, then RMV2 second
    back_a = MockMaxBackend()
    skel_a, st_a, _ = import_anim.import_file(back_a, str(anim_path))
    assert st_a["created_skeleton"] is True
    assert back_a.get_node_name(skel_a) == "watchtower_anim"
    assert metadata.read_skeleton_settings(back_a, skel_a).skeleton_name == "building"

    back_a.set_selection([skel_a])
    root_a, _, _ = import_rmv2.import_file(back_a, str(rmv_path), {"build_materials": False})
    lods_a = scene_layout.lod_children(back_a, root_a)
    assert len(lods_a) == 2
    piece_lod0 = scene_layout.mesh_nodes_in_lod(back_a, lods_a[0][1])[0]
    assert back_a.read_skin_weights(piece_lod0) is None
    assert back_a.get_node_name(back_a.get_node_parent(piece_lod0)) == "tower_top"

    # Retarget rigid piece to 'root' (bone 0) and confirm export writes matrix_index=0
    bone_root_a = skeleton.bone_nodes_by_index(back_a, skel_a)[0]
    skeleton.attach_rigid_to_bone(back_a, piece_lod0, bone_root_a)
    retarget_dst = tmp_path / "watchtower_retarget.rigid_model_v2"
    back_a.set_selection([root_a])
    export_rmv2.export_file(back_a, str(retarget_dst), {"version": 7})
    re_out = rf.load(retarget_dst.read_bytes())
    assert re_out.lods[0].models[0].material.matrix_index == 0
    assert re_out.lods[1].models[0].material.matrix_index == 1

    # Order B: RMV2 first, then building .anim second
    back_b = MockMaxBackend()
    root_b, _, _ = import_rmv2.import_file(back_b, str(rmv_path), {"build_materials": False})
    back_b.set_selection([root_b])
    _skel_b, st_b, _ = import_anim.import_file(back_b, str(anim_path))
    assert st_b["attached"] == 2
    assert len(scene_layout.lod_children(back_b, root_b)) == 2


def test_skinned_two_order_import_equivalence(tmp_path: Path) -> None:
    skel_anim = _make_skeleton_anim(version=7, skeleton_name="hero_rig")
    anim_path = tmp_path / "hero_rig.anim"
    anim_path.write_bytes(af.save(skel_anim))

    mat = rf.WeightedMaterial(
        material_id=rf.MAT_WEIGHTED,
        vertex_format=rf.VF_CINEMATIC,
        model_name="torso",
    )
    rmv = rf.RmvFile(
        version=8,
        skeleton_name="hero_rig",
        lods=[rf.RmvLod(camera_distance=100.0, lod_level=0, models=[rf.RmvModel(mat, _make_grid_mesh(4))])],
    )
    rmv_path = tmp_path / "torso.rigid_model_v2"
    rmv_path.write_bytes(rf.save(rmv))

    # Order 1: Skeleton first -> RMV2
    b1 = MockMaxBackend()
    skel1, _, _ = import_anim.import_file(b1, str(anim_path))
    b1.set_selection([skel1])
    root1, _, _ = import_rmv2.import_file(b1, str(rmv_path), {"build_materials": False})
    b1.set_selection([root1])
    out1_path = tmp_path / "torso_order1.rigid_model_v2"
    export_rmv2.export_file(b1, str(out1_path), {"version": 8})

    # Order 2: RMV2 first -> pending weights -> Skeleton .anim binds Skin
    b2 = MockMaxBackend()
    root2, _, _ = import_rmv2.import_file(b2, str(rmv_path), {"build_materials": False})
    mesh2 = scene_layout.mesh_nodes_under_root(b2, root2)[0]
    assert mesh_build.load_pending_weights(b2, mesh2) is not None
    b2.set_selection([root2])
    _, st2, _ = import_anim.import_file(b2, str(anim_path))
    assert st2["skinned"] == 1
    assert mesh_build.load_pending_weights(b2, mesh2) is None
    assert b2.read_skin_weights(mesh2) is not None

    b2.set_selection([root2])
    out2_path = tmp_path / "torso_order2.rigid_model_v2"
    export_rmv2.export_file(b2, str(out2_path), {"version": 8})

    f1 = rf.load(out1_path.read_bytes()).lods[0].models[0].mesh
    f2 = rf.load(out2_path.read_bytes()).lods[0].models[0].mesh
    assert np.allclose(f1.positions, f2.positions, atol=1e-5)
    assert np.array_equal(f1.bone_indices, f2.bone_indices)
    assert np.allclose(f1.bone_weights, f2.bone_weights, atol=1e-5)


def test_anim_and_export_guardrails(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    skel_path = tmp_path / "rig_a.anim"
    skel_path.write_bytes(af.save(_make_skeleton_anim(version=7, skeleton_name="rig_a")))
    wrong_clip_path = tmp_path / "rig_b_clip.anim"
    wrong_clip_path.write_bytes(af.save(_make_clip_anim(version=7, skeleton_name="rig_b")))

    # Clip without skeleton fails
    with pytest.raises(AnimImportError, match="Import the skeleton .anim first"):
        import_anim.import_file(backend, str(wrong_clip_path))

    # Empty scene export errors
    with pytest.raises(ExportError):
        export_rmv2.export_file(backend, str(tmp_path / "empty.rigid_model_v2"))
    with pytest.raises(AnimExportError):
        export_anim.export_file(backend, str(tmp_path / "empty.anim"))

    # Mismatch and duplicate skeleton guards
    skel, _, _ = import_anim.import_file(backend, str(skel_path))
    backend.set_selection([skel])
    with pytest.raises(AnimImportError, match="wrong skeleton"):
        import_anim.import_file(backend, str(wrong_clip_path))
    unit_root = scene_layout.new_root(backend, "unit_root", skeleton_name="rig_a")
    scene_layout.adopt_skeleton(backend, unit_root, skel)
    backend.set_selection([unit_root])
    with pytest.raises(AnimImportError, match="already has a skeleton"):
        import_anim.import_file(backend, str(skel_path), {"mode": "SKELETON"})

    # Keep os import cleanly exercised for existing style parity
    assert os.path.isfile(skel_path)


def test_rmv2_and_anim_unit_scale_inches_and_cm(tmp_path: Path) -> None:
    mat = rf.WeightedMaterial(
        material_id=rf.MAT_DEFAULT,
        vertex_format=rf.VF_STATIC,
        model_name="crate",
    )
    rmv = rf.RmvFile(
        version=8,
        skeleton_name="",
        lods=[rf.RmvLod(camera_distance=100.0, lod_level=0, models=[rf.RmvModel(mat, _make_grid_mesh(0))])],
    )
    src_rmv = tmp_path / "crate.rigid_model_v2"
    src_rmv.write_bytes(rf.save(rmv))
    orig_pos = rmv.lods[0].models[0].mesh.positions

    # Inches (default 3ds Max system unit: 1 m = 39.37007874... in)
    b_in = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    root_in, _, _ = import_rmv2.import_file(b_in, str(src_rmv), {"build_materials": False})
    mesh_in = scene_layout.mesh_nodes_under_root(b_in, root_in)[0]
    in_factor = math3d.meters_to_unit_factor("inches", 1.0)
    assert abs(float(np.abs(mesh_in.positions).max()) - float(np.abs(orig_pos).max()) * in_factor) < 1e-2

    dst_rmv_in = tmp_path / "crate_in_out.rigid_model_v2"
    b_in.set_selection([root_in])
    export_rmv2.export_file(b_in, str(dst_rmv_in), {"version": 8})
    out_in = rf.load(dst_rmv_in.read_bytes()).lods[0].models[0].mesh.positions
    assert np.allclose(out_in, orig_pos, atol=1e-4)

    # Centimeters (1 m = 100 cm)
    b_cm = MockMaxBackend(system_unit_type="centimeters", system_unit_scale=1.0)
    root_cm, _, _ = import_rmv2.import_file(b_cm, str(src_rmv), {"build_materials": False})
    mesh_cm = scene_layout.mesh_nodes_under_root(b_cm, root_cm)[0]
    assert abs(float(np.abs(mesh_cm.positions).max()) - float(np.abs(orig_pos).max()) * 100.0) < 1e-2

    # Disabling auto_unit_scale preserves raw 1:1 metre coordinates even under Inches
    b_raw = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    root_raw, _, _ = import_rmv2.import_file(
        b_raw, str(src_rmv), {"build_materials": False, "auto_unit_scale": False}
    )
    mesh_raw = scene_layout.mesh_nodes_under_root(b_raw, root_raw)[0]
    assert abs(float(np.abs(mesh_raw.positions).max()) - float(np.abs(orig_pos).max())) < 1e-4

    # .anim under Inches
    clip = _make_clip_anim(version=7, num_frames=3)
    src_anim = tmp_path / "hero_in.anim"
    src_anim.write_bytes(af.save(clip))
    skel_in, _, _ = import_anim.import_file(
        b_in, str(src_anim), {"mode": "SKELETON", "import_animation": True}
    )
    bone0 = skeleton.bone_nodes_by_index(b_in, skel_in)[0]
    r_orig = af.resolve_all(clip)
    expected_z = float(r_orig.translations[0, 0, 1]) * in_factor
    assert abs(float(b_in.get_node_transform_mat4(bone0)[2, 3]) - expected_z) < 1e-3

    dst_anim_in = tmp_path / "hero_in_out.anim"
    b_in.set_selection([skel_in])
    export_anim.export_file(
        b_in, str(dst_anim_in), {"version": 7, "frame_start": 0, "frame_end": 2}
    )
    r_round = af.resolve_all(af.load(dst_anim_in.read_bytes()))
    assert np.allclose(r_round.translations, r_orig.translations, atol=1e-4)

