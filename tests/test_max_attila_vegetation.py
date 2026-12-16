"""Tests for Total War: Attila / Rome II vegetation, billboards, battle grass,
`_tech.cs2.parsed`, `tree_metadata.txt`, and 3ds Max 2026 plugin UI controls."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from max_rmv2 import (
    capabilities,
    export_rmv2,
    import_rmv2,
    materials,
    metadata,
    scene_layout,
)
from tests.mock_max_backend import MockMaxBackend
from tw_formats import cs2_parsed as cp
from tw_formats import rmv2_format as rf

# ---------------------------------------------------------------------------
# Helpers for realistic synthetic Attila assets
# ---------------------------------------------------------------------------


def _make_attila_tree_rmv2(
    bone1_offset: tuple[float, float, float] = (0.4, 0.25, 0.0),
    tints: tuple[tuple[float, float, float, float], ...] = (
        (0.8, 0.7, 0.5, 1.0),
        (0.6, 0.8, 0.4, 1.0),
        (0.9, 0.85, 0.6, 1.0),
    ),
) -> rf.RmvFile:
    """Build a realistic 2-LOD Attila tree RMV2 v6 (LOD0: trunk + canopy, LOD1: billboard)."""
    # Trunk: 4 vertices forming 2 triangles with blended weights so bone1_offset is encoded
    trunk_pos = np.array(
        [
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, 6.0, 0.5],
            [-0.5, 6.0, 0.5],
        ],
        dtype=np.float32,
    )
    trunk = rf.RmvMeshData.empty(4, 0)
    trunk.positions = trunk_pos
    trunk.normals = np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32)
    trunk.tangents = np.tile([1.0, 0.0, 0.0], (4, 1)).astype(np.float32)
    trunk.binormals = np.tile([0.0, 1.0, 0.0], (4, 1)).astype(np.float32)
    trunk.uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    trunk.colours = np.array(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [0.9, 0.9, 0.9, 0.35],
            [0.9, 0.9, 0.9, 0.35],
        ],
        dtype=np.float32,
    )
    trunk.extras["weights_and_bone"] = np.array(
        [
            [0.9, 0.1, 1.0, 2.0],
            [0.9, 0.1, 1.0, 2.0],
            [0.3, 0.7, 1.0, 2.0],
            [0.3, 0.7, 1.0, 2.0],
        ],
        dtype=np.float32,
    )
    trunk.vegetation_bone1_offset = bone1_offset
    trunk.indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

    # Canopy leaf card: pure w1=1.0 (bone 2) inheriting sibling trunk bone1_offset
    leaf_pos = np.array(
        [
            [-3.0, 5.0, -2.0],
            [3.0, 5.0, -2.0],
            [3.0, 10.0, 2.0],
            [-3.0, 10.0, 2.0],
        ],
        dtype=np.float32,
    )
    leaf = rf.RmvMeshData.empty(4, 0)
    leaf.positions = leaf_pos
    leaf.normals = np.tile([0.0, 1.0, 0.0], (4, 1)).astype(np.float32)
    leaf.tangents = np.tile([1.0, 0.0, 0.0], (4, 1)).astype(np.float32)
    leaf.binormals = np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32)
    leaf.uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    leaf.colours = np.array(
        [
            [0.8, 0.9, 0.7, 0.6],
            [0.8, 0.9, 0.7, 0.6],
            [0.8, 0.9, 0.7, 0.95],
            [0.8, 0.9, 0.7, 0.95],
        ],
        dtype=np.float32,
    )
    leaf.extras["weights_and_bone"] = np.tile(
        np.array([0.0, 1.0, 2.0, 0.0], dtype=np.float32), (4, 1)
    )
    leaf.vegetation_bone1_offset = bone1_offset
    leaf.indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

    vec4_tints = [(i + 1, tints[i]) for i in range(3)]
    mat_trunk = rf.WeightedMaterial(
        material_id=rf.MAT_TREE,
        vertex_format=rf.VF_VEGETATION,
        model_name="oak_lod01 subobject 0",
        textures=[
            (0, "battleterrain/vegetation/trees/textures/oak/oak_bark_diffuse.dds"),
            (1, "battleterrain/vegetation/trees/textures/oak/oak_bark_normal.dds"),
            (11, "commontextures/test_gray.dds"),
            (12, "commontextures/test_gloss_map.dds"),
        ],
        vec4_params=list(vec4_tints),
    )
    mat_leaf = rf.WeightedMaterial(
        material_id=rf.MAT_TREE_LEAF,
        vertex_format=rf.VF_VEGETATION,
        model_name="oak_lod01 subobject 1",
        textures=[
            (0, "battleterrain/vegetation/trees/textures/oak/oak_leaves_diffuse.dds"),
            (1, "battleterrain/vegetation/trees/textures/oak/oak_leaves_normal.dds"),
            (11, "commontextures/test_gray.dds"),
            (12, "commontextures/test_gloss_map.dds"),
        ],
        vec4_params=list(vec4_tints),
    )

    # Distant billboard (LOD1, mat 89, declared VF 7)
    bb_mesh = rf.RmvMeshData.empty(4, 0)
    bb_mesh.positions = np.array(
        [
            [-3.0, 10.0, 0.0],
            [3.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
            [3.0, 10.0, 0.0],
        ],
        dtype=np.float32,
    )
    bb_mesh.uv0 = np.array(
        [[0.25, 0.0], [0.0, 1.0], [0.25, 1.0], [0.0, 0.0]], dtype=np.float32
    )
    bb_mesh.indices = np.array([0, 2, 1, 0, 1, 3], dtype=np.uint16)
    mat_bb = rf.WeightedMaterial(
        material_id=rf.MAT_TREE_BILLBOARD,
        vertex_format=rf.VF_POSITION_UV,
        model_name="generated_billboard",
        textures=[
            (0, "battleterrain/vegetation/trees/textures/oak/oak_a_billboard_diffuse.dds")
        ],
        vec4_params=list(vec4_tints),
    )

    lod0 = rf.RmvLod(
        camera_distance=100.0,
        lod_level=0,
        models=[
            rf.RmvModel(material=mat_trunk, mesh=trunk, shader_name="default_dry"),
            rf.RmvModel(material=mat_leaf, mesh=leaf, shader_name="default_dry"),
        ],
    )
    lod1 = rf.RmvLod(
        camera_distance=500.0,
        lod_level=1,
        models=[
            rf.RmvModel(material=mat_bb, mesh=bb_mesh, shader_name="default"),
        ],
    )
    return rf.RmvFile(version=6, skeleton_name="tree", lods=[lod0, lod1])


def _make_attila_grass_rmv2(version: int = 6) -> rf.RmvFile:
    """Build a 2-triangle unshared Attila battle grass RMV2 (`mat 69`, `VF_GRASS`)."""
    mesh = rf.RmvMeshData.empty(6, 0)
    mesh.positions = np.array(
        [
            [-0.4, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 0.6, 0.1],
            [0.0, 0.0, -0.4],
            [0.0, 0.0, 0.4],
            [0.1, 0.55, 0.0],
        ],
        dtype=np.float32,
    )
    mesh.normals = np.tile([0.0, 1.0, 0.0], (6, 1)).astype(np.float32)
    mesh.uv0 = np.array(
        [[0.0, 1.0], [1.0, 1.0], [0.5, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.0]],
        dtype=np.float32,
    )
    mesh.colours = np.array(
        [
            [0.9, 0.95, 0.85, 0.0],
            [0.9, 0.95, 0.85, 0.0],
            [0.9, 0.95, 0.85, 1.0],
            [0.85, 0.9, 0.8, 0.0],
            [0.85, 0.9, 0.8, 0.0],
            [0.85, 0.9, 0.8, 0.9],
        ],
        dtype=np.float32,
    )
    mesh.indices = np.arange(6, dtype=np.uint16)

    mat = rf.WeightedMaterial(
        material_id=rf.MAT_GRASS,
        vertex_format=rf.VF_GRASS,
        model_name="grass_card",
        textures=[
            (0, "battleterrain/grass/textures/grass_diffuse.dds"),
            (11, "commontextures/test_gray.dds"),
            (12, "commontextures/test_gloss_map.dds"),
        ],
    )
    lod0 = rf.RmvLod(
        camera_distance=100.0,
        lod_level=0,
        models=[rf.RmvModel(material=mat, mesh=mesh, shader_name="default_dry")],
    )
    return rf.RmvFile(version=version, skeleton_name="", lods=[lod0])


# ---------------------------------------------------------------------------
# 1. Binary format tests (`cs2_parsed` & `rmv2_format`)
# ---------------------------------------------------------------------------


def test_cs2_parsed_build_and_byte_identical_roundtrip(tmp_path: Path) -> None:
    pos0 = np.array([[0, 0, 0], [1, 0, 0], [0, 3, 0]], dtype=np.float32)
    idx0 = np.array([0, 1, 2], dtype=np.uint16)
    pos1 = np.array([[-1, 2, 0], [1, 2, 0], [0, 6, 1]], dtype=np.float32)
    idx1 = np.array([0, 1, 2], dtype=np.uint16)

    tech = cp.build_cs2_parsed_from_meshes([(pos0, idx0), (pos1, idx1)])
    assert tech.version == 0
    assert tech.section_name == "lowest_lod"
    assert len(tech.vertices) == 6
    assert len(tech.faces) == 2
    assert tech.faces[0].submesh_index == 0
    assert tech.faces[1].submesh_index == 1
    assert len(tech.emitters) == 2
    assert len(tech.emitter_face_groups) == 2
    assert sorted(i for grp in tech.emitter_face_groups for i in grp) == [0, 1]

    raw = cp.save_cs2_parsed(tech)
    parsed = cp.load_cs2_parsed(raw)
    assert cp.save_cs2_parsed(parsed) == raw
    np.testing.assert_allclose(parsed.vertices[:3], pos0)
    np.testing.assert_allclose(parsed.vertices[3:], pos1)

    with pytest.raises(cp.Cs2ParsedError):
        cp.load_cs2_parsed(raw[:10])


def test_tree_metadata_lookup_and_format(tmp_path: Path) -> None:
    trees_dir = tmp_path / "battleterrain" / "vegetation" / "trees"
    oak_dir = trees_dir / "oak"
    oak_dir.mkdir(parents=True)
    meta_file = trees_dir / "tree_metadata.txt"
    meta_file.write_text(
        "Filename\tCollX\tCollY\tCollZ\tCollHeight\tCollRadius\tLod1\tLod2\tLod3\tLod4\tBurnable\n"
        "battleterrain/vegetation/trees/oak/oak_a.rigid_model_v2\t0.1\t0\t-0.05\t9.5\t0.55\t80\t160\t300\t3000\t1\n"
        "battleterrain/vegetation/trees/stones/stonea.rigid_model_v2\t0\t0\t0\t0.8\t1.2\t80\t160\t300\t3000\t0\n",
        encoding="utf-8",
    )
    rmv_path = oak_dir / "oak_a.rigid_model_v2"
    rmv_path.write_bytes(b"")

    entry = cp.find_tree_metadata_entry(str(rmv_path))
    assert entry is not None
    assert entry.filename.endswith("oak/oak_a.rigid_model_v2")
    assert entry.coll_x == pytest.approx(0.1)
    assert entry.coll_z == pytest.approx(-0.05)
    assert entry.coll_height == pytest.approx(9.5)
    assert entry.coll_radius == pytest.approx(0.55)
    assert entry.burnable is True

    row = cp.format_tree_metadata_row(
        entry.filename,
        coll_center=(entry.coll_x, entry.coll_y, entry.coll_z),
        coll_height=entry.coll_height,
        coll_radius=entry.coll_radius,
        burnable=entry.burnable,
    )
    assert row.startswith("battleterrain/vegetation/trees/oak/oak_a.rigid_model_v2\t")
    assert row.endswith("\t1")


def test_rmv2_attila_bone1_propagation_and_billboard_declared_vf() -> None:
    rmv = _make_attila_tree_rmv2(bone1_offset=(0.42, 0.18, -0.05))
    blob = rf.save(rmv)
    loaded = rf.load(blob)

    trunk_m = loaded.lods[0].models[0]
    leaf_m = loaded.lods[0].models[1]
    bb_m = loaded.lods[1].models[0]

    # Bone 1 offset inferred on blended trunk and propagated to sibling pure-w1 canopy
    np.testing.assert_allclose(trunk_m.mesh.vegetation_bone1_offset, (0.42, 0.18, -0.05), atol=1e-2)
    np.testing.assert_allclose(leaf_m.mesh.vegetation_bone1_offset, (0.42, 0.18, -0.05), atol=1e-2)
    np.testing.assert_allclose(leaf_m.mesh.positions, rmv.lods[0].models[1].mesh.positions, atol=2e-2)

    # Billboard material writes declared_vf = 7 (VF_ROME2_TREE) while using 12B VF_POSITION_UV
    assert bb_m.material.material_id == rf.MAT_TREE_BILLBOARD
    assert bb_m.material.vertex_format == rf.VF_POSITION_UV
    assert rf.declared_format_id(rf.VF_POSITION_UV, rf.MAT_TREE_BILLBOARD) == rf.VF_ROME2_TREE


# ---------------------------------------------------------------------------
# 2. Full 3ds Max import/export roundtrips (trees, grass, billboards, cs2)
# ---------------------------------------------------------------------------


def test_attila_tree_full_roundtrip_with_tech_cs2_and_live_vfx_edit(tmp_path: Path) -> None:
    trees_dir = tmp_path / "battleterrain" / "vegetation" / "trees"
    oak_dir = trees_dir / "oak"
    oak_dir.mkdir(parents=True)
    (trees_dir / "tree_metadata.txt").write_text(
        "Filename\tCollX\tCollY\tCollZ\tCollHeight\tCollRadius\tLod1\tLod2\tLod3\tLod4\tBurnable\n"
        "battleterrain/vegetation/trees/oak/oak_a.rigid_model_v2\t0.15\t0\t-0.1\t8.5\t0.45\t80\t160\t300\t3000\t1\n",
        encoding="utf-8",
    )

    rmv = _make_attila_tree_rmv2()
    src_rmv = oak_dir / "oak_a.rigid_model_v2"
    src_rmv.write_bytes(rf.save(rmv))

    lod0_models = rmv.lods[0].models
    tech_in = cp.build_cs2_parsed_from_meshes(
        [(m.mesh.positions, m.mesh.indices) for m in lod0_models],
        emitters=[
            cp.Cs2ParsedVfxEmitter.from_position((0.0, 2.0, 0.0)),
            cp.Cs2ParsedVfxEmitter.from_position((0.5, 6.5, -0.5)),
        ],
    )
    src_cs2 = Path(cp.companion_cs2_parsed_path(str(src_rmv)))
    src_cs2.write_bytes(cp.save_cs2_parsed(tech_in))

    backend = MockMaxBackend()
    root, stats, warnings = import_rmv2.import_file(
        backend,
        str(src_rmv),
        {
            "auto_unit_scale": False,
            "build_materials": False,
            "import_tech_cs2_vfx": True,
        },
    )
    assert root is not None
    assert not warnings
    assert stats["tech_cs2"] is True
    assert stats["tech_cs2_vfx"] == 2

    rs = metadata.read_root_settings(backend, root)
    assert rs is not None
    assert rs.has_tech_cs2 is True
    assert len(rs.tech_cs2_vfx_emitters) == 2
    assert rs.tree_meta_coll_height == pytest.approx(8.5)
    assert rs.tree_meta_coll_radius == pytest.approx(0.45)
    assert rs.tree_meta_burnable is True

    # Move the first live TechVFX Point helper in 3ds Max and verify export reads it!
    vfx_group = import_rmv2.find_tech_vfx_group(backend, root)
    assert vfx_group is not None
    vfx_children = backend.get_node_children(vfx_group)
    assert len(vfx_children) == 2
    # Move emitter 0 to game-space (1.25, 3.5, -0.75) using game_to_max_v
    from max_rmv2 import math3d

    moved_m4 = np.eye(4, dtype=np.float64)
    moved_m4[:3, 3] = math3d.game_to_max_v((1.25, 3.5, -0.75))
    backend.set_node_transform_mat4(vfx_children[0], moved_m4)

    dst_rmv = tmp_path / "oak_a_out.rigid_model_v2"
    backend.set_selection([root])
    exp_stats, exp_warnings = export_rmv2.export_file(
        backend, str(dst_rmv), {"auto_unit_scale": False}
    )
    assert not exp_warnings
    assert exp_stats["tech_cs2_bytes"] > 0

    out_rmv = rf.load(dst_rmv.read_bytes())
    assert out_rmv.version == 6
    assert out_rmv.skeleton_name == "tree"
    assert len(out_rmv.lods) == 2
    assert out_rmv.lods[0].models[0].shader_name == "default_dry"
    assert out_rmv.lods[1].models[0].material.material_id == rf.MAT_TREE_BILLBOARD
    assert out_rmv.lods[1].models[0].material.vertex_format == rf.VF_POSITION_UV
    # Verify vec4 tint params preserved
    tints_out = dict(out_rmv.lods[0].models[1].material.vec4_params)
    np.testing.assert_allclose(tints_out[1], (0.8, 0.7, 0.5, 1.0), atol=1e-4)

    dst_cs2 = Path(cp.companion_cs2_parsed_path(str(dst_rmv)))
    assert dst_cs2.is_file()
    out_tech = cp.load_cs2_parsed(dst_cs2.read_bytes())
    assert len(out_tech.faces) == 4  # 2 trunk tris + 2 leaf tris (billboard excluded!)
    assert len(out_tech.emitters) == 2
    np.testing.assert_allclose(out_tech.emitters[0].position, (1.25, 3.5, -0.75), atol=1e-4)
    np.testing.assert_allclose(out_tech.emitters[1].position, (0.5, 6.5, -0.5), atol=1e-4)


@pytest.mark.parametrize("version", [5, 6])
def test_attila_battle_grass_roundtrip(tmp_path: Path, version: int) -> None:
    rmv = _make_attila_grass_rmv2(version=version)
    src = tmp_path / f"grass_v{version}.rigid_model_v2"
    dst = tmp_path / f"grass_v{version}_out.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    backend = MockMaxBackend()
    root, stats, warns = import_rmv2.import_file(
        backend, str(src), {"auto_unit_scale": False, "build_materials": False}
    )
    assert root is not None
    assert not warns
    assert stats["meshes"] == 1

    backend.set_selection([root])
    exp_stats, exp_warns = export_rmv2.export_file(
        backend, str(dst), {"auto_unit_scale": False}
    )
    assert not exp_warns
    assert exp_stats["tech_cs2_bytes"] == 0

    out = rf.load(dst.read_bytes())
    assert out.version == version
    om = out.lods[0].models[0]
    assert om.material.material_id == rf.MAT_GRASS
    assert om.material.vertex_format == rf.VF_GRASS
    assert om.shader_name == "default_dry"
    # Unshared per-triangle corners: index[k] == k
    assert om.mesh.vertex_count == 6
    np.testing.assert_array_equal(om.mesh.indices, np.arange(6, dtype=np.uint16))
    assert "face_normal" in om.mesh.extras
    # Check face_normal is unit length
    fn_norms = np.linalg.norm(om.mesh.extras["face_normal"], axis=1)
    np.testing.assert_allclose(fn_norms, 1.0, atol=0.05)


def test_attila_scratch_export_and_billboard_generator(tmp_path: Path) -> None:
    backend = MockMaxBackend()
    root = scene_layout.new_root(backend, "custom_pine", skeleton_name="", version=6)
    lod0 = scene_layout.new_lod(backend, root, "custom_pine_lod0", level=0, camera_distance=100.0)

    # Create a simple unpainted scratch pyramid mesh (Max Z-up: x in [-2, 2], y in [-1.5, 1.5], z in [0, 9])
    verts = np.array(
        [
            [-2.0, -1.5, 0.0],
            [2.0, -1.5, 0.0],
            [2.0, 1.5, 0.0],
            [-2.0, 1.5, 0.0],
            [0.0, 0.0, 9.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
    uv0 = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], dtype=np.float32)
    node = backend.create_mesh_node("pine_canopy", verts, tris, uv0=uv0, parent=lod0)
    ms = metadata.MeshSettings(
        model_name="pine_canopy",
        material_id="tree_leaf",
        material_id_raw=rf.MAT_TREE_LEAF,
        vertex_format="AUTO",
        shader_name="",
        textures=[
            metadata.TextureSlot.from_int(
                0, "battleterrain/vegetation/trees/textures/pine/pine_diffuse.dds"
            )
        ],
        textures_initialized=True,
    )
    metadata.write_mesh_settings(backend, node, ms)

    # Generate billboard quad automatically from 3D LOD0 bounds
    bb_node, info = export_rmv2.create_attila_billboard_node(
        backend, root, auto_unit_scale=False
    )
    assert info["radius"] == pytest.approx(2.0, abs=1e-4)
    assert info["height"] == pytest.approx(9.0, abs=1e-4)
    bb_ms = metadata.read_mesh_settings(backend, bb_node)
    assert bb_ms.material_id == "tree_billboard_material"
    assert bb_ms.vertex_format == "POSITION_UV"
    assert bb_ms.textures[0].path.endswith("textures/pine/custom_pine_billboard_diffuse.dds")

    # Auto-generate fire VFX emitters so _tech.cs2.parsed is enabled
    emitters = export_rmv2.auto_generate_tech_cs2_vfx(
        backend, root, auto_unit_scale=False, spawn_helpers=False
    )
    assert len(emitters) == 2

    dst = tmp_path / "custom_pine.rigid_model_v2"
    backend.set_selection([root])
    stats, warns = export_rmv2.export_file(backend, str(dst), {"auto_unit_scale": False})
    assert not warns
    assert stats["lods"] == 2
    assert stats["tech_cs2_bytes"] > 0

    out = rf.load(dst.read_bytes())
    assert out.skeleton_name == "tree"
    m0 = out.lods[0].models[0]
    assert m0.material.material_id == rf.MAT_TREE_LEAF
    assert m0.material.vertex_format == rf.VF_VEGETATION
    assert m0.shader_name == "default_dry"
    # Neutral white tint defaults written automatically
    assert {idx for idx, _ in m0.material.vec4_params} >= {1, 2, 3}
    # Unpainted scratch mesh defaults RGBA to (1, 1, 1, 0)
    np.testing.assert_allclose(m0.mesh.colours[:, :3], 1.0, atol=1e-2)
    np.testing.assert_allclose(m0.mesh.colours[:, 3], 0.0, atol=1e-2)

    bb_m = out.lods[1].models[0]
    assert bb_m.material.material_id == rf.MAT_TREE_BILLBOARD
    assert bb_m.material.vertex_format == rf.VF_POSITION_UV
    assert bb_m.mesh.vertex_count == 4
    assert len(bb_m.mesh.indices) == 6
    assert bb_m.mesh.uv0[:, 0].max() == pytest.approx(0.25, abs=1e-3)


def test_attila_material_preview_placeholder_filter_and_seasonal_fallback(tmp_path: Path) -> None:
    # Check placeholder filtering and alpha modes
    raw_tex = [
        (0, "battleterrain/vegetation/trees/textures/oak/oak_diffuse.dds"),
        (1, "battleterrain/vegetation/trees/textures/oak/oak_normal.dds"),
        (11, "commontextures/test_gray.dds"),
        (12, "commontextures/test_gloss_map.dds"),
    ]
    t_bark, a_bark = materials.preview_textures_and_alpha(rf.MAT_TREE, raw_tex, "NONE")
    assert a_bark == "OPAQUE"
    assert [t for t, _ in t_bark] == [0, 1]

    t_leaf, a_leaf = materials.preview_textures_and_alpha(rf.MAT_TREE_LEAF, raw_tex, "NONE")
    assert a_leaf == "TRANSPARENT"
    assert [t for t, _ in t_leaf] == [0, 1]

    _, a_bb = materials.preview_textures_and_alpha(rf.MAT_TREE_BILLBOARD, raw_tex[:1], "NONE")
    assert a_bb == "TRANSPARENT"

    _, a_grass = materials.preview_textures_and_alpha(rf.MAT_GRASS, raw_tex, "NONE")
    assert a_grass == "TRANSPARENT"

    # Check seasonal diffuse fallback and sibling ../textures/<species>/ resolution
    model_dir = tmp_path / "trees" / "beech"
    tex_dir = tmp_path / "trees" / "textures" / "beech"
    model_dir.mkdir(parents=True)
    tex_dir.mkdir(parents=True)
    seasonal = tex_dir / "beech_leaves_su_diffuse.dds"
    seasonal.write_bytes(b"DDS ")

    resolved = materials.resolve_texture_path(
        "battleterrain/vegetation/trees/textures/beech/beech_leaves_diffuse.dds",
        texture_root="",
        fallback_dir=str(model_dir),
        texture_type=0,
    )
    assert resolved == str(seasonal)


# ---------------------------------------------------------------------------
# 3. Offscreen PySide6 UI tests (dialogs & MainPanel)
# ---------------------------------------------------------------------------


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_attila_dialogs_options_and_persistence(qapp, tmp_path: Path) -> None:
    from PySide6 import QtCore

    from max_rmv2.ui.dialogs import ExportRmv2Dialog, ImportRmv2Dialog

    ini = str(tmp_path / "ui_attila.ini")
    qs = QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)

    imp1 = ImportRmv2Dialog(qsettings=qs)
    assert imp1.get_options()["import_tech_cs2_vfx"] is False
    imp1.import_tech_cs2_vfx_check.setChecked(True)
    assert imp1.get_options()["import_tech_cs2_vfx"] is True
    # Turning off helpers disables import_tech_cs2_vfx in get_options()
    imp1.create_helpers_check.setChecked(False)
    assert imp1.import_tech_cs2_vfx_check.isEnabled() is False
    assert imp1.get_options()["import_tech_cs2_vfx"] is False
    imp1.create_helpers_check.setChecked(True)
    imp1._save_dialog_settings()
    imp1.close()

    imp2 = ImportRmv2Dialog(qsettings=qs)
    assert imp2.import_tech_cs2_vfx_check.isChecked() is True
    assert imp2.get_options()["import_tech_cs2_vfx"] is True
    imp2.close()

    exp = ExportRmv2Dialog()
    assert exp.get_options()["write_tech_cs2"] is True
    exp.write_tech_cs2_check.setChecked(False)
    assert exp.get_options()["write_tech_cs2"] is False
    exp.close()


def test_main_panel_attila_controls_presets_tints_and_actions(qapp, tmp_path: Path) -> None:
    from PySide6 import QtCore

    from max_rmv2.ui.main_panel import TotalWarDockWidget

    backend = MockMaxBackend()
    panel = TotalWarDockWidget(
        backend=backend,
        qsettings=QtCore.QSettings(
            str(tmp_path / "panel.ini"), QtCore.QSettings.Format.IniFormat
        ),
        interactive=False,
    )

    # Create v6 root + LOD0 + mesh
    root = scene_layout.new_root(backend, "beech_test", skeleton_name="tree", version=6)
    lod0 = scene_layout.new_lod(backend, root, "beech_test_lod0", level=0, camera_distance=100.0)
    verts = np.array(
        [[-1.5, -1.5, 0.0], [1.5, -1.5, 0.0], [0.0, 1.5, 8.0]], dtype=np.float32
    )
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    mesh_node = backend.create_mesh_node("beech_trunk", verts, tris, parent=lod0)

    # Capabilities check
    assert "attila_tech_cs2" in capabilities.collection_caps("RMV2", 6)
    assert "attila_tech_cs2" in capabilities.collection_caps("RMV2", 5)
    assert "attila_tech_cs2" not in capabilities.collection_caps("RMV2", 8)
    assert "attila_tech_cs2" not in capabilities.collection_caps("RMV2", 2)

    backend.set_selection([mesh_node])
    panel.refresh_from_selection()
    assert not panel.root_attila_tech_group.isHidden()
    assert not panel.mesh_attila_veg_group.isHidden()

    # Apply Tree Bark preset
    idx = panel.mesh_attila_preset_combo.findData("TREE", QtCore.Qt.ItemDataRole.UserRole)
    assert idx >= 0
    panel.mesh_attila_preset_combo.setCurrentIndex(idx)
    panel.action_apply_attila_preset()

    ms = metadata.read_mesh_settings(backend, mesh_node)
    assert ms.material_id == "tree"
    assert ms.vertex_format == "VEGETATION"
    assert ms.shader_name == "default_dry"
    assert not panel.mesh_attila_tint_container.isHidden()
    assert not panel.mesh_attila_b1_container.isHidden()

    # Edit tint 1 and Bone 1 offset via UI spinboxes
    panel.mesh_attila_tint_spins[0][0].setValue(0.45)
    panel.mesh_attila_tint_spins[0][1].setValue(0.65)
    panel.mesh_attila_tint_spins[0][2].setValue(0.25)
    panel.mesh_attila_b1_tx.setValue(0.35)
    panel.mesh_attila_b1_ty.setValue(0.15)
    ms2 = metadata.read_mesh_settings(backend, mesh_node)
    tints = metadata.get_attila_tint_colours(ms2)
    assert tints[0][:3] == pytest.approx([0.45, 0.65, 0.25], abs=1e-3)
    assert metadata.get_attila_bone1_offset(ms2) == pytest.approx([0.35, 0.15, 0.0], abs=1e-4)

    # Test Auto-Gen 2 Emitters + Spawn Fire VFX + Generate Billboard + Copy tree_metadata row
    panel.action_auto_generate_tech_vfx()
    rs = metadata.read_root_settings(backend, root)
    assert rs is not None and rs.has_tech_cs2 is True
    assert len(rs.tech_cs2_vfx_emitters) == 2

    panel.action_spawn_tech_vfx_helpers()
    assert import_rmv2.find_tech_vfx_group(backend, root) is not None
    assert "live helper" in panel.root_tech_vfx_label.text()

    panel.action_generate_attila_billboard()
    lods = scene_layout.lod_children(backend, root)
    assert len(lods) == 2

    panel.root_tmeta_height.setValue(8.0)
    panel.root_tmeta_radius.setValue(0.5)
    panel.action_copy_tree_metadata_row()
    assert "beech_test.rigid_model_v2\t" in panel.io_log.toPlainText()

    # Switch root to v8 -> Attila groups hide cleanly
    v8_idx = panel.root_version_combo.findData(8, QtCore.Qt.ItemDataRole.UserRole)
    panel.root_version_combo.setCurrentIndex(v8_idx)
    assert panel.root_attila_tech_group.isHidden()
    assert panel.mesh_attila_veg_group.isHidden()

    panel.close()
