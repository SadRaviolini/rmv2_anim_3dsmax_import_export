"""Tests for Shogun 2 Vegetation (.rigid_model_v2, .tree_mesh, .collision, v0-v2)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from max_rmv2 import export_rmv2, import_rmv2, metadata, scene_layout
from max_rmv2.max_backend import LiveMaxBackend
from max_rmv2.ui.dialogs import ExportRmv2Dialog, ImportRmv2Dialog
from max_rmv2.ui.main_panel import TotalWarDockWidget
from tests.mock_max_backend import MockMaxBackend
from tests.test_max_normals import _FakeMaxRuntime, _FakePoint3
from tw_formats import rmv2_format as rf


def _build_synthetic_oak_tree(
    *,
    version: int = 2,
    m1_ty: float = 0.4378,
    branch_mid: int = rf.MAT_S2_TREE_BRANCH,
    leaf_mid: int = rf.MAT_S2_TREE_LEAF,
    billboard_mid: int | None = rf.MAT_S2_TREE_BILLBOARD,
    include_weights_bone: bool = True,
    tex_stem: str = "battleterrain/vegetation/climate/japan_lowland/trees/oak",
    bb_tex_stem: str = "battleterrain/vegetation/climate/japan_lowland/trees/oak_a_billboard",
) -> tuple[rf.RmvFile, rf.TreeCollision]:
    """Create a multi-LOD Shogun 2 tree with back-to-back leaf cards and indexed billboard."""
    m0 = rf.IDENTITY_3X4
    m1 = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, float(m1_ty), 0.0, 0.0, 1.0, 0.0)
    use_mats = branch_mid in rf.S2_TREE_MATRIX_MATERIAL_IDS
    leaf_fmt = rf.VF_S2_TREE_V3 if leaf_mid == rf.MAT_S2_TREE_LEAF else rf.VF_S2_TREE_LEGACY
    branch_fmt = (
        rf.VF_S2_TREE_V3 if branch_mid == rf.MAT_S2_TREE_BRANCH else rf.VF_S2_TREE_LEGACY
    )

    # Back-to-back duplicated leaf card (6 unshared corners = front + back tri)
    # Both faces keep the exact same outward spherical canopy normal!
    front_p = np.array(
        [[1.0, 6.0, -1.0], [1.8, 7.2, -0.4], [0.4, 7.0, 0.3]], dtype=np.float32
    )
    leaf_pos = np.vstack([front_p, front_p[[0, 2, 1]]])
    out_n = np.array([-0.0683, 0.8140, -0.5771], dtype=np.float32)
    out_n /= float(np.linalg.norm(out_n))
    leaf_mesh = rf.RmvMeshData.empty(6, 0)
    leaf_mesh.positions = leaf_pos
    leaf_mesh.normals = np.tile(out_n, (6, 1))
    leaf_mesh.tangents = np.tile(np.array([1.0, 0.0, 0.0], np.float32), (6, 1))
    leaf_mesh.binormals = np.tile(np.array([0.0, 0.5771, 0.8140], np.float32), (6, 1))
    leaf_mesh.uv0 = np.array(
        [
            [0.25, 0.25],
            [0.75, 0.5],
            [0.5, 0.75],
            [0.25, 0.25],
            [0.5, 0.75],
            [0.75, 0.5],
        ],
        dtype=np.float32,
    )
    leaf_mesh.colours = np.tile(np.array([1.0, 1.0, 1.0, 0.25], np.float32), (6, 1))
    if include_weights_bone:
        leaf_mesh.extras["weights_and_bone"] = np.tile(
            np.array([0.0, 1.0, 2.0, 0.0], np.float32), (6, 1)
        )
    leaf_mesh.indices = np.arange(6, dtype=np.uint16)

    leaf_mat = rf.Shogun2Material.build(
        version=version,
        material_id=leaf_mid,
        shader_name="rigid_default",
        texture_paths=(tex_stem,),
        bone_index=None,
        texture_slots=1,
        bone_matrices=(m0, m1) if use_mats else None,
    )
    leaf_mat.vertex_format = leaf_fmt

    # Lower trunk triangle blending bone 0 and bone 1
    branch_mesh = rf.RmvMeshData.empty(3, 0)
    branch_mesh.positions = np.array(
        [[0.2, 0.1, 0.5], [0.25, 1.4, 0.0], [-0.2, 1.4, -0.3]], dtype=np.float32
    )
    branch_mesh.normals = np.tile(np.array([0.4749, 0.4758, 0.7402], np.float32), (3, 1))
    branch_mesh.tangents = np.tile(np.array([0.8687, -0.3879, -0.3081], np.float32), (3, 1))
    branch_mesh.binormals = np.tile(np.array([-0.1405, -0.7896, 0.5977], np.float32), (3, 1))
    branch_mesh.uv0 = np.array([[0.1, 0.2], [0.9, 0.2], [0.5, 1.0]], dtype=np.float32)
    branch_mesh.colours = np.array(
        [[1.0, 1.0, 1.0, 0.05], [1.0, 1.0, 1.0, 0.12], [1.0, 1.0, 1.0, 0.12]],
        dtype=np.float32,
    )
    if include_weights_bone:
        branch_mesh.extras["weights_and_bone"] = np.array(
            [[1.0, 0.0, 1.0, 2.0], [0.8, 0.2, 1.0, 2.0], [0.0, 1.0, 2.0, 0.0]],
            dtype=np.float32,
        )
    branch_mesh.indices = np.arange(3, dtype=np.uint16)

    branch_mat = rf.Shogun2Material.build(
        version=version,
        material_id=branch_mid,
        shader_name="rigid_default",
        texture_paths=(tex_stem,),
        bone_index=None,
        texture_slots=1,
        bone_matrices=(m0, m1) if use_mats else None,
    )
    branch_mat.vertex_format = branch_fmt

    lods = [
        rf.RmvLod(
            camera_distance=40.0,
            lod_level=0,
            models=[
                rf.RmvModel(
                    material=leaf_mat,
                    mesh=leaf_mesh,
                    render_flag=0,
                    shader_name="rigid_default",
                ),
                rf.RmvModel(
                    material=branch_mat,
                    mesh=branch_mesh,
                    render_flag=0,
                    shader_name="rigid_default",
                ),
            ],
        )
    ]

    if billboard_mid is not None:
        # Genuinely indexed billboard quad (4 verts, 6 indices)
        bb_mesh = rf.RmvMeshData.empty(4, 0)
        bb_mesh.positions = np.array(
            [
                [-4.0, 0.0, 0.1],
                [4.0, 0.0, 0.1],
                [4.0, 8.0, 0.1],
                [-4.0, 8.0, 0.1],
            ],
            dtype=np.float32,
        )
        bb_n = np.array([-0.4456, 0.8867, 0.1236], dtype=np.float32)
        bb_n /= float(np.linalg.norm(bb_n))
        bb_mesh.normals = np.tile(bb_n, (4, 1))
        bb_mesh.uv0 = np.array(
            [[0.0, 1.0], [0.25, 1.0], [0.25, 0.0], [0.0, 0.0]], dtype=np.float32
        )
        bb_mesh.colours = np.zeros((4, 4), dtype=np.float32)
        bb_mesh.indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)

        bb_mat = rf.Shogun2Material.build(
            version=version,
            material_id=billboard_mid,
            shader_name="rigid_default",
            texture_paths=(bb_tex_stem,),
            bone_index=None,
            texture_slots=1,
        )
        bb_mat.vertex_format = rf.VF_S2_TREE_BILLBOARD
        lods.append(
            rf.RmvLod(
                camera_distance=200.0,
                lod_level=1,
                models=[
                    rf.RmvModel(
                        material=bb_mat,
                        mesh=bb_mesh,
                        render_flag=0,
                        shader_name="rigid_default",
                    )
                ],
            )
        )

    rmv = rf.RmvFile(version=version, lods=lods)
    reloaded = rf.load(rf.save(rmv))
    mins = [m.computed_bbox()[0] for lod in reloaded.lods for m in lod.models]
    maxs = [m.computed_bbox()[1] for lod in reloaded.lods for m in lod.models]
    col = rf.TreeCollision(
        center=(0.093, 0.0, 0.083),
        radius=0.208,
        bbox_min=tuple(float(v) for v in np.min(mins, axis=0)),
        bbox_max=tuple(float(v) for v in np.max(maxs, axis=0)),
    )
    return reloaded, col


@pytest.mark.parametrize(
    "unit_type,import_poly",
    [("inches", False), ("meters", True)],
)
def test_shogun2_tree_v2_and_collision_roundtrip_units_and_poly(
    tmp_path: Path, unit_type: str, import_poly: bool
) -> None:
    rmv, col = _build_synthetic_oak_tree(version=2, m1_ty=0.4378)
    src = tmp_path / "oak_a.rigid_model_v2"
    src.write_bytes(rf.save(rmv))
    (tmp_path / "oak_a.rigid_model_v2.collision").write_bytes(rf.save_tree_collision(col))

    backend = MockMaxBackend(system_unit_type=unit_type, system_unit_scale=1.0)
    root, stats, warnings = import_rmv2.import_file(
        backend,
        str(src),
        {
            "import_lods": "ALL",
            "build_materials": False,
            "import_as_editable_poly": import_poly,
        },
    )
    assert not warnings
    assert stats["collision"] is True
    assert stats["lods"] == 2
    assert stats["meshes"] == 3

    rs = metadata.read_root_settings(backend, root)
    assert rs is not None
    assert rs.version == 2
    assert rs.has_tree_collision is True
    np.testing.assert_allclose(rs.tree_collision_center, col.center, atol=1e-6)
    assert rs.tree_collision_radius == pytest.approx(col.radius, abs=1e-6)

    meshes = scene_layout.mesh_nodes_under_root(backend, root)
    names = [backend.get_node_name(m) for m in meshes]
    assert any(n.endswith("_leaf_lod0") for n in names)
    assert any(n.endswith("_branch_lod0") for n in names)
    assert any(n.endswith("_billboard_lod1") for n in names)

    exp_mesh_type = "EDITABLE_POLY" if import_poly else "EDITABLE_MESH"
    for m in meshes:
        assert m.mesh_type == exp_mesh_type

    leaf_node = next(m for m in meshes if "_leaf" in backend.get_node_name(m))
    leaf_ms = metadata.read_mesh_settings(backend, leaf_node)
    assert leaf_ms.material_id == "shogun2_tree_leaf"
    assert leaf_ms.vertex_format == "S2_TREE_V3"
    extra = json.loads(leaf_ms.extra_json)
    assert extra["s2_bone_matrices"][1][7] == pytest.approx(0.4378, abs=1e-6)

    # Verify M0/M1 reconstructed Z height in Max metres or inches (approx 6..7.2 m)
    unit_scale = 39.37007874 if unit_type == "inches" else 1.0
    snap = backend.extract_mesh_snapshot(leaf_node)
    assert snap is not None
    world_pos = snap["positions"] @ snap["world_mat4"][:3, :3].T + snap["world_mat4"][:3, 3]
    leaf_max_z = float(world_pos[:, 2].max())
    assert leaf_max_z == pytest.approx(7.2 * unit_scale, abs=0.05 * unit_scale)

    # Export back cleanly with companion .collision
    dst = tmp_path / "oak_roundtrip.rigid_model_v2"
    backend.set_selection([root])
    exp_stats, exp_warnings = export_rmv2.export_file(
        backend,
        str(dst),
        {"source": "AUTO", "version": 2, "write_tree_collision": True},
    )
    assert not exp_warnings
    assert exp_stats["collision_bytes"] == 48
    assert (tmp_path / "oak_roundtrip.rigid_model_v2.collision").is_file()

    out_rmv = rf.load(dst.read_bytes())
    assert out_rmv.version == 2
    assert len(out_rmv.lods) == 2

    out_leaf = out_rmv.lods[0].models[0]
    out_branch = out_rmv.lods[0].models[1]
    out_bb = out_rmv.lods[1].models[0]
    assert out_leaf.material.material_id == rf.MAT_S2_TREE_LEAF
    assert out_leaf.material.vertex_format == rf.VF_S2_TREE_V3
    assert out_leaf.mesh.vertex_count == 6
    assert len(out_leaf.mesh.indices) == 6
    assert out_branch.material.material_id == rf.MAT_S2_TREE_BRANCH
    assert out_branch.mesh.vertex_count == 3
    assert len(out_branch.mesh.indices) == 3
    # Indexed billboard must preserve 4 vertices & 6 indices (not unshared to 6!)
    assert out_bb.material.material_id == rf.MAT_S2_TREE_BILLBOARD
    assert out_bb.material.vertex_format == rf.VF_S2_TREE_BILLBOARD
    assert out_bb.mesh.vertex_count == 4
    assert len(out_bb.mesh.indices) == 6

    np.testing.assert_allclose(
        out_leaf.material.bone_matrices[1],
        rmv.lods[0].models[0].material.bone_matrices[1],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        out_leaf.mesh.positions, rmv.lods[0].models[0].mesh.positions, atol=2e-2
    )
    np.testing.assert_allclose(
        out_leaf.mesh.colours, rmv.lods[0].models[0].mesh.colours, atol=5e-3
    )
    np.testing.assert_allclose(
        out_leaf.mesh.extras["weights_and_bone"],
        rmv.lods[0].models[0].mesh.extras["weights_and_bone"],
        atol=5e-3,
    )
    out_col = rf.load_tree_collision(
        (tmp_path / "oak_roundtrip.rigid_model_v2.collision").read_bytes()
    )
    np.testing.assert_allclose(out_col.center, col.center, atol=1e-5)
    assert out_col.radius == pytest.approx(col.radius, abs=1e-5)


def test_shogun2_tree_geometry_pivot_and_collision_edits_via_ui(
    qtbot, tmp_path: Path
) -> None:
    rmv, col = _build_synthetic_oak_tree(version=2, m1_ty=0.4378)
    src = tmp_path / "oak_edit.rigid_model_v2"
    src.write_bytes(rf.save(rmv))
    (tmp_path / "oak_edit.rigid_model_v2.collision").write_bytes(rf.save_tree_collision(col))

    backend = MockMaxBackend(system_unit_type="meters", system_unit_scale=1.0)
    qs = QtCore.QSettings(str(tmp_path / "ui_edit.ini"), QtCore.QSettings.Format.IniFormat)
    dock = TotalWarDockWidget(backend=backend, qsettings=qs, interactive=False)
    qtbot.addWidget(dock)

    root, _, _ = import_rmv2.import_file(backend, str(src), {"build_materials": False})
    backend.set_selection([root])
    dock.refresh_from_selection()

    assert not dock.root_tree_col_group.isHidden()
    assert dock.root_tree_col_check.isChecked() is True
    dock.root_tree_col_cx.setValue(0.35)
    dock.root_tree_col_cz.setValue(-0.15)
    dock.root_tree_col_radius.setValue(0.45)

    # Select leaf mesh -> shift geometry up by +3m in Max Z (+3m in game Y) -> change M1.ty to 1.25
    meshes = scene_layout.mesh_nodes_under_root(backend, root)
    leaf_node = next(m for m in meshes if "_leaf" in backend.get_node_name(m))
    leaf_node.positions[:, 2] += 3.0

    backend.set_selection([leaf_node])
    dock.refresh_from_selection()
    assert not dock.mesh_s2_pivot_group.isHidden()
    assert dock.mesh_s2_m1_ty.value() == pytest.approx(0.4378, abs=1e-4)
    dock.mesh_s2_m1_ty.setValue(1.25)

    dst = tmp_path / "oak_edited_out.rigid_model_v2"
    backend.set_selection([root])
    stats, warnings = export_rmv2.export_file(backend, str(dst), {"source": "AUTO"})
    assert not warnings
    assert stats["collision_bytes"] == 48

    re_rmv = rf.load(dst.read_bytes())
    re_leaf = re_rmv.lods[0].models[0]
    assert re_leaf.material.bone_matrices[1][7] == pytest.approx(1.25, abs=1e-5)

    expected_positions = rmv.lods[0].models[0].mesh.positions.copy()
    expected_positions[:, 1] += 3.0
    np.testing.assert_allclose(re_leaf.mesh.positions, expected_positions, atol=2e-2)

    re_col = rf.load_tree_collision(
        (tmp_path / "oak_edited_out.rigid_model_v2.collision").read_bytes()
    )
    np.testing.assert_allclose(re_col.center, (0.35, 0.0, -0.15), atol=1e-5)
    assert re_col.radius == pytest.approx(0.45, abs=1e-5)
    # Union AABB max Y must reflect the +3m shifted leaf canopy (7.2 + 3.0 = 10.2)
    assert re_col.bbox_max[1] == pytest.approx(10.2, abs=0.05)


def test_shogun2_tree_mesh_legacy_shrub_prop_and_decal_roundtrip(tmp_path: Path) -> None:
    # 1) Legacy .tree_mesh (v1: mat 20 leaf, mat 19 branch, mat 8 billboard) -> no .collision!
    legacy_rmv, _ = _build_synthetic_oak_tree(
        version=1,
        branch_mid=rf.MAT_S2_TREE_BRANCH_LEGACY,
        leaf_mid=rf.MAT_S2_TREE_LEAF_LEGACY,
        billboard_mid=rf.MAT_S2_TREE_BILLBOARD,
    )
    tm_src = tmp_path / "old_oak.tree_mesh"
    tm_src.write_bytes(rf.save(legacy_rmv))

    backend = MockMaxBackend(system_unit_type="meters")
    root, stats, warnings = import_rmv2.import_file(backend, str(tm_src), {"build_materials": False})
    assert not warnings
    assert stats["collision"] is False

    tm_dst = tmp_path / "old_oak_out.tree_mesh"
    backend.set_selection([root])
    exp_stats, exp_warnings = export_rmv2.export_file(
        backend, str(tm_dst), {"source": "AUTO", "write_tree_collision": True}
    )
    assert not exp_warnings
    assert exp_stats["collision_bytes"] == 0
    assert not (tmp_path / "old_oak_out.tree_mesh.collision").exists()

    re_legacy = rf.load(tm_dst.read_bytes())
    assert re_legacy.version == 1
    assert re_legacy.lods[0].models[0].material.material_id == rf.MAT_S2_TREE_LEAF_LEGACY
    assert re_legacy.lods[0].models[0].material.vertex_format == rf.VF_S2_TREE_LEGACY
    assert re_legacy.lods[0].models[1].material.material_id == rf.MAT_S2_TREE_BRANCH_LEGACY
    assert re_legacy.lods[1].models[0].material.material_id == rf.MAT_S2_TREE_BILLBOARD

    # 2) Shrub (v1: 43/44 without billboard) & v0 burned decal (matType 7)
    shrub_rmv, _ = _build_synthetic_oak_tree(
        version=1,
        m1_ty=0.0,
        branch_mid=rf.MAT_S2_TREE_BRANCH,
        leaf_mid=rf.MAT_S2_TREE_LEAF,
        billboard_mid=None,
    )
    shrub_src = tmp_path / "shrub_a.rigid_model_v2"
    shrub_src.write_bytes(rf.save(shrub_rmv))
    b2 = MockMaxBackend(system_unit_type="meters")
    r2, _, _ = import_rmv2.import_file(b2, str(shrub_src), {"build_materials": False})
    shrub_dst = tmp_path / "shrub_a_out.rigid_model_v2"
    b2.set_selection([r2])
    s2, w2 = export_rmv2.export_file(b2, str(shrub_dst), {"source": "AUTO"})
    assert not w2
    assert s2["collision_bytes"] == 0
    assert rf.load(shrub_dst.read_bytes()).version == 1

    decal_rmv, _ = _build_synthetic_oak_tree(
        version=0,
        branch_mid=rf.MAT_S2_TREE_DECAL,
        leaf_mid=rf.MAT_S2_TREE_DECAL,
        billboard_mid=None,
        tex_stem="battleterrain/vegetation/climate/default/trees/shrub_burned",
    )
    decal_src = tmp_path / "shrub_dec-burned.rigid_model_v2"
    decal_src.write_bytes(rf.save(decal_rmv))
    b3 = MockMaxBackend(system_unit_type="meters")
    r3, _, _ = import_rmv2.import_file(b3, str(decal_src), {"build_materials": False})
    decal_dst = tmp_path / "shrub_dec-burned_out.rigid_model_v2"
    b3.set_selection([r3])
    s3, w3 = export_rmv2.export_file(b3, str(decal_dst), {"source": "AUTO"})
    assert not w3
    assert s3["collision_bytes"] == 0
    re_decal = rf.load(decal_dst.read_bytes())
    assert re_decal.version == 0
    assert re_decal.lods[0].models[0].material.material_id == rf.MAT_S2_TREE_DECAL
    assert re_decal.lods[0].models[0].material.bone_matrices is None


def test_shogun2_tree_combined_lods_and_seasonal_diffuse_normal_previews(
    qtbot, tmp_path: Path
) -> None:
    tex_root = tmp_path / "data"
    trees_dir = tex_root / "battleterrain" / "vegetation" / "climate" / "japan_lowland" / "trees"
    trees_dir.mkdir(parents=True)
    oak_su_diff = trees_dir / "oak_su_diffuse.dds"
    oak_su_nrm = trees_dir / "oak_su_normal.dds"
    bb_su_diff = trees_dir / "oak_a_billboard_su_diffuse.dds"
    for p in (oak_su_diff, oak_su_nrm, bb_su_diff):
        p.write_bytes(b"DDS ")

    rmv, _col = _build_synthetic_oak_tree(version=2)
    src = tmp_path / "oak_a.rigid_model_v2"
    src.write_bytes(rf.save(rmv))

    for renderer, exp_mat_type in (
        ("Default_Scanline_Renderer", "STANDARD"),
        ("Arnold", "PHYSICAL"),
    ):
        backend = MockMaxBackend(renderer_name=renderer, system_unit_type="meters")
        _root, _stats, warnings = import_rmv2.import_file(
            backend,
            str(src),
            {
                "import_lods": "ALL",
                "create_helpers": False,
                "combine_lod_subobjects": True,
                "build_materials": True,
                "texture_root": str(tex_root),
            },
        )
        assert not warnings
        mesh_nodes = [n for n in backend.get_all_nodes() if backend.is_mesh_node(n)]
        assert [backend.get_node_name(n) for n in mesh_nodes] == ["oak_a_lod01", "oak_a_lod02"]

        lod0_node, lod1_node = mesh_nodes
        multi = lod0_node.material
        assert multi is not None
        assert multi["material_type"] == "MULTI_SUB"
        subs = multi["sub_materials"]
        assert len(subs) == 2
        # Combined order follows rmv.lods[0].models: Leaf (44, TRANSPARENT) then Branch (43, OPAQUE)
        leaf_sub, branch_sub = subs[0], subs[1]
        assert leaf_sub["material_type"] == exp_mat_type
        assert leaf_sub["base_color_path"] == str(oak_su_diff)
        assert leaf_sub["normal_path"] == str(oak_su_nrm)
        assert leaf_sub["alpha_mode"] == "TRANSPARENT"

        assert branch_sub["material_type"] == exp_mat_type
        assert branch_sub["base_color_path"] == str(oak_su_diff)
        assert branch_sub["normal_path"] == str(oak_su_nrm)
        assert branch_sub["alpha_mode"] == "OPAQUE"

        # Billboard: diffuse cutout ONLY, NO normal map (never binds diffuse as normal!)
        bb_mat = lod1_node.material
        assert bb_mat is not None
        assert bb_mat["material_type"] == exp_mat_type
        assert bb_mat["base_color_path"] == str(bb_su_diff)
        assert bb_mat["normal_path"] is None
        assert bb_mat["alpha_mode"] == "TRANSPARENT"

    # Also test TotalWarDockWidget._on_rebuild_material_preview directly
    b_ui = MockMaxBackend(renderer_name="Arnold", system_unit_type="meters")
    qs = QtCore.QSettings(str(tmp_path / "preview.ini"), QtCore.QSettings.Format.IniFormat)
    dock = TotalWarDockWidget(backend=b_ui, qsettings=qs, interactive=False)
    qtbot.addWidget(dock)
    r_ui, _, _ = import_rmv2.import_file(b_ui, str(src), {"build_materials": False})
    dock.pref_texture_root_edit.setText(str(tex_root))
    dock.pref_texture_root_edit.editingFinished.emit()
    for node in scene_layout.mesh_nodes_under_root(b_ui, r_ui):
        b_ui.set_selection([node])
        dock.refresh_from_selection()
        dock._on_rebuild_material_preview()
        mname = b_ui.get_node_name(node)
        if "_branch" in mname:
            assert node.material["alpha_mode"] == "OPAQUE"
            assert node.material["normal_path"] == str(oak_su_nrm)
        elif "_leaf" in mname:
            assert node.material["alpha_mode"] == "TRANSPARENT"
            assert node.material["normal_path"] == str(oak_su_nrm)
        elif "_billboard" in mname:
            assert node.material["alpha_mode"] == "TRANSPARENT"
            assert node.material["normal_path"] is None


def test_scratch_s2_tree_billboard_defaults_mirrored_and_auto_lod(tmp_path: Path) -> None:
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 2.0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
    nrm = np.tile(np.array([[0.0, -1.0, 0.0]], dtype=np.float32), (3, 1))

    # 1. ensure_default_textures stems & unpainted scratch RGBA defaults + mirrored winding
    backend = MockMaxBackend(system_unit_type="meters")
    leaf = backend.create_mesh_node(
        "scratch_leaf",
        pos,
        tris,
        uv0=uv,
        normals=nrm,
        colours=None,
        world_mat4=np.diag([-1.0, 1.0, 1.0, 1.0]),
    )
    leaf_ms = metadata.MeshSettings(
        material_id="shogun2_tree_leaf",
        vertex_format="AUTO",
    )
    metadata.ensure_default_textures(leaf_ms, container="RMV2")
    assert leaf_ms.textures[0].path == "battleterrain/vegetation/climate/japan_lowland/trees/oak"
    metadata.write_mesh_settings(backend, leaf, leaf_ms)

    bb = backend.create_mesh_node(
        "scratch_bb",
        pos,
        tris,
        uv0=uv,
        normals=nrm,
        colours=None,
    )
    bb_ms = metadata.MeshSettings(
        material_id="shogun2_tree_billboard",
        vertex_format="AUTO",
    )
    metadata.ensure_default_textures(bb_ms, container="RMV2")
    assert (
        bb_ms.textures[0].path
        == "battleterrain/vegetation/climate/japan_lowland/trees/oak_a_billboard"
    )
    metadata.write_mesh_settings(backend, bb, bb_ms)

    dst_leaf = tmp_path / "scratch_leaf.rigid_model_v2"
    backend.set_selection([leaf])
    _, warnings = export_rmv2.export_file(
        backend,
        str(dst_leaf),
        {"source": "SELECTED", "version": 2, "auto_lods": True, "auto_lod_count": 2},
    )
    assert any("mirrored" in w.lower() for w in warnings)
    out_leaf_rmv = rf.load(dst_leaf.read_bytes())
    assert len(out_leaf_rmv.lods) == 2
    m0 = out_leaf_rmv.lods[0].models[0]
    assert m0.material.material_id == rf.MAT_S2_TREE_LEAF
    assert m0.material.vertex_format == rf.VF_S2_TREE_V3
    # Unpainted scratch tree defaults RGBA to (1, 1, 1, 0) (no accidental wind sway!)
    np.testing.assert_allclose(m0.mesh.colours, np.tile([1.0, 1.0, 1.0, 0.0], (3, 1)), atol=1e-3)
    np.testing.assert_allclose(
        m0.mesh.extras["weights_and_bone"], np.tile([0.0, 1.0, 2.0, 0.0], (3, 1)), atol=1e-3
    )

    dst_bb = tmp_path / "scratch_bb.rigid_model_v2"
    backend.set_selection([bb])
    _, bb_w = export_rmv2.export_file(backend, str(dst_bb), {"source": "SELECTED", "version": 2})
    assert not bb_w
    out_bb = rf.load(dst_bb.read_bytes()).lods[0].models[0]
    assert out_bb.material.material_id == rf.MAT_S2_TREE_BILLBOARD
    assert out_bb.material.vertex_format == rf.VF_S2_TREE_BILLBOARD
    # Unpainted scratch billboard defaults RGBA to (0, 0, 0, 0)
    np.testing.assert_allclose(out_bb.mesh.colours, np.zeros((3, 4)), atol=1e-6)


def test_live_backend_s2_tree_alpha_and_outward_back_to_back_normals(monkeypatch) -> None:
    """Verify Edit_Normals outward vectors on back-to-back leaf cards and Vertex Alpha -2."""
    rt = _FakeMaxRuntime()
    map_store: dict[tuple[str, int], tuple[list[_FakePoint3], list[_FakePoint3]]] = {}

    def _base_key(snap, ch: int) -> tuple[str, int]:
        name = getattr(snap, "name", "").removesuffix("_snap")
        return (name, int(ch))

    def _get_store(snap, ch: int):
        return map_store.get(_base_key(snap, ch))

    def _set_map_support(snap, ch: int, supported: bool) -> None:
        if supported and _base_key(snap, ch) not in map_store:
            map_store[_base_key(snap, ch)] = ([], [])

    def _set_num_map_verts(snap, ch: int, count: int, **_kw) -> None:
        key = _base_key(snap, ch)
        verts, faces = map_store.setdefault(key, ([], []))
        if len(verts) < int(count):
            verts.extend(_FakePoint3() for _ in range(int(count) - len(verts)))
        map_store[key] = (verts[: int(count)], faces)

    def _set_num_map_faces(snap, ch: int, count: int, **_kw) -> None:
        key = _base_key(snap, ch)
        verts, faces = map_store.setdefault(key, ([], []))
        if len(faces) < int(count):
            faces.extend(_FakePoint3(1, 1, 1) for _ in range(int(count) - len(faces)))
        map_store[key] = (verts, faces[: int(count)])

    def _set_map_vert(snap, ch: int, idx1: int, pt: _FakePoint3) -> None:
        verts, _faces = map_store[_base_key(snap, ch)]
        verts[int(idx1) - 1] = pt

    def _set_map_face(snap, ch: int, idx1: int, pt: _FakePoint3) -> None:
        _verts, faces = map_store[_base_key(snap, ch)]
        faces[int(idx1) - 1] = pt

    rt.meshop = SimpleNamespace(
        setNumMaps=lambda *a, **kw: None,
        setMapSupport=_set_map_support,
        setNumMapVerts=_set_num_map_verts,
        setNumMapFaces=_set_num_map_faces,
        setMapVert=_set_map_vert,
        setMapFace=_set_map_face,
        getMapSupport=lambda snap, ch: _get_store(snap, ch) is not None,
        getNumMapVerts=lambda snap, ch: len((_get_store(snap, ch) or ([], []))[0]),
        getMapVert=lambda snap, ch, i1: map_store[_base_key(snap, ch)][0][int(i1) - 1],
        getMapFace=lambda snap, ch, i1: map_store[_base_key(snap, ch)][1][int(i1) - 1],
    )
    fake_pymxs = types.ModuleType("pymxs")
    fake_pymxs.runtime = rt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pymxs", fake_pymxs)

    rmv, _col = _build_synthetic_oak_tree(version=2, billboard_mid=None)
    leaf_src = rmv.lods[0].models[0].mesh
    backend = LiveMaxBackend()
    pos_max = leaf_src.positions[:, [0, 2, 1]].copy()
    pos_max[:, 1] *= -1.0
    nrm_max = leaf_src.normals[:, [0, 2, 1]].copy()
    nrm_max[:, 1] *= -1.0
    tris_max = leaf_src.indices.reshape(-1, 3)[:, [0, 2, 1]].astype(np.int32)
    uv0_max = leaf_src.uv0.copy()
    uv0_max[:, 1] = 1.0 - uv0_max[:, 1]

    leaf_node = backend.create_mesh_node(
        name="oak_live_leaf_lod0",
        positions=pos_max,
        tris=tris_max,
        uv0=uv0_max,
        colours=leaf_src.colours,
        normals=nrm_max,
        smoothing_groups=np.array([1, 2], dtype=np.uint32),
        apply_explicit_normals=True,
    )
    assert leaf_node.baked_corner_normals
    # Override channel 0 support False to emulate artist painting only Vertex Alpha (-2)
    map_store.pop(("oak_live_leaf_lod0", 0), None)
    assert ("oak_live_leaf_lod0", -2) in map_store

    snap = backend.extract_mesh_snapshot(leaf_node)
    assert snap is not None
    # Both front (face 0) and back (face 1) keep identical outward normals from Edit_Normals
    tri_loops = np.asarray(snap["tri_loops"], dtype=np.int32).reshape(-1, 3)
    n0 = snap["normals"][tri_loops[0]]
    n1 = snap["normals"][tri_loops[1]]
    np.testing.assert_allclose(n0, n1, atol=1e-4)
    np.testing.assert_allclose(n0, np.tile(nrm_max[0], (3, 1)), atol=1e-3)
    np.testing.assert_allclose(snap["colours"][:, :3], 1.0, atol=1e-5)
    np.testing.assert_allclose(snap["colours"][:, 3], 0.25, atol=1e-3)


def test_ui_s2_vegetation_dialogs_dock_controls_and_tooltips(qtbot, tmp_path: Path) -> None:
    backend = MockMaxBackend(system_unit_type="meters")
    qs = QtCore.QSettings(str(tmp_path / "veg_ui.ini"), QtCore.QSettings.Format.IniFormat)

    imp_dlg = ImportRmv2Dialog(backend=backend, qsettings=qs, initial_path="/tmp/oak.tree_mesh")
    qtbot.addWidget(imp_dlg)
    assert ".tree_mesh" in imp_dlg.windowTitle()
    assert ".tree_mesh" in imp_dlg.path_edit.toolTip()
    assert ".tree_mesh" in imp_dlg.browse_btn.toolTip()
    assert imp_dlg.filepaths() == ["/tmp/oak.tree_mesh"]
    assert imp_dlg.get_options() == {
        "import_lods": "ALL",
        "auto_unit_scale": True,
        "global_scale": 1.0,
        "attach_skeleton": True,
        "build_materials": True,
        "texture_root": "",
        "create_helpers": True,
        "combine_lod_subobjects": False,
        "create_attach_empties": False,
        "import_tech_cs2_vfx": False,
        "create_smoothing_groups": True,
        "import_explicit_normals": True,
        "import_as_editable_poly": False,
    }

    exp_dlg = ExportRmv2Dialog(backend=backend, qsettings=qs, initial_path="/tmp/oak.tree_mesh")
    qtbot.addWidget(exp_dlg)
    assert ".tree_mesh" in exp_dlg.path_edit.toolTip()
    assert "write_tree_collision" in exp_dlg.get_options()
    assert exp_dlg.get_options()["write_tree_collision"] is True

    dock = TotalWarDockWidget(backend=backend, qsettings=qs, interactive=False)
    qtbot.addWidget(dock)

    # All new S2 vegetation/collision interactive widgets must carry non-empty tooltips
    for w in (
        dock.root_tree_col_group,
        dock.root_tree_col_check,
        dock.root_tree_col_cx,
        dock.root_tree_col_cy,
        dock.root_tree_col_cz,
        dock.root_tree_col_radius,
        dock.root_tree_col_bbox_label,
        dock.mesh_s2_pivot_group,
        dock.mesh_s2_m1_tx,
        dock.mesh_s2_m1_ty,
        dock.mesh_s2_m1_tz,
        exp_dlg.write_tree_collision_check,
    ):
        assert w.toolTip().strip(), f"{type(w).__name__} missing tooltip"
        if isinstance(w, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
            assert w.lineEdit().toolTip().strip()

    # Check capability visibility toggles across RMV2 v8 vs v2 and materials 43/44/19/20 vs 8/7
    dock.action_new_root()
    root = dock._current_root
    lods = scene_layout.lod_children(backend, root, include_empty=True)
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    mnode = backend.create_mesh_node("tree_part", pos, tris, parent=lods[0][1])

    # Default v8 hides tree collision & S2 pivot
    backend.set_selection([root, mnode])
    dock.refresh_from_selection()
    assert dock.root_tree_col_group.isHidden() is True
    assert dock.mesh_s2_pivot_group.isHidden() is True

    # Switching root version to RMV2 v2 reveals tree collision group
    v2_idx = dock.root_version_combo.findData(2, QtCore.Qt.ItemDataRole.UserRole)
    dock.root_version_combo.setCurrentIndex(v2_idx)
    assert dock.root_tree_col_group.isHidden() is False

    # Selecting matrix materials (43/44/19/20) reveals M1 pivot; 8/7/3 hides it
    for mat_name in (
        "shogun2_tree_branch",
        "shogun2_tree_leaf",
        "shogun2_tree_branch_legacy",
        "shogun2_tree_leaf_legacy",
    ):
        idx = dock.mesh_mat_id_combo.findData(mat_name, QtCore.Qt.ItemDataRole.UserRole)
        dock.mesh_mat_id_combo.setCurrentIndex(idx)
        assert dock.mesh_s2_pivot_group.isHidden() is False, mat_name

    for mat_name in ("shogun2_tree_billboard", "shogun2_tree_decal", "shogun2_grass"):
        idx = dock.mesh_mat_id_combo.findData(mat_name, QtCore.Qt.ItemDataRole.UserRole)
        dock.mesh_mat_id_combo.setCurrentIndex(idx)
        assert dock.mesh_s2_pivot_group.isHidden() is True, mat_name
