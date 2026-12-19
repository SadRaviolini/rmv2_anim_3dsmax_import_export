"""Tests for legacy .windows_model import/export and legacy .rigid_model / ARM / VMPF / VWM audit fixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from max_rmv2 import (
    capabilities,
    export_arm,
    export_vmpf,
    export_windows_model,
    import_arm,
    import_vmpf,
    import_windows_model,
    materials,
    metadata,
    scene_layout,
)
from max_rmv2.ui.dialogs import (
    ExportWindowsModelDialog,
    ImportArmDialog,
    ImportWindowsModelDialog,
)
from max_rmv2.ui.main_panel import TotalWarDockWidget
from tests.mock_max_backend import MockMaxBackend
from tw_formats import arm_format as armf
from tw_formats import vmpf_format as vf
from tw_formats import windows_model_format as wmf


def _quad_game(
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    colours_argb: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    ox, oy, oz = offset
    pos = np.array(
        [
            [0.0 + ox, 0.0 + oy, 0.0 + oz],
            [1.0 + ox, 0.0 + oy, 0.0 + oz],
            [1.0 + ox, 1.0 + oy, 0.0 + oz],
            [0.0 + ox, 1.0 + oy, 0.0 + oz],
        ],
        dtype=np.float32,
    )
    norm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1))
    uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    uv1 = np.array([[0.1, 0.2], [0.9, 0.2], [0.9, 0.8], [0.1, 0.8]], dtype=np.float32)
    tan = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    bn = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
    if colours_argb is None:
        # On-disk ARGB [A, R, G, B]
        colours_argb = np.array(
            [
                [1.0, 0.2, 0.4, 0.6],
                [0.8, 0.5, 0.7, 0.9],
                [0.6, 0.9, 0.3, 0.1],
                [1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return pos, norm, uv0, uv1, tan, bn, colours_argb, indices


def _make_part(
    name: str,
    *,
    version: int = 5,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    diffuse: str = "Eastern_European_farmhouse_windows_diffuse",
    colours_argb: np.ndarray | None = None,
) -> wmf.WindowsModelPart:
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_game(offset, colours_argb)
    mesh = armf.ArmMesh(
        version=version,
        textures=[diffuse, diffuse.replace("_diffuse", "_normal"), diffuse.replace("_diffuse", "_gloss_map"), ""],
        texture_flags=[0, 0, 0],
        float_params=[],
        vec4_params=[],
        bone_index=None,
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=indices,
    )
    return wmf.WindowsModelPart(name=name, mesh=mesh)


def _assert_all_interactive_widgets_have_tooltips(dialog: QtWidgets.QDialog) -> None:
    widget_types = (
        QtWidgets.QCheckBox,
        QtWidgets.QComboBox,
        QtWidgets.QDoubleSpinBox,
        QtWidgets.QSpinBox,
        QtWidgets.QLineEdit,
        QtWidgets.QPushButton,
    )
    for w in dialog.findChildren(QtWidgets.QWidget):
        if isinstance(w, widget_types) and not w.isHidden():
            if w.objectName() == "qt_spinbox_lineedit":
                continue
            assert w.toolTip().strip(), f"Widget {w!r} ({w.objectName()}) lacks a tooltip"


# ---------------------------------------------------------------------------
# 1. Binary format tests (.windows_model) & ARGB helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [4, 5])
def test_windows_model_binary_roundtrip_and_bbox(version: int) -> None:
    p1 = _make_part("windowa01_mat_0", version=version, offset=(0.0, 0.0, 0.0))
    p2 = _make_part("doora01_mat_0", version=version, offset=(2.5, 1.0, -0.5))
    wm = wmf.WindowsModelFile(parts=[p1, p2])
    wm.bounding_box = wm.computed_bounding_box()

    blob = wmf.save(wm)
    decoded = wmf.load(blob)
    assert len(decoded.parts) == 2
    assert [p.name for p in decoded.parts] == ["windowa01_mat_0", "doora01_mat_0"]
    assert decoded.version == version
    assert decoded.bounding_box is not None
    np.testing.assert_allclose(decoded.bounding_box, (0.0, 0.0, -0.5, 3.5, 2.0, 0.0), atol=1e-6)
    assert wmf.save(decoded) == blob


def test_windows_model_bad_magic_and_trailing_errors() -> None:
    with pytest.raises(wmf.WindowsModelError):
        wmf.load(b"\x01\x00\x00\x00\x01\x00\x00\x00A\x00\xDE\xAD\xBE\xEF\x05\x00\x00\x00")
    wm = wmf.WindowsModelFile(parts=[_make_part("windowa01_mat_0")])
    with pytest.raises(wmf.WindowsModelError):
        wmf.load(wmf.save(wm) + b"\x00\x00")


def test_arm_argb_rgba_helpers() -> None:
    argb = np.array([[1.0, 0.2, 0.4, 0.6], [0.25, 0.9, 0.5, 0.1]], dtype=np.float32)
    rgba = armf.argb_to_rgba(argb)
    np.testing.assert_allclose(rgba, [[0.2, 0.4, 0.6, 1.0], [0.9, 0.5, 0.1, 0.25]])
    np.testing.assert_allclose(armf.rgba_to_argb(rgba), argb)


# ---------------------------------------------------------------------------
# 2. 3ds Max .windows_model import/export roundtrip, combined & multi-file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [4, 5])
def test_windows_model_max_roundtrip_with_inches_and_colours(
    tmp_path: Path, version: int
) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    p1 = _make_part("windowa01_mat_0", version=version, offset=(0.0, 0.0, 0.0))
    p2 = _make_part("doora01_mat_0", version=version, offset=(1.5, 0.5, -0.25))
    wm_in = wmf.WindowsModelFile(parts=[p1, p2])
    wm_in.bounding_box = wm_in.computed_bounding_box()

    src = tmp_path / f"house_v{version}_windows_doors.windows_model"
    src.write_bytes(wmf.save(wm_in))

    root, stats, warnings = import_windows_model.import_file(
        backend, str(src), {"build_materials": False}
    )
    assert stats["parts"] == 2
    assert stats["meshes"] == 2
    assert stats["version"] == version
    assert not warnings

    rs = metadata.read_root_settings(backend, root)
    assert rs is not None and rs.container == "WINDOWS" and rs.arm_version == version

    meshes = scene_layout.mesh_nodes_under_root(backend, root)
    assert [backend.get_node_name(m) for m in meshes] == [
        "windowa01_mat_0",
        "doora01_mat_0",
    ]
    # Verify ARGB -> RGBA conversion in 3ds Max mesh colours!
    expected_rgba = armf.argb_to_rgba(p1.mesh.colours)
    np.testing.assert_allclose(meshes[0].colours, expected_rgba, atol=1e-5)

    dst = tmp_path / f"house_v{version}_out.windows_model"
    backend.set_selection([root])
    exp_stats, exp_warnings = export_windows_model.export_file(backend, str(dst))
    assert exp_stats["parts"] == 2
    assert not exp_warnings

    wm_out = wmf.load(dst.read_bytes())
    assert wm_out.version == version
    assert [p.name for p in wm_out.parts] == ["windowa01_mat_0", "doora01_mat_0"]
    np.testing.assert_allclose(wm_out.parts[0].mesh.positions, p1.mesh.positions, atol=1e-4)
    np.testing.assert_allclose(wm_out.parts[1].mesh.positions, p2.mesh.positions, atol=1e-4)
    np.testing.assert_allclose(wm_out.parts[0].mesh.uv0, p1.mesh.uv0, atol=1e-5)
    np.testing.assert_allclose(wm_out.parts[0].mesh.uv1, p1.mesh.uv1, atol=1e-5)
    np.testing.assert_allclose(wm_out.parts[0].mesh.colours, p1.mesh.colours, atol=1e-5)
    assert wm_out.bounding_box is not None
    np.testing.assert_allclose(wm_out.bounding_box, wm_in.bounding_box, atol=1e-4)


def test_windows_model_no_helpers_combine_and_multi_file(tmp_path: Path) -> None:
    wm1 = wmf.WindowsModelFile(
        parts=[
            _make_part("windowa01_mat_0", diffuse="windows_diffuse"),
            _make_part("doora01_mat_0", offset=(2, 0, 0), diffuse="doors_diffuse"),
        ]
    )
    wm_same = wmf.WindowsModelFile(
        parts=[
            _make_part("windowa01_mat_0", diffuse="windows_diffuse"),
            _make_part("windowa02_mat_0", offset=(2, 0, 0), diffuse="windows_diffuse"),
        ]
    )
    wm2 = wmf.WindowsModelFile(parts=[_make_part("windowb01_mat_0", offset=(0, 3, 0))])
    f1 = tmp_path / "bldg1_windows_doors.windows_model"
    f_same = tmp_path / "bldg_same_windows.windows_model"
    f2 = tmp_path / "bldg2_windows_doors.windows_model"
    f1.write_bytes(wmf.save(wm1))
    f_same.write_bytes(wmf.save(wm_same))
    f2.write_bytes(wmf.save(wm2))

    # Combined single-mesh import with distinct textures -> 2-slot Multi/Sub-Object
    backend = MockMaxBackend()
    root, stats, warnings = import_windows_model.import_file(
        backend,
        str(f1),
        {"create_helpers": False, "combine_lod_subobjects": True, "build_materials": True},
    )
    assert root is None
    assert stats["meshes"] == 1
    assert not warnings
    node = stats["nodes"][0]
    assert node.material is not None
    assert node.material["material_type"] == "MULTI_SUB"
    assert len(node.material["sub_materials"]) == 2

    # Combined single-mesh import with identical textures -> deduplicated single material
    backend_same = MockMaxBackend()
    _, stats_same, warns_same = import_windows_model.import_file(
        backend_same,
        str(f_same),
        {"create_helpers": False, "combine_lod_subobjects": True, "build_materials": True},
    )
    assert not warns_same
    same_node = stats_same["nodes"][0]
    assert same_node.material is not None
    assert same_node.material["material_type"] == "PHYSICAL"
    np.testing.assert_array_equal(
        same_node.face_mat_ids, np.ones((4,), dtype=np.int32)
    )

    # Multi-file import puts each file onto its own layer
    backend2 = MockMaxBackend()
    roots, mstats, mwarns = import_windows_model.import_files(
        backend2, [str(f1), str(f2)], {"build_materials": False}
    )
    assert mstats["files"] == 2
    assert mstats["parts"] == 3
    assert len(roots) == 2
    assert not mwarns


# ---------------------------------------------------------------------------
# 3. Legacy .rigid_model / ARM / VMPF audit regression tests
# ---------------------------------------------------------------------------


def test_rigid_model_argb_vertex_colours_and_unpainted_white_default(tmp_path: Path) -> None:
    """Verify .rigid_model ARGB (A=1, RGB=mossy AO) imports as true RGBA in Max and roundtrips."""
    mossy_argb = np.array(
        [
            [1.0, 0.392, 0.448, 0.360],
            [1.0, 0.616, 0.616, 0.616],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.8, 0.2, 0.1],
        ],
        dtype=np.float32,
    )
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_game(colours_argb=mossy_argb)
    am = armf.ArmMesh(
        version=5,
        textures=["rock_diffuse", "rock_normal", "rock_gloss_map", ""],
        texture_flags=[0, 0, 0],
        float_params=[],
        vec4_params=[],
        bone_index=None,
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=indices,
    )
    src = tmp_path / "boulder.rigid_model"
    arm_in = armf.ArmFile(meshes=[am], bounding_box=armf.ArmFile(meshes=[am]).computed_bounding_box())
    src.write_bytes(armf.save(arm_in))

    backend = MockMaxBackend()
    root, _, warnings = import_arm.import_file(backend, str(src), {"build_materials": False})
    assert not warnings
    mnode = scene_layout.mesh_nodes_under_root(backend, root)[0]
    # In 3ds Max RGBA: row 0 must be mossy green (R=0.392, G=0.448, B=0.360, A=1.0), NOT red-tinted!
    np.testing.assert_allclose(mnode.colours[0], [0.392, 0.448, 0.360, 1.0], atol=1e-5)
    np.testing.assert_allclose(mnode.colours[1], [0.616, 0.616, 0.616, 1.0], atol=1e-5)
    np.testing.assert_allclose(mnode.colours[2], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(mnode.colours[3], [0.8, 0.2, 0.1, 0.5], atol=1e-5)

    # Roundtrip back to .rigid_model restores exact on-disk ARGB
    dst = tmp_path / "boulder_out.rigid_model"
    backend.set_selection([root])
    export_arm.export_file(backend, str(dst), {"version": 5})
    arm_out = armf.load(dst.read_bytes())
    np.testing.assert_allclose(arm_out.meshes[0].colours, mossy_argb, atol=1e-5)

    # Unpainted scratch mesh (colours=None) must export opaque white (1,1,1,1), never black
    backend2 = MockMaxBackend()
    scratch = backend2.create_mesh_node(
        name="scratch_prop",
        positions=pos,
        tris=np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32),
        uv0=uv0,
        colours=None,
    )
    backend2.set_selection([scratch])
    dst_scratch = tmp_path / "scratch.rigid_model"
    export_arm.export_file(backend2, str(dst_scratch), {"version": 5, "rigid_model": True})
    arm_scratch = armf.load(dst_scratch.read_bytes())
    np.testing.assert_allclose(arm_scratch.meshes[0].colours, np.ones((4, 4), dtype=np.float32), atol=1e-5)

    # Same for unpainted rigid VMPF
    dst_vmpf = tmp_path / "scratch.variant_part_mesh"
    export_vmpf.export_file(backend2, str(dst_vmpf), {"version": 3, "rigid": True})
    vmpf_out = vf.load(dst_vmpf.read_bytes())
    ch = vf.decode_vertices(vmpf_out, vmpf_out.parts[0])
    np.testing.assert_allclose(ch["colour"], np.ones((4, 4), dtype=np.float32), atol=1e-5)


def test_legacy_importers_respect_smoothing_and_explicit_normals_flags(tmp_path: Path) -> None:
    pos, norm, uv0, uv1, tan, bn, col, indices = _quad_game()
    am = armf.ArmMesh(
        version=5,
        textures=["t_diffuse", "", "", ""],
        positions=pos,
        normals=norm,
        uv0=uv0,
        uv1=uv1,
        tangents=tan,
        binormals=bn,
        colours=col,
        indices=indices,
    )
    src = tmp_path / "flat.rigid_model"
    src.write_bytes(armf.save(armf.ArmFile(meshes=[am], bounding_box=armf.ArmFile(meshes=[am]).computed_bounding_box())))

    backend = MockMaxBackend()
    root, _, _ = import_arm.import_file(
        backend,
        str(src),
        {
            "build_materials": False,
            "create_smoothing_groups": False,
            "import_explicit_normals": False,
        },
    )
    mnode = scene_layout.mesh_nodes_under_root(backend, root)[0]
    assert np.all(mnode.smoothing_groups == 0)
    assert mnode.explicit_normals_applied is False

    # Same check on VMPF rigid
    vmpf_file = vf.VmpfFile(
        version=3,
        vertex_format=vf.VF_RIGID,
        parts=[vf.VmpfPart(vertices=vf.encode_rigid_vertices(pos, norm, tan, bn, uv0, uv1, col), indices=indices.astype(np.uint16))],
    )
    vsrc = tmp_path / "flat.variant_part_mesh"
    vsrc.write_bytes(vf.save(vmpf_file))
    root_v, _, _ = import_vmpf.import_file(
        backend,
        str(vsrc),
        {"create_smoothing_groups": False, "import_explicit_normals": False},
    )
    vnode = scene_layout.mesh_nodes_under_root(backend, root_v)[0]
    assert np.all(vnode.smoothing_groups == 0)
    assert vnode.explicit_normals_applied is False


def test_ntw_aaa_textures_case_insensitive_resolution(tmp_path: Path) -> None:
    bldg_dir = tmp_path / "buildings" / "eastern_europe_building02"
    aaa_dir = tmp_path / "buildings" / "aaa_textures"
    bldg_dir.mkdir(parents=True)
    aaa_dir.mkdir(parents=True)
    tex_file = aaa_dir / "eastern_european_farmhouse_windows_diffuse.dds"
    tex_file.write_bytes(b"DDS ")

    # Sibling fallback_dir -> ../aaa_textures with mixed-case bare stem
    found = materials.resolve_texture_path(
        "Eastern_European_farmhouse_windows_diffuse",
        texture_root="",
        fallback_dir=str(bldg_dir),
    )
    assert found == str(tex_file)

    # Also resolves via texture_root/buildings/aaa_textures
    found_root = materials.resolve_texture_path(
        "Eastern_European_farmhouse_windows_diffuse",
        texture_root=str(tmp_path),
        fallback_dir="",
    )
    assert found_root == str(tex_file)


# ---------------------------------------------------------------------------
# 4. Capabilities, Metadata, Dialogs & Dock UI tests (offscreen PySide6)
# ---------------------------------------------------------------------------


def test_windows_capabilities_and_ui_dialogs(tmp_path: Path) -> None:
    assert capabilities.collection_caps("WINDOWS", 5) == set()
    assert capabilities.object_caps("WINDOWS", 5) == {"model_name", "textures", "shader_params"}
    assert capabilities.object_caps("WINDOWS", 3) == {"model_name", "textures"}
    assert metadata.version_items_for_container("WINDOWS") == metadata.WINDOWS_VERSION_ITEMS

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    qs = QtCore.QSettings(str(tmp_path / "win_ui.ini"), QtCore.QSettings.Format.IniFormat)
    backend = MockMaxBackend()

    imp_dlg = ImportWindowsModelDialog(None, backend=backend, qsettings=qs)
    _assert_all_interactive_widgets_have_tooltips(imp_dlg)
    imp_dlg.create_helpers_check.setChecked(False)
    imp_dlg.combine_lod_subobjects_check.setChecked(True)
    imp_dlg.create_smoothing_groups_check.setChecked(False)
    imp_dlg.import_explicit_normals_check.setChecked(False)
    imp_dlg._save_dialog_settings()

    imp_dlg2 = ImportWindowsModelDialog(None, backend=backend, qsettings=qs)
    opts = imp_dlg2.get_options()
    assert opts["create_helpers"] is False
    assert opts["combine_lod_subobjects"] is True
    assert opts["create_smoothing_groups"] is False
    assert opts["import_explicit_normals"] is False

    exp_dlg = ExportWindowsModelDialog(None, backend=backend)
    _assert_all_interactive_widgets_have_tooltips(exp_dlg)
    assert exp_dlg.get_options()["version"] is None

    arm_dlg = ImportArmDialog(None, backend=backend, qsettings=qs)
    _assert_all_interactive_widgets_have_tooltips(arm_dlg)
    assert arm_dlg.get_options()["create_smoothing_groups"] is True
    assert arm_dlg.get_options()["import_explicit_normals"] is True

    dock = TotalWarDockWidget(None, backend=backend, qsettings=qs, interactive=False)
    assert dock.btn_import_windows.toolTip().strip()
    assert dock.btn_export_windows.toolTip().strip()
    containers = [
        dock.root_container_combo.itemData(i, QtCore.Qt.ItemDataRole.UserRole)
        for i in range(dock.root_container_combo.count())
    ]
    assert "WINDOWS" in containers
    dock.close()
