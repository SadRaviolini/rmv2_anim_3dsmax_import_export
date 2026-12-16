"""PySide6 / pytest-qt tests for max_rmv2 dialogs, tooltips, capabilities, and startup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

from max_rmv2 import metadata, scene_layout, startup
from max_rmv2.ui import (
    ExportAnimDialog,
    ExportArmDialog,
    ExportRmaDialog,
    ExportRmv2Dialog,
    ExportVmpfDialog,
    ExportVwmDialog,
    ImportAnimDialog,
    ImportArmDialog,
    ImportRmaDialog,
    ImportRmv2Dialog,
    ImportVmpfDialog,
    ImportVwmDialog,
    TotalWarDockWidget,
    check_runtime_dependencies,
)
from tests.mock_max_backend import MockMaxBackend


def test_check_runtime_dependencies() -> None:
    ok, msgs = check_runtime_dependencies()
    assert ok is True
    joined = " ".join(msgs)
    assert "NumPy:" in joined
    assert "PySide6:" in joined
    assert "shiboken6:" in joined


def _assert_interactive_widgets_have_tooltips(dialog: QtWidgets.QDialog) -> None:
    interactive = (
        dialog.findChildren(QtWidgets.QCheckBox)
        + dialog.findChildren(QtWidgets.QComboBox)
        + dialog.findChildren(QtWidgets.QDoubleSpinBox)
        + dialog.findChildren(QtWidgets.QSpinBox)
        + dialog.findChildren(QtWidgets.QLineEdit)
    )
    assert interactive
    for w in interactive:
        assert w.toolTip().strip(), f"{type(dialog).__name__}.{type(w).__name__} missing tooltip"


def test_all_12_dialogs_and_tooltips(qtbot) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    backend.set_animation_range(5, 42)

    imp_rmv = ImportRmv2Dialog(
        backend=backend,
        default_scale=2.5,
        default_texture_root="/tmp/tex",
        initial_path="/tmp/unit.rigid_model_v2",
    )
    qtbot.addWidget(imp_rmv)
    assert imp_rmv.filepath() == "/tmp/unit.rigid_model_v2"
    assert imp_rmv.filepaths() == ["/tmp/unit.rigid_model_v2"]
    assert "Inches" in imp_rmv.unit_label.text()
    assert imp_rmv.combine_lod_subobjects_check.isEnabled() is False
    imp_rmv.lods_combo.setCurrentIndex(1)
    imp_rmv.attach_empties_check.setChecked(True)
    assert imp_rmv.get_options() == {
        "import_lods": "FIRST",
        "auto_unit_scale": True,
        "global_scale": 2.5,
        "attach_skeleton": True,
        "build_materials": True,
        "texture_root": "/tmp/tex",
        "create_helpers": True,
        "combine_lod_subobjects": False,
        "create_attach_empties": True,
        "import_tech_cs2_vfx": False,
        "create_smoothing_groups": True,
        "import_explicit_normals": True,
        "import_as_editable_poly": False,
    }

    exp_rmv = ExportRmv2Dialog(
        backend=backend, default_scale=1.5, initial_path="/tmp/out.rigid_model_v2"
    )
    qtbot.addWidget(exp_rmv)
    assert exp_rmv.filepath() == "/tmp/out.rigid_model_v2"
    assert exp_rmv.auto_lod_count_spin.isEnabled() is False
    exp_rmv.auto_lods_check.setChecked(True)
    assert exp_rmv.auto_lod_count_spin.isEnabled() is True
    exp_rmv.auto_lod_count_spin.setValue(3)
    exp_rmv.skeleton_name_edit.setText("humanoid")
    exp_opts = exp_rmv.get_options()
    assert exp_opts["auto_lods"] is True
    assert exp_opts["auto_lod_count"] == 3
    assert exp_opts["skeleton_name"] == "humanoid"
    assert exp_opts["global_scale"] == 1.5
    assert exp_opts["auto_unit_scale"] is True

    imp_anim = ImportAnimDialog(backend=backend, initial_path="/tmp/walk.anim")
    qtbot.addWidget(imp_anim)
    imp_anim.mode_combo.setCurrentIndex(1)
    imp_anim.import_anim_check.setChecked(True)
    assert imp_anim.get_options() == {
        "mode": "SKELETON",
        "auto_unit_scale": True,
        "global_scale": 1.0,
        "import_animation": True,
        "attach_meshes": True,
    }

    exp_anim = ExportAnimDialog(backend=backend, initial_path="/tmp/out.anim")
    qtbot.addWidget(exp_anim)
    assert exp_anim.frame_start_spin.value() == 5
    assert exp_anim.frame_end_spin.value() == 42
    assert exp_anim.frame_start_spin.isEnabled() is True
    exp_anim.mode_combo.setCurrentIndex(1)  # BINDPOSE
    assert exp_anim.frame_start_spin.isEnabled() is False
    assert exp_anim.frame_end_spin.isEnabled() is False
    assert exp_anim.get_options()["mode"] == "BINDPOSE"

    legacy_dialogs: list[QtWidgets.QDialog] = [
        ImportArmDialog(backend=backend, initial_path="/tmp/p.animatable_rigid_model"),
        ExportArmDialog(backend=backend, initial_path="/tmp/p.rigid_model"),
        ImportVmpfDialog(backend=backend, initial_path="/tmp/p.variant_part_mesh"),
        ExportVmpfDialog(backend=backend, initial_path="/tmp/p.variant_part_mesh"),
        ImportVwmDialog(backend=backend, initial_path="/tmp/p.variant_weighted_mesh"),
        ExportVwmDialog(backend=backend, initial_path="/tmp/p.variant_weighted_mesh"),
        ImportRmaDialog(backend=backend, initial_path="/tmp/p.rigid_model_animation"),
        ExportRmaDialog(backend=backend, initial_path="/tmp/p.rigid_model_animation"),
    ]
    for dlg in [imp_rmv, exp_rmv, imp_anim, exp_anim, *legacy_dialogs]:
        qtbot.addWidget(dlg)
        _assert_interactive_widgets_have_tooltips(dlg)
        opts = dlg.get_options()  # type: ignore[attr-defined]
        assert "auto_unit_scale" in opts
        assert "Inches" in dlg.unit_label.text()  # type: ignore[attr-defined]
        if isinstance(
            dlg,
            (ImportRmv2Dialog, ImportArmDialog, ImportVmpfDialog, ImportVwmDialog, ImportRmaDialog),
        ):
            assert opts.get("import_as_editable_poly") is False
            assert opts.get("create_helpers") is True
        if isinstance(
            dlg,
            (ImportRmv2Dialog, ImportArmDialog, ImportVwmDialog, ImportRmaDialog),
        ):
            assert "PhysicalMaterial" in dlg.build_materials_check.text()

    scanline_backend = MockMaxBackend(renderer_name="Default_Scanline_Renderer")
    imp_scanline = ImportRmv2Dialog(backend=scanline_backend, initial_path="/tmp/p.rigid_model_v2")
    qtbot.addWidget(imp_scanline)
    _assert_interactive_widgets_have_tooltips(imp_scanline)
    assert "Standard (Legacy)" in imp_scanline.build_materials_check.text()
    imp_scanline.import_as_editable_poly_check.setChecked(True)
    assert imp_scanline.get_options()["import_as_editable_poly"] is True


def test_dock_widget_selection_sync_capabilities_tooltips_and_qsettings(
    qtbot, tmp_path: Path
) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    ini_path = str(tmp_path / "settings.ini")
    qs = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)

    dock = TotalWarDockWidget(backend=backend, qsettings=qs, interactive=False)
    qtbot.addWidget(dock)
    assert dock.objectName() == "TotalWarRMV2Dock"
    assert dock.tabs.count() == 4
    assert "Inches" in dock.io_unit_label.text()
    for i in range(dock.tabs.count()):
        assert dock.tabs.tabToolTip(i).strip()

    # Check key controls carry non-empty tooltips
    for w in (
        dock.btn_import_rmv2,
        dock.btn_import_arm,
        dock.btn_import_vmpf,
        dock.btn_import_vwm,
        dock.btn_import_rma,
        dock.root_container_combo,
        dock.mesh_vfmt_combo,
        dock.btn_copy_settings,
        dock.pref_auto_unit_check,
        dock.skel_header_type_combo,
    ):
        assert w.toolTip().strip()

    # Create root and add a second LOD
    dock.action_new_root()
    assert dock.root_name_label.text() == "rmv2_model_0"
    assert dock.lod_table.rowCount() == 1
    dock.action_new_lod()
    assert dock.lod_table.rowCount() == 2

    # Edit LOD distance in table and confirm persisted in AppData
    dist_item = dock.lod_table.item(1, 2)
    assert dist_item is not None
    dist_item.setText("275")
    lods = scene_layout.lod_children(backend, dock._current_root, include_empty=True)
    ls1 = metadata.read_lod_settings(backend, lods[1][1])
    assert ls1 is not None
    assert abs(ls1.camera_distance - 275.0) < 1e-6

    # Create two meshes under lod0 and select both
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    mesh = backend.create_mesh_node("hero_body", pos, tris, parent=lods[0][1])
    mesh2 = backend.create_mesh_node("hero_cape", pos, tris, parent=lods[0][1])
    metadata.write_mesh_settings(backend, mesh, metadata.MeshSettings(model_name="hero"))
    backend.set_selection([mesh, mesh2])
    dock.refresh_from_selection()

    assert dock.mesh_node_label.text() == "hero_body"
    assert dock.mesh_model_name_edit.text() == "hero"

    # Edit mesh format & alpha, populate default textures, rebuild preview, copy settings
    cidx = dock.mesh_vfmt_combo.findData("WEIGHTED", QtCore.Qt.ItemDataRole.UserRole)
    dock.mesh_vfmt_combo.setCurrentIndex(cidx)
    dock.mesh_model_name_edit.setText("hero_edited")
    dock.mesh_model_name_edit.editingFinished.emit()
    dock._on_populate_default_textures()
    dock._on_rebuild_material_preview()
    dock.action_copy_mesh_settings()

    ms_saved = metadata.read_mesh_settings(backend, mesh)
    assert ms_saved.model_name == "hero_edited"
    assert ms_saved.vertex_format == "WEIGHTED"
    assert len(ms_saved.textures) == len(metadata.DEFAULT_TEXTURES)
    assert mesh.material is not None
    ms2_copied = metadata.read_mesh_settings(backend, mesh2)
    assert ms2_copied.model_name == "hero_edited"
    assert ms2_copied.vertex_format == "WEIGHTED"

    # Switch container format dynamically & test capability gating
    backend.set_selection([mesh])
    dock.refresh_from_selection()
    for target_c, root_params_vis, mesh_params_vis, mesh_vfmt_vis in (
        ("VMPF", True, False, True),
        ("ARM", False, True, False),
        ("VWM", True, True, False),  # unskinned mesh in VWM is rigid ARM attachment
    ):
        idx = dock.root_container_combo.findData(target_c, QtCore.Qt.ItemDataRole.UserRole)
        assert idx >= 0
        dock.root_container_combo.setCurrentIndex(idx)
        assert not dock.root_params_group.isHidden() is root_params_vis
        assert not dock.mesh_params_group.isHidden() is mesh_params_vis
        assert not dock.mesh_vfmt_combo.isHidden() is mesh_vfmt_vis

    # Exercise Root Shader Parameters defaults & add
    idx_vmpf = dock.root_container_combo.findData("VMPF", QtCore.Qt.ItemDataRole.UserRole)
    dock.root_container_combo.setCurrentIndex(idx_vmpf)
    dock._on_default_shader_params(is_root=True)
    assert dock.root_params_table.rowCount() > 0

    # Create a skeleton and sync/edit SkeletonSettings
    skel_root = backend.create_dummy("humanoid", parent=dock._current_root)
    metadata.write_skeleton_settings(
        backend,
        skel_root,
        metadata.SkeletonSettings(
            skeleton_name="humanoid",
            anim_version=1,
            anim_fps=20.0,
            events_json='[["FIRE_TIME", "0.2"]]',
        ),
    )
    backend.create_bone("bn_root", np.eye(4, dtype=np.float64), 0.2, parent=skel_root)
    backend.set_selection([skel_root])
    dock.refresh_from_selection()
    assert dock.skel_name_edit.text() == "humanoid"
    assert dock.skel_bone_count_label.text() == "1"
    assert "FIRE_TIME" in dock.skel_events_label.text()
    dock.skel_flags_edit.setText("flag_a, flag_b")
    dock.skel_flags_edit.editingFinished.emit()
    ss_saved = metadata.read_skeleton_settings(backend, skel_root)
    assert ss_saved is not None and ss_saved.flags == "flag_a, flag_b"

    # Preferences (including auto_unit_scale) persist across fresh instance
    dock.pref_texture_root_edit.setText("/tmp/tw_textures")
    dock.pref_texture_root_edit.editingFinished.emit()
    dock.pref_default_scale_spin.setValue(0.25)
    dock.pref_auto_unit_check.setChecked(False)

    qs2 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    dock2 = TotalWarDockWidget(backend=backend, qsettings=qs2, interactive=False)
    qtbot.addWidget(dock2)
    assert dock2.get_texture_root() == "/tmp/tw_textures"
    assert abs(dock2.get_default_scale() - 0.25) < 1e-6
    assert dock2.get_auto_unit_scale() is False


def test_startup_singleton_docking(qtbot, tmp_path: Path) -> None:
    backend = MockMaxBackend()
    qs = QtCore.QSettings(
        str(tmp_path / "startup.ini"), QtCore.QSettings.Format.IniFormat
    )
    main_win = QtWidgets.QMainWindow()
    qtbot.addWidget(main_win)
    startup._DOCK_INSTANCE = None

    d1 = startup.open_tool_panel(
        parent=main_win, backend=backend, qsettings=qs, interactive=False
    )
    d2 = startup.open_tool_panel(
        parent=main_win, backend=backend, qsettings=qs, interactive=False
    )
    assert d1 is d2
    assert main_win.findChild(QtWidgets.QDockWidget, "TotalWarRMV2Dock") is d1
    startup._DOCK_INSTANCE = None


def test_import_dialog_settings_persistence_and_multi_paths(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    backend = MockMaxBackend(system_unit_type="inches", system_unit_scale=1.0)
    ini_path = str(tmp_path / "dialog_prefs.ini")

    qs1 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    dlg1 = ImportRmv2Dialog(
        backend=backend,
        qsettings=qs1,
        default_scale=1.0,
        default_auto_unit_scale=True,
        default_texture_root="",
        initial_path="/tmp/models/beech_a.rigid_model_v2; /tmp/models/beech_b.rigid_model_v2",
    )
    qtbot.addWidget(dlg1)
    assert dlg1.filepaths() == [
        "/tmp/models/beech_a.rigid_model_v2",
        "/tmp/models/beech_b.rigid_model_v2",
    ]
    assert dlg1.filepath() == "/tmp/models/beech_a.rigid_model_v2"
    assert dlg1.combine_lod_subobjects_check.isEnabled() is False
    assert dlg1.attach_empties_check.isEnabled() is True

    dlg1.lods_combo.setCurrentIndex(1)  # FIRST
    dlg1.auto_unit_check.setChecked(False)
    dlg1.scale_spin.setValue(2.25)
    dlg1.attach_skeleton_check.setChecked(False)
    dlg1.build_materials_check.setChecked(False)
    dlg1.texture_root_edit.setText("/custom/tex")
    dlg1.create_helpers_check.setChecked(False)
    assert dlg1.combine_lod_subobjects_check.isEnabled() is True
    assert dlg1.attach_empties_check.isEnabled() is False
    dlg1.combine_lod_subobjects_check.setChecked(True)
    dlg1.create_smoothing_groups_check.setChecked(False)
    dlg1.import_explicit_normals_check.setChecked(False)
    dlg1.import_as_editable_poly_check.setChecked(True)
    dlg1.accept()

    # Re-open from fresh QSettings instance -> exact state is restored
    qs2 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    dlg2 = ImportRmv2Dialog(backend=backend, qsettings=qs2)
    qtbot.addWidget(dlg2)
    assert dlg2._get_last_dir() == "/tmp/models"
    assert dlg2.combine_lod_subobjects_check.isEnabled() is True
    assert dlg2.get_options() == {
        "import_lods": "FIRST",
        "auto_unit_scale": False,
        "global_scale": 2.25,
        "attach_skeleton": False,
        "build_materials": False,
        "texture_root": "/custom/tex",
        "create_helpers": False,
        "combine_lod_subobjects": True,
        "create_attach_empties": False,
        "import_tech_cs2_vfx": False,
        "create_smoothing_groups": False,
        "import_explicit_normals": False,
        "import_as_editable_poly": True,
    }

    # Changing options and closing via reject() still persists settings
    dlg2.import_as_editable_poly_check.setChecked(False)
    dlg2.scale_spin.setValue(0.5)
    dlg2.reject()

    qs3 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    dlg3 = ImportRmv2Dialog(backend=backend, qsettings=qs3)
    qtbot.addWidget(dlg3)
    assert dlg3.get_options()["import_as_editable_poly"] is False
    assert abs(dlg3.get_options()["global_scale"] - 0.5) < 1e-6

    # Verify ARM dialog persistence as well
    arm1 = ImportArmDialog(backend=backend, qsettings=qs3)
    qtbot.addWidget(arm1)
    arm1.create_helpers_check.setChecked(False)
    arm1.import_as_editable_poly_check.setChecked(True)
    arm1.close()

    qs4 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    arm2 = ImportArmDialog(backend=backend, qsettings=qs4)
    qtbot.addWidget(arm2)
    assert arm2.get_options()["create_helpers"] is False
    assert arm2.get_options()["import_as_editable_poly"] is True

    # Verify dock panel multi-file RMV2 import routes through import_files onto separate layers
    beech_dir = Path(__file__).resolve().parent / "Rome_2_Vegetation_Beech"
    beech_a = str(beech_dir / "beech_a.rigid_model_v2")
    beech_b = str(beech_dir / "beech_b.rigid_model_v2")
    dock = TotalWarDockWidget(backend=backend, qsettings=qs4, interactive=False)
    qtbot.addWidget(dock)

    monkeypatch.setattr(ImportRmv2Dialog, "exec", lambda self: int(QtWidgets.QDialog.DialogCode.Accepted))
    monkeypatch.setattr(ImportRmv2Dialog, "filepaths", lambda self: [beech_a, beech_b])
    monkeypatch.setattr(ImportRmv2Dialog, "filepath", lambda self: beech_a)

    dock.action_import_rmv2()
    assert "beech_a" in backend.layers
    assert "beech_b" in backend.layers
    dock.close()
    startup._DOCK_INSTANCE = None
