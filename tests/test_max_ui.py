"""PySide6 / pytest-qt tests for max_rmv2 dialogs, dock panel, and startup entry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

from max_rmv2 import metadata, scene_layout, startup
from max_rmv2.ui import (
    ExportAnimDialog,
    ExportRmv2Dialog,
    ImportAnimDialog,
    ImportRmv2Dialog,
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


def test_dialogs_construct_and_return_options(qtbot) -> None:
    backend = MockMaxBackend()
    backend.set_animation_range(5, 42)

    imp_rmv = ImportRmv2Dialog(
        default_scale=2.5,
        default_texture_root="/tmp/tex",
        initial_path="/tmp/unit.rigid_model_v2",
    )
    qtbot.addWidget(imp_rmv)
    assert imp_rmv.filepath() == "/tmp/unit.rigid_model_v2"
    imp_rmv.lods_combo.setCurrentIndex(1)
    imp_rmv.attach_empties_check.setChecked(True)
    opts = imp_rmv.get_options()
    assert opts == {
        "import_lods": "FIRST",
        "global_scale": 2.5,
        "attach_skeleton": True,
        "build_materials": True,
        "texture_root": "/tmp/tex",
        "create_attach_empties": True,
    }

    exp_rmv = ExportRmv2Dialog(default_scale=1.5, initial_path="/tmp/out.rigid_model_v2")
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

    imp_anim = ImportAnimDialog(initial_path="/tmp/walk.anim")
    qtbot.addWidget(imp_anim)
    imp_anim.mode_combo.setCurrentIndex(1)
    imp_anim.import_anim_check.setChecked(True)
    anim_opts = imp_anim.get_options()
    assert anim_opts == {
        "mode": "SKELETON",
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
    eanim_opts = exp_anim.get_options()
    assert eanim_opts["mode"] == "BINDPOSE"


def test_dock_widget_selection_sync_and_qsettings(qtbot, tmp_path: Path) -> None:
    backend = MockMaxBackend()
    ini_path = str(tmp_path / "settings.ini")
    qs = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)

    dock = TotalWarDockWidget(backend=backend, qsettings=qs, interactive=False)
    qtbot.addWidget(dock)
    assert dock.objectName() == "TotalWarRMV2Dock"
    assert dock.tabs.count() == 4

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

    # Create a mesh under lod0 and select it
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    mesh = backend.create_mesh_node("hero_body", pos, tris, parent=lods[0][1])
    metadata.write_mesh_settings(backend, mesh, metadata.MeshSettings(model_name="hero"))
    backend.set_selection([mesh])
    dock.refresh_from_selection()

    assert dock.mesh_node_label.text() == "hero_body"
    assert dock.mesh_model_name_edit.text() == "hero"

    # Edit mesh format & alpha, populate default textures, rebuild material preview
    cidx = dock.mesh_vfmt_combo.findData("WEIGHTED", QtCore.Qt.ItemDataRole.UserRole)
    dock.mesh_vfmt_combo.setCurrentIndex(cidx)
    dock.mesh_model_name_edit.setText("hero_edited")
    dock.mesh_model_name_edit.editingFinished.emit()
    dock._on_populate_default_textures()
    dock._on_rebuild_material_preview()

    ms_saved = metadata.read_mesh_settings(backend, mesh)
    assert ms_saved.model_name == "hero_edited"
    assert ms_saved.vertex_format == "WEIGHTED"
    assert len(ms_saved.textures) == len(metadata.DEFAULT_TEXTURES)
    assert mesh.material is not None

    # Create a skeleton and sync/edit SkeletonSettings
    skel_root = backend.create_dummy("humanoid", parent=dock._current_root)
    metadata.write_skeleton_settings(
        backend,
        skel_root,
        metadata.SkeletonSettings(skeleton_name="humanoid", anim_version=7, anim_fps=20.0),
    )
    backend.create_bone("bn_root", np.eye(4, dtype=np.float64), 0.2, parent=skel_root)
    backend.set_selection([skel_root])
    dock.refresh_from_selection()
    assert dock.skel_name_edit.text() == "humanoid"
    assert dock.skel_bone_count_label.text() == "1"
    dock.skel_flags_edit.setText("flag_a, flag_b")
    dock.skel_flags_edit.editingFinished.emit()
    ss_saved = metadata.read_skeleton_settings(backend, skel_root)
    assert ss_saved is not None and ss_saved.flags == "flag_a, flag_b"

    # Preferences persist across fresh TotalWarDockWidget instance
    dock.pref_texture_root_edit.setText("/tmp/tw_textures")
    dock.pref_texture_root_edit.editingFinished.emit()
    dock.pref_default_scale_spin.setValue(0.25)

    qs2 = QtCore.QSettings(ini_path, QtCore.QSettings.Format.IniFormat)
    dock2 = TotalWarDockWidget(backend=backend, qsettings=qs2, interactive=False)
    qtbot.addWidget(dock2)
    assert dock2.get_texture_root() == "/tmp/tw_textures"
    assert abs(dock2.get_default_scale() - 0.25) < 1e-6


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
