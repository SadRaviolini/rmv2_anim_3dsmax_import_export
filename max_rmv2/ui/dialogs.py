"""PySide6 import/export option dialogs and runtime dependency checks."""

from __future__ import annotations

import importlib
import logging
from typing import Any

from PySide6 import QtCore, QtWidgets

from ..max_backend import MaxSceneBackend
from ..metadata import ANIM_VERSIONS, RMV2_VERSIONS

_LOG = logging.getLogger(__name__)


def check_runtime_dependencies() -> tuple[bool, list[str]]:
    """Verify required Python packages for the 3ds Max 2026 toolset.

    Returns `(all_ok, messages)` without importing `bpy` or requiring live `pymxs`.
    """
    messages: list[str] = []
    all_ok = True
    for mod_name, label in (
        ("numpy", "NumPy"),
        ("PySide6", "PySide6"),
        ("shiboken6", "shiboken6"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "unknown")
            messages.append(f"{label}: {ver}")
        except (ImportError, OSError, RuntimeError) as exc:
            all_ok = False
            messages.append(f"{label}: MISSING ({exc})")
    return all_ok, messages


def _make_path_row(
    parent: QtWidgets.QWidget,
    filter_str: str,
    save: bool = False,
    directory: bool = False,
    initial: str = "",
) -> tuple[QtWidgets.QHBoxLayout, QtWidgets.QLineEdit, QtWidgets.QPushButton]:
    row = QtWidgets.QHBoxLayout()
    edit = QtWidgets.QLineEdit(initial, parent)
    btn = QtWidgets.QPushButton("Browse...", parent)

    def _browse() -> None:
        if directory:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                parent, "Select Directory", edit.text() or ""
            )
        elif save:
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                parent, "Save File", edit.text() or "", filter_str
            )
        else:
            chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
                parent, "Open File", edit.text() or "", filter_str
            )
        if chosen:
            edit.setText(chosen)

    btn.clicked.connect(_browse)
    row.addWidget(edit, 1)
    row.addWidget(btn)
    return row, edit, btn


class ImportRmv2Dialog(QtWidgets.QDialog):
    """Options dialog for importing `.rigid_model_v2` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        default_scale: float = 1.0,
        default_texture_root: str = "",
        initial_path: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Total War Model (.rigid_model_v2)")
        self.setMinimumWidth(460)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Total War Model (*.rigid_model_v2);;All Files (*)",
            save=False,
            initial=initial_path,
        )
        form.addRow("Model File:", path_row)

        self.lods_combo = QtWidgets.QComboBox(self)
        self.lods_combo.addItem("All LODs", "ALL")
        self.lods_combo.addItem("First LOD Only (LOD0)", "FIRST")
        form.addRow("LODs to Import:", self.lods_combo)

        self.scale_spin = QtWidgets.QDoubleSpinBox(self)
        self.scale_spin.setRange(0.001, 1000.0)
        self.scale_spin.setDecimals(4)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(float(default_scale))
        form.addRow("Global Scale:", self.scale_spin)

        self.attach_skeleton_check = QtWidgets.QCheckBox(
            "Attach / skin to selected skeleton", self
        )
        self.attach_skeleton_check.setChecked(True)
        form.addRow("", self.attach_skeleton_check)

        self.build_materials_check = QtWidgets.QCheckBox(
            "Create PhysicalMaterial viewport previews", self
        )
        self.build_materials_check.setChecked(True)
        form.addRow("", self.build_materials_check)

        tex_row, self.texture_root_edit, self.texture_browse_btn = _make_path_row(
            self,
            "",
            directory=True,
            initial=default_texture_root,
        )
        form.addRow("Texture Root Dir:", tex_row)

        self.attach_empties_check = QtWidgets.QCheckBox(
            "Create Point helpers for attachment points", self
        )
        self.attach_empties_check.setChecked(False)
        form.addRow("", self.attach_empties_check)

        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.button_box = buttons

    def _on_accept(self) -> None:
        if not self.filepath():
            QtWidgets.QMessageBox.warning(
                self, "Missing File", "Select a .rigid_model_v2 file to import."
            )
            return
        self.accept()

    def filepath(self) -> str:
        return self.path_edit.text().strip()

    def get_options(self) -> dict[str, Any]:
        return {
            "import_lods": self.lods_combo.currentData(
                QtCore.Qt.ItemDataRole.UserRole
            ),
            "global_scale": float(self.scale_spin.value()),
            "attach_skeleton": bool(self.attach_skeleton_check.isChecked()),
            "build_materials": bool(self.build_materials_check.isChecked()),
            "texture_root": self.texture_root_edit.text().strip(),
            "create_attach_empties": bool(self.attach_empties_check.isChecked()),
        }


class ExportRmv2Dialog(QtWidgets.QDialog):
    """Options dialog for exporting `.rigid_model_v2` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        default_scale: float = 1.0,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Total War Model (.rigid_model_v2)")
        self.setMinimumWidth(460)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Total War Model (*.rigid_model_v2);;All Files (*)",
            save=True,
            initial=initial_path,
        )
        form.addRow("Output File:", path_row)

        self.source_combo = QtWidgets.QComboBox(self)
        self.source_combo.addItem("Auto (Active Root or Selection)", "AUTO")
        self.source_combo.addItem("RMV2 Root Hierarchy", "ROOT")
        self.source_combo.addItem("Selected Meshes Only", "SELECTED")
        self.source_combo.addItem("Visible Scene Meshes", "VISIBLE")
        form.addRow("Export Source:", self.source_combo)

        self.version_combo = QtWidgets.QComboBox(self)
        self.version_combo.addItem("Auto (from Root metadata or v8)", None)
        for ver in reversed(RMV2_VERSIONS):
            self.version_combo.addItem(f"Version {ver}", ver)
        form.addRow("RMV2 Version:", self.version_combo)

        self.skeleton_name_edit = QtWidgets.QLineEdit(self)
        self.skeleton_name_edit.setPlaceholderText(
            "Leave blank to keep Root skeleton name"
        )
        form.addRow("Skeleton Name:", self.skeleton_name_edit)

        self.scale_spin = QtWidgets.QDoubleSpinBox(self)
        self.scale_spin.setRange(0.001, 1000.0)
        self.scale_spin.setDecimals(4)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(float(default_scale))
        form.addRow("Global Scale:", self.scale_spin)

        self.apply_modifiers_check = QtWidgets.QCheckBox(
            "Evaluate modifier stack (excluding Skin)", self
        )
        self.apply_modifiers_check.setChecked(True)
        form.addRow("", self.apply_modifiers_check)

        self.high_precision_check = QtWidgets.QCheckBox(
            "High precision (v8 float32 positions)", self
        )
        self.high_precision_check.setChecked(True)
        form.addRow("", self.high_precision_check)

        self.write_attach_check = QtWidgets.QCheckBox(
            "Write attachment points", self
        )
        self.write_attach_check.setChecked(True)
        form.addRow("", self.write_attach_check)

        self.auto_lods_check = QtWidgets.QCheckBox(
            "Generate lower LODs automatically from LOD0", self
        )
        self.auto_lods_check.setChecked(False)
        form.addRow("", self.auto_lods_check)

        self.auto_lod_count_spin = QtWidgets.QSpinBox(self)
        self.auto_lod_count_spin.setRange(2, 8)
        self.auto_lod_count_spin.setValue(4)
        self.auto_lod_count_spin.setEnabled(False)
        form.addRow("Auto LOD Count:", self.auto_lod_count_spin)

        self.auto_lods_check.toggled.connect(self.auto_lod_count_spin.setEnabled)

        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.button_box = buttons

    def _on_accept(self) -> None:
        if not self.filepath():
            QtWidgets.QMessageBox.warning(
                self, "Missing File", "Choose a destination .rigid_model_v2 file."
            )
            return
        self.accept()

    def filepath(self) -> str:
        return self.path_edit.text().strip()

    def get_options(self) -> dict[str, Any]:
        return {
            "source": self.source_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "skeleton_name": self.skeleton_name_edit.text().strip(),
            "global_scale": float(self.scale_spin.value()),
            "apply_modifiers": bool(self.apply_modifiers_check.isChecked()),
            "high_precision": bool(self.high_precision_check.isChecked()),
            "write_attach_points": bool(self.write_attach_check.isChecked()),
            "auto_lods": bool(self.auto_lods_check.isChecked()),
            "auto_lod_count": int(self.auto_lod_count_spin.value()),
        }


class ImportAnimDialog(QtWidgets.QDialog):
    """Options dialog for importing `.anim` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        default_scale: float = 1.0,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Total War Animation (.anim)")
        self.setMinimumWidth(460)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Total War Animation (*.anim);;All Files (*)",
            save=False,
            initial=initial_path,
        )
        form.addRow("Anim File:", path_row)

        self.mode_combo = QtWidgets.QComboBox(self)
        self.mode_combo.addItem("Auto (detect bind-pose vs clip)", None)
        self.mode_combo.addItem("Skeleton (create rig hierarchy)", "SKELETON")
        self.mode_combo.addItem("Animation (apply keys to skeleton)", "ANIMATION")
        form.addRow("Import Mode:", self.mode_combo)

        self.scale_spin = QtWidgets.QDoubleSpinBox(self)
        self.scale_spin.setRange(0.001, 1000.0)
        self.scale_spin.setDecimals(4)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(float(default_scale))
        form.addRow("Global Scale:", self.scale_spin)

        self.import_anim_check = QtWidgets.QCheckBox(
            "Also key animation frames when importing a Skeleton", self
        )
        self.import_anim_check.setChecked(False)
        form.addRow("", self.import_anim_check)

        self.attach_meshes_check = QtWidgets.QCheckBox(
            "Bind/attach selected meshes to imported skeleton", self
        )
        self.attach_meshes_check.setChecked(True)
        form.addRow("", self.attach_meshes_check)

        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.button_box = buttons

    def _on_accept(self) -> None:
        if not self.filepath():
            QtWidgets.QMessageBox.warning(
                self, "Missing File", "Select a .anim file to import."
            )
            return
        self.accept()

    def filepath(self) -> str:
        return self.path_edit.text().strip()

    def get_options(self) -> dict[str, Any]:
        return {
            "mode": self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "global_scale": float(self.scale_spin.value()),
            "import_animation": bool(self.import_anim_check.isChecked()),
            "attach_meshes": bool(self.attach_meshes_check.isChecked()),
        }


class ExportAnimDialog(QtWidgets.QDialog):
    """Options dialog for exporting `.anim` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        default_scale: float = 1.0,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Total War Animation (.anim)")
        self.setMinimumWidth(460)

        rng_start, rng_end = (0, 100)
        default_fps = 0.0
        if backend is not None:
            try:
                rng_start, rng_end = backend.get_animation_range()
            except (RuntimeError, AttributeError, ValueError) as exc:
                _LOG.debug("Could not read animation range: %s", exc)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Total War Animation (*.anim);;All Files (*)",
            save=True,
            initial=initial_path,
        )
        form.addRow("Output File:", path_row)

        self.mode_combo = QtWidgets.QComboBox(self)
        self.mode_combo.addItem("Animation Clip (frame range)", "ANIMATION")
        self.mode_combo.addItem("Bind Pose Skeleton (2 static frames)", "BINDPOSE")
        form.addRow("Export Mode:", self.mode_combo)

        self.version_combo = QtWidgets.QComboBox(self)
        self.version_combo.addItem("Auto (from Skeleton metadata or v7)", None)
        for ver in reversed(ANIM_VERSIONS):
            self.version_combo.addItem(f"Version {ver}", ver)
        form.addRow("Anim Version:", self.version_combo)

        self.skeleton_name_edit = QtWidgets.QLineEdit(self)
        self.skeleton_name_edit.setPlaceholderText(
            "Leave blank to keep Skeleton metadata name"
        )
        form.addRow("Skeleton Name:", self.skeleton_name_edit)

        self.scale_spin = QtWidgets.QDoubleSpinBox(self)
        self.scale_spin.setRange(0.001, 1000.0)
        self.scale_spin.setDecimals(4)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(float(default_scale))
        form.addRow("Global Scale:", self.scale_spin)

        self.fps_spin = QtWidgets.QDoubleSpinBox(self)
        self.fps_spin.setRange(0.0, 240.0)
        self.fps_spin.setDecimals(2)
        self.fps_spin.setValue(default_fps)
        self.fps_spin.setSpecialValueText("Auto (from Skeleton / Scene)")
        form.addRow("Frame Rate (FPS):", self.fps_spin)

        self.frame_start_spin = QtWidgets.QSpinBox(self)
        self.frame_start_spin.setRange(-100000, 100000)
        self.frame_start_spin.setValue(int(rng_start))
        form.addRow("Start Frame:", self.frame_start_spin)

        self.frame_end_spin = QtWidgets.QSpinBox(self)
        self.frame_end_spin.setRange(-100000, 100000)
        self.frame_end_spin.setValue(int(rng_end))
        form.addRow("End Frame:", self.frame_end_spin)

        def _on_mode_changed() -> None:
            is_anim = (
                self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
                == "ANIMATION"
            )
            self.frame_start_spin.setEnabled(is_anim)
            self.frame_end_spin.setEnabled(is_anim)

        self.mode_combo.currentIndexChanged.connect(_on_mode_changed)

        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.button_box = buttons

    def _on_accept(self) -> None:
        if not self.filepath():
            QtWidgets.QMessageBox.warning(
                self, "Missing File", "Choose a destination .anim file."
            )
            return
        if (
            self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) == "ANIMATION"
            and self.frame_end_spin.value() < self.frame_start_spin.value()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Frame Range",
                "End Frame must be greater than or equal to Start Frame.",
            )
            return
        self.accept()

    def filepath(self) -> str:
        return self.path_edit.text().strip()

    def get_options(self) -> dict[str, Any]:
        return {
            "mode": self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "skeleton_name": self.skeleton_name_edit.text().strip(),
            "global_scale": float(self.scale_spin.value()),
            "frame_rate": float(self.fps_spin.value()),
            "frame_start": int(self.frame_start_spin.value()),
            "frame_end": int(self.frame_end_spin.value()),
        }
