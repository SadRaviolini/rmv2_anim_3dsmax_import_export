"""PySide6 import/export option dialogs, tooltips, and runtime dependency checks."""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtWidgets

from .. import math3d, metadata
from ..max_backend import MaxSceneBackend

_LOG = logging.getLogger(__name__)


def parse_multi_paths(text: str) -> list[str]:
    """Parse one or more `;`-separated file paths from a line edit."""
    out: list[str] = []
    for chunk in str(text or "").split(";"):
        cleaned = chunk.strip().strip('"').strip("'")
        if cleaned:
            out.append(cleaned)
    return out


def _qs_bool(qs: QtCore.QSettings, key: str, default: bool) -> bool:
    if not qs.contains(key):
        return bool(default)
    raw = qs.value(key, default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(raw)


def _qs_float(qs: QtCore.QSettings, key: str, default: float) -> float:
    if not qs.contains(key):
        return float(default)
    try:
        return float(qs.value(key, default))
    except (TypeError, ValueError):
        return float(default)


def _qs_str(qs: QtCore.QSettings, key: str, default: str) -> str:
    if not qs.contains(key):
        return str(default)
    return str(qs.value(key, default) or "")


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


def _set_tip(widget: QtWidgets.QWidget | None, tip: str) -> None:
    if widget is not None and tip:
        widget.setToolTip(tip)
        if isinstance(widget, QtWidgets.QAbstractSpinBox):
            line_edit = widget.lineEdit()
            if line_edit is not None:
                line_edit.setToolTip(tip)


def _add_row(
    form: QtWidgets.QFormLayout,
    label_text: str,
    field: QtWidgets.QWidget | QtWidgets.QLayout,
    tip: str = "",
) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(label_text, form.parentWidget())
    _set_tip(lbl, tip)
    if isinstance(field, QtWidgets.QLayout):
        for i in range(field.count()):
            w = field.itemAt(i).widget()
            if w is not None and tip and not w.toolTip():
                _set_tip(w, tip)
        form.addRow(lbl, field)
    else:
        if tip and not field.toolTip():
            _set_tip(field, tip)
        form.addRow(lbl, field)
    return lbl


def _populate_combo(
    combo: QtWidgets.QComboBox,
    items: list[tuple[Any, str, str]],
) -> None:
    combo.clear()
    for key, label, tip in items:
        idx = combo.count()
        combo.addItem(label, key)
        if tip:
            combo.setItemData(idx, tip, QtCore.Qt.ItemDataRole.ToolTipRole)


def _make_path_row(
    parent: QtWidgets.QWidget,
    filter_str: str,
    save: bool = False,
    directory: bool = False,
    initial: str = "",
    edit_tip: str = "",
    browse_tip: str = "",
    multi: bool = False,
    get_start_dir: Callable[[], str] | None = None,
    on_picked: Callable[[str], None] | None = None,
) -> tuple[QtWidgets.QHBoxLayout, QtWidgets.QLineEdit, QtWidgets.QPushButton]:
    row = QtWidgets.QHBoxLayout()
    edit = QtWidgets.QLineEdit(initial, parent)
    btn = QtWidgets.QPushButton("Browse...", parent)
    _set_tip(edit, edit_tip)
    _set_tip(btn, browse_tip or "Browse for a file or folder on disk.")

    def _seed_path() -> str:
        raw = edit.text().strip()
        if raw:
            if multi:
                parsed = parse_multi_paths(raw)
                return parsed[0] if parsed else ""
            return raw
        return get_start_dir() if get_start_dir is not None else ""

    def _browse() -> None:
        seed = _seed_path()
        if directory:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                parent, "Select Directory", seed
            )
            if chosen:
                edit.setText(chosen)
                if on_picked is not None:
                    on_picked(chosen)
        elif multi:
            chosen_list, _ = QtWidgets.QFileDialog.getOpenFileNames(
                parent, "Open File(s)", seed, filter_str
            )
            if chosen_list:
                edit.setText("; ".join(chosen_list))
                if on_picked is not None:
                    on_picked(chosen_list[0])
        elif save:
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                parent, "Save File", seed, filter_str
            )
            if chosen:
                edit.setText(chosen)
                if on_picked is not None:
                    on_picked(chosen)
        else:
            chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
                parent, "Open File", seed, filter_str
            )
            if chosen:
                edit.setText(chosen)
                if on_picked is not None:
                    on_picked(chosen)

    btn.clicked.connect(_browse)
    row.addWidget(edit, 1)
    row.addWidget(btn)
    return row, edit, btn


def _add_unit_scale_widgets(
    form: QtWidgets.QFormLayout,
    parent: QtWidgets.QWidget,
    backend: MaxSceneBackend | None = None,
    *,
    default_scale: float = 1.0,
    default_auto_unit_scale: bool = True,
) -> tuple[QtWidgets.QLabel, QtWidgets.QCheckBox, QtWidgets.QDoubleSpinBox]:
    unit_type, unit_scale = ("meters", 1.0)
    if backend is not None:
        try:
            unit_type, unit_scale = backend.get_system_unit_info()
        except (RuntimeError, AttributeError, ValueError, TypeError) as exc:
            _LOG.debug("Failed to inspect backend units (%s)", exc)

    unit_summary_label = QtWidgets.QLabel(
        math3d.format_system_unit_summary(unit_type, unit_scale), parent
    )
    _add_row(
        form,
        "Scene Units:",
        unit_summary_label,
        metadata.FIELD_TOOLTIPS["auto_unit_scale"],
    )

    auto_unit_check = QtWidgets.QCheckBox(
        "Auto-convert Units (Metres <-> 3ds Max System Units)", parent
    )
    auto_unit_check.setChecked(bool(default_auto_unit_scale))
    _set_tip(auto_unit_check, metadata.FIELD_TOOLTIPS["auto_unit_scale"])
    form.addRow("", auto_unit_check)

    scale_spin = QtWidgets.QDoubleSpinBox(parent)
    scale_spin.setRange(0.0001, 1000.0)
    scale_spin.setDecimals(4)
    scale_spin.setSingleStep(0.1)
    scale_spin.setValue(float(default_scale))
    _add_row(
        form,
        "Global Scale:",
        scale_spin,
        metadata.FIELD_TOOLTIPS["global_scale"],
    )
    return unit_summary_label, auto_unit_check, scale_spin


def _material_checkbox_label(
    backend: MaxSceneBackend | None,
    suffix: str = "viewport previews",
) -> str:
    is_scanline = False
    if backend is not None:
        try:
            is_scanline = bool(backend.is_scanline_renderer())
        except (RuntimeError, AttributeError, ValueError, TypeError) as exc:
            _LOG.debug("Failed to inspect active renderer (%s)", exc)
    if is_scanline:
        return f"Create Standard (Legacy) {suffix} (Scanline)"
    return f"Create PhysicalMaterial {suffix}"


class _BaseIoDialog(QtWidgets.QDialog):
    """Shared base dialog providing filepath access, OK/Cancel buttons, QSettings persistence, and tooltips."""

    path_edit: QtWidgets.QLineEdit
    button_box: QtWidgets.QDialogButtonBox
    _settings_group: str = ""
    _multi_file: bool = False

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        qsettings: QtCore.QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._qsettings = qsettings
        self._last_dir: str = ""

    def _settings_key(self, name: str) -> str:
        return f"{self._settings_group}/{name}"

    def _get_last_dir(self) -> str:
        if self._last_dir:
            return self._last_dir
        if self._qsettings is not None and self._settings_group:
            return _qs_str(self._qsettings, self._settings_key("last_dir"), "")
        return ""

    def _record_picked_path(self, path: str) -> None:
        cleaned = str(path or "").strip()
        if cleaned:
            self._last_dir = cleaned if os.path.isdir(cleaned) else os.path.dirname(cleaned)

    def _restore_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        last_dir = _qs_str(qs, self._settings_key("last_dir"), "")
        if last_dir:
            self._last_dir = last_dir

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        paths = self.filepaths()
        if paths:
            self._record_picked_path(paths[0])
        if self._last_dir:
            qs.setValue(self._settings_key("last_dir"), self._last_dir)
        qs.sync()

    def done(self, result: int) -> None:
        self._save_dialog_settings()
        super().done(result)

    def closeEvent(self, event: Any) -> None:
        self._save_dialog_settings()
        super().closeEvent(event)

    def _add_ok_cancel(
        self,
        layout: QtWidgets.QVBoxLayout,
        missing_title: str = "Missing File",
        missing_msg: str = "Select a file path before continuing.",
    ) -> None:
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        cancel_btn = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        _set_tip(ok_btn, "Confirm options and execute.")
        _set_tip(cancel_btn, "Cancel without modifying the scene or disk.")

        def _on_accept() -> None:
            if not self.filepaths():
                QtWidgets.QMessageBox.warning(self, missing_title, missing_msg)
                return
            if self._validate_extra():
                self.accept()

        buttons.accepted.connect(_on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.button_box = buttons

    def _validate_extra(self) -> bool:
        return True

    def filepath(self) -> str:
        if self._multi_file:
            paths = self.filepaths()
            return paths[0] if paths else ""
        return self.path_edit.text().strip()

    def filepaths(self) -> list[str]:
        if self._multi_file:
            return parse_multi_paths(self.path_edit.text())
        p = self.path_edit.text().strip()
        return [p] if p else []


# ---------------------------------------------------------------------------
# RMV2 & Anim Dialogs
# ---------------------------------------------------------------------------


class ImportRmv2Dialog(_BaseIoDialog):
    """Options dialog for importing `.rigid_model_v2` (v0-v3, v5-v8) files."""

    _settings_group = "dialogs/ImportRmv2"

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        default_texture_root: str = "",
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Import Total War Model (.rigid_model_v2 / .tree_mesh)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_tip = (
            "Path to one or multiple ';'-separated .rigid_model_v2 or legacy Shogun 2 "
            ".tree_mesh (v0-v3 Shogun 2 models, grass, trees/shrubs/billboards, or v5-v8) "
            "files to import. Multi-file imports place each model onto its own layer."
        )
        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Total War Model (*.rigid_model_v2 *.tree_mesh);;Rigid Model v2 (*.rigid_model_v2);;Shogun 2 Legacy Tree (*.tree_mesh);;All Files (*)",
            save=False,
            initial=initial_path,
            edit_tip=path_tip,
            browse_tip="Select one or multiple .rigid_model_v2 or .tree_mesh files to import.",
            multi=True,
            get_start_dir=self._get_last_dir,
            on_picked=self._record_picked_path,
        )
        _add_row(form, "Model File(s):", path_row, path_tip)

        self.lods_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.lods_combo,
            [
                ("ALL", "All LODs", "Import every LOD level contained in the file (hides coarser LODs)."),
                ("FIRST", "First LOD Only (LOD0)", "Import only LOD0 (highest detail)."),
            ],
        )
        _add_row(form, "LODs to Import:", self.lods_combo, metadata.FIELD_TOOLTIPS["import_lods"])

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        self.attach_skeleton_check = QtWidgets.QCheckBox(
            "Attach / skin to selected skeleton", self
        )
        self.attach_skeleton_check.setChecked(True)
        _set_tip(self.attach_skeleton_check, metadata.FIELD_TOOLTIPS["attach_skeleton"])
        form.addRow("", self.attach_skeleton_check)

        self.build_materials_check = QtWidgets.QCheckBox(
            _material_checkbox_label(backend, "viewport previews"), self
        )
        self.build_materials_check.setChecked(True)
        _set_tip(self.build_materials_check, metadata.FIELD_TOOLTIPS["build_materials"])
        form.addRow("", self.build_materials_check)

        tex_row, self.texture_root_edit, self.texture_browse_btn = _make_path_row(
            self,
            "",
            directory=True,
            initial=default_texture_root,
            edit_tip=metadata.FIELD_TOOLTIPS["texture_root"],
        )
        _add_row(form, "Texture Root Dir:", tex_row, metadata.FIELD_TOOLTIPS["texture_root"])

        self.create_helpers_check = QtWidgets.QCheckBox(
            "Create Helper hierarchy objects (Root / LOD Dummies)", self
        )
        self.create_helpers_check.setChecked(True)
        _set_tip(self.create_helpers_check, metadata.FIELD_TOOLTIPS["create_helpers"])
        form.addRow("", self.create_helpers_check)

        self.combine_lod_subobjects_check = QtWidgets.QCheckBox(
            "Combine LOD subobjects into one mesh/poly per LOD", self
        )
        self.combine_lod_subobjects_check.setChecked(False)
        _set_tip(
            self.combine_lod_subobjects_check,
            metadata.FIELD_TOOLTIPS["combine_lod_subobjects"],
        )
        form.addRow("", self.combine_lod_subobjects_check)

        self.attach_empties_check = QtWidgets.QCheckBox(
            "Create Point helpers for attachment points", self
        )
        self.attach_empties_check.setChecked(False)
        _set_tip(self.attach_empties_check, metadata.FIELD_TOOLTIPS["create_attach_empties"])
        form.addRow("", self.attach_empties_check)

        self.import_tech_cs2_vfx_check = QtWidgets.QCheckBox(
            "Import _tech.cs2.parsed Fire VFX helpers (Attila / Rome II)", self
        )
        self.import_tech_cs2_vfx_check.setChecked(False)
        _set_tip(
            self.import_tech_cs2_vfx_check,
            metadata.FIELD_TOOLTIPS["import_tech_cs2_vfx"],
        )
        form.addRow("", self.import_tech_cs2_vfx_check)

        self.create_smoothing_groups_check = QtWidgets.QCheckBox(
            "Create 3ds Max smoothing groups", self
        )
        self.create_smoothing_groups_check.setChecked(True)
        _set_tip(
            self.create_smoothing_groups_check,
            metadata.FIELD_TOOLTIPS["create_smoothing_groups"],
        )
        form.addRow("", self.create_smoothing_groups_check)

        self.import_explicit_normals_check = QtWidgets.QCheckBox(
            "Import explicit vertex normals", self
        )
        self.import_explicit_normals_check.setChecked(True)
        _set_tip(
            self.import_explicit_normals_check,
            metadata.FIELD_TOOLTIPS["import_explicit_normals"],
        )
        form.addRow("", self.import_explicit_normals_check)

        self.import_as_editable_poly_check = QtWidgets.QCheckBox(
            "Import as Editable Poly (instead of Editable Mesh)", self
        )
        self.import_as_editable_poly_check.setChecked(False)
        _set_tip(
            self.import_as_editable_poly_check,
            metadata.FIELD_TOOLTIPS["import_as_editable_poly"],
        )
        form.addRow("", self.import_as_editable_poly_check)

        self.create_helpers_check.toggled.connect(self._sync_helper_dependent_controls)

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Select one or more .rigid_model_v2 files to import."
        )
        self._restore_dialog_settings()
        self._sync_helper_dependent_controls()

    def _sync_helper_dependent_controls(self) -> None:
        helpers_on = bool(self.create_helpers_check.isChecked())
        self.combine_lod_subobjects_check.setEnabled(not helpers_on)
        self.attach_empties_check.setEnabled(helpers_on)
        self.import_tech_cs2_vfx_check.setEnabled(helpers_on)

    def _restore_dialog_settings(self) -> None:
        super()._restore_dialog_settings()
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        lods_key = self._settings_key("import_lods")
        if qs.contains(lods_key):
            idx = self.lods_combo.findData(
                _qs_str(qs, lods_key, "ALL"), QtCore.Qt.ItemDataRole.UserRole
            )
            if idx >= 0:
                self.lods_combo.setCurrentIndex(idx)
        if qs.contains(self._settings_key("auto_unit_scale")):
            self.auto_unit_check.setChecked(
                _qs_bool(qs, self._settings_key("auto_unit_scale"), True)
            )
        if qs.contains(self._settings_key("global_scale")):
            self.scale_spin.setValue(_qs_float(qs, self._settings_key("global_scale"), 1.0))
        if qs.contains(self._settings_key("attach_skeleton")):
            self.attach_skeleton_check.setChecked(
                _qs_bool(qs, self._settings_key("attach_skeleton"), True)
            )
        if qs.contains(self._settings_key("build_materials")):
            self.build_materials_check.setChecked(
                _qs_bool(qs, self._settings_key("build_materials"), True)
            )
        if qs.contains(self._settings_key("texture_root")):
            self.texture_root_edit.setText(
                _qs_str(qs, self._settings_key("texture_root"), "")
            )
        if qs.contains(self._settings_key("create_helpers")):
            self.create_helpers_check.setChecked(
                _qs_bool(qs, self._settings_key("create_helpers"), True)
            )
        if qs.contains(self._settings_key("combine_lod_subobjects")):
            self.combine_lod_subobjects_check.setChecked(
                _qs_bool(qs, self._settings_key("combine_lod_subobjects"), False)
            )
        if qs.contains(self._settings_key("create_attach_empties")):
            self.attach_empties_check.setChecked(
                _qs_bool(qs, self._settings_key("create_attach_empties"), False)
            )
        if qs.contains(self._settings_key("import_tech_cs2_vfx")):
            self.import_tech_cs2_vfx_check.setChecked(
                _qs_bool(qs, self._settings_key("import_tech_cs2_vfx"), False)
            )
        if qs.contains(self._settings_key("create_smoothing_groups")):
            self.create_smoothing_groups_check.setChecked(
                _qs_bool(qs, self._settings_key("create_smoothing_groups"), True)
            )
        if qs.contains(self._settings_key("import_explicit_normals")):
            self.import_explicit_normals_check.setChecked(
                _qs_bool(qs, self._settings_key("import_explicit_normals"), True)
            )
        if qs.contains(self._settings_key("import_as_editable_poly")):
            self.import_as_editable_poly_check.setChecked(
                _qs_bool(qs, self._settings_key("import_as_editable_poly"), False)
            )

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        qs.setValue(
            self._settings_key("import_lods"),
            self.lods_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )
        qs.setValue(
            self._settings_key("auto_unit_scale"),
            bool(self.auto_unit_check.isChecked()),
        )
        qs.setValue(self._settings_key("global_scale"), float(self.scale_spin.value()))
        qs.setValue(
            self._settings_key("attach_skeleton"),
            bool(self.attach_skeleton_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("build_materials"),
            bool(self.build_materials_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("texture_root"),
            self.texture_root_edit.text().strip(),
        )
        qs.setValue(
            self._settings_key("create_helpers"),
            bool(self.create_helpers_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("combine_lod_subobjects"),
            bool(self.combine_lod_subobjects_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("create_attach_empties"),
            bool(self.attach_empties_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_tech_cs2_vfx"),
            bool(self.import_tech_cs2_vfx_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("create_smoothing_groups"),
            bool(self.create_smoothing_groups_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_explicit_normals"),
            bool(self.import_explicit_normals_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_as_editable_poly"),
            bool(self.import_as_editable_poly_check.isChecked()),
        )
        super()._save_dialog_settings()

    def filepaths(self) -> list[str]:
        return parse_multi_paths(self.path_edit.text())

    def filepath(self) -> str:
        paths = self.filepaths()
        return paths[0] if paths else ""

    def get_options(self) -> dict[str, Any]:
        helpers_on = bool(self.create_helpers_check.isChecked())
        return {
            "import_lods": self.lods_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
            "attach_skeleton": bool(self.attach_skeleton_check.isChecked()),
            "build_materials": bool(self.build_materials_check.isChecked()),
            "texture_root": self.texture_root_edit.text().strip(),
            "create_helpers": helpers_on,
            "combine_lod_subobjects": (not helpers_on)
            and bool(self.combine_lod_subobjects_check.isChecked()),
            "create_attach_empties": bool(self.attach_empties_check.isChecked()),
            "import_tech_cs2_vfx": helpers_on
            and bool(self.import_tech_cs2_vfx_check.isChecked()),
            "create_smoothing_groups": bool(
                self.create_smoothing_groups_check.isChecked()
            ),
            "import_explicit_normals": bool(
                self.import_explicit_normals_check.isChecked()
            ),
            "import_as_editable_poly": bool(
                self.import_as_editable_poly_check.isChecked()
            ),
        }


class ExportRmv2Dialog(_BaseIoDialog):
    """Options dialog for exporting `.rigid_model_v2` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Export Total War Model (.rigid_model_v2 / .tree_mesh)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Total War Model (*.rigid_model_v2 *.tree_mesh);;Rigid Model v2 (*.rigid_model_v2);;Shogun 2 Legacy Tree (*.tree_mesh);;All Files (*)",
            save=True,
            initial=initial_path,
            edit_tip="Destination .rigid_model_v2 or legacy .tree_mesh file path.",
        )
        _add_row(
            form,
            "Output File:",
            path_row,
            "Destination .rigid_model_v2 or legacy .tree_mesh file path.",
        )

        self.source_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.source_combo,
            [
                ("AUTO", "Auto (Active Root or Selection)", "Export the active RMV2 root if available, else selected/visible meshes."),
                ("ROOT", "RMV2 Root Hierarchy", "Export LODs collected under the active RMV2 root helper."),
                ("SELECTED", "Selected Meshes Only", "Export only the currently selected meshes into LOD0."),
                ("VISIBLE", "Visible Scene Meshes", "Export all unhidden meshes in the scene into LOD0."),
            ],
        )
        _add_row(form, "Export Source:", self.source_combo, metadata.FIELD_TOOLTIPS["source"])

        self.version_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.version_combo,
            [
                (None, "Auto (from Root metadata or v8)", "Use the RMV2 version configured on the active Root helper (default v8)."),
                *metadata.RMV2_VERSION_ITEMS,
            ],
        )
        _add_row(form, "RMV2 Version:", self.version_combo, metadata.FIELD_TOOLTIPS["version"])

        self.skeleton_name_edit = QtWidgets.QLineEdit(self)
        self.skeleton_name_edit.setPlaceholderText("Leave blank to keep Root skeleton name")
        _add_row(form, "Skeleton Name:", self.skeleton_name_edit, metadata.FIELD_TOOLTIPS["skeleton_name"])

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        self.apply_modifiers_check = QtWidgets.QCheckBox(
            "Evaluate modifier stack (excluding Skin)", self
        )
        self.apply_modifiers_check.setChecked(True)
        _set_tip(
            self.apply_modifiers_check,
            "Evaluate modeling modifiers (before Skin) on export so geometry matches viewport.",
        )
        form.addRow("", self.apply_modifiers_check)

        self.high_precision_check = QtWidgets.QCheckBox(
            "High precision (v6+ float normals/UVs)", self
        )
        self.high_precision_check.setChecked(True)
        _set_tip(self.high_precision_check, metadata.FIELD_TOOLTIPS["high_precision"])
        form.addRow("", self.high_precision_check)

        self.write_attach_check = QtWidgets.QCheckBox("Write attachment points", self)
        self.write_attach_check.setChecked(True)
        _set_tip(self.write_attach_check, metadata.FIELD_TOOLTIPS["write_attach_points"])
        form.addRow("", self.write_attach_check)

        self.write_tree_collision_check = QtWidgets.QCheckBox(
            "Write companion .collision (Shogun 2 trees)", self
        )
        self.write_tree_collision_check.setChecked(True)
        _set_tip(
            self.write_tree_collision_check,
            metadata.FIELD_TOOLTIPS["write_tree_collision"],
        )
        form.addRow("", self.write_tree_collision_check)

        self.write_tech_cs2_check = QtWidgets.QCheckBox(
            "Write companion _tech.cs2.parsed (Attila / Rome II)", self
        )
        self.write_tech_cs2_check.setChecked(True)
        _set_tip(
            self.write_tech_cs2_check,
            metadata.FIELD_TOOLTIPS["write_tech_cs2"],
        )
        form.addRow("", self.write_tech_cs2_check)

        self.auto_lods_check = QtWidgets.QCheckBox(
            "Generate lower LODs automatically from LOD0", self
        )
        self.auto_lods_check.setChecked(False)
        _set_tip(self.auto_lods_check, metadata.FIELD_TOOLTIPS["auto_lods"])
        form.addRow("", self.auto_lods_check)

        self.auto_lod_count_spin = QtWidgets.QSpinBox(self)
        self.auto_lod_count_spin.setRange(2, 8)
        self.auto_lod_count_spin.setValue(4)
        self.auto_lod_count_spin.setEnabled(False)
        _add_row(
            form,
            "Auto LOD Count:",
            self.auto_lod_count_spin,
            metadata.FIELD_TOOLTIPS["auto_lod_count"],
        )
        self.auto_lods_check.toggled.connect(self.auto_lod_count_spin.setEnabled)

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Choose a destination .rigid_model_v2 or .tree_mesh file."
        )

    def get_options(self) -> dict[str, Any]:
        return {
            "source": self.source_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "skeleton_name": self.skeleton_name_edit.text().strip(),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
            "apply_modifiers": bool(self.apply_modifiers_check.isChecked()),
            "high_precision": bool(self.high_precision_check.isChecked()),
            "write_attach_points": bool(self.write_attach_check.isChecked()),
            "write_tree_collision": bool(self.write_tree_collision_check.isChecked()),
            "write_tech_cs2": bool(self.write_tech_cs2_check.isChecked()),
            "auto_lods": bool(self.auto_lods_check.isChecked()),
            "auto_lod_count": int(self.auto_lod_count_spin.value()),
        }


class ImportAnimDialog(_BaseIoDialog):
    """Options dialog for importing `.anim` files."""

    _settings_group = "dialogs/ImportAnim"

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Import Total War Animation (.anim)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Total War Animation (*.anim);;All Files (*)",
            save=False,
            initial=initial_path,
            edit_tip="Path to the .anim file (v0, v1, v4-v8).",
            get_start_dir=self._get_last_dir,
            on_picked=self._record_picked_path,
        )
        _add_row(form, "Anim File:", path_row, "Path to the .anim file to import.")

        self.mode_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.mode_combo,
            [
                (None, "Auto (detect bind-pose vs clip)", "Build a new skeleton for bind-pose / Shogun 2 standalone clips, or key onto an existing skeleton."),
                ("SKELETON", "Skeleton (create rig hierarchy)", "Always construct a new bone hierarchy from frame 0."),
                ("ANIMATION", "Animation (apply keys to skeleton)", "Key timeline frames onto the selected or active skeleton."),
            ],
        )
        _add_row(form, "Import Mode:", self.mode_combo, metadata.FIELD_TOOLTIPS["anim_mode"])

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        self.import_anim_check = QtWidgets.QCheckBox(
            "Also key animation frames when importing a Skeleton", self
        )
        self.import_anim_check.setChecked(False)
        _set_tip(self.import_anim_check, metadata.FIELD_TOOLTIPS["anim_import_animation"])
        form.addRow("", self.import_anim_check)

        self.attach_meshes_check = QtWidgets.QCheckBox(
            "Bind/attach selected meshes to imported skeleton", self
        )
        self.attach_meshes_check.setChecked(True)
        _set_tip(self.attach_meshes_check, metadata.FIELD_TOOLTIPS["anim_attach_meshes"])
        form.addRow("", self.attach_meshes_check)

        layout.addLayout(form)
        self._add_ok_cancel(layout, "Missing File", "Select a .anim file to import.")
        self._restore_dialog_settings()

    def _restore_dialog_settings(self) -> None:
        super()._restore_dialog_settings()
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        mode_key = self._settings_key("mode")
        if qs.contains(mode_key):
            raw_mode = _qs_str(qs, mode_key, "")
            target_mode = raw_mode if raw_mode else None
            idx = self.mode_combo.findData(target_mode, QtCore.Qt.ItemDataRole.UserRole)
            if idx >= 0:
                self.mode_combo.setCurrentIndex(idx)
        if qs.contains(self._settings_key("auto_unit_scale")):
            self.auto_unit_check.setChecked(
                _qs_bool(qs, self._settings_key("auto_unit_scale"), True)
            )
        if qs.contains(self._settings_key("global_scale")):
            self.scale_spin.setValue(_qs_float(qs, self._settings_key("global_scale"), 1.0))
        if qs.contains(self._settings_key("import_animation")):
            self.import_anim_check.setChecked(
                _qs_bool(qs, self._settings_key("import_animation"), False)
            )
        if qs.contains(self._settings_key("attach_meshes")):
            self.attach_meshes_check.setChecked(
                _qs_bool(qs, self._settings_key("attach_meshes"), True)
            )

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        mode_val = self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        qs.setValue(self._settings_key("mode"), "" if mode_val is None else str(mode_val))
        qs.setValue(
            self._settings_key("auto_unit_scale"),
            bool(self.auto_unit_check.isChecked()),
        )
        qs.setValue(self._settings_key("global_scale"), float(self.scale_spin.value()))
        qs.setValue(
            self._settings_key("import_animation"),
            bool(self.import_anim_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("attach_meshes"),
            bool(self.attach_meshes_check.isChecked()),
        )
        super()._save_dialog_settings()

    def get_options(self) -> dict[str, Any]:
        return {
            "mode": self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
            "import_animation": bool(self.import_anim_check.isChecked()),
            "attach_meshes": bool(self.attach_meshes_check.isChecked()),
        }


class ExportAnimDialog(_BaseIoDialog):
    """Options dialog for exporting `.anim` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Export Total War Animation (.anim)")
        self.setMinimumWidth(480)

        rng_start, rng_end = (0, 100)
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
            edit_tip="Destination .anim file path.",
        )
        _add_row(form, "Output File:", path_row, "Destination .anim file path.")

        self.mode_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.mode_combo,
            [
                ("ANIMATION", "Animation Clip (frame range)", "Sample transforms across the specified start..end frame range."),
                ("BINDPOSE", "Bind Pose Skeleton (2 static frames)", "Sample the current pose into a 2-frame skeleton file matching CA conventions."),
            ],
        )
        _add_row(form, "Export Mode:", self.mode_combo, metadata.FIELD_TOOLTIPS["anim_export_mode"])

        self.version_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.version_combo,
            [
                (None, "Auto (from Skeleton metadata or v7)", "Use the .anim version saved on the selected skeleton (default v7)."),
                *metadata.ANIM_VERSION_ITEMS,
            ],
        )
        _add_row(form, "Anim Version:", self.version_combo, metadata.FIELD_TOOLTIPS["anim_version"])

        self.skeleton_name_edit = QtWidgets.QLineEdit(self)
        self.skeleton_name_edit.setPlaceholderText("Leave blank to keep Skeleton metadata name")
        _add_row(form, "Skeleton Name:", self.skeleton_name_edit, metadata.FIELD_TOOLTIPS["skeleton_name"])

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        self.fps_spin = QtWidgets.QDoubleSpinBox(self)
        self.fps_spin.setRange(0.0, 240.0)
        self.fps_spin.setDecimals(2)
        self.fps_spin.setValue(0.0)
        self.fps_spin.setSpecialValueText("Auto (from Skeleton / Scene)")
        _add_row(form, "Frame Rate (FPS):", self.fps_spin, metadata.FIELD_TOOLTIPS["anim_fps"])

        self.frame_start_spin = QtWidgets.QSpinBox(self)
        self.frame_start_spin.setRange(-100000, 100000)
        self.frame_start_spin.setValue(int(rng_start))
        _add_row(form, "Start Frame:", self.frame_start_spin, metadata.FIELD_TOOLTIPS["anim_frame_start"])

        self.frame_end_spin = QtWidgets.QSpinBox(self)
        self.frame_end_spin.setRange(-100000, 100000)
        self.frame_end_spin.setValue(int(rng_end))
        _add_row(form, "End Frame:", self.frame_end_spin, metadata.FIELD_TOOLTIPS["anim_frame_end"])

        def _on_mode_changed() -> None:
            is_anim = (
                self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) == "ANIMATION"
            )
            self.frame_start_spin.setEnabled(is_anim)
            self.frame_end_spin.setEnabled(is_anim)

        self.mode_combo.currentIndexChanged.connect(_on_mode_changed)

        layout.addLayout(form)
        self._add_ok_cancel(layout, "Missing File", "Choose a destination .anim file.")

    def _validate_extra(self) -> bool:
        if (
            self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) == "ANIMATION"
            and self.frame_end_spin.value() < self.frame_start_spin.value()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Frame Range",
                "End Frame must be greater than or equal to Start Frame.",
            )
            return False
        return True

    def get_options(self) -> dict[str, Any]:
        return {
            "mode": self.mode_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "skeleton_name": self.skeleton_name_edit.text().strip(),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
            "frame_rate": float(self.fps_spin.value()),
            "frame_start": int(self.frame_start_spin.value()),
            "frame_end": int(self.frame_end_spin.value()),
        }


# ---------------------------------------------------------------------------
# Pre-Rome 2 Legacy Dialogs (Shogun 2, Napoleon, Empire)
# ---------------------------------------------------------------------------


class ImportArmDialog(_BaseIoDialog):
    """Options dialog for importing `.animatable_rigid_model` / `.rigid_model`."""

    _settings_group = "dialogs/ImportArm"
    _multi_file = True

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        default_texture_root: str = "",
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Import ARM / Rigid Model (.animatable_rigid_model / .rigid_model)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_tip = (
            "Path to one or multiple ';'-separated .animatable_rigid_model or "
            ".rigid_model files to import. Multi-file imports place each model onto its own layer."
        )
        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "ARM / Rigid Model (*.animatable_rigid_model *.rigid_model);;All Files (*)",
            save=False,
            initial=initial_path,
            edit_tip=path_tip,
            browse_tip="Select one or multiple .animatable_rigid_model or .rigid_model files to import.",
            multi=True,
            get_start_dir=self._get_last_dir,
            on_picked=self._record_picked_path,
        )
        _add_row(form, "ARM / Rigid File(s):", path_row, path_tip)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        self.attach_skeleton_check = QtWidgets.QCheckBox(
            "Attach rigid pieces to matching skeleton bones", self
        )
        self.attach_skeleton_check.setChecked(True)
        _set_tip(self.attach_skeleton_check, metadata.FIELD_TOOLTIPS["attach_skeleton"])
        form.addRow("", self.attach_skeleton_check)

        self.build_materials_check = QtWidgets.QCheckBox(
            _material_checkbox_label(backend, "viewport previews"), self
        )
        self.build_materials_check.setChecked(True)
        _set_tip(self.build_materials_check, metadata.FIELD_TOOLTIPS["build_materials"])
        form.addRow("", self.build_materials_check)

        tex_row, self.texture_root_edit, self.texture_browse_btn = _make_path_row(
            self,
            "",
            directory=True,
            initial=default_texture_root,
            edit_tip=metadata.FIELD_TOOLTIPS["texture_root"],
        )
        _add_row(form, "Texture Root Dir:", tex_row, metadata.FIELD_TOOLTIPS["texture_root"])

        self.create_helpers_check = QtWidgets.QCheckBox(
            "Create Helper hierarchy objects (Root / LOD Dummies)", self
        )
        self.create_helpers_check.setChecked(True)
        _set_tip(self.create_helpers_check, metadata.FIELD_TOOLTIPS["create_helpers"])
        form.addRow("", self.create_helpers_check)

        self.combine_lod_subobjects_check = QtWidgets.QCheckBox(
            "Combine LOD subobjects into one mesh/poly per LOD", self
        )
        self.combine_lod_subobjects_check.setChecked(False)
        _set_tip(
            self.combine_lod_subobjects_check,
            metadata.FIELD_TOOLTIPS["combine_lod_subobjects"],
        )
        form.addRow("", self.combine_lod_subobjects_check)

        self.create_smoothing_groups_check = QtWidgets.QCheckBox(
            "Create 3ds Max Smoothing Groups from normals", self
        )
        self.create_smoothing_groups_check.setChecked(True)
        _set_tip(
            self.create_smoothing_groups_check,
            metadata.FIELD_TOOLTIPS["create_smoothing_groups"],
        )
        form.addRow("", self.create_smoothing_groups_check)

        self.import_explicit_normals_check = QtWidgets.QCheckBox(
            "Import explicit vertex normals (Edit_Normals)", self
        )
        self.import_explicit_normals_check.setChecked(True)
        _set_tip(
            self.import_explicit_normals_check,
            metadata.FIELD_TOOLTIPS["import_explicit_normals"],
        )
        form.addRow("", self.import_explicit_normals_check)

        self.import_as_editable_poly_check = QtWidgets.QCheckBox(
            "Import as Editable Poly (instead of Editable Mesh)", self
        )
        self.import_as_editable_poly_check.setChecked(False)
        _set_tip(
            self.import_as_editable_poly_check,
            metadata.FIELD_TOOLTIPS["import_as_editable_poly"],
        )
        form.addRow("", self.import_as_editable_poly_check)

        self.create_helpers_check.toggled.connect(self._sync_helper_dependent_controls)

        layout.addLayout(form)
        self._add_ok_cancel(
            layout,
            "Missing File",
            "Select one or more .animatable_rigid_model or .rigid_model files.",
        )
        self._restore_dialog_settings()
        self._sync_helper_dependent_controls()

    def _sync_helper_dependent_controls(self) -> None:
        helpers_on = bool(self.create_helpers_check.isChecked())
        self.combine_lod_subobjects_check.setEnabled(not helpers_on)

    def _restore_dialog_settings(self) -> None:
        super()._restore_dialog_settings()
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        if qs.contains(self._settings_key("auto_unit_scale")):
            self.auto_unit_check.setChecked(
                _qs_bool(qs, self._settings_key("auto_unit_scale"), True)
            )
        if qs.contains(self._settings_key("global_scale")):
            self.scale_spin.setValue(_qs_float(qs, self._settings_key("global_scale"), 1.0))
        if qs.contains(self._settings_key("attach_skeleton")):
            self.attach_skeleton_check.setChecked(
                _qs_bool(qs, self._settings_key("attach_skeleton"), True)
            )
        if qs.contains(self._settings_key("build_materials")):
            self.build_materials_check.setChecked(
                _qs_bool(qs, self._settings_key("build_materials"), True)
            )
        if qs.contains(self._settings_key("texture_root")):
            self.texture_root_edit.setText(
                _qs_str(qs, self._settings_key("texture_root"), "")
            )
        if qs.contains(self._settings_key("create_helpers")):
            self.create_helpers_check.setChecked(
                _qs_bool(qs, self._settings_key("create_helpers"), True)
            )
        if qs.contains(self._settings_key("combine_lod_subobjects")):
            self.combine_lod_subobjects_check.setChecked(
                _qs_bool(qs, self._settings_key("combine_lod_subobjects"), False)
            )
        if qs.contains(self._settings_key("create_smoothing_groups")):
            self.create_smoothing_groups_check.setChecked(
                _qs_bool(qs, self._settings_key("create_smoothing_groups"), True)
            )
        if qs.contains(self._settings_key("import_explicit_normals")):
            self.import_explicit_normals_check.setChecked(
                _qs_bool(qs, self._settings_key("import_explicit_normals"), True)
            )
        if qs.contains(self._settings_key("import_as_editable_poly")):
            self.import_as_editable_poly_check.setChecked(
                _qs_bool(qs, self._settings_key("import_as_editable_poly"), False)
            )

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        qs.setValue(
            self._settings_key("auto_unit_scale"),
            bool(self.auto_unit_check.isChecked()),
        )
        qs.setValue(self._settings_key("global_scale"), float(self.scale_spin.value()))
        qs.setValue(
            self._settings_key("attach_skeleton"),
            bool(self.attach_skeleton_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("build_materials"),
            bool(self.build_materials_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("texture_root"),
            self.texture_root_edit.text().strip(),
        )
        qs.setValue(
            self._settings_key("create_helpers"),
            bool(self.create_helpers_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("combine_lod_subobjects"),
            bool(self.combine_lod_subobjects_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("create_smoothing_groups"),
            bool(self.create_smoothing_groups_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_explicit_normals"),
            bool(self.import_explicit_normals_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_as_editable_poly"),
            bool(self.import_as_editable_poly_check.isChecked()),
        )
        super()._save_dialog_settings()

    def get_options(self) -> dict[str, Any]:
        helpers_on = bool(self.create_helpers_check.isChecked())
        return {
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
            "attach_skeleton": bool(self.attach_skeleton_check.isChecked()),
            "build_materials": bool(self.build_materials_check.isChecked()),
            "texture_root": self.texture_root_edit.text().strip(),
            "create_helpers": helpers_on,
            "combine_lod_subobjects": (not helpers_on)
            and bool(self.combine_lod_subobjects_check.isChecked()),
            "create_smoothing_groups": bool(
                self.create_smoothing_groups_check.isChecked()
            ),
            "import_explicit_normals": bool(
                self.import_explicit_normals_check.isChecked()
            ),
            "import_as_editable_poly": bool(
                self.import_as_editable_poly_check.isChecked()
            ),
        }


class ExportArmDialog(_BaseIoDialog):
    """Options dialog for exporting `.animatable_rigid_model` / `.rigid_model`."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Export ARM / Rigid Model (.animatable_rigid_model / .rigid_model)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Animatable Rigid Model (*.animatable_rigid_model);;Rigid Model (*.rigid_model);;All Files (*)",
            save=True,
            initial=initial_path,
            edit_tip="Destination .animatable_rigid_model or .rigid_model path.",
        )
        _add_row(form, "Output File:", path_row, "Destination ARM / Rigid Model path.")

        self.version_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.version_combo,
            [
                (None, "Auto (from Root metadata or v5)", "Use the ARM version stored on the active Root helper (default v5)."),
                *metadata.ARM_VERSION_ITEMS,
            ],
        )
        _add_row(form, "ARM Version:", self.version_combo, metadata.FIELD_TOOLTIPS["version"])

        self.rigid_model_check = QtWidgets.QCheckBox(
            "Export static .rigid_model (omit bone indices, write bounding box)", self
        )
        self.rigid_model_check.setChecked(initial_path.lower().endswith(".rigid_model"))
        _set_tip(
            self.rigid_model_check,
            "Write a static .rigid_model footer bounding box without bone indices.",
        )
        form.addRow("", self.rigid_model_check)

        self.use_bone_world_check = QtWidgets.QCheckBox(
            "Convert rigid meshes into attached bone-local coordinates", self
        )
        self.use_bone_world_check.setChecked(True)
        _set_tip(self.use_bone_world_check, metadata.FIELD_TOOLTIPS["arm_use_bone_world"])
        form.addRow("", self.use_bone_world_check)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Choose a destination .animatable_rigid_model or .rigid_model file."
        )

    def get_options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "use_bone_world": bool(self.use_bone_world_check.isChecked()),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }
        if self.rigid_model_check.isChecked():
            opts["rigid_model"] = True
        return opts


class ImportVmpfDialog(_BaseIoDialog):
    """Options dialog for importing Shogun 2 `.variant_part_mesh` files."""

    _settings_group = "dialogs/ImportVmpf"
    _multi_file = True

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Import Variant Part Mesh (.variant_part_mesh)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_tip = (
            "Path to one or multiple ';'-separated Shogun 2 .variant_part_mesh files to "
            "import. Multi-file imports place each model onto its own layer."
        )
        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Variant Part Mesh (*.variant_part_mesh);;All Files (*)",
            save=False,
            initial=initial_path,
            edit_tip=path_tip,
            browse_tip="Select one or multiple .variant_part_mesh files to import.",
            multi=True,
            get_start_dir=self._get_last_dir,
            on_picked=self._record_picked_path,
        )
        _add_row(form, "VMPF File(s):", path_row, path_tip)

        skel_row, self.skeleton_path_edit, self.skeleton_browse_btn = _make_path_row(
            self,
            "Total War Animation (*.anim);;All Files (*)",
            save=False,
            initial="",
            edit_tip=metadata.FIELD_TOOLTIPS["vmpf_import_skeleton"],
        )
        _add_row(
            form,
            "Reference .anim (optional):",
            skel_row,
            metadata.FIELD_TOOLTIPS["vmpf_import_skeleton"],
        )

        self.attach_skeleton_check = QtWidgets.QCheckBox(
            "Bind / parent parts to active skeleton", self
        )
        self.attach_skeleton_check.setChecked(True)
        _set_tip(self.attach_skeleton_check, metadata.FIELD_TOOLTIPS["attach_skeleton"])
        form.addRow("", self.attach_skeleton_check)

        self.create_helpers_check = QtWidgets.QCheckBox(
            "Create Helper hierarchy objects (Root / LOD Dummies)", self
        )
        self.create_helpers_check.setChecked(True)
        _set_tip(self.create_helpers_check, metadata.FIELD_TOOLTIPS["create_helpers"])
        form.addRow("", self.create_helpers_check)

        self.combine_lod_subobjects_check = QtWidgets.QCheckBox(
            "Combine LOD subobjects into one mesh/poly per LOD", self
        )
        self.combine_lod_subobjects_check.setChecked(False)
        _set_tip(
            self.combine_lod_subobjects_check,
            metadata.FIELD_TOOLTIPS["combine_lod_subobjects"],
        )
        form.addRow("", self.combine_lod_subobjects_check)

        self.import_as_editable_poly_check = QtWidgets.QCheckBox(
            "Import as Editable Poly (instead of Editable Mesh)", self
        )
        self.import_as_editable_poly_check.setChecked(False)
        _set_tip(
            self.import_as_editable_poly_check,
            metadata.FIELD_TOOLTIPS["import_as_editable_poly"],
        )
        form.addRow("", self.import_as_editable_poly_check)

        self.create_helpers_check.toggled.connect(self._sync_helper_dependent_controls)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Select one or more .variant_part_mesh files to import."
        )
        self._restore_dialog_settings()
        self._sync_helper_dependent_controls()

    def _sync_helper_dependent_controls(self) -> None:
        helpers_on = bool(self.create_helpers_check.isChecked())
        self.combine_lod_subobjects_check.setEnabled(not helpers_on)

    def _restore_dialog_settings(self) -> None:
        super()._restore_dialog_settings()
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        if qs.contains(self._settings_key("skeleton_path")):
            self.skeleton_path_edit.setText(
                _qs_str(qs, self._settings_key("skeleton_path"), "")
            )
        if qs.contains(self._settings_key("attach_skeleton")):
            self.attach_skeleton_check.setChecked(
                _qs_bool(qs, self._settings_key("attach_skeleton"), True)
            )
        if qs.contains(self._settings_key("create_helpers")):
            self.create_helpers_check.setChecked(
                _qs_bool(qs, self._settings_key("create_helpers"), True)
            )
        if qs.contains(self._settings_key("combine_lod_subobjects")):
            self.combine_lod_subobjects_check.setChecked(
                _qs_bool(qs, self._settings_key("combine_lod_subobjects"), False)
            )
        if qs.contains(self._settings_key("import_as_editable_poly")):
            self.import_as_editable_poly_check.setChecked(
                _qs_bool(qs, self._settings_key("import_as_editable_poly"), False)
            )
        if qs.contains(self._settings_key("auto_unit_scale")):
            self.auto_unit_check.setChecked(
                _qs_bool(qs, self._settings_key("auto_unit_scale"), True)
            )
        if qs.contains(self._settings_key("global_scale")):
            self.scale_spin.setValue(_qs_float(qs, self._settings_key("global_scale"), 1.0))

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        qs.setValue(
            self._settings_key("skeleton_path"),
            self.skeleton_path_edit.text().strip(),
        )
        qs.setValue(
            self._settings_key("attach_skeleton"),
            bool(self.attach_skeleton_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("create_helpers"),
            bool(self.create_helpers_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("combine_lod_subobjects"),
            bool(self.combine_lod_subobjects_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_as_editable_poly"),
            bool(self.import_as_editable_poly_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("auto_unit_scale"),
            bool(self.auto_unit_check.isChecked()),
        )
        qs.setValue(self._settings_key("global_scale"), float(self.scale_spin.value()))
        super()._save_dialog_settings()

    def get_options(self) -> dict[str, Any]:
        helpers_on = bool(self.create_helpers_check.isChecked())
        return {
            "skeleton_path": self.skeleton_path_edit.text().strip(),
            "attach_skeleton": bool(self.attach_skeleton_check.isChecked()),
            "create_helpers": helpers_on,
            "combine_lod_subobjects": (not helpers_on)
            and bool(self.combine_lod_subobjects_check.isChecked()),
            "import_as_editable_poly": bool(
                self.import_as_editable_poly_check.isChecked()
            ),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }


class ExportVmpfDialog(_BaseIoDialog):
    """Options dialog for exporting Shogun 2 `.variant_part_mesh` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Export Variant Part Mesh (.variant_part_mesh)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Variant Part Mesh (*.variant_part_mesh);;All Files (*)",
            save=True,
            initial=initial_path,
            edit_tip="Destination .variant_part_mesh path.",
        )
        _add_row(form, "Output File:", path_row, "Destination .variant_part_mesh path.")

        self.version_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.version_combo,
            [
                (None, "Auto (from Root metadata or v3)", "Use the VMPF version stored on the active Root helper (default v3)."),
                *metadata.VMPF_VERSION_ITEMS,
            ],
        )
        _add_row(form, "VMPF Version:", self.version_combo, metadata.FIELD_TOOLTIPS["version"])

        self.skeleton_name_edit = QtWidgets.QLineEdit(self)
        self.skeleton_name_edit.setPlaceholderText("e.g. man_shogun (blank to use Root)")
        _add_row(form, "Skeleton Name:", self.skeleton_name_edit, metadata.FIELD_TOOLTIPS["skeleton_name"])

        self.library_check = QtWidgets.QCheckBox(
            "Export as Named Rigid Library (VF_RIGID_NAMED)", self
        )
        self.library_check.setChecked(False)
        _set_tip(
            self.library_check,
            "Write multiple named rigid props under LOD0 into a VF_RIGID_NAMED library.",
        )
        form.addRow("", self.library_check)

        self.auto_lods_check = QtWidgets.QCheckBox(
            "Generate lower LOD parts automatically from LOD0", self
        )
        self.auto_lods_check.setChecked(False)
        _set_tip(self.auto_lods_check, metadata.FIELD_TOOLTIPS["auto_lods"])
        form.addRow("", self.auto_lods_check)

        self.auto_lod_count_spin = QtWidgets.QSpinBox(self)
        self.auto_lod_count_spin.setRange(2, 6)
        self.auto_lod_count_spin.setValue(4)
        self.auto_lod_count_spin.setEnabled(False)
        _add_row(
            form,
            "Auto LOD Count:",
            self.auto_lod_count_spin,
            metadata.FIELD_TOOLTIPS["auto_lod_count"],
        )
        self.auto_lods_check.toggled.connect(self.auto_lod_count_spin.setEnabled)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Choose a destination .variant_part_mesh file."
        )

    def get_options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "skeleton_name": self.skeleton_name_edit.text().strip(),
            "auto_lods": bool(self.auto_lods_check.isChecked()),
            "auto_lod_count": int(self.auto_lod_count_spin.value()),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }
        if self.library_check.isChecked():
            opts["library"] = True
        return opts


class ImportVwmDialog(_BaseIoDialog):
    """Options dialog for importing `.variant_weighted_mesh` files."""

    _settings_group = "dialogs/ImportVwm"
    _multi_file = True

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        default_texture_root: str = "",
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Import Variant Weighted Mesh (.variant_weighted_mesh)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_tip = (
            "Path to one or multiple ';'-separated Empire / Napoleon .variant_weighted_mesh "
            "files to import. Multi-file imports place each model onto its own layer."
        )
        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Variant Weighted Mesh (*.variant_weighted_mesh);;All Files (*)",
            save=False,
            initial=initial_path,
            edit_tip=path_tip,
            browse_tip="Select one or multiple .variant_weighted_mesh files to import.",
            multi=True,
            get_start_dir=self._get_last_dir,
            on_picked=self._record_picked_path,
        )
        _add_row(form, "VWM File(s):", path_row, path_tip)

        self.lods_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.lods_combo,
            [
                ("ALL", "Merge All Companion _lodN Files", "Automatically locate and merge sibling _lod0/_lod1/... files into one root."),
                ("SINGLE", "Import This File Only", "Import only the selected .variant_weighted_mesh file."),
            ],
        )
        _add_row(form, "LOD Files:", self.lods_combo, metadata.FIELD_TOOLTIPS["vwm_import_lod_mode"])

        skel_row, self.skeleton_path_edit, self.skeleton_browse_btn = _make_path_row(
            self,
            "Total War Animation (*.anim);;All Files (*)",
            save=False,
            initial="",
            edit_tip=metadata.FIELD_TOOLTIPS["vwm_skeleton_path"],
        )
        _add_row(
            form,
            "Unit Skeleton .anim:",
            skel_row,
            metadata.FIELD_TOOLTIPS["vwm_skeleton_path"],
        )

        self.hide_variants_check = QtWidgets.QCheckBox(
            "Show only the first variant per body/prop group", self
        )
        self.hide_variants_check.setChecked(True)
        _set_tip(self.hide_variants_check, metadata.FIELD_TOOLTIPS["vwm_hide_variants"])
        form.addRow("", self.hide_variants_check)

        self.build_materials_check = QtWidgets.QCheckBox(
            _material_checkbox_label(backend, "previews for rigid ARM attachments"), self
        )
        self.build_materials_check.setChecked(True)
        _set_tip(self.build_materials_check, metadata.FIELD_TOOLTIPS["build_materials"])
        form.addRow("", self.build_materials_check)

        tex_row, self.texture_root_edit, self.texture_browse_btn = _make_path_row(
            self,
            "",
            directory=True,
            initial=default_texture_root,
            edit_tip=metadata.FIELD_TOOLTIPS["texture_root"],
        )
        _add_row(form, "Texture Root Dir:", tex_row, metadata.FIELD_TOOLTIPS["texture_root"])

        self.create_helpers_check = QtWidgets.QCheckBox(
            "Create Helper hierarchy objects (Root / LOD Dummies)", self
        )
        self.create_helpers_check.setChecked(True)
        _set_tip(self.create_helpers_check, metadata.FIELD_TOOLTIPS["create_helpers"])
        form.addRow("", self.create_helpers_check)

        self.combine_lod_subobjects_check = QtWidgets.QCheckBox(
            "Combine LOD subobjects into one mesh/poly per LOD", self
        )
        self.combine_lod_subobjects_check.setChecked(False)
        _set_tip(
            self.combine_lod_subobjects_check,
            metadata.FIELD_TOOLTIPS["combine_lod_subobjects"],
        )
        form.addRow("", self.combine_lod_subobjects_check)

        self.import_as_editable_poly_check = QtWidgets.QCheckBox(
            "Import as Editable Poly (instead of Editable Mesh)", self
        )
        self.import_as_editable_poly_check.setChecked(False)
        _set_tip(
            self.import_as_editable_poly_check,
            metadata.FIELD_TOOLTIPS["import_as_editable_poly"],
        )
        form.addRow("", self.import_as_editable_poly_check)

        self.create_helpers_check.toggled.connect(self._sync_helper_dependent_controls)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Select one or more .variant_weighted_mesh files to import."
        )
        self._restore_dialog_settings()
        self._sync_helper_dependent_controls()

    def _sync_helper_dependent_controls(self) -> None:
        helpers_on = bool(self.create_helpers_check.isChecked())
        self.combine_lod_subobjects_check.setEnabled(not helpers_on)

    def _restore_dialog_settings(self) -> None:
        super()._restore_dialog_settings()
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        lods_key = self._settings_key("import_lods")
        if qs.contains(lods_key):
            idx = self.lods_combo.findData(
                _qs_str(qs, lods_key, "ALL"), QtCore.Qt.ItemDataRole.UserRole
            )
            if idx >= 0:
                self.lods_combo.setCurrentIndex(idx)
        if qs.contains(self._settings_key("skeleton_path")):
            self.skeleton_path_edit.setText(
                _qs_str(qs, self._settings_key("skeleton_path"), "")
            )
        if qs.contains(self._settings_key("hide_variants")):
            self.hide_variants_check.setChecked(
                _qs_bool(qs, self._settings_key("hide_variants"), True)
            )
        if qs.contains(self._settings_key("build_materials")):
            self.build_materials_check.setChecked(
                _qs_bool(qs, self._settings_key("build_materials"), True)
            )
        if qs.contains(self._settings_key("texture_root")):
            self.texture_root_edit.setText(
                _qs_str(qs, self._settings_key("texture_root"), "")
            )
        if qs.contains(self._settings_key("create_helpers")):
            self.create_helpers_check.setChecked(
                _qs_bool(qs, self._settings_key("create_helpers"), True)
            )
        if qs.contains(self._settings_key("combine_lod_subobjects")):
            self.combine_lod_subobjects_check.setChecked(
                _qs_bool(qs, self._settings_key("combine_lod_subobjects"), False)
            )
        if qs.contains(self._settings_key("import_as_editable_poly")):
            self.import_as_editable_poly_check.setChecked(
                _qs_bool(qs, self._settings_key("import_as_editable_poly"), False)
            )
        if qs.contains(self._settings_key("auto_unit_scale")):
            self.auto_unit_check.setChecked(
                _qs_bool(qs, self._settings_key("auto_unit_scale"), True)
            )
        if qs.contains(self._settings_key("global_scale")):
            self.scale_spin.setValue(_qs_float(qs, self._settings_key("global_scale"), 1.0))

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        qs.setValue(
            self._settings_key("import_lods"),
            self.lods_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
        )
        qs.setValue(
            self._settings_key("skeleton_path"),
            self.skeleton_path_edit.text().strip(),
        )
        qs.setValue(
            self._settings_key("hide_variants"),
            bool(self.hide_variants_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("build_materials"),
            bool(self.build_materials_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("texture_root"),
            self.texture_root_edit.text().strip(),
        )
        qs.setValue(
            self._settings_key("create_helpers"),
            bool(self.create_helpers_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("combine_lod_subobjects"),
            bool(self.combine_lod_subobjects_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_as_editable_poly"),
            bool(self.import_as_editable_poly_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("auto_unit_scale"),
            bool(self.auto_unit_check.isChecked()),
        )
        qs.setValue(self._settings_key("global_scale"), float(self.scale_spin.value()))
        super()._save_dialog_settings()

    def get_options(self) -> dict[str, Any]:
        helpers_on = bool(self.create_helpers_check.isChecked())
        return {
            "import_lods": self.lods_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "skeleton_path": self.skeleton_path_edit.text().strip(),
            "hide_variants": bool(self.hide_variants_check.isChecked()),
            "build_materials": bool(self.build_materials_check.isChecked()),
            "texture_root": self.texture_root_edit.text().strip(),
            "create_helpers": helpers_on,
            "combine_lod_subobjects": (not helpers_on)
            and bool(self.combine_lod_subobjects_check.isChecked()),
            "import_as_editable_poly": bool(
                self.import_as_editable_poly_check.isChecked()
            ),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }


class ExportVwmDialog(_BaseIoDialog):
    """Options dialog for exporting `.variant_weighted_mesh` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Export Variant Weighted Mesh (.variant_weighted_mesh)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Variant Weighted Mesh (*.variant_weighted_mesh);;All Files (*)",
            save=True,
            initial=initial_path,
            edit_tip="Destination .variant_weighted_mesh path.",
        )
        _add_row(form, "Output File:", path_row, "Destination .variant_weighted_mesh path.")

        self.version_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.version_combo,
            [
                (None, "Auto (from Root metadata or v1)", "Use the VWM version stored on the active Root helper (default v1)."),
                *metadata.VWM_VERSION_ITEMS,
            ],
        )
        _add_row(form, "VWM Version:", self.version_combo, metadata.FIELD_TOOLTIPS["version"])

        self.split_lods_check = QtWidgets.QCheckBox(
            "Write separate _lodN files per LOD helper", self
        )
        self.split_lods_check.setChecked(False)
        _set_tip(self.split_lods_check, metadata.FIELD_TOOLTIPS["vwm_split_lods"])
        form.addRow("", self.split_lods_check)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Choose a destination .variant_weighted_mesh file."
        )

    def get_options(self) -> dict[str, Any]:
        return {
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "split_lods": bool(self.split_lods_check.isChecked()),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }


class ImportRmaDialog(_BaseIoDialog):
    """Options dialog for importing `.rigid_model_animation` files."""

    _settings_group = "dialogs/ImportRma"
    _multi_file = True

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        default_texture_root: str = "",
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Import Rigid Model Animation (.rigid_model_animation)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_tip = (
            "Path to one or multiple ';'-separated .rigid_model_animation files to import. "
            "Multi-file imports place each model onto its own layer."
        )
        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Rigid Model Animation (*.rigid_model_animation);;All Files (*)",
            save=False,
            initial=initial_path,
            edit_tip=path_tip,
            browse_tip="Select one or multiple .rigid_model_animation files to import.",
            multi=True,
            get_start_dir=self._get_last_dir,
            on_picked=self._record_picked_path,
        )
        _add_row(form, "RMA File(s):", path_row, path_tip)

        self.import_skeleton_check = QtWidgets.QCheckBox(
            "Import embedded headerless .anim skeleton & animation clip", self
        )
        self.import_skeleton_check.setChecked(True)
        _set_tip(self.import_skeleton_check, metadata.FIELD_TOOLTIPS["rma_import_skeleton"])
        form.addRow("", self.import_skeleton_check)

        self.build_materials_check = QtWidgets.QCheckBox(
            _material_checkbox_label(backend, "viewport previews"), self
        )
        self.build_materials_check.setChecked(True)
        _set_tip(self.build_materials_check, metadata.FIELD_TOOLTIPS["build_materials"])
        form.addRow("", self.build_materials_check)

        tex_row, self.texture_root_edit, self.texture_browse_btn = _make_path_row(
            self,
            "",
            directory=True,
            initial=default_texture_root,
            edit_tip=metadata.FIELD_TOOLTIPS["texture_root"],
        )
        _add_row(form, "Texture Root Dir:", tex_row, metadata.FIELD_TOOLTIPS["texture_root"])

        self.create_helpers_check = QtWidgets.QCheckBox(
            "Create Helper hierarchy objects (Root / LOD Dummies)", self
        )
        self.create_helpers_check.setChecked(True)
        _set_tip(self.create_helpers_check, metadata.FIELD_TOOLTIPS["create_helpers"])
        form.addRow("", self.create_helpers_check)

        self.combine_lod_subobjects_check = QtWidgets.QCheckBox(
            "Combine LOD subobjects into one mesh/poly per LOD", self
        )
        self.combine_lod_subobjects_check.setChecked(False)
        _set_tip(
            self.combine_lod_subobjects_check,
            metadata.FIELD_TOOLTIPS["combine_lod_subobjects"],
        )
        form.addRow("", self.combine_lod_subobjects_check)

        self.import_as_editable_poly_check = QtWidgets.QCheckBox(
            "Import as Editable Poly (instead of Editable Mesh)", self
        )
        self.import_as_editable_poly_check.setChecked(False)
        _set_tip(
            self.import_as_editable_poly_check,
            metadata.FIELD_TOOLTIPS["import_as_editable_poly"],
        )
        form.addRow("", self.import_as_editable_poly_check)

        self.create_helpers_check.toggled.connect(self._sync_helper_dependent_controls)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Select one or more .rigid_model_animation files to import."
        )
        self._restore_dialog_settings()
        self._sync_helper_dependent_controls()

    def _sync_helper_dependent_controls(self) -> None:
        helpers_on = bool(self.create_helpers_check.isChecked())
        self.combine_lod_subobjects_check.setEnabled(not helpers_on)

    def _restore_dialog_settings(self) -> None:
        super()._restore_dialog_settings()
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        if qs.contains(self._settings_key("import_skeleton")):
            self.import_skeleton_check.setChecked(
                _qs_bool(qs, self._settings_key("import_skeleton"), True)
            )
        if qs.contains(self._settings_key("build_materials")):
            self.build_materials_check.setChecked(
                _qs_bool(qs, self._settings_key("build_materials"), True)
            )
        if qs.contains(self._settings_key("texture_root")):
            self.texture_root_edit.setText(
                _qs_str(qs, self._settings_key("texture_root"), "")
            )
        if qs.contains(self._settings_key("create_helpers")):
            self.create_helpers_check.setChecked(
                _qs_bool(qs, self._settings_key("create_helpers"), True)
            )
        if qs.contains(self._settings_key("combine_lod_subobjects")):
            self.combine_lod_subobjects_check.setChecked(
                _qs_bool(qs, self._settings_key("combine_lod_subobjects"), False)
            )
        if qs.contains(self._settings_key("import_as_editable_poly")):
            self.import_as_editable_poly_check.setChecked(
                _qs_bool(qs, self._settings_key("import_as_editable_poly"), False)
            )
        if qs.contains(self._settings_key("auto_unit_scale")):
            self.auto_unit_check.setChecked(
                _qs_bool(qs, self._settings_key("auto_unit_scale"), True)
            )
        if qs.contains(self._settings_key("global_scale")):
            self.scale_spin.setValue(_qs_float(qs, self._settings_key("global_scale"), 1.0))

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        qs.setValue(
            self._settings_key("import_skeleton"),
            bool(self.import_skeleton_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("build_materials"),
            bool(self.build_materials_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("texture_root"),
            self.texture_root_edit.text().strip(),
        )
        qs.setValue(
            self._settings_key("create_helpers"),
            bool(self.create_helpers_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("combine_lod_subobjects"),
            bool(self.combine_lod_subobjects_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_as_editable_poly"),
            bool(self.import_as_editable_poly_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("auto_unit_scale"),
            bool(self.auto_unit_check.isChecked()),
        )
        qs.setValue(self._settings_key("global_scale"), float(self.scale_spin.value()))
        super()._save_dialog_settings()

    def get_options(self) -> dict[str, Any]:
        helpers_on = bool(self.create_helpers_check.isChecked())
        return {
            "import_skeleton": bool(self.import_skeleton_check.isChecked()),
            "build_materials": bool(self.build_materials_check.isChecked()),
            "texture_root": self.texture_root_edit.text().strip(),
            "create_helpers": helpers_on,
            "combine_lod_subobjects": (not helpers_on)
            and bool(self.combine_lod_subobjects_check.isChecked()),
            "import_as_editable_poly": bool(
                self.import_as_editable_poly_check.isChecked()
            ),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }


class ExportRmaDialog(_BaseIoDialog):
    """Options dialog for exporting `.rigid_model_animation` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Export Rigid Model Animation (.rigid_model_animation)")
        self.setMinimumWidth(480)

        rng_start, rng_end = (0, 100)
        if backend is not None:
            try:
                rng_start, rng_end = backend.get_animation_range()
            except (RuntimeError, AttributeError, ValueError) as exc:
                _LOG.debug("Could not read animation range: %s", exc)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Rigid Model Animation (*.rigid_model_animation);;All Files (*)",
            save=True,
            initial=initial_path,
            edit_tip="Destination .rigid_model_animation file path.",
        )
        _add_row(form, "Output File:", path_row, "Destination .rigid_model_animation path.")

        self.version_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.version_combo,
            [
                (None, "Auto (from Root metadata or v5)", "Use the ARM version saved on the active Root helper (default v5)."),
                *metadata.ARM_VERSION_ITEMS,
            ],
        )
        _add_row(form, "ARM Version:", self.version_combo, metadata.FIELD_TOOLTIPS["version"])

        anim_row, self.anim_path_edit, self.anim_browse_btn = _make_path_row(
            self,
            "Total War Animation (*.anim);;All Files (*)",
            save=False,
            initial="",
            edit_tip=metadata.FIELD_TOOLTIPS["rma_anim_path"],
        )
        _add_row(
            form,
            "External .anim (optional):",
            anim_row,
            metadata.FIELD_TOOLTIPS["rma_anim_path"],
        )

        self.frame_start_spin = QtWidgets.QSpinBox(self)
        self.frame_start_spin.setRange(-100000, 100000)
        self.frame_start_spin.setValue(int(rng_start))
        _add_row(form, "Start Frame:", self.frame_start_spin, metadata.FIELD_TOOLTIPS["anim_frame_start"])

        self.frame_end_spin = QtWidgets.QSpinBox(self)
        self.frame_end_spin.setRange(-100000, 100000)
        self.frame_end_spin.setValue(int(rng_end))
        _add_row(form, "End Frame:", self.frame_end_spin, metadata.FIELD_TOOLTIPS["anim_frame_end"])

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Choose a destination .rigid_model_animation file."
        )

    def _validate_extra(self) -> bool:
        if (
            not self.anim_path_edit.text().strip()
            and self.frame_end_spin.value() < self.frame_start_spin.value()
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Frame Range",
                "End Frame must be greater than or equal to Start Frame.",
            )
            return False
        return True

    def get_options(self) -> dict[str, Any]:
        return {
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "anim_path": self.anim_path_edit.text().strip(),
            "frame_start": int(self.frame_start_spin.value()),
            "frame_end": int(self.frame_end_spin.value()),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }


# ---------------------------------------------------------------------------
# Windows Model (.windows_model) Import / Export
# ---------------------------------------------------------------------------


class ImportWindowsModelDialog(_BaseIoDialog):
    """Options dialog for importing `.windows_model` building window/door files."""

    _settings_group = "dialogs/ImportWindowsModel"
    _multi_file = True

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        default_texture_root: str = "",
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Import Windows Model (.windows_model)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_tip = (
            "Path to one or multiple ';'-separated .windows_model files (Empire / Napoleon / "
            "Shogun 2 building windows and doors). Multi-file imports place each model onto its own layer."
        )
        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Windows Model (*.windows_model);;All Files (*)",
            save=False,
            initial=initial_path,
            edit_tip=path_tip,
            browse_tip="Select one or multiple .windows_model files to import.",
            multi=True,
            get_start_dir=self._get_last_dir,
            on_picked=self._record_picked_path,
        )
        _add_row(form, "Windows File(s):", path_row, path_tip)

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        self.build_materials_check = QtWidgets.QCheckBox(
            _material_checkbox_label(backend, "viewport previews"), self
        )
        self.build_materials_check.setChecked(True)
        _set_tip(self.build_materials_check, metadata.FIELD_TOOLTIPS["build_materials"])
        form.addRow("", self.build_materials_check)

        tex_row, self.texture_root_edit, self.texture_browse_btn = _make_path_row(
            self,
            "",
            directory=True,
            initial=default_texture_root,
            edit_tip=metadata.FIELD_TOOLTIPS["texture_root"],
        )
        _add_row(form, "Texture Root Dir:", tex_row, metadata.FIELD_TOOLTIPS["texture_root"])

        self.create_helpers_check = QtWidgets.QCheckBox(
            "Create Helper hierarchy objects (Root / LOD Dummies)", self
        )
        self.create_helpers_check.setChecked(True)
        _set_tip(self.create_helpers_check, metadata.FIELD_TOOLTIPS["create_helpers"])
        form.addRow("", self.create_helpers_check)

        self.combine_lod_subobjects_check = QtWidgets.QCheckBox(
            "Combine all window/door parts into one mesh/poly", self
        )
        self.combine_lod_subobjects_check.setChecked(False)
        _set_tip(
            self.combine_lod_subobjects_check,
            metadata.FIELD_TOOLTIPS["combine_lod_subobjects"],
        )
        form.addRow("", self.combine_lod_subobjects_check)

        self.create_smoothing_groups_check = QtWidgets.QCheckBox(
            "Create 3ds Max Smoothing Groups from normals", self
        )
        self.create_smoothing_groups_check.setChecked(True)
        _set_tip(
            self.create_smoothing_groups_check,
            metadata.FIELD_TOOLTIPS["create_smoothing_groups"],
        )
        form.addRow("", self.create_smoothing_groups_check)

        self.import_explicit_normals_check = QtWidgets.QCheckBox(
            "Import explicit vertex normals (Edit_Normals)", self
        )
        self.import_explicit_normals_check.setChecked(True)
        _set_tip(
            self.import_explicit_normals_check,
            metadata.FIELD_TOOLTIPS["import_explicit_normals"],
        )
        form.addRow("", self.import_explicit_normals_check)

        self.import_as_editable_poly_check = QtWidgets.QCheckBox(
            "Import as Editable Poly (instead of Editable Mesh)", self
        )
        self.import_as_editable_poly_check.setChecked(False)
        _set_tip(
            self.import_as_editable_poly_check,
            metadata.FIELD_TOOLTIPS["import_as_editable_poly"],
        )
        form.addRow("", self.import_as_editable_poly_check)

        self.create_helpers_check.toggled.connect(self._sync_helper_dependent_controls)

        layout.addLayout(form)
        self._add_ok_cancel(
            layout,
            "Missing File",
            "Select one or more .windows_model files.",
        )
        self._restore_dialog_settings()
        self._sync_helper_dependent_controls()

    def _sync_helper_dependent_controls(self) -> None:
        helpers_on = bool(self.create_helpers_check.isChecked())
        self.combine_lod_subobjects_check.setEnabled(not helpers_on)

    def _restore_dialog_settings(self) -> None:
        super()._restore_dialog_settings()
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        if qs.contains(self._settings_key("auto_unit_scale")):
            self.auto_unit_check.setChecked(
                _qs_bool(qs, self._settings_key("auto_unit_scale"), True)
            )
        if qs.contains(self._settings_key("global_scale")):
            self.scale_spin.setValue(_qs_float(qs, self._settings_key("global_scale"), 1.0))
        if qs.contains(self._settings_key("build_materials")):
            self.build_materials_check.setChecked(
                _qs_bool(qs, self._settings_key("build_materials"), True)
            )
        if qs.contains(self._settings_key("texture_root")):
            self.texture_root_edit.setText(
                _qs_str(qs, self._settings_key("texture_root"), "")
            )
        if qs.contains(self._settings_key("create_helpers")):
            self.create_helpers_check.setChecked(
                _qs_bool(qs, self._settings_key("create_helpers"), True)
            )
        if qs.contains(self._settings_key("combine_lod_subobjects")):
            self.combine_lod_subobjects_check.setChecked(
                _qs_bool(qs, self._settings_key("combine_lod_subobjects"), False)
            )
        if qs.contains(self._settings_key("create_smoothing_groups")):
            self.create_smoothing_groups_check.setChecked(
                _qs_bool(qs, self._settings_key("create_smoothing_groups"), True)
            )
        if qs.contains(self._settings_key("import_explicit_normals")):
            self.import_explicit_normals_check.setChecked(
                _qs_bool(qs, self._settings_key("import_explicit_normals"), True)
            )
        if qs.contains(self._settings_key("import_as_editable_poly")):
            self.import_as_editable_poly_check.setChecked(
                _qs_bool(qs, self._settings_key("import_as_editable_poly"), False)
            )

    def _save_dialog_settings(self) -> None:
        qs = self._qsettings
        if qs is None or not self._settings_group:
            return
        qs.setValue(
            self._settings_key("auto_unit_scale"),
            bool(self.auto_unit_check.isChecked()),
        )
        qs.setValue(self._settings_key("global_scale"), float(self.scale_spin.value()))
        qs.setValue(
            self._settings_key("build_materials"),
            bool(self.build_materials_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("texture_root"),
            self.texture_root_edit.text().strip(),
        )
        qs.setValue(
            self._settings_key("create_helpers"),
            bool(self.create_helpers_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("combine_lod_subobjects"),
            bool(self.combine_lod_subobjects_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("create_smoothing_groups"),
            bool(self.create_smoothing_groups_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_explicit_normals"),
            bool(self.import_explicit_normals_check.isChecked()),
        )
        qs.setValue(
            self._settings_key("import_as_editable_poly"),
            bool(self.import_as_editable_poly_check.isChecked()),
        )
        super()._save_dialog_settings()

    def get_options(self) -> dict[str, Any]:
        helpers_on = bool(self.create_helpers_check.isChecked())
        return {
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
            "build_materials": bool(self.build_materials_check.isChecked()),
            "texture_root": self.texture_root_edit.text().strip(),
            "create_helpers": helpers_on,
            "combine_lod_subobjects": (not helpers_on)
            and bool(self.combine_lod_subobjects_check.isChecked()),
            "create_smoothing_groups": bool(
                self.create_smoothing_groups_check.isChecked()
            ),
            "import_explicit_normals": bool(
                self.import_explicit_normals_check.isChecked()
            ),
            "import_as_editable_poly": bool(
                self.import_as_editable_poly_check.isChecked()
            ),
        }


class ExportWindowsModelDialog(_BaseIoDialog):
    """Options dialog for exporting `.windows_model` files."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        default_scale: float = 1.0,
        default_auto_unit_scale: bool = True,
        initial_path: str = "",
    ) -> None:
        super().__init__(parent, qsettings=qsettings)
        self.setWindowTitle("Export Windows Model (.windows_model)")
        self.setMinimumWidth(480)

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        path_row, self.path_edit, self.browse_btn = _make_path_row(
            self,
            "Windows Model (*.windows_model);;All Files (*)",
            save=True,
            initial=initial_path,
            edit_tip="Destination .windows_model file path (typically *_windows_doors.windows_model).",
        )
        _add_row(form, "Output File:", path_row, "Destination .windows_model path.")

        self.version_combo = QtWidgets.QComboBox(self)
        _populate_combo(
            self.version_combo,
            [
                (
                    None,
                    "Auto (from Root metadata or v5)",
                    "Use the version stored on the active Root helper (default v5).",
                ),
                *metadata.WINDOWS_VERSION_ITEMS,
            ],
        )
        _add_row(form, "Object Version:", self.version_combo, metadata.FIELD_TOOLTIPS["version"])

        self.unit_label, self.auto_unit_check, self.scale_spin = _add_unit_scale_widgets(
            form,
            self,
            backend,
            default_scale=default_scale,
            default_auto_unit_scale=default_auto_unit_scale,
        )

        layout.addLayout(form)
        self._add_ok_cancel(
            layout, "Missing File", "Choose a destination .windows_model file."
        )

    def get_options(self) -> dict[str, Any]:
        return {
            "version": self.version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole),
            "auto_unit_scale": bool(self.auto_unit_check.isChecked()),
            "global_scale": float(self.scale_spin.value()),
        }
