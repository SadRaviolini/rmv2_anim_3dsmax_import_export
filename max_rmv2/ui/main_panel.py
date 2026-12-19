"""Dockable PySide6 panel for Total War RMV2, Pre-Rome 2 & Anim tools in 3ds Max 2026."""

from __future__ import annotations

import json
import os
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from tw_formats import cs2_parsed as cp
from tw_formats import rmv2_format as rf

from .. import (
    capabilities,
    export_anim,
    export_arm,
    export_rma,
    export_rmv2,
    export_vmpf,
    export_vwm,
    export_windows_model,
    import_anim,
    import_arm,
    import_rma,
    import_rmv2,
    import_vmpf,
    import_vwm,
    import_windows_model,
    materials,
    math3d,
    metadata,
    scene_layout,
    skeleton,
)
from ..max_backend import MaxSceneBackend, get_default_backend
from .dialogs import (
    ExportAnimDialog,
    ExportArmDialog,
    ExportRmaDialog,
    ExportRmv2Dialog,
    ExportVmpfDialog,
    ExportVwmDialog,
    ExportWindowsModelDialog,
    ImportAnimDialog,
    ImportArmDialog,
    ImportRmaDialog,
    ImportRmv2Dialog,
    ImportVmpfDialog,
    ImportVwmDialog,
    ImportWindowsModelDialog,
    _add_row,
    _populate_combo,
    _set_tip,
    check_runtime_dependencies,
)


def _format_vec4(vals: list[float]) -> str:
    padded = (list(vals) + [0.0, 0.0, 0.0, 0.0])[:4]
    return ", ".join(f"{float(v):g}" for v in padded)


def _parse_vec4(text: str) -> list[float] | None:
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 4:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def _is_s2_tree_matrix_mesh(
    ms: metadata.MeshSettings,
    container: str,
    version: int,
) -> bool:
    if (
        str(container or "RMV2").upper() != "RMV2"
        or int(version) not in rf.SHOGUN2_VERSIONS
    ):
        return False
    mid = metadata.resolved_shogun2_material_id(ms)
    return mid is not None and mid in rf.S2_TREE_MATRIX_MATERIAL_IDS


def _read_s2_m1_translation(ms: metadata.MeshSettings) -> tuple[float, float, float]:
    if ms.extra_json:
        try:
            extra = json.loads(ms.extra_json)
        except ValueError:
            extra = {}
        mats = extra.get("s2_bone_matrices") if isinstance(extra, dict) else None
        if isinstance(mats, (list, tuple)) and len(mats) >= 2:
            m1 = mats[1]
            if isinstance(m1, (list, tuple)) and len(m1) >= 12:
                return (float(m1[3]), float(m1[7]), float(m1[11]))
    return (0.0, 0.0, 0.0)


def _write_s2_m1_translation(
    ms: metadata.MeshSettings, tx: float, ty: float, tz: float
) -> None:
    try:
        extra = json.loads(ms.extra_json) if ms.extra_json else {}
    except ValueError:
        extra = {}
    if not isinstance(extra, dict):
        extra = {}
    mats = extra.get("s2_bone_matrices")
    if (
        isinstance(mats, list)
        and len(mats) == 2
        and all(isinstance(r, list) and len(r) >= 12 for r in mats)
    ):
        m0 = [float(v) for v in mats[0][:12]]
        m1 = [float(v) for v in mats[1][:12]]
    else:
        m0 = [float(v) for v in rf.IDENTITY_3X4]
        m1 = [float(v) for v in rf.IDENTITY_3X4]
    m1[3] = float(tx)
    m1[7] = float(ty)
    m1[11] = float(tz)
    extra["s2_bone_matrices"] = [m0, m1]
    ms.extra_json = json.dumps(extra)


_ATTILA_PRESET_ITEMS: list[tuple[str, str, str]] = [
    ("TREE", "Tree Bark (mat 74, VF 6)", "Attila / Rome II opaque tree trunk & branches (60B VEGETATION, default_dry)"),
    ("LEAF", "Tree Leaf / Shrub (mat 75, VF 6)", "Attila / Rome II alpha-cutout canopy leaves & shrubs (60B VEGETATION, default_dry)"),
    ("BILLBOARD", "Tree Billboard (mat 89, VF 7)", "Attila / Rome II 4-vertex distant tree billboard (12B POSITION_UV, declared VF 7, default)"),
    ("GRASS", "Battle Grass (mat 69, VF 5)", "Attila / Rome II unshared per-triangle battle grass (28B GRASS, default_dry)"),
]


def _set_swatch_colour(btn: QtWidgets.QPushButton, r: float, g: float, b: float) -> None:
    cr = max(0, min(255, round(float(r) * 255.0)))
    cg = max(0, min(255, round(float(g) * 255.0)))
    cb = max(0, min(255, round(float(b) * 255.0)))
    btn.setStyleSheet(
        f"background-color: rgb({cr}, {cg}, {cb}); border: 1px solid #555;"
    )


class TotalWarDockWidget(QtWidgets.QDockWidget):
    """Main dockable tool window (`objectName = 'TotalWarRMV2Dock'`)."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        backend: MaxSceneBackend | None = None,
        qsettings: QtCore.QSettings | None = None,
        interactive: bool = True,
    ) -> None:
        super().__init__("Total War RMV2 / Legacy / Anim", parent)
        self.setObjectName("TotalWarRMV2Dock")
        self.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea
        )

        self._backend = backend
        self._qsettings = qsettings or QtCore.QSettings(
            "SadRaviolini", "TotalWarRMV2Max2026"
        )
        self._interactive = interactive
        self._syncing = False

        self._current_root: Any | None = None
        self._current_mesh: Any | None = None
        self._current_skel: Any | None = None
        self._lod_nodes: list[Any] = []
        self._root_form_rows: dict[str, tuple[QtWidgets.QLabel, QtWidgets.QWidget]] = {}
        self._mesh_form_rows: dict[str, tuple[QtWidgets.QLabel, QtWidgets.QWidget]] = {}

        container = QtWidgets.QWidget(self)
        root_layout = QtWidgets.QVBoxLayout(container)
        root_layout.setContentsMargins(6, 6, 6, 6)

        # Header / selection sync bar
        top_bar = QtWidgets.QHBoxLayout()
        self.selection_label = QtWidgets.QLabel("Selection: (none)", container)
        _set_tip(
            self.selection_label,
            "Active 3ds Max selection summary synchronized with the Total War panel.",
        )
        self.refresh_btn = QtWidgets.QPushButton("Refresh Selection", container)
        _set_tip(
            self.refresh_btn,
            "Re-read the active 3ds Max selection and refresh Root, Mesh, Skeleton, and Unit info.",
        )
        self.refresh_btn.clicked.connect(self.refresh_from_selection)
        top_bar.addWidget(self.selection_label, 1)
        top_bar.addWidget(self.refresh_btn)
        root_layout.addLayout(top_bar)

        self.tabs = QtWidgets.QTabWidget(container)
        self.tabs.addTab(self._build_io_tab(), "Import / Export")
        self.tabs.setTabToolTip(
            0,
            "Import and export modern RMV2 (v1-8), .anim (v0-8), and Pre-Rome 2 legacy formats.",
        )
        self.tabs.addTab(self._build_model_tab(), "Model && LODs")
        self.tabs.setTabToolTip(
            1,
            "Edit Root container format/version, skeleton link, VMPF/VWM shader parameters, and LOD ladder.",
        )
        self.tabs.addTab(self._build_mesh_tab(), "Mesh && Textures")
        self.tabs.setTabToolTip(
            2,
            "Edit per-mesh format, material, texture slots, shader parameters, and viewport previews.",
        )
        self.tabs.addTab(self._build_skeleton_tab(), "Skeleton && Settings")
        self.tabs.setTabToolTip(
            3,
            "Edit skeleton/.anim export settings, event summary, unit scale conversion, and QSettings defaults.",
        )
        root_layout.addWidget(self.tabs, 1)

        self.setWidget(container)
        self._load_preferences()
        self.refresh_from_selection()

    @property
    def backend(self) -> MaxSceneBackend:
        if self._backend is None:
            self._backend = get_default_backend()
        return self._backend

    @backend.setter
    def backend(self, value: MaxSceneBackend) -> None:
        self._backend = value
        self.refresh_from_selection()

    # ------------------------------------------------------------------
    # Preferences (QSettings)
    # ------------------------------------------------------------------

    def get_texture_root(self) -> str:
        return str(self._qsettings.value("texture_root", "") or "")

    def get_default_scale(self) -> float:
        raw = self._qsettings.value("default_scale", 1.0)
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 1.0

    def get_auto_unit_scale(self) -> bool:
        raw = self._qsettings.value("auto_unit_scale", True)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            return raw.strip().lower() not in ("0", "false", "no", "off")
        return bool(raw)

    def _load_preferences(self) -> None:
        self._syncing = True
        try:
            self.pref_texture_root_edit.setText(self.get_texture_root())
            self.pref_default_scale_spin.setValue(self.get_default_scale())
            self.pref_auto_unit_check.setChecked(self.get_auto_unit_scale())
        finally:
            self._syncing = False

    def _save_preferences(self) -> None:
        if self._syncing:
            return
        self._qsettings.setValue(
            "texture_root", self.pref_texture_root_edit.text().strip()
        )
        self._qsettings.setValue(
            "default_scale", float(self.pref_default_scale_spin.value())
        )
        self._qsettings.setValue(
            "auto_unit_scale", bool(self.pref_auto_unit_check.isChecked())
        )
        self._qsettings.sync()

    def closeEvent(self, event: Any) -> None:
        self._save_preferences()
        self._qsettings.sync()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Tab builders
    # ------------------------------------------------------------------

    def _build_io_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(inner)

        self.io_unit_label = QtWidgets.QLabel("Scene Units: (loading...)", inner)
        _set_tip(self.io_unit_label, metadata.FIELD_TOOLTIPS["auto_unit_scale"])
        layout.addWidget(self.io_unit_label)

        model_box = QtWidgets.QGroupBox("Models (.rigid_model_v2 / .tree_mesh, v0-v3 && v5-v8)", inner)
        _set_tip(
            model_box,
            "Modern and Shogun 2 (grass, trees, shrubs, billboards, .tree_mesh, .collision) RigidModel v2 import, export, and batch export.",
        )
        m_lay = QtWidgets.QVBoxLayout(model_box)
        self.btn_import_rmv2 = QtWidgets.QPushButton("Import .rigid_model_v2 / .tree_mesh...", inner)
        _set_tip(
            self.btn_import_rmv2,
            "Import one or multiple Total War .rigid_model_v2 or legacy .tree_mesh (v0-v3 Shogun 2 models, "
            "grass, trees/billboards + companion .collision, or v5-v8 Rome II through Warhammer III) files.",
        )
        self.btn_export_rmv2 = QtWidgets.QPushButton("Export .rigid_model_v2 / .tree_mesh...", inner)
        _set_tip(
            self.btn_export_rmv2,
            "Export active Root hierarchy or selected meshes to a .rigid_model_v2 or .tree_mesh file (with companion .collision for trees).",
        )
        self.btn_batch_export = QtWidgets.QPushButton(
            "Batch Export All Scene Roots...", inner
        )
        _set_tip(
            self.btn_batch_export,
            "Export every RMV2 Root helper in the scene to individual .rigid_model_v2 files.",
        )
        self.btn_import_rmv2.clicked.connect(self.action_import_rmv2)
        self.btn_export_rmv2.clicked.connect(self.action_export_rmv2)
        self.btn_batch_export.clicked.connect(self.action_batch_export_rmv2)
        m_lay.addWidget(self.btn_import_rmv2)
        m_lay.addWidget(self.btn_export_rmv2)
        m_lay.addWidget(self.btn_batch_export)
        layout.addWidget(model_box)

        anim_box = QtWidgets.QGroupBox("Skeletons && Animations (.anim, v0-v1 && v4-v8)", inner)
        _set_tip(
            anim_box,
            "Import and export Total War skeleton rigs and animation clips across Empire through Warhammer III.",
        )
        a_lay = QtWidgets.QVBoxLayout(anim_box)
        self.btn_import_anim = QtWidgets.QPushButton("Import .anim...", inner)
        _set_tip(
            self.btn_import_anim,
            "Import a Total War .anim (v0/v1 Shogun 2/Empire/Napoleon or v4-v8 Rome II+).",
        )
        self.btn_export_anim = QtWidgets.QPushButton("Export .anim...", inner)
        _set_tip(
            self.btn_export_anim,
            "Export the selected skeleton bind pose or timeline animation clip to .anim.",
        )
        self.btn_import_anim.clicked.connect(self.action_import_anim)
        self.btn_export_anim.clicked.connect(self.action_export_anim)
        a_lay.addWidget(self.btn_import_anim)
        a_lay.addWidget(self.btn_export_anim)
        layout.addWidget(anim_box)

        legacy_box = QtWidgets.QGroupBox(
            "Pre-Rome 2 Legacy (Shogun 2, Napoleon, Empire)", inner
        )
        _set_tip(
            legacy_box,
            "Importers and exporters for Empire, Napoleon, and Shogun 2 mesh/animation containers.",
        )
        l_grid = QtWidgets.QGridLayout(legacy_box)

        self.btn_import_arm = QtWidgets.QPushButton("Import ARM / Rigid...", inner)
        _set_tip(
            self.btn_import_arm,
            "Import one or multiple .animatable_rigid_model or static .rigid_model (v0-v5) files.",
        )
        self.btn_export_arm = QtWidgets.QPushButton("Export ARM / Rigid...", inner)
        _set_tip(
            self.btn_export_arm,
            "Export .animatable_rigid_model (bone-parented) or .rigid_model (static bounding box).",
        )
        self.btn_import_vmpf = QtWidgets.QPushButton("Import VMPF...", inner)
        _set_tip(
            self.btn_import_vmpf,
            "Import one or multiple Shogun 2 .variant_part_mesh unit parts (skinned or rigid/named library).",
        )
        self.btn_export_vmpf = QtWidgets.QPushButton("Export VMPF...", inner)
        _set_tip(
            self.btn_export_vmpf,
            "Export Shogun 2 .variant_part_mesh (bone-local skinned, rigid LODs, or named library).",
        )
        self.btn_import_vwm = QtWidgets.QPushButton("Import VWM...", inner)
        _set_tip(
            self.btn_import_vwm,
            "Import one or multiple Empire / Napoleon .variant_weighted_mesh files (merges companion _lodN files and attachments).",
        )
        self.btn_export_vwm = QtWidgets.QPushButton("Export VWM...", inner)
        _set_tip(
            self.btn_export_vwm,
            "Export Empire / Napoleon .variant_weighted_mesh (up to 8 bone influences + rigid ARM attachments).",
        )
        self.btn_import_rma = QtWidgets.QPushButton("Import RMA...", inner)
        _set_tip(
            self.btn_import_rma,
            "Import one or multiple .rigid_model_animation files (ARM rigid pieces plus embedded headerless .anim skeleton/clip).",
        )
        self.btn_export_rma = QtWidgets.QPushButton("Export RMA...", inner)
        _set_tip(
            self.btn_export_rma,
            "Export .rigid_model_animation (ARM rigid pieces plus embedded headerless .anim clip).",
        )
        self.btn_import_windows = QtWidgets.QPushButton("Import Windows...", inner)
        _set_tip(
            self.btn_import_windows,
            "Import one or multiple .windows_model files (Empire / Napoleon / Shogun 2 named building windows and doors).",
        )
        self.btn_export_windows = QtWidgets.QPushButton("Export Windows...", inner)
        _set_tip(
            self.btn_export_windows,
            "Export named building window/door meshes to a .windows_model file with overall bounding box.",
        )

        self.btn_import_arm.clicked.connect(self.action_import_arm)
        self.btn_export_arm.clicked.connect(self.action_export_arm)
        self.btn_import_vmpf.clicked.connect(self.action_import_vmpf)
        self.btn_export_vmpf.clicked.connect(self.action_export_vmpf)
        self.btn_import_vwm.clicked.connect(self.action_import_vwm)
        self.btn_export_vwm.clicked.connect(self.action_export_vwm)
        self.btn_import_rma.clicked.connect(self.action_import_rma)
        self.btn_export_rma.clicked.connect(self.action_export_rma)
        self.btn_import_windows.clicked.connect(self.action_import_windows_model)
        self.btn_export_windows.clicked.connect(self.action_export_windows_model)

        l_grid.addWidget(self.btn_import_arm, 0, 0)
        l_grid.addWidget(self.btn_export_arm, 0, 1)
        l_grid.addWidget(self.btn_import_vmpf, 1, 0)
        l_grid.addWidget(self.btn_export_vmpf, 1, 1)
        l_grid.addWidget(self.btn_import_vwm, 2, 0)
        l_grid.addWidget(self.btn_export_vwm, 2, 1)
        l_grid.addWidget(self.btn_import_rma, 3, 0)
        l_grid.addWidget(self.btn_export_rma, 3, 1)
        l_grid.addWidget(self.btn_import_windows, 4, 0)
        l_grid.addWidget(self.btn_export_windows, 4, 1)
        layout.addWidget(legacy_box)

        self.io_log = QtWidgets.QPlainTextEdit(inner)
        self.io_log.setReadOnly(True)
        self.io_log.setMinimumHeight(100)
        self.io_log.setPlaceholderText("Import / export summary and warnings appear here.")
        _set_tip(self.io_log, "Operation log showing imported/exported counts and validation warnings.")
        layout.addWidget(self.io_log, 1)

        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    def _build_model_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(inner)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_new_root = QtWidgets.QPushButton("New RMV2 Root", inner)
        _set_tip(
            self.btn_new_root,
            "Create a new Total War Root Dummy helper and LOD0 child layer.",
        )
        self.btn_new_lod = QtWidgets.QPushButton("Add LOD Dummy", inner)
        _set_tip(
            self.btn_new_lod,
            "Add the next LOD Dummy helper and matching layer under the active Root.",
        )
        self.btn_isolate_lod = QtWidgets.QPushButton("Show Only Best LOD", inner)
        _set_tip(
            self.btn_isolate_lod,
            "Show only the most detailed LOD level (LOD0) and hide coarser LODs.",
        )
        self.btn_new_root.clicked.connect(self.action_new_root)
        self.btn_new_lod.clicked.connect(self.action_new_lod)
        self.btn_isolate_lod.clicked.connect(self.action_isolate_best_lod)
        btn_row.addWidget(self.btn_new_root)
        btn_row.addWidget(self.btn_new_lod)
        btn_row.addWidget(self.btn_isolate_lod)
        layout.addLayout(btn_row)

        form = QtWidgets.QFormLayout()
        self.root_name_label = QtWidgets.QLabel("(none)", inner)
        _add_row(form, "Active Root:", self.root_name_label, "Active Total War asset Root helper in the scene.")

        self.root_container_combo = QtWidgets.QComboBox(inner)
        _populate_combo(self.root_container_combo, metadata.CONTAINER_ITEMS)
        self.root_container_combo.currentIndexChanged.connect(self._on_container_changed)
        lbl_c = _add_row(
            form,
            "Container Format:",
            self.root_container_combo,
            metadata.FIELD_TOOLTIPS["container"],
        )
        self._root_form_rows["container"] = (lbl_c, self.root_container_combo)

        self.root_version_combo = QtWidgets.QComboBox(inner)
        _populate_combo(self.root_version_combo, metadata.RMV2_VERSION_ITEMS)
        self.root_version_combo.currentIndexChanged.connect(self._on_root_edited)
        lbl_v = _add_row(
            form,
            "Format Version:",
            self.root_version_combo,
            metadata.FIELD_TOOLTIPS["version"],
        )
        self._root_form_rows["version"] = (lbl_v, self.root_version_combo)

        self.root_skel_edit = QtWidgets.QLineEdit(inner)
        self.root_skel_edit.editingFinished.connect(self._on_root_edited)
        lbl_s = _add_row(
            form,
            "Skeleton Name:",
            self.root_skel_edit,
            metadata.FIELD_TOOLTIPS["skeleton_name"],
        )
        self._root_form_rows["skeleton_name"] = (lbl_s, self.root_skel_edit)

        self.root_ap_count_label = QtWidgets.QLabel("0", inner)
        lbl_ap = _add_row(
            form,
            "Attachment Points:",
            self.root_ap_count_label,
            "Number of RMV2 v5+ attachment points preserved on the active Root helper.",
        )
        self._root_form_rows["attach_points"] = (lbl_ap, self.root_ap_count_label)

        self.root_has_attach_check = QtWidgets.QCheckBox(
            "Write VMPF Trailer Attachment", inner
        )
        self.root_has_attach_check.toggled.connect(self._on_root_edited)
        lbl_ha = _add_row(
            form,
            "Trailer Attach:",
            self.root_has_attach_check,
            metadata.FIELD_TOOLTIPS["has_attachment"],
        )
        self._root_form_rows["has_attachment"] = (lbl_ha, self.root_has_attach_check)

        layout.addLayout(form)

        # VMPF v3 Root Material Names
        self.root_mat_names_group = QtWidgets.QGroupBox("Root Material Set Names (VMPF v3)", inner)
        _set_tip(self.root_mat_names_group, metadata.FIELD_TOOLTIPS["material_names"])
        rmn_form = QtWidgets.QFormLayout(self.root_mat_names_group)
        self.root_mat_name_edits: list[QtWidgets.QLineEdit] = []
        for idx in range(3):
            ed = QtWidgets.QLineEdit(self.root_mat_names_group)
            ed.editingFinished.connect(self._on_root_edited)
            _add_row(rmn_form, f"Material Name {idx + 1}:", ed, metadata.FIELD_TOOLTIPS["material_names"])
            self.root_mat_name_edits.append(ed)
        layout.addWidget(self.root_mat_names_group)

        # VMPF / VWM Root Shader Parameters
        self.root_params_group = QtWidgets.QGroupBox("Root Shader Parameters (VMPF / VWM)", inner)
        _set_tip(self.root_params_group, metadata.FIELD_TOOLTIPS["shader_params"])
        rp_lay = QtWidgets.QVBoxLayout(self.root_params_group)
        rp_hdr = QtWidgets.QHBoxLayout()
        self.btn_root_param_add_f = QtWidgets.QPushButton("+ Float", self.root_params_group)
        self.btn_root_param_add_v = QtWidgets.QPushButton("+ Vec4", self.root_params_group)
        self.btn_root_param_remove = QtWidgets.QPushButton("Remove", self.root_params_group)
        self.btn_root_param_defaults = QtWidgets.QPushButton("Defaults", self.root_params_group)
        _set_tip(self.btn_root_param_add_f, "Append a named scalar float shader parameter.")
        _set_tip(self.btn_root_param_add_v, "Append a named 4-component float vector shader parameter.")
        _set_tip(self.btn_root_param_remove, "Remove the selected shader parameter row.")
        _set_tip(self.btn_root_param_defaults, "Populate vanilla default shader parameters.")
        self.btn_root_param_add_f.clicked.connect(lambda: self._on_add_shader_param(is_root=True, kind="FLOAT"))
        self.btn_root_param_add_v.clicked.connect(lambda: self._on_add_shader_param(is_root=True, kind="VEC4"))
        self.btn_root_param_remove.clicked.connect(lambda: self._on_remove_shader_param(is_root=True))
        self.btn_root_param_defaults.clicked.connect(lambda: self._on_default_shader_params(is_root=True))
        for btn in (
            self.btn_root_param_add_f,
            self.btn_root_param_add_v,
            self.btn_root_param_remove,
            self.btn_root_param_defaults,
        ):
            rp_hdr.addWidget(btn)
        rp_lay.addLayout(rp_hdr)

        self.root_params_table = QtWidgets.QTableWidget(0, 3, self.root_params_group)
        self.root_params_table.setHorizontalHeaderLabels(["Name", "Kind", "Value"])
        self.root_params_table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.root_params_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.root_params_table.setMinimumHeight(110)
        self._set_header_tooltips(
            self.root_params_table,
            [
                "Shader parameter identifier (e.g. light_scale, specfactor).",
                "Parameter data type (FLOAT scalar or VEC4 four floats).",
                "Float scalar or 4 comma-separated floats for VEC4.",
            ],
        )
        self.root_params_table.itemChanged.connect(lambda _it: self._save_shader_params(is_root=True))
        rp_lay.addWidget(self.root_params_table)
        layout.addWidget(self.root_params_group)

        # Shogun 2 Tree Collision (.rigid_model_v2.collision CLSN v1)
        self.root_tree_col_group = QtWidgets.QGroupBox("Shogun 2 Tree Collision (.collision)", inner)
        _set_tip(self.root_tree_col_group, metadata.FIELD_TOOLTIPS["write_tree_collision"])
        tc_form = QtWidgets.QFormLayout(self.root_tree_col_group)

        self.root_tree_col_check = QtWidgets.QCheckBox(
            "Enable companion .rigid_model_v2.collision (CLSN v1)",
            self.root_tree_col_group,
        )
        self.root_tree_col_check.toggled.connect(self._on_root_edited)
        _set_tip(self.root_tree_col_check, metadata.FIELD_TOOLTIPS["tree_collision_enabled"])
        tc_form.addRow("", self.root_tree_col_check)

        tc_center_row = QtWidgets.QHBoxLayout()
        self.root_tree_col_cx = QtWidgets.QDoubleSpinBox(self.root_tree_col_group)
        self.root_tree_col_cy = QtWidgets.QDoubleSpinBox(self.root_tree_col_group)
        self.root_tree_col_cz = QtWidgets.QDoubleSpinBox(self.root_tree_col_group)
        for sp in (self.root_tree_col_cx, self.root_tree_col_cy, self.root_tree_col_cz):
            sp.setRange(-1000.0, 1000.0)
            sp.setDecimals(4)
            sp.setSingleStep(0.05)
            sp.valueChanged.connect(self._on_root_edited)
            _set_tip(sp, metadata.FIELD_TOOLTIPS["tree_collision_center"])
            tc_center_row.addWidget(sp, 1)
        _add_row(
            tc_form,
            "Trunk Center (m):",
            tc_center_row,
            metadata.FIELD_TOOLTIPS["tree_collision_center"],
        )

        self.root_tree_col_radius = QtWidgets.QDoubleSpinBox(self.root_tree_col_group)
        self.root_tree_col_radius.setRange(0.001, 100.0)
        self.root_tree_col_radius.setDecimals(4)
        self.root_tree_col_radius.setSingleStep(0.05)
        self.root_tree_col_radius.setValue(0.25)
        self.root_tree_col_radius.valueChanged.connect(self._on_root_edited)
        _add_row(
            tc_form,
            "Trunk Radius (m):",
            self.root_tree_col_radius,
            metadata.FIELD_TOOLTIPS["tree_collision_radius"],
        )

        self.root_tree_col_bbox_label = QtWidgets.QLabel(
            "(auto AABB on export)", self.root_tree_col_group
        )
        self.root_tree_col_bbox_label.setWordWrap(True)
        _add_row(
            tc_form,
            "Collision AABB (m):",
            self.root_tree_col_bbox_label,
            "Cached companion collision overall tree AABB in game metres (updated from exported meshes when geometry changes).",
        )
        layout.addWidget(self.root_tree_col_group)

        # Attila / Rome II Tech Collision, Fire VFX (_tech.cs2.parsed) & Tree Metadata
        self.root_attila_tech_group = QtWidgets.QGroupBox(
            "Attila / Rome II Vegetation (_tech.cs2.parsed & Billboard)", inner
        )
        _set_tip(self.root_attila_tech_group, metadata.FIELD_TOOLTIPS["write_tech_cs2"])
        at_form = QtWidgets.QFormLayout(self.root_attila_tech_group)

        self.root_tech_cs2_check = QtWidgets.QCheckBox(
            "Enable companion _tech.cs2.parsed (collision + fire VFX)",
            self.root_attila_tech_group,
        )
        self.root_tech_cs2_check.toggled.connect(self._on_root_edited)
        _set_tip(self.root_tech_cs2_check, metadata.FIELD_TOOLTIPS["tech_cs2_enabled"])
        at_form.addRow("", self.root_tech_cs2_check)

        self.root_tech_vfx_label = QtWidgets.QLabel(
            "0 emitter(s)", self.root_attila_tech_group
        )
        _add_row(
            at_form,
            "Fire VFX Emitters:",
            self.root_tech_vfx_label,
            metadata.FIELD_TOOLTIPS["tech_cs2_spawn_vfx"],
        )

        at_btn_row = QtWidgets.QHBoxLayout()
        self.btn_tech_spawn_vfx = QtWidgets.QPushButton(
            "Spawn / Edit Fire VFX", self.root_attila_tech_group
        )
        self.btn_tech_auto_vfx = QtWidgets.QPushButton(
            "Auto-Gen 2 Emitters", self.root_attila_tech_group
        )
        self.btn_attila_gen_bb = QtWidgets.QPushButton(
            "Generate Billboard (89)", self.root_attila_tech_group
        )
        _set_tip(self.btn_tech_spawn_vfx, metadata.FIELD_TOOLTIPS["tech_cs2_spawn_vfx"])
        _set_tip(self.btn_tech_auto_vfx, metadata.FIELD_TOOLTIPS["tech_cs2_auto_vfx"])
        _set_tip(self.btn_attila_gen_bb, metadata.FIELD_TOOLTIPS["attila_billboard_generate"])
        self.btn_tech_spawn_vfx.clicked.connect(self.action_spawn_tech_vfx_helpers)
        self.btn_tech_auto_vfx.clicked.connect(self.action_auto_generate_tech_vfx)
        self.btn_attila_gen_bb.clicked.connect(self.action_generate_attila_billboard)
        at_btn_row.addWidget(self.btn_tech_spawn_vfx)
        at_btn_row.addWidget(self.btn_tech_auto_vfx)
        at_btn_row.addWidget(self.btn_attila_gen_bb)
        at_form.addRow("", at_btn_row)

        tmeta_c_row = QtWidgets.QHBoxLayout()
        self.root_tmeta_cx = QtWidgets.QDoubleSpinBox(self.root_attila_tech_group)
        self.root_tmeta_cy = QtWidgets.QDoubleSpinBox(self.root_attila_tech_group)
        self.root_tmeta_cz = QtWidgets.QDoubleSpinBox(self.root_attila_tech_group)
        for sp in (self.root_tmeta_cx, self.root_tmeta_cy, self.root_tmeta_cz):
            sp.setRange(-1000.0, 1000.0)
            sp.setDecimals(3)
            sp.setSingleStep(0.05)
            sp.valueChanged.connect(self._on_root_edited)
            _set_tip(sp, metadata.FIELD_TOOLTIPS["tree_meta_coll_center"])
            tmeta_c_row.addWidget(sp, 1)
        _add_row(
            at_form,
            "Meta Coll XYZ (m):",
            tmeta_c_row,
            metadata.FIELD_TOOLTIPS["tree_meta_coll_center"],
        )

        tmeta_dim_row = QtWidgets.QHBoxLayout()
        self.root_tmeta_height = QtWidgets.QDoubleSpinBox(self.root_attila_tech_group)
        self.root_tmeta_height.setRange(0.0, 500.0)
        self.root_tmeta_height.setDecimals(3)
        self.root_tmeta_height.setSingleStep(0.25)
        self.root_tmeta_height.setPrefix("H: ")
        self.root_tmeta_height.valueChanged.connect(self._on_root_edited)
        _set_tip(self.root_tmeta_height, metadata.FIELD_TOOLTIPS["tree_meta_coll_height"])

        self.root_tmeta_radius = QtWidgets.QDoubleSpinBox(self.root_attila_tech_group)
        self.root_tmeta_radius.setRange(0.0, 100.0)
        self.root_tmeta_radius.setDecimals(3)
        self.root_tmeta_radius.setSingleStep(0.05)
        self.root_tmeta_radius.setPrefix("R: ")
        self.root_tmeta_radius.valueChanged.connect(self._on_root_edited)
        _set_tip(self.root_tmeta_radius, metadata.FIELD_TOOLTIPS["tree_meta_coll_radius"])

        self.root_tmeta_burnable = QtWidgets.QCheckBox("Burnable", self.root_attila_tech_group)
        self.root_tmeta_burnable.setChecked(True)
        self.root_tmeta_burnable.toggled.connect(self._on_root_edited)
        _set_tip(self.root_tmeta_burnable, metadata.FIELD_TOOLTIPS["tree_meta_burnable"])

        self.btn_tmeta_copy = QtWidgets.QPushButton("Copy Row", self.root_attila_tech_group)
        self.btn_tmeta_copy.clicked.connect(self.action_copy_tree_metadata_row)
        _set_tip(self.btn_tmeta_copy, metadata.FIELD_TOOLTIPS["tree_meta_copy_row"])

        tmeta_dim_row.addWidget(self.root_tmeta_height, 1)
        tmeta_dim_row.addWidget(self.root_tmeta_radius, 1)
        tmeta_dim_row.addWidget(self.root_tmeta_burnable)
        tmeta_dim_row.addWidget(self.btn_tmeta_copy)
        _add_row(
            at_form,
            "tree_metadata.txt:",
            tmeta_dim_row,
            metadata.FIELD_TOOLTIPS["tree_meta_copy_row"],
        )

        layout.addWidget(self.root_attila_tech_group)

        # LOD table section
        self.lod_section_group = QtWidgets.QGroupBox("LODs under Active Root", inner)
        _set_tip(
            self.lod_section_group,
            "Ordered LOD levels under the active Root helper. Edit Level, Camera Distance, and Quality directly.",
        )
        lod_lay = QtWidgets.QVBoxLayout(self.lod_section_group)
        self.lod_table = QtWidgets.QTableWidget(0, 4, self.lod_section_group)
        self.lod_table.setHorizontalHeaderLabels(
            ["LOD", "Level", "Camera Dist", "Quality"]
        )
        self.lod_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.lod_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.lod_table.setMinimumHeight(110)
        self._set_header_tooltips(
            self.lod_table,
            [
                "LOD Dummy helper node name.",
                "Integer LOD level index written into RMV2 / VMPF / VWM.",
                "Camera switch-out distance in metres (RMV2).",
                "Quality tier flag written into RMV2 v7+ LOD headers.",
            ],
        )
        self.lod_table.itemChanged.connect(self._on_lod_item_changed)
        lod_lay.addWidget(self.lod_table)
        layout.addWidget(self.lod_section_group, 1)

        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    def _build_mesh_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(inner)

        top_mesh_row = QtWidgets.QHBoxLayout()
        self.mesh_node_label = QtWidgets.QLabel("(no mesh selected)", inner)
        _set_tip(self.mesh_node_label, "Active mesh node whose metadata is shown below.")
        self.btn_copy_settings = QtWidgets.QPushButton("Copy Settings to Selected", inner)
        _set_tip(self.btn_copy_settings, metadata.FIELD_TOOLTIPS["copy_settings"])
        self.btn_copy_settings.clicked.connect(self.action_copy_mesh_settings)
        top_mesh_row.addWidget(self.mesh_node_label, 1)
        top_mesh_row.addWidget(self.btn_copy_settings)
        layout.addLayout(top_mesh_row)

        form = QtWidgets.QFormLayout()

        self.mesh_model_name_edit = QtWidgets.QLineEdit(inner)
        self.mesh_model_name_edit.editingFinished.connect(self._on_mesh_edited)
        lbl = _add_row(form, "Model Name:", self.mesh_model_name_edit, metadata.FIELD_TOOLTIPS["model_name"])
        self._mesh_form_rows["model_name"] = (lbl, self.mesh_model_name_edit)

        self.mesh_vfmt_combo = QtWidgets.QComboBox(inner)
        _populate_combo(self.mesh_vfmt_combo, metadata.VERTEX_FORMAT_ITEMS)
        self.mesh_vfmt_combo.currentIndexChanged.connect(self._on_mesh_edited)
        lbl = _add_row(form, "Vertex Format:", self.mesh_vfmt_combo, metadata.FIELD_TOOLTIPS["vertex_format"])
        self._mesh_form_rows["vertex_format"] = (lbl, self.mesh_vfmt_combo)

        self.mesh_mat_id_combo = QtWidgets.QComboBox(inner)
        _populate_combo(self.mesh_mat_id_combo, metadata.MATERIAL_ID_ITEMS)
        self.mesh_mat_id_combo.currentIndexChanged.connect(self._on_mesh_edited)
        lbl = _add_row(form, "Material ID:", self.mesh_mat_id_combo, metadata.FIELD_TOOLTIPS["material_id"])
        self._mesh_form_rows["material_id"] = (lbl, self.mesh_mat_id_combo)

        self.mesh_mat_raw_spin = QtWidgets.QSpinBox(inner)
        self.mesh_mat_raw_spin.setRange(0, 65535)
        self.mesh_mat_raw_spin.valueChanged.connect(self._on_mesh_edited)
        lbl = _add_row(
            form,
            "Raw Material ID:",
            self.mesh_mat_raw_spin,
            metadata.FIELD_TOOLTIPS["material_id_raw"],
        )
        self._mesh_form_rows["material_id_raw"] = (lbl, self.mesh_mat_raw_spin)

        self.mesh_alpha_combo = QtWidgets.QComboBox(inner)
        _populate_combo(self.mesh_alpha_combo, metadata.ALPHA_MODE_ITEMS)
        self.mesh_alpha_combo.currentIndexChanged.connect(self._on_mesh_edited)
        lbl = _add_row(form, "Alpha Mode:", self.mesh_alpha_combo, metadata.FIELD_TOOLTIPS["alpha_mode"])
        self._mesh_form_rows["alpha_mode"] = (lbl, self.mesh_alpha_combo)

        self.mesh_render_flag_spin = QtWidgets.QSpinBox(inner)
        self.mesh_render_flag_spin.setRange(0, 65535)
        self.mesh_render_flag_spin.valueChanged.connect(self._on_mesh_edited)
        lbl = _add_row(
            form,
            "Render Flag:",
            self.mesh_render_flag_spin,
            metadata.FIELD_TOOLTIPS["render_flag"],
        )
        self._mesh_form_rows["render_flag"] = (lbl, self.mesh_render_flag_spin)

        self.mesh_shader_edit = QtWidgets.QLineEdit(inner)
        self.mesh_shader_edit.editingFinished.connect(self._on_mesh_edited)
        lbl = _add_row(form, "Shader Name:", self.mesh_shader_edit, metadata.FIELD_TOOLTIPS["shader_name"])
        self._mesh_form_rows["shader_name"] = (lbl, self.mesh_shader_edit)

        self.mesh_tex_dir_edit = QtWidgets.QLineEdit(inner)
        self.mesh_tex_dir_edit.editingFinished.connect(self._on_mesh_edited)
        lbl = _add_row(
            form,
            "Texture Directory:",
            self.mesh_tex_dir_edit,
            metadata.FIELD_TOOLTIPS["texture_directory"],
        )
        self._mesh_form_rows["texture_directory"] = (lbl, self.mesh_tex_dir_edit)

        self.mesh_filters_edit = QtWidgets.QLineEdit(inner)
        self.mesh_filters_edit.editingFinished.connect(self._on_mesh_edited)
        lbl = _add_row(form, "Filters:", self.mesh_filters_edit, metadata.FIELD_TOOLTIPS["filters"])
        self._mesh_form_rows["filters"] = (lbl, self.mesh_filters_edit)

        self.mesh_matrix_idx_spin = QtWidgets.QSpinBox(inner)
        self.mesh_matrix_idx_spin.setRange(-1, 65535)
        self.mesh_matrix_idx_spin.valueChanged.connect(self._on_mesh_edited)
        lbl = _add_row(form, "Matrix / Bone Index:", self.mesh_matrix_idx_spin, metadata.FIELD_TOOLTIPS["matrix_index"])
        self._mesh_form_rows["matrix_index"] = (lbl, self.mesh_matrix_idx_spin)

        self.mesh_parent_matrix_idx_spin = QtWidgets.QSpinBox(inner)
        self.mesh_parent_matrix_idx_spin.setRange(-1, 65535)
        self.mesh_parent_matrix_idx_spin.valueChanged.connect(self._on_mesh_edited)
        lbl = _add_row(
            form,
            "Parent Matrix Index:",
            self.mesh_parent_matrix_idx_spin,
            metadata.FIELD_TOOLTIPS["parent_matrix_index"],
        )
        self._mesh_form_rows["parent_matrix_index"] = (lbl, self.mesh_parent_matrix_idx_spin)

        layout.addLayout(form)

        # Per-mesh Material Names (VMPF Rigid / Named library)
        self.mesh_mat_names_group = QtWidgets.QGroupBox("Part Material Names (VMPF Rigid)", inner)
        _set_tip(self.mesh_mat_names_group, metadata.FIELD_TOOLTIPS["material_names"])
        mmn_form = QtWidgets.QFormLayout(self.mesh_mat_names_group)
        self.mesh_mat_name_edits: list[QtWidgets.QLineEdit] = []
        for idx in range(3):
            ed = QtWidgets.QLineEdit(self.mesh_mat_names_group)
            ed.editingFinished.connect(self._on_mesh_edited)
            _add_row(mmn_form, f"Material {idx + 1}:", ed, metadata.FIELD_TOOLTIPS["material_names"])
            self.mesh_mat_name_edits.append(ed)
        layout.addWidget(self.mesh_mat_names_group)

        # Shogun 2 Tree Bone 1 Pivot (M1 translation, game metres)
        self.mesh_s2_pivot_group = QtWidgets.QGroupBox(
            "Shogun 2 Tree Bone 1 Pivot (M1, metres)", inner
        )
        _set_tip(self.mesh_s2_pivot_group, metadata.FIELD_TOOLTIPS["s2_bone1_pivot"])
        s2p_form = QtWidgets.QFormLayout(self.mesh_s2_pivot_group)
        s2p_row = QtWidgets.QHBoxLayout()
        self.mesh_s2_m1_tx = QtWidgets.QDoubleSpinBox(self.mesh_s2_pivot_group)
        self.mesh_s2_m1_ty = QtWidgets.QDoubleSpinBox(self.mesh_s2_pivot_group)
        self.mesh_s2_m1_tz = QtWidgets.QDoubleSpinBox(self.mesh_s2_pivot_group)
        for sp in (self.mesh_s2_m1_tx, self.mesh_s2_m1_ty, self.mesh_s2_m1_tz):
            sp.setRange(-1000.0, 1000.0)
            sp.setDecimals(4)
            sp.setSingleStep(0.05)
            sp.valueChanged.connect(self._on_mesh_edited)
            _set_tip(sp, metadata.FIELD_TOOLTIPS["s2_bone1_pivot"])
            s2p_row.addWidget(sp, 1)
        _add_row(
            s2p_form,
            "M1 Pivot XYZ (m):",
            s2p_row,
            metadata.FIELD_TOOLTIPS["s2_bone1_pivot"],
        )
        layout.addWidget(self.mesh_s2_pivot_group)

        # Attila / Rome II Vegetation (presets, 3 tint palette colours, Bone 1 offset)
        self.mesh_attila_veg_group = QtWidgets.QGroupBox(
            "Attila / Rome II Vegetation", inner
        )
        _set_tip(self.mesh_attila_veg_group, metadata.FIELD_TOOLTIPS["attila_veg_preset"])
        av_form = QtWidgets.QFormLayout(self.mesh_attila_veg_group)

        preset_row = QtWidgets.QHBoxLayout()
        self.mesh_attila_preset_combo = QtWidgets.QComboBox(self.mesh_attila_veg_group)
        _populate_combo(self.mesh_attila_preset_combo, _ATTILA_PRESET_ITEMS)
        self.btn_attila_apply_preset = QtWidgets.QPushButton(
            "Apply Preset", self.mesh_attila_veg_group
        )
        self.btn_attila_apply_preset.clicked.connect(self.action_apply_attila_preset)
        _set_tip(self.mesh_attila_preset_combo, metadata.FIELD_TOOLTIPS["attila_veg_preset"])
        _set_tip(self.btn_attila_apply_preset, metadata.FIELD_TOOLTIPS["attila_veg_preset"])
        preset_row.addWidget(self.mesh_attila_preset_combo, 1)
        preset_row.addWidget(self.btn_attila_apply_preset)
        _add_row(
            av_form,
            "Quick Preset:",
            preset_row,
            metadata.FIELD_TOOLTIPS["attila_veg_preset"],
        )

        self.mesh_attila_tint_container = QtWidgets.QWidget(self.mesh_attila_veg_group)
        tint_form = QtWidgets.QFormLayout(self.mesh_attila_tint_container)
        tint_form.setContentsMargins(0, 0, 0, 0)
        self.mesh_attila_tint_buttons: list[QtWidgets.QPushButton] = []
        self.mesh_attila_tint_spins: list[
            tuple[QtWidgets.QDoubleSpinBox, QtWidgets.QDoubleSpinBox, QtWidgets.QDoubleSpinBox]
        ] = []
        for tidx in range(3):
            t_row = QtWidgets.QHBoxLayout()
            swatch = QtWidgets.QPushButton("", self.mesh_attila_tint_container)
            swatch.setFixedSize(26, 22)
            _set_swatch_colour(swatch, 1.0, 1.0, 1.0)
            _set_tip(swatch, metadata.FIELD_TOOLTIPS["attila_tint_colours"])
            swatch.clicked.connect(lambda _checked=False, idx=tidx: self._pick_attila_tint(idx))
            t_row.addWidget(swatch)
            spins: list[QtWidgets.QDoubleSpinBox] = []
            for chan_lbl in ("R", "G", "B"):
                sp = QtWidgets.QDoubleSpinBox(self.mesh_attila_tint_container)
                sp.setRange(0.0, 2.0)
                sp.setDecimals(3)
                sp.setSingleStep(0.05)
                sp.setValue(1.0)
                sp.setPrefix(f"{chan_lbl}: ")
                sp.valueChanged.connect(self._on_mesh_edited)
                _set_tip(sp, metadata.FIELD_TOOLTIPS["attila_tint_colours"])
                t_row.addWidget(sp, 1)
                spins.append(sp)
            self.mesh_attila_tint_buttons.append(swatch)
            self.mesh_attila_tint_spins.append((spins[0], spins[1], spins[2]))
            _add_row(
                tint_form,
                f"Tint {tidx + 1} (vec4 #{tidx + 1}):",
                t_row,
                metadata.FIELD_TOOLTIPS["attila_tint_colours"],
            )
        self.btn_attila_reset_tints = QtWidgets.QPushButton(
            "Reset Tints to White", self.mesh_attila_tint_container
        )
        self.btn_attila_reset_tints.clicked.connect(self._on_reset_attila_tints)
        _set_tip(self.btn_attila_reset_tints, metadata.FIELD_TOOLTIPS["attila_tint_colours"])
        tint_form.addRow("", self.btn_attila_reset_tints)
        av_form.addRow(self.mesh_attila_tint_container)

        self.mesh_attila_b1_container = QtWidgets.QWidget(self.mesh_attila_veg_group)
        b1_form = QtWidgets.QFormLayout(self.mesh_attila_b1_container)
        b1_form.setContentsMargins(0, 0, 0, 0)
        b1_row = QtWidgets.QHBoxLayout()
        self.mesh_attila_b1_tx = QtWidgets.QDoubleSpinBox(self.mesh_attila_b1_container)
        self.mesh_attila_b1_ty = QtWidgets.QDoubleSpinBox(self.mesh_attila_b1_container)
        self.mesh_attila_b1_tz = QtWidgets.QDoubleSpinBox(self.mesh_attila_b1_container)
        for sp in (self.mesh_attila_b1_tx, self.mesh_attila_b1_ty, self.mesh_attila_b1_tz):
            sp.setRange(-1000.0, 1000.0)
            sp.setDecimals(4)
            sp.setSingleStep(0.05)
            sp.valueChanged.connect(self._on_mesh_edited)
            _set_tip(sp, metadata.FIELD_TOOLTIPS["attila_bone1_offset"])
            b1_row.addWidget(sp, 1)
        _add_row(
            b1_form,
            "Bone 1 Offset XYZ (m):",
            b1_row,
            metadata.FIELD_TOOLTIPS["attila_bone1_offset"],
        )
        av_form.addRow(self.mesh_attila_b1_container)

        layout.addWidget(self.mesh_attila_veg_group)

        # Texture slots section
        self.mesh_tex_group = QtWidgets.QGroupBox("Texture Slots", inner)
        _set_tip(self.mesh_tex_group, metadata.FIELD_TOOLTIPS["textures"])
        tex_lay = QtWidgets.QVBoxLayout(self.mesh_tex_group)
        tex_header = QtWidgets.QHBoxLayout()
        self.btn_tex_add = QtWidgets.QPushButton("Add", self.mesh_tex_group)
        self.btn_tex_remove = QtWidgets.QPushButton("Remove", self.mesh_tex_group)
        self.btn_tex_defaults = QtWidgets.QPushButton("Defaults", self.mesh_tex_group)
        self.btn_tex_preview = QtWidgets.QPushButton("Rebuild Preview", self.mesh_tex_group)
        _set_tip(self.btn_tex_add, "Append a texture slot to this mesh.")
        _set_tip(self.btn_tex_remove, "Remove the selected texture slot row.")
        _set_tip(self.btn_tex_defaults, "Populate standard placeholder texture slots for this container.")
        _set_tip(
            self.btn_tex_preview,
            "Build/update the 3ds Max viewport preview material (Standard (Legacy) for Scanline, "
            "or PhysicalMaterial for Arnold/other renderers) using Texture Root Dir.",
        )
        self.btn_tex_add.clicked.connect(self._on_add_texture_slot)
        self.btn_tex_remove.clicked.connect(self._on_remove_texture_slot)
        self.btn_tex_defaults.clicked.connect(self._on_populate_default_textures)
        self.btn_tex_preview.clicked.connect(self._on_rebuild_material_preview)
        for btn in (
            self.btn_tex_add,
            self.btn_tex_remove,
            self.btn_tex_defaults,
            self.btn_tex_preview,
        ):
            tex_header.addWidget(btn)
        tex_lay.addLayout(tex_header)

        self.tex_table = QtWidgets.QTableWidget(0, 3, self.mesh_tex_group)
        self.tex_table.setHorizontalHeaderLabels(["Type", "Raw ID", "Pack Path"])
        self.tex_table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.tex_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.tex_table.setMinimumHeight(110)
        self._set_header_tooltips(
            self.tex_table,
            [
                "TextureType slot role (BaseColour, Normal, MaterialMap, Diffuse, Gloss, etc.).",
                "Numeric TextureType integer written in binary.",
                "Pack-relative DDS texture path or ARM texture set name.",
            ],
        )
        self.tex_table.itemChanged.connect(self._on_texture_item_changed)
        tex_lay.addWidget(self.tex_table)
        layout.addWidget(self.mesh_tex_group)

        # Per-mesh Shader Parameters (ARM v4+ / VWM Rigid Attachments)
        self.mesh_params_group = QtWidgets.QGroupBox("Mesh Shader Parameters (ARM v4+)", inner)
        _set_tip(self.mesh_params_group, metadata.FIELD_TOOLTIPS["shader_params"])
        mp_lay = QtWidgets.QVBoxLayout(self.mesh_params_group)
        mp_hdr = QtWidgets.QHBoxLayout()
        self.btn_mesh_param_add_f = QtWidgets.QPushButton("+ Float", self.mesh_params_group)
        self.btn_mesh_param_add_v = QtWidgets.QPushButton("+ Vec4", self.mesh_params_group)
        self.btn_mesh_param_remove = QtWidgets.QPushButton("Remove", self.mesh_params_group)
        self.btn_mesh_param_defaults = QtWidgets.QPushButton("Defaults", self.mesh_params_group)
        _set_tip(self.btn_mesh_param_add_f, "Append a named float shader parameter to this mesh.")
        _set_tip(self.btn_mesh_param_add_v, "Append a named vec4 shader parameter to this mesh.")
        _set_tip(self.btn_mesh_param_remove, "Remove the selected shader parameter row.")
        _set_tip(self.btn_mesh_param_defaults, "Populate vanilla default ARM/Rigid shader parameters.")
        self.btn_mesh_param_add_f.clicked.connect(lambda: self._on_add_shader_param(is_root=False, kind="FLOAT"))
        self.btn_mesh_param_add_v.clicked.connect(lambda: self._on_add_shader_param(is_root=False, kind="VEC4"))
        self.btn_mesh_param_remove.clicked.connect(lambda: self._on_remove_shader_param(is_root=False))
        self.btn_mesh_param_defaults.clicked.connect(lambda: self._on_default_shader_params(is_root=False))
        for btn in (
            self.btn_mesh_param_add_f,
            self.btn_mesh_param_add_v,
            self.btn_mesh_param_remove,
            self.btn_mesh_param_defaults,
        ):
            mp_hdr.addWidget(btn)
        mp_lay.addLayout(mp_hdr)

        self.mesh_params_table = QtWidgets.QTableWidget(0, 3, self.mesh_params_group)
        self.mesh_params_table.setHorizontalHeaderLabels(["Name", "Kind", "Value"])
        self.mesh_params_table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.mesh_params_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.mesh_params_table.setMinimumHeight(110)
        self._set_header_tooltips(
            self.mesh_params_table,
            [
                "Shader parameter identifier (e.g. light_scale, specfactor).",
                "Parameter data type (FLOAT or VEC4).",
                "Scalar float or 4 comma-separated floats.",
            ],
        )
        self.mesh_params_table.itemChanged.connect(lambda _it: self._save_shader_params(is_root=False))
        mp_lay.addWidget(self.mesh_params_table)
        layout.addWidget(self.mesh_params_group)

        layout.addStretch(1)
        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    def _build_skeleton_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(inner)

        skel_box = QtWidgets.QGroupBox("Active Skeleton (.anim metadata)", inner)
        _set_tip(skel_box, "Inspect and edit metadata stored on the active Total War skeleton.")
        sform = QtWidgets.QFormLayout(skel_box)
        self.skel_node_label = QtWidgets.QLabel("(none)", inner)
        _add_row(sform, "Skeleton Node:", self.skel_node_label, "Active Skeleton Dummy node.")

        self.skel_name_edit = QtWidgets.QLineEdit(inner)
        self.skel_name_edit.editingFinished.connect(self._on_skeleton_edited)
        _add_row(sform, "Skeleton Name:", self.skel_name_edit, metadata.FIELD_TOOLTIPS["skeleton_name"])

        self.skel_anim_ver_combo = QtWidgets.QComboBox(inner)
        _populate_combo(self.skel_anim_ver_combo, metadata.ANIM_VERSION_ITEMS)
        self.skel_anim_ver_combo.currentIndexChanged.connect(self._on_skeleton_edited)
        _add_row(sform, "Anim Version:", self.skel_anim_ver_combo, metadata.FIELD_TOOLTIPS["anim_version"])

        self.skel_header_type_combo = QtWidgets.QComboBox(inner)
        _populate_combo(self.skel_header_type_combo, metadata.ANIM_HEADER_TYPE_ITEMS)
        self.skel_header_type_combo.currentIndexChanged.connect(self._on_skeleton_edited)
        _add_row(
            sform,
            "Header Type:",
            self.skel_header_type_combo,
            metadata.FIELD_TOOLTIPS["anim_header_type"],
        )

        self.skel_fps_spin = QtWidgets.QDoubleSpinBox(inner)
        self.skel_fps_spin.setRange(1.0, 240.0)
        self.skel_fps_spin.setValue(20.0)
        self.skel_fps_spin.valueChanged.connect(self._on_skeleton_edited)
        _add_row(sform, "Anim FPS:", self.skel_fps_spin, metadata.FIELD_TOOLTIPS["anim_fps"])

        self.skel_flags_edit = QtWidgets.QLineEdit(inner)
        self.skel_flags_edit.setPlaceholderText("Comma-separated v7+ bone flags")
        self.skel_flags_edit.editingFinished.connect(self._on_skeleton_edited)
        _add_row(sform, "Anim Flags:", self.skel_flags_edit, metadata.FIELD_TOOLTIPS["anim_flags"])

        self.skel_bone_count_label = QtWidgets.QLabel("0", inner)
        _add_row(sform, "Bones:", self.skel_bone_count_label, "Total bone count in active skeleton hierarchy.")

        self.skel_events_label = QtWidgets.QLabel("(none)", inner)
        self.skel_events_label.setWordWrap(True)
        _add_row(
            sform,
            "Anim Events:",
            self.skel_events_label,
            "Preserved animation event markers (e.g. Shogun 2 FIRE_TIME events).",
        )
        layout.addWidget(skel_box)

        pref_box = QtWidgets.QGroupBox("Tool Settings (persisted via QSettings)", inner)
        _set_tip(pref_box, "Default unit scale and texture path settings saved across 3ds Max sessions.")
        pform = QtWidgets.QFormLayout(pref_box)

        self.pref_unit_summary_label = QtWidgets.QLabel("", inner)
        _add_row(
            pform,
            "Scene Units:",
            self.pref_unit_summary_label,
            metadata.FIELD_TOOLTIPS["auto_unit_scale"],
        )

        self.pref_auto_unit_check = QtWidgets.QCheckBox(
            "Auto-convert Units (Metres <-> 3ds Max System Units)", inner
        )
        self.pref_auto_unit_check.setChecked(True)
        _set_tip(self.pref_auto_unit_check, metadata.FIELD_TOOLTIPS["auto_unit_scale"])
        self.pref_auto_unit_check.toggled.connect(self._save_preferences)
        pform.addRow("", self.pref_auto_unit_check)

        tex_row = QtWidgets.QHBoxLayout()
        self.pref_texture_root_edit = QtWidgets.QLineEdit(inner)
        self.pref_texture_root_edit.editingFinished.connect(self._save_preferences)
        self.pref_texture_root_btn = QtWidgets.QPushButton("Browse...", inner)
        _set_tip(self.pref_texture_root_edit, metadata.FIELD_TOOLTIPS["texture_root"])
        _set_tip(self.pref_texture_root_btn, "Choose your extracted Total War 'data/' texture folder.")
        self.pref_texture_root_btn.clicked.connect(self._browse_pref_texture_root)
        tex_row.addWidget(self.pref_texture_root_edit, 1)
        tex_row.addWidget(self.pref_texture_root_btn)
        _add_row(pform, "Texture Root Dir:", tex_row, metadata.FIELD_TOOLTIPS["texture_root"])

        self.pref_default_scale_spin = QtWidgets.QDoubleSpinBox(inner)
        self.pref_default_scale_spin.setRange(0.0001, 1000.0)
        self.pref_default_scale_spin.setDecimals(4)
        self.pref_default_scale_spin.setSingleStep(0.1)
        self.pref_default_scale_spin.valueChanged.connect(self._save_preferences)
        _add_row(
            pform,
            "Default Scale:",
            self.pref_default_scale_spin,
            metadata.FIELD_TOOLTIPS["global_scale"],
        )
        layout.addWidget(pref_box)

        dep_box = QtWidgets.QGroupBox("Runtime Diagnostics", inner)
        _set_tip(dep_box, "Installed Python runtime libraries detected inside 3ds Max / test environment.")
        d_lay = QtWidgets.QVBoxLayout(dep_box)
        ok, msgs = check_runtime_dependencies()
        status = "OK" if ok else "MISSING DEPENDENCIES"
        self.diag_label = QtWidgets.QLabel(f"{status}: " + ", ".join(msgs), inner)
        self.diag_label.setWordWrap(True)
        _set_tip(self.diag_label, "Detected NumPy, PySide6, and shiboken6 versions.")
        d_lay.addWidget(self.diag_label)
        layout.addWidget(dep_box)

        layout.addStretch(1)
        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    @staticmethod
    def _set_header_tooltips(table: QtWidgets.QTableWidget, tips: list[str]) -> None:
        for col, tip in enumerate(tips):
            it = table.horizontalHeaderItem(col)
            if it is not None and tip:
                it.setToolTip(tip)

    @staticmethod
    def _set_row_visible(
        rows: dict[str, tuple[QtWidgets.QLabel, QtWidgets.QWidget]],
        key: str,
        visible: bool,
    ) -> None:
        pair = rows.get(key)
        if pair is None:
            return
        lbl, widget = pair
        lbl.setVisible(visible)
        widget.setVisible(visible)

    def _browse_pref_texture_root(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Texture Root Directory", self.pref_texture_root_edit.text() or ""
        )
        if chosen:
            self.pref_texture_root_edit.setText(chosen)
            self._save_preferences()

    # ------------------------------------------------------------------
    # Refresh & selection sync
    # ------------------------------------------------------------------

    def _refresh_unit_labels(self) -> None:
        try:
            u_type, u_scale = self.backend.get_system_unit_info()
            text = math3d.format_system_unit_summary(u_type, u_scale)
        except (RuntimeError, AttributeError, ValueError, TypeError):
            text = "1 Unit = 1 Meters (1 m = 1 units)"
        self.io_unit_label.setText(f"Scene Units: {text}")
        self.pref_unit_summary_label.setText(text)

    def refresh_from_selection(self) -> None:
        """Synchronize UI widgets with current backend selection."""
        backend = self.backend
        sel = backend.get_selection()
        if sel:
            names = [backend.get_node_name(n) for n in sel[:3]]
            suffix = f" (+{len(sel) - 3})" if len(sel) > 3 else ""
            self.selection_label.setText("Selection: " + ", ".join(names) + suffix)
        else:
            self.selection_label.setText("Selection: (none)")

        root: Any | None = None
        for node in sel:
            root = scene_layout.find_root_of(backend, node)
            if root is not None:
                break
        if root is None:
            roots = scene_layout.find_all_roots(backend)
            if len(roots) == 1:
                root = roots[0]

        mesh_node: Any | None = None
        for node in sel:
            if backend.is_mesh_node(node):
                mesh_node = node
                break

        skel_node = skeleton.find_context_skeleton(backend)

        self._current_root = root
        self._current_mesh = mesh_node
        self._current_skel = skel_node

        self._syncing = True
        try:
            self._refresh_unit_labels()
            self._populate_root_widgets()
            self._populate_mesh_widgets()
            self._populate_skeleton_widgets()
        finally:
            self._syncing = False

    def _sync_root_version_combo(self, container: str, version: int) -> None:
        items = metadata.version_items_for_container(container)
        _populate_combo(self.root_version_combo, items)
        v_idx = self.root_version_combo.findData(
            int(version), QtCore.Qt.ItemDataRole.UserRole
        )
        if v_idx >= 0:
            self.root_version_combo.setCurrentIndex(v_idx)

    def _populate_shader_params_table(
        self,
        table: QtWidgets.QTableWidget,
        params: list[metadata.ShaderParam],
    ) -> None:
        table.setRowCount(0)
        for row, p in enumerate(params):
            table.insertRow(row)
            name_it = QtWidgets.QTableWidgetItem(p.name)
            kind_it = QtWidgets.QTableWidgetItem(p.kind.upper())
            kind_it.setFlags(kind_it.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            val_text = (
                _format_vec4(p.vec4_value)
                if p.kind.upper() == "VEC4"
                else f"{float(p.float_value):g}"
            )
            val_it = QtWidgets.QTableWidgetItem(val_text)
            table.setItem(row, 0, name_it)
            table.setItem(row, 1, kind_it)
            table.setItem(row, 2, val_it)

    def _populate_root_widgets(self) -> None:
        backend = self.backend
        root = self._current_root
        enabled = root is not None
        self.root_container_combo.setEnabled(enabled)
        self.root_version_combo.setEnabled(enabled)
        self.root_skel_edit.setEnabled(enabled)
        self.root_has_attach_check.setEnabled(enabled)
        self.btn_new_lod.setEnabled(enabled)
        self.lod_table.setEnabled(enabled)
        self.lod_table.setRowCount(0)
        self.root_params_table.setRowCount(0)
        self._lod_nodes = []

        if root is None:
            self.root_name_label.setText("(none)")
            self.root_skel_edit.setText("")
            self.root_ap_count_label.setText("0")
            self.root_mat_names_group.setVisible(False)
            self.root_params_group.setVisible(False)
            self.root_tree_col_group.setVisible(False)
            self.root_tree_col_check.setEnabled(False)
            self.root_tree_col_check.setChecked(False)
            for sp in (
                self.root_tree_col_cx,
                self.root_tree_col_cy,
                self.root_tree_col_cz,
                self.root_tree_col_radius,
            ):
                sp.setEnabled(False)
            self.root_tree_col_bbox_label.setText("(auto AABB on export)")
            self.root_attila_tech_group.setVisible(False)
            self.root_tech_cs2_check.setEnabled(False)
            self.root_tech_cs2_check.setChecked(False)
            self.root_tech_vfx_label.setText("0 emitter(s)")
            for w in (
                self.btn_tech_spawn_vfx,
                self.btn_tech_auto_vfx,
                self.btn_attila_gen_bb,
                self.root_tmeta_cx,
                self.root_tmeta_cy,
                self.root_tmeta_cz,
                self.root_tmeta_height,
                self.root_tmeta_radius,
                self.root_tmeta_burnable,
                self.btn_tmeta_copy,
            ):
                w.setEnabled(False)
            self._set_row_visible(self._root_form_rows, "has_attachment", False)
            return

        self.root_name_label.setText(backend.get_node_name(root))
        rs = metadata.read_root_settings(backend, root) or metadata.RootSettings()
        container = str(rs.container or "RMV2").upper()
        version = metadata.active_version(rs)
        caps = capabilities.collection_caps(container, version)

        c_idx = self.root_container_combo.findData(
            container, QtCore.Qt.ItemDataRole.UserRole
        )
        if c_idx >= 0:
            self.root_container_combo.setCurrentIndex(c_idx)
        self._sync_root_version_combo(container, version)

        self._set_row_visible(self._root_form_rows, "skeleton_name", "skeleton_name" in caps)
        self._set_row_visible(self._root_form_rows, "attach_points", "attach_points" in caps)
        self._set_row_visible(self._root_form_rows, "has_attachment", "has_attachment" in caps)
        self.root_mat_names_group.setVisible("material_names" in caps)
        self.root_params_group.setVisible("shader_params" in caps)
        self.lod_section_group.setVisible(True)

        self.root_skel_edit.setText(rs.skeleton_name)
        self.root_ap_count_label.setText(str(len(rs.attach_points)))
        self.root_has_attach_check.setChecked(bool(rs.has_attachment))

        show_tc = "tree_collision" in caps
        self.root_tree_col_group.setVisible(show_tc)
        self.root_tree_col_check.setEnabled(enabled and show_tc)
        tc_on = bool(rs.has_tree_collision)
        self.root_tree_col_check.setChecked(tc_on)
        c = list(rs.tree_collision_center) + [0.0, 0.0, 0.0]
        self.root_tree_col_cx.setValue(float(c[0]))
        self.root_tree_col_cy.setValue(float(c[1]))
        self.root_tree_col_cz.setValue(float(c[2]))
        self.root_tree_col_radius.setValue(float(rs.tree_collision_radius))
        for sp in (
            self.root_tree_col_cx,
            self.root_tree_col_cy,
            self.root_tree_col_cz,
            self.root_tree_col_radius,
        ):
            sp.setEnabled(enabled and show_tc and tc_on)
        bmin = list(rs.tree_collision_bbox_min) + [0.0, 0.0, 0.0]
        bmax = list(rs.tree_collision_bbox_max) + [0.0, 0.0, 0.0]
        has_bbox = tc_on and (
            any(abs(float(v)) > 1e-9 for v in bmin[:3])
            or any(abs(float(v)) > 1e-9 for v in bmax[:3])
        )
        if has_bbox:
            self.root_tree_col_bbox_label.setText(
                f"[{bmin[0]:.3f}, {bmin[1]:.3f}, {bmin[2]:.3f}] .. "
                f"[{bmax[0]:.3f}, {bmax[1]:.3f}, {bmax[2]:.3f}]"
            )
        else:
            self.root_tree_col_bbox_label.setText("(auto AABB on export)")

        show_at = "attila_tech_cs2" in caps
        self.root_attila_tech_group.setVisible(show_at)
        self.root_tech_cs2_check.setEnabled(enabled and show_at)
        at_on = bool(rs.has_tech_cs2)
        self.root_tech_cs2_check.setChecked(at_on)
        live_vfx = import_rmv2.read_tech_cs2_vfx_helpers(backend, root, 1.0)
        if live_vfx:
            self.root_tech_vfx_label.setText(f"{len(live_vfx)} live helper(s)")
        else:
            self.root_tech_vfx_label.setText(
                f"{len(rs.tech_cs2_vfx_emitters)} emitter(s) stored"
            )
        for btn in (
            self.btn_tech_spawn_vfx,
            self.btn_tech_auto_vfx,
            self.btn_attila_gen_bb,
            self.btn_tmeta_copy,
        ):
            btn.setEnabled(enabled and show_at)
        tmc = list(rs.tree_meta_coll_center) + [0.0, 0.0, 0.0]
        self.root_tmeta_cx.setValue(float(tmc[0]))
        self.root_tmeta_cy.setValue(float(tmc[1]))
        self.root_tmeta_cz.setValue(float(tmc[2]))
        self.root_tmeta_height.setValue(float(rs.tree_meta_coll_height))
        self.root_tmeta_radius.setValue(float(rs.tree_meta_coll_radius))
        self.root_tmeta_burnable.setChecked(bool(rs.tree_meta_burnable))
        for w in (
            self.root_tmeta_cx,
            self.root_tmeta_cy,
            self.root_tmeta_cz,
            self.root_tmeta_height,
            self.root_tmeta_radius,
            self.root_tmeta_burnable,
        ):
            w.setEnabled(enabled and show_at)

        for i, ed in enumerate(self.root_mat_name_edits):
            ed.setText(rs.material_names[i] if i < len(rs.material_names) else "")

        if "shader_params" in caps:
            self._populate_shader_params_table(self.root_params_table, rs.shader_params)

        children = scene_layout.lod_children(backend, root, include_empty=True)
        for row, (lvl, lod_node) in enumerate(children):
            self._lod_nodes.append(lod_node)
            ls = metadata.read_lod_settings(backend, lod_node) or metadata.LodSettings(
                lod_level=lvl
            )
            self.lod_table.insertRow(row)
            name_item = QtWidgets.QTableWidgetItem(backend.get_node_name(lod_node))
            name_item.setFlags(name_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            lvl_item = QtWidgets.QTableWidgetItem(str(ls.lod_level))
            dist_item = QtWidgets.QTableWidgetItem(f"{ls.camera_distance:g}")
            qual_item = QtWidgets.QTableWidgetItem(str(ls.quality_level))
            self.lod_table.setItem(row, 0, name_item)
            self.lod_table.setItem(row, 1, lvl_item)
            self.lod_table.setItem(row, 2, dist_item)
            self.lod_table.setItem(row, 3, qual_item)

    def _active_container_version(self) -> tuple[str, int]:
        if self._current_root is not None:
            rs = metadata.read_root_settings(self.backend, self._current_root)
            if rs is not None:
                return str(rs.container or "RMV2").upper(), metadata.active_version(rs)
        return "RMV2", 8

    def _populate_mesh_widgets(self) -> None:
        backend = self.backend
        node = self._current_mesh
        enabled = node is not None
        container, version = self._active_container_version()

        is_attachment = False
        if node is not None and container == "VWM":
            pending = False
            try:
                from .. import mesh_build

                pending = mesh_build.load_pending_weights(backend, node) is not None
            except ImportError:
                pending = False
            is_attachment = (backend.read_skin_weights(node) is None) and not pending

        caps = capabilities.object_caps(container, version, is_attachment=is_attachment)
        allowed_fmts = capabilities.vertex_format_items(container, version)
        if allowed_fmts:
            _populate_combo(self.mesh_vfmt_combo, allowed_fmts)
        else:
            _populate_combo(self.mesh_vfmt_combo, metadata.VERTEX_FORMAT_ITEMS)

        for key in (
            "model_name",
            "vertex_format",
            "material_id",
            "alpha_mode",
            "render_flag",
            "shader_name",
            "texture_directory",
            "filters",
            "matrix_index",
            "parent_matrix_index",
        ):
            self._set_row_visible(self._mesh_form_rows, key, key in caps)
        self._set_row_visible(self._mesh_form_rows, "material_id_raw", "material_id" in caps)
        self.mesh_mat_names_group.setVisible("material_names" in caps)
        self.mesh_tex_group.setVisible("textures" in caps)
        self.mesh_params_group.setVisible("shader_params" in caps)

        for w in (
            self.mesh_model_name_edit,
            self.mesh_vfmt_combo,
            self.mesh_mat_id_combo,
            self.mesh_mat_raw_spin,
            self.mesh_alpha_combo,
            self.mesh_render_flag_spin,
            self.mesh_shader_edit,
            self.mesh_tex_dir_edit,
            self.mesh_filters_edit,
            self.mesh_matrix_idx_spin,
            self.mesh_parent_matrix_idx_spin,
            self.mesh_s2_m1_tx,
            self.mesh_s2_m1_ty,
            self.mesh_s2_m1_tz,
            self.mesh_attila_preset_combo,
            self.btn_attila_apply_preset,
            self.btn_attila_reset_tints,
            self.mesh_attila_b1_tx,
            self.mesh_attila_b1_ty,
            self.mesh_attila_b1_tz,
            self.tex_table,
            self.btn_tex_add,
            self.btn_tex_remove,
            self.btn_tex_defaults,
            self.btn_tex_preview,
            self.btn_copy_settings,
            self.mesh_params_table,
        ):
            w.setEnabled(enabled)
        for btn in self.mesh_attila_tint_buttons:
            btn.setEnabled(enabled)
        for r_sp, g_sp, b_sp in self.mesh_attila_tint_spins:
            r_sp.setEnabled(enabled)
            g_sp.setEnabled(enabled)
            b_sp.setEnabled(enabled)

        self.tex_table.setRowCount(0)
        self.mesh_params_table.setRowCount(0)
        if node is None:
            self.mesh_node_label.setText("(no mesh selected)")
            self.mesh_model_name_edit.setText("")
            self.mesh_s2_pivot_group.setVisible(False)
            self.mesh_attila_veg_group.setVisible(False)
            for sp in (self.mesh_s2_m1_tx, self.mesh_s2_m1_ty, self.mesh_s2_m1_tz):
                sp.setValue(0.0)
            for sp in (self.mesh_attila_b1_tx, self.mesh_attila_b1_ty, self.mesh_attila_b1_tz):
                sp.setValue(0.0)
            for ed in self.mesh_mat_name_edits:
                ed.setText("")
            return

        self.mesh_node_label.setText(backend.get_node_name(node))
        ms = metadata.read_mesh_settings(backend, node)
        self.mesh_model_name_edit.setText(ms.model_name)

        v_idx = self.mesh_vfmt_combo.findData(
            ms.vertex_format, QtCore.Qt.ItemDataRole.UserRole
        )
        if v_idx >= 0:
            self.mesh_vfmt_combo.setCurrentIndex(v_idx)

        m_idx = self.mesh_mat_id_combo.findData(
            ms.material_id, QtCore.Qt.ItemDataRole.UserRole
        )
        if m_idx >= 0:
            self.mesh_mat_id_combo.setCurrentIndex(m_idx)

        self.mesh_mat_raw_spin.setValue(int(ms.material_id_raw))
        self.mesh_mat_raw_spin.setEnabled(
            enabled and ("material_id" in caps) and (ms.material_id == "OTHER")
        )

        a_idx = self.mesh_alpha_combo.findData(
            ms.alpha_mode, QtCore.Qt.ItemDataRole.UserRole
        )
        if a_idx >= 0:
            self.mesh_alpha_combo.setCurrentIndex(a_idx)

        self.mesh_render_flag_spin.setValue(int(ms.render_flag))
        self.mesh_shader_edit.setText(ms.shader_name)
        self.mesh_tex_dir_edit.setText(ms.texture_directory)
        self.mesh_filters_edit.setText(ms.filters)
        self.mesh_matrix_idx_spin.setValue(int(ms.matrix_index))
        self.mesh_parent_matrix_idx_spin.setValue(int(ms.parent_matrix_index))

        show_s2_pivot = _is_s2_tree_matrix_mesh(ms, container, version)
        self.mesh_s2_pivot_group.setVisible(show_s2_pivot)
        tx, ty, tz = _read_s2_m1_translation(ms)
        self.mesh_s2_m1_tx.setValue(tx)
        self.mesh_s2_m1_ty.setValue(ty)
        self.mesh_s2_m1_tz.setValue(tz)
        for sp in (self.mesh_s2_m1_tx, self.mesh_s2_m1_ty, self.mesh_s2_m1_tz):
            sp.setEnabled(enabled and show_s2_pivot)

        show_attila_veg = container == "RMV2" and version in (5, 6)
        self.mesh_attila_veg_group.setVisible(show_attila_veg)
        show_tints = show_attila_veg and metadata.is_attila_tint_settings(ms)
        show_b1 = show_attila_veg and metadata.is_attila_veg_tree_settings(ms)
        self.mesh_attila_tint_container.setVisible(show_tints)
        self.mesh_attila_b1_container.setVisible(show_b1)
        tints = metadata.get_attila_tint_colours(ms)
        for tidx in range(3):
            rgba = tints[tidx]
            r_sp, g_sp, b_sp = self.mesh_attila_tint_spins[tidx]
            r_sp.setValue(float(rgba[0]))
            g_sp.setValue(float(rgba[1]))
            b_sp.setValue(float(rgba[2]))
            _set_swatch_colour(self.mesh_attila_tint_buttons[tidx], rgba[0], rgba[1], rgba[2])
            self.mesh_attila_tint_buttons[tidx].setEnabled(enabled and show_tints)
            r_sp.setEnabled(enabled and show_tints)
            g_sp.setEnabled(enabled and show_tints)
            b_sp.setEnabled(enabled and show_tints)
        self.btn_attila_reset_tints.setEnabled(enabled and show_tints)
        b1_off = metadata.get_attila_bone1_offset(ms)
        self.mesh_attila_b1_tx.setValue(float(b1_off[0]))
        self.mesh_attila_b1_ty.setValue(float(b1_off[1]))
        self.mesh_attila_b1_tz.setValue(float(b1_off[2]))
        for sp in (self.mesh_attila_b1_tx, self.mesh_attila_b1_ty, self.mesh_attila_b1_tz):
            sp.setEnabled(enabled and show_b1)

        for i, ed in enumerate(self.mesh_mat_name_edits):
            ed.setText(ms.material_names[i] if i < len(ms.material_names) else "")

        if "textures" in caps:
            for row, slot in enumerate(ms.textures):
                self.tex_table.insertRow(row)
                combo = QtWidgets.QComboBox(self.tex_table)
                _populate_combo(combo, metadata.TEXTURE_TYPE_ITEMS)
                c_idx = combo.findData(slot.texture_type, QtCore.Qt.ItemDataRole.UserRole)
                if c_idx >= 0:
                    combo.setCurrentIndex(c_idx)
                combo.currentIndexChanged.connect(self._on_texture_combo_changed)
                self.tex_table.setCellWidget(row, 0, combo)
                raw_item = QtWidgets.QTableWidgetItem(str(slot.type_as_int()))
                path_item = QtWidgets.QTableWidgetItem(slot.path)
                self.tex_table.setItem(row, 1, raw_item)
                self.tex_table.setItem(row, 2, path_item)

        if "shader_params" in caps:
            self._populate_shader_params_table(self.mesh_params_table, ms.shader_params)

    def _populate_skeleton_widgets(self) -> None:
        backend = self.backend
        skel = self._current_skel
        enabled = skel is not None
        for w in (
            self.skel_name_edit,
            self.skel_anim_ver_combo,
            self.skel_header_type_combo,
            self.skel_fps_spin,
            self.skel_flags_edit,
        ):
            w.setEnabled(enabled)

        if skel is None:
            self.skel_node_label.setText("(none)")
            self.skel_name_edit.setText("")
            self.skel_flags_edit.setText("")
            self.skel_bone_count_label.setText("0")
            self.skel_events_label.setText("(none)")
            return

        self.skel_node_label.setText(backend.get_node_name(skel))
        ss = metadata.read_skeleton_settings(backend, skel) or metadata.SkeletonSettings()
        self.skel_name_edit.setText(ss.skeleton_name)
        v_idx = self.skel_anim_ver_combo.findData(
            int(ss.anim_version), QtCore.Qt.ItemDataRole.UserRole
        )
        if v_idx >= 0:
            self.skel_anim_ver_combo.setCurrentIndex(v_idx)

        h_idx = self.skel_header_type_combo.findData(
            int(ss.anim_header_type), QtCore.Qt.ItemDataRole.UserRole
        )
        if h_idx >= 0:
            self.skel_header_type_combo.setCurrentIndex(h_idx)

        self.skel_fps_spin.setValue(float(ss.anim_fps or 20.0))
        self.skel_flags_edit.setText(ss.flags)
        self.skel_bone_count_label.setText(
            str(len(skeleton.collect_skeleton_bones(backend, skel)))
        )

        event_text = "(none)"
        raw_events = (ss.events_json or "").strip()
        if raw_events:
            try:
                parsed = json.loads(raw_events)
                if isinstance(parsed, list) and parsed:
                    preview = [":".join(str(x) for x in ev[:2]) for ev in parsed[:3]]
                    more = f" (+{len(parsed) - 3})" if len(parsed) > 3 else ""
                    event_text = f"{len(parsed)} event(s): " + ", ".join(preview) + more
            except ValueError:
                event_text = "(unreadable events metadata)"
        self.skel_events_label.setText(event_text)

    # ------------------------------------------------------------------
    # Property writers
    # ------------------------------------------------------------------

    def _on_container_changed(self) -> None:
        if self._syncing or self._current_root is None:
            return
        rs = (
            metadata.read_root_settings(self.backend, self._current_root)
            or metadata.RootSettings()
        )
        new_container = str(
            self.root_container_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) or "RMV2"
        )
        rs.container = new_container
        new_version = metadata.active_version(rs)
        metadata.write_root_settings(self.backend, self._current_root, rs)

        meshes = scene_layout.mesh_nodes_under_root(self.backend, self._current_root)
        converted = capabilities.convert_invalid_vertex_formats(
            self.backend, meshes, new_container, new_version
        )
        if converted:
            self._append_log(
                f"Converted incompatible vertex formats on {len(converted)} mesh(es) for {new_container}."
            )
        self.refresh_from_selection()

    def _on_root_edited(self) -> None:
        if self._syncing or self._current_root is None:
            return
        rs = (
            metadata.read_root_settings(self.backend, self._current_root)
            or metadata.RootSettings()
        )
        container = str(
            self.root_container_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) or rs.container
        )
        rs.container = container
        ver = self.root_version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        if ver is not None:
            metadata.set_active_version(rs, int(ver))
        else:
            ver = metadata.active_version(rs)

        caps = capabilities.collection_caps(container, int(ver))
        if "skeleton_name" in caps:
            rs.skeleton_name = self.root_skel_edit.text().strip()
        if "has_attachment" in caps:
            rs.has_attachment = bool(self.root_has_attach_check.isChecked())
        if "material_names" in caps:
            rs.material_names = [ed.text().strip() for ed in self.root_mat_name_edits]
        if "tree_collision" in caps and not self.root_tree_col_group.isHidden():
            rs.has_tree_collision = bool(self.root_tree_col_check.isChecked())
            rs.tree_collision_center = [
                float(self.root_tree_col_cx.value()),
                float(self.root_tree_col_cy.value()),
                float(self.root_tree_col_cz.value()),
            ]
            rs.tree_collision_radius = float(self.root_tree_col_radius.value())
        if "attila_tech_cs2" in caps and not self.root_attila_tech_group.isHidden():
            rs.has_tech_cs2 = bool(self.root_tech_cs2_check.isChecked())
            rs.tree_meta_coll_center = [
                float(self.root_tmeta_cx.value()),
                float(self.root_tmeta_cy.value()),
                float(self.root_tmeta_cz.value()),
            ]
            rs.tree_meta_coll_height = float(self.root_tmeta_height.value())
            rs.tree_meta_coll_radius = float(self.root_tmeta_radius.value())
            rs.tree_meta_burnable = bool(self.root_tmeta_burnable.isChecked())
        metadata.write_root_settings(self.backend, self._current_root, rs)
        self.refresh_from_selection()

    def _save_shader_params(self, *, is_root: bool) -> None:
        if self._syncing:
            return
        if is_root:
            if self._current_root is None:
                return
            table = self.root_params_table
        else:
            if self._current_mesh is None:
                return
            table = self.mesh_params_table

        params: list[metadata.ShaderParam] = []
        for row in range(table.rowCount()):
            name_it = table.item(row, 0)
            kind_it = table.item(row, 1)
            val_it = table.item(row, 2)
            name = name_it.text().strip() if name_it is not None else ""
            kind = (kind_it.text().strip().upper() if kind_it is not None else "FLOAT")
            val_str = val_it.text().strip() if val_it is not None else "0"
            if kind == "VEC4":
                parsed = _parse_vec4(val_str) or [1.0, 1.0, 1.0, 1.0]
                params.append(metadata.ShaderParam(name=name, kind="VEC4", vec4_value=parsed))
            else:
                try:
                    fval = float(val_str)
                except ValueError:
                    fval = 0.0
                params.append(metadata.ShaderParam(name=name, kind="FLOAT", float_value=fval))

        if is_root:
            assert self._current_root is not None
            rs = (
                metadata.read_root_settings(self.backend, self._current_root)
                or metadata.RootSettings()
            )
            rs.shader_params = params
            rs.shader_params_initialized = True
            metadata.write_root_settings(self.backend, self._current_root, rs)
        else:
            assert self._current_mesh is not None
            ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
            ms.shader_params = params
            ms.shader_params_initialized = True
            metadata.write_mesh_settings(self.backend, self._current_mesh, ms)

    def _on_add_shader_param(self, *, is_root: bool, kind: str) -> None:
        if is_root:
            if self._current_root is None:
                return
            rs = (
                metadata.read_root_settings(self.backend, self._current_root)
                or metadata.RootSettings()
            )
            rs.shader_params.append(
                metadata.ShaderParam(
                    name=f"param_{len(rs.shader_params)}",
                    kind=kind,
                    float_value=1.0,
                    vec4_value=[1.0, 1.0, 1.0, 1.0],
                )
            )
            rs.shader_params_initialized = True
            metadata.write_root_settings(self.backend, self._current_root, rs)
        else:
            if self._current_mesh is None:
                return
            ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
            ms.shader_params.append(
                metadata.ShaderParam(
                    name=f"param_{len(ms.shader_params)}",
                    kind=kind,
                    float_value=1.0,
                    vec4_value=[1.0, 1.0, 1.0, 1.0],
                )
            )
            ms.shader_params_initialized = True
            metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
        self.refresh_from_selection()

    def _on_remove_shader_param(self, *, is_root: bool) -> None:
        if is_root:
            if self._current_root is None:
                return
            row = self.root_params_table.currentRow()
            rs = (
                metadata.read_root_settings(self.backend, self._current_root)
                or metadata.RootSettings()
            )
            if 0 <= row < len(rs.shader_params):
                rs.shader_params.pop(row)
                metadata.write_root_settings(self.backend, self._current_root, rs)
                self.refresh_from_selection()
        else:
            if self._current_mesh is None:
                return
            row = self.mesh_params_table.currentRow()
            ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
            if 0 <= row < len(ms.shader_params):
                ms.shader_params.pop(row)
                metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
                self.refresh_from_selection()

    def _on_default_shader_params(self, *, is_root: bool) -> None:
        if is_root:
            if self._current_root is None:
                return
            rs = (
                metadata.read_root_settings(self.backend, self._current_root)
                or metadata.RootSettings()
            )
            rs.shader_params_initialized = False
            metadata.ensure_default_params(rs)
            metadata.write_root_settings(self.backend, self._current_root, rs)
        else:
            if self._current_mesh is None:
                return
            ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
            ms.shader_params_initialized = False
            metadata.ensure_default_params(ms)
            metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
        self.refresh_from_selection()

    def _on_lod_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._syncing:
            return
        row = item.row()
        if not (0 <= row < len(self._lod_nodes)):
            return
        lod_node = self._lod_nodes[row]
        ls = metadata.read_lod_settings(self.backend, lod_node) or metadata.LodSettings()
        try:
            lvl_it = self.lod_table.item(row, 1)
            dist_it = self.lod_table.item(row, 2)
            qual_it = self.lod_table.item(row, 3)
            if lvl_it is not None:
                ls.lod_level = int(lvl_it.text())
            if dist_it is not None:
                ls.camera_distance = float(dist_it.text())
            if qual_it is not None:
                ls.quality_level = int(qual_it.text())
            ls.lod_values_set = True
        except ValueError:
            return
        metadata.write_lod_settings(self.backend, lod_node, ls)

    def _on_mesh_edited(self) -> None:
        if self._syncing or self._current_mesh is None:
            return
        container, version = self._active_container_version()
        is_att = (
            container == "VWM"
            and self.backend.read_skin_weights(self._current_mesh) is None
        )
        caps = capabilities.object_caps(container, version, is_attachment=is_att)

        was_s2_pivot = not self.mesh_s2_pivot_group.isHidden()
        was_attila_tints = not self.mesh_attila_tint_container.isHidden()
        was_attila_b1 = not self.mesh_attila_b1_container.isHidden()
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        if "model_name" in caps:
            ms.model_name = self.mesh_model_name_edit.text().strip()
        if "vertex_format" in caps:
            ms.vertex_format = str(
                self.mesh_vfmt_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) or "AUTO"
            )
        if "material_id" in caps:
            ms.material_id = str(
                self.mesh_mat_id_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
                or "AUTO"
            )
            ms.material_id_raw = int(self.mesh_mat_raw_spin.value())
            self.mesh_mat_raw_spin.setEnabled(ms.material_id == "OTHER")
        if "alpha_mode" in caps:
            ms.alpha_mode = str(
                self.mesh_alpha_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
                or "OPAQUE"
            )
        if "render_flag" in caps:
            ms.render_flag = int(self.mesh_render_flag_spin.value())
        if "shader_name" in caps:
            ms.shader_name = self.mesh_shader_edit.text().strip()
        if "texture_directory" in caps:
            ms.texture_directory = self.mesh_tex_dir_edit.text().strip()
        if "filters" in caps:
            ms.filters = self.mesh_filters_edit.text().strip()
        if "matrix_index" in caps:
            ms.matrix_index = int(self.mesh_matrix_idx_spin.value())
        if "parent_matrix_index" in caps:
            ms.parent_matrix_index = int(self.mesh_parent_matrix_idx_spin.value())
        if "material_names" in caps:
            ms.material_names = [ed.text().strip() for ed in self.mesh_mat_name_edits]

        show_s2_pivot = _is_s2_tree_matrix_mesh(ms, container, version)
        if was_s2_pivot and show_s2_pivot:
            _write_s2_m1_translation(
                ms,
                self.mesh_s2_m1_tx.value(),
                self.mesh_s2_m1_ty.value(),
                self.mesh_s2_m1_tz.value(),
            )

        show_attila_veg = container == "RMV2" and version in (5, 6)
        show_attila_tints = show_attila_veg and metadata.is_attila_tint_settings(ms)
        show_attila_b1 = show_attila_veg and metadata.is_attila_veg_tree_settings(ms)
        if was_attila_tints and show_attila_tints:
            new_tints: list[list[float]] = []
            for tidx in range(3):
                r_sp, g_sp, b_sp = self.mesh_attila_tint_spins[tidx]
                r, g, b = float(r_sp.value()), float(g_sp.value()), float(b_sp.value())
                new_tints.append([r, g, b, 1.0])
                _set_swatch_colour(self.mesh_attila_tint_buttons[tidx], r, g, b)
            metadata.set_attila_tint_colours(ms, new_tints)
        if was_attila_b1 and show_attila_b1:
            metadata.set_attila_bone1_offset(
                ms,
                [
                    float(self.mesh_attila_b1_tx.value()),
                    float(self.mesh_attila_b1_ty.value()),
                    float(self.mesh_attila_b1_tz.value()),
                ],
            )

        metadata.write_mesh_settings(self.backend, self._current_mesh, ms)

        if (
            show_s2_pivot != was_s2_pivot
            or show_attila_tints != was_attila_tints
            or show_attila_b1 != was_attila_b1
        ):
            self._syncing = True
            try:
                if show_s2_pivot != was_s2_pivot:
                    self.mesh_s2_pivot_group.setVisible(show_s2_pivot)
                    tx, ty, tz = _read_s2_m1_translation(ms)
                    self.mesh_s2_m1_tx.setValue(tx)
                    self.mesh_s2_m1_ty.setValue(ty)
                    self.mesh_s2_m1_tz.setValue(tz)
                    for sp in (self.mesh_s2_m1_tx, self.mesh_s2_m1_ty, self.mesh_s2_m1_tz):
                        sp.setEnabled(show_s2_pivot)
                if show_attila_tints != was_attila_tints:
                    self.mesh_attila_tint_container.setVisible(show_attila_tints)
                    tints = metadata.get_attila_tint_colours(ms)
                    for tidx in range(3):
                        rgba = tints[tidx]
                        r_sp, g_sp, b_sp = self.mesh_attila_tint_spins[tidx]
                        r_sp.setValue(float(rgba[0]))
                        g_sp.setValue(float(rgba[1]))
                        b_sp.setValue(float(rgba[2]))
                        _set_swatch_colour(
                            self.mesh_attila_tint_buttons[tidx], rgba[0], rgba[1], rgba[2]
                        )
                        self.mesh_attila_tint_buttons[tidx].setEnabled(show_attila_tints)
                        r_sp.setEnabled(show_attila_tints)
                        g_sp.setEnabled(show_attila_tints)
                        b_sp.setEnabled(show_attila_tints)
                    self.btn_attila_reset_tints.setEnabled(show_attila_tints)
                if show_attila_b1 != was_attila_b1:
                    self.mesh_attila_b1_container.setVisible(show_attila_b1)
                    b1_off = metadata.get_attila_bone1_offset(ms)
                    self.mesh_attila_b1_tx.setValue(float(b1_off[0]))
                    self.mesh_attila_b1_ty.setValue(float(b1_off[1]))
                    self.mesh_attila_b1_tz.setValue(float(b1_off[2]))
                    for sp in (
                        self.mesh_attila_b1_tx,
                        self.mesh_attila_b1_ty,
                        self.mesh_attila_b1_tz,
                    ):
                        sp.setEnabled(show_attila_b1)
            finally:
                self._syncing = False

    def _pick_attila_tint(self, idx: int) -> None:
        if self._current_mesh is None or not (0 <= idx < 3):
            return
        r_sp, g_sp, b_sp = self.mesh_attila_tint_spins[idx]
        initial = QtGui.QColor.fromRgbF(
            max(0.0, min(1.0, float(r_sp.value()))),
            max(0.0, min(1.0, float(g_sp.value()))),
            max(0.0, min(1.0, float(b_sp.value()))),
        )
        chosen = QtWidgets.QColorDialog.getColor(
            initial, self, f"Pick Attila Tint Colour {idx + 1}"
        )
        if not chosen.isValid():
            return
        self._syncing = True
        try:
            r_sp.setValue(float(chosen.redF()))
            g_sp.setValue(float(chosen.greenF()))
            b_sp.setValue(float(chosen.blueF()))
        finally:
            self._syncing = False
        self._on_mesh_edited()

    def _on_reset_attila_tints(self) -> None:
        if self._current_mesh is None:
            return
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        metadata.set_attila_tint_colours(ms, metadata.DEFAULT_ATTILA_TINTS)
        metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
        self.refresh_from_selection()
        self._append_log(
            f"Reset Attila tint colours to white on '{self.backend.get_node_name(self._current_mesh)}'."
        )

    def action_apply_attila_preset(self) -> None:
        """Apply the chosen Attila / Rome II vegetation preset to the selected mesh(es)."""
        if self._current_mesh is None:
            return
        preset = str(
            self.mesh_attila_preset_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
            or "TREE"
        )
        selected_meshes = [
            n for n in self.backend.get_selection() if self.backend.is_mesh_node(n)
        ]
        if not selected_meshes:
            selected_meshes = [self._current_mesh]

        for node in selected_meshes:
            ms = metadata.read_mesh_settings(self.backend, node)
            if preset == "TREE":
                ms.material_id = "tree"
                ms.material_id_raw = rf.MAT_TREE
                ms.vertex_format = "VEGETATION"
                ms.shader_name = "default_dry"
                ms.alpha_mode = "OPAQUE"
                metadata.set_attila_tint_colours(
                    ms, metadata.get_attila_tint_colours(ms)
                )
            elif preset == "LEAF":
                ms.material_id = "tree_leaf"
                ms.material_id_raw = rf.MAT_TREE_LEAF
                ms.vertex_format = "VEGETATION"
                ms.shader_name = "default_dry"
                ms.alpha_mode = "TRANSPARENT"
                metadata.set_attila_tint_colours(
                    ms, metadata.get_attila_tint_colours(ms)
                )
            elif preset == "BILLBOARD":
                ms.material_id = "tree_billboard_material"
                ms.material_id_raw = rf.MAT_TREE_BILLBOARD
                ms.vertex_format = "POSITION_UV"
                ms.shader_name = rf.DEFAULT_SHADER_NAME
                ms.alpha_mode = "NONE"
            elif preset == "GRASS":
                ms.material_id = "grass"
                ms.material_id_raw = rf.MAT_GRASS
                ms.vertex_format = "GRASS"
                ms.shader_name = "default_dry"
                ms.alpha_mode = "TRANSPARENT"
            ms.textures_initialized = False
            metadata.ensure_default_textures(ms, container="RMV2")
            metadata.write_mesh_settings(self.backend, node, ms)

        if self._current_root is not None and preset in ("TREE", "LEAF"):
            rs = metadata.read_root_settings(self.backend, self._current_root)
            if rs is not None and rs.version == 6 and not rs.skeleton_name:
                rs.skeleton_name = "tree"
                metadata.write_root_settings(self.backend, self._current_root, rs)

        self.refresh_from_selection()
        self._append_log(
            f"Applied Attila '{preset}' preset to {len(selected_meshes)} mesh(es)."
        )

    def action_spawn_tech_vfx_helpers(self) -> None:
        """Spawn (or select existing) 3ds Max Point helpers for Attila `_tech.cs2.parsed` fire VFX."""
        if self._current_root is None:
            return
        rs = metadata.read_root_settings(self.backend, self._current_root)
        if rs is None:
            return
        scale = math3d.resolve_import_scale(
            self.backend,
            self.get_default_scale(),
            self.get_auto_unit_scale(),
        )
        if not rs.tech_cs2_vfx_emitters:
            try:
                export_rmv2.auto_generate_tech_cs2_vfx(
                    self.backend,
                    self._current_root,
                    auto_unit_scale=self.get_auto_unit_scale(),
                    global_scale=self.get_default_scale(),
                    spawn_helpers=True,
                )
            except export_rmv2.ExportError as exc:
                self._report_error("Spawn Fire VFX Failed", exc)
                return
        helpers = import_rmv2.spawn_tech_cs2_vfx_helpers(
            self.backend, self._current_root, scale=scale, replace=False
        )
        if helpers:
            self.backend.set_selection(helpers)
        self.refresh_from_selection()
        self._append_log(
            f"Fire VFX helpers ready ({len(helpers)} emitter(s) under TechVFX)."
        )

    def action_auto_generate_tech_vfx(self) -> None:
        """Auto-generate 2 default fire VFX emitters from the 3D bounding box under the active root."""
        if self._current_root is None:
            return
        try:
            emitters = export_rmv2.auto_generate_tech_cs2_vfx(
                self.backend,
                self._current_root,
                auto_unit_scale=self.get_auto_unit_scale(),
                global_scale=self.get_default_scale(),
                spawn_helpers=import_rmv2.find_tech_vfx_group(
                    self.backend, self._current_root
                )
                is not None,
            )
            self.refresh_from_selection()
            self._append_log(
                f"Generated {len(emitters)} default fire VFX emitter(s) for _tech.cs2.parsed."
            )
        except (export_rmv2.ExportError, ValueError, RuntimeError) as exc:
            self._report_error("Auto-Generate Fire VFX Failed", exc)

    def action_generate_attila_billboard(self) -> None:
        """Generate/update a vanilla-spec 4-vertex Attila distant billboard (`mat 89`) on the furthest LOD."""
        if self._current_root is None:
            return
        try:
            bb_node, info = export_rmv2.create_attila_billboard_node(
                self.backend,
                self._current_root,
                auto_unit_scale=self.get_auto_unit_scale(),
                global_scale=self.get_default_scale(),
            )
            self.backend.set_selection([bb_node])
            self.refresh_from_selection()
            self._append_log(
                f"Generated Attila billboard '{self.backend.get_node_name(bb_node)}' "
                f"(radius={info['radius']:.3f}m, height={info['height']:.3f}m, mat 89, declared VF 7)."
            )
        except (export_rmv2.ExportError, ValueError, RuntimeError) as exc:
            self._report_error("Generate Attila Billboard Failed", exc)

    def action_copy_tree_metadata_row(self) -> None:
        """Format and copy the tab-separated `tree_metadata.txt` row for the active root."""
        if self._current_root is None:
            return
        rs = metadata.read_root_settings(self.backend, self._current_root)
        if rs is None:
            return
        root_name = self.backend.get_node_name(self._current_root)
        cx, cy, cz = (list(rs.tree_meta_coll_center) + [0.0, 0.0, 0.0])[:3]
        lod_dists: list[float] = []
        for _lvl, lod_node in scene_layout.lod_children(
            self.backend, self._current_root, include_empty=True
        ):
            ls = metadata.read_lod_settings(self.backend, lod_node)
            if ls is not None:
                lod_dists.append(float(ls.camera_distance))
        row_text = cp.format_tree_metadata_row(
            f"{root_name}.rigid_model_v2",
            coll_center=(float(cx), float(cy), float(cz)),
            coll_height=float(rs.tree_meta_coll_height),
            coll_radius=float(rs.tree_meta_coll_radius),
            lod_distances=lod_dists or (80.0, 160.0, 300.0, 3000.0),
            burnable=bool(rs.tree_meta_burnable),
        )
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(row_text)
        self._append_log(f"Copied tree_metadata.txt row: {row_text}")

    def action_copy_mesh_settings(self) -> None:
        """Copy MeshSettings from the primary selected mesh to all other selected meshes."""
        if self._current_mesh is None:
            return
        src = metadata.read_mesh_settings(self.backend, self._current_mesh)
        src_h = self.backend.get_node_handle(self._current_mesh)
        targets = [
            n
            for n in self.backend.get_selection()
            if self.backend.is_mesh_node(n) and self.backend.get_node_handle(n) != src_h
        ]
        if not targets:
            self._append_log("Select at least two meshes to copy mesh settings.")
            return
        src_dict = src.to_dict()
        for target in targets:
            existing = metadata.read_mesh_settings(self.backend, target)
            cloned = metadata.MeshSettings.from_dict(src_dict)
            cloned.assigned_lod_name = existing.assigned_lod_name
            cloned.rigid_bone_attached = existing.rigid_bone_attached
            cloned.extra_json = existing.extra_json
            metadata.write_mesh_settings(self.backend, target, cloned)
        self._append_log(
            f"Copied settings from '{self.backend.get_node_name(self._current_mesh)}' "
            f"to {len(targets)} mesh(es)."
        )

    def _save_texture_table(self) -> None:
        if self._syncing or self._current_mesh is None:
            return
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        slots: list[metadata.TextureSlot] = []
        for row in range(self.tex_table.rowCount()):
            combo = self.tex_table.cellWidget(row, 0)
            raw_it = self.tex_table.item(row, 1)
            path_it = self.tex_table.item(row, 2)
            ttype = (
                str(combo.currentData(QtCore.Qt.ItemDataRole.UserRole))
                if isinstance(combo, QtWidgets.QComboBox)
                else "BaseColour"
            )
            try:
                raw_val = int(raw_it.text()) if raw_it is not None else 0
            except ValueError:
                raw_val = 0
            slot = metadata.TextureSlot(
                texture_type=ttype,
                raw_type=raw_val,
                path=path_it.text().strip() if path_it is not None else "",
            )
            if ttype != "OTHER":
                slot.raw_type = slot.type_as_int()
            slots.append(slot)
        ms.textures = slots
        ms.textures_initialized = True
        metadata.write_mesh_settings(self.backend, self._current_mesh, ms)

    def _on_texture_combo_changed(self) -> None:
        if self._syncing or self._current_mesh is None:
            return
        self._save_texture_table()
        self._syncing = True
        try:
            ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
            for row, slot in enumerate(ms.textures):
                it = self.tex_table.item(row, 1)
                if it is not None:
                    it.setText(str(slot.type_as_int()))
        finally:
            self._syncing = False

    def _on_texture_item_changed(self, _item: QtWidgets.QTableWidgetItem) -> None:
        if self._syncing or self._current_mesh is None:
            return
        self._save_texture_table()

    def _on_add_texture_slot(self) -> None:
        if self._current_mesh is None:
            return
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        ms.textures.append(metadata.TextureSlot.from_int(27, ""))
        ms.textures_initialized = True
        metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
        self.refresh_from_selection()

    def _on_remove_texture_slot(self) -> None:
        if self._current_mesh is None:
            return
        row = self.tex_table.currentRow()
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        if 0 <= row < len(ms.textures):
            ms.textures.pop(row)
            metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
            self.refresh_from_selection()

    def _on_populate_default_textures(self) -> None:
        if self._current_mesh is None:
            return
        container, _ = self._active_container_version()
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        ms.textures_initialized = False
        metadata.ensure_default_textures(ms, container=container)
        metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
        self.refresh_from_selection()

    def _on_rebuild_material_preview(self) -> None:
        if self._current_mesh is None:
            return
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        mat_id = (
            metadata.resolved_attila_material_id(ms)
            or metadata.resolved_shogun2_material_id(ms)
        )
        preview_tex, preview_alpha = materials.preview_textures_and_alpha(
            mat_id,
            [(s.type_as_int(), s.path) for s in ms.textures],
            ms.alpha_mode,
        )
        mat = materials.build_material(
            backend=self.backend,
            name=ms.model_name or self.backend.get_node_name(self._current_mesh),
            textures=preview_tex,
            alpha_mode=preview_alpha,
            texture_root=self.get_texture_root(),
        )
        self.backend.assign_material(self._current_mesh, mat)
        self._append_log(
            f"Rebuilt material preview for '{self.backend.get_node_name(self._current_mesh)}'."
        )

    def _on_skeleton_edited(self) -> None:
        if self._syncing or self._current_skel is None:
            return
        ss = (
            metadata.read_skeleton_settings(self.backend, self._current_skel)
            or metadata.SkeletonSettings()
        )
        ss.skeleton_name = self.skel_name_edit.text().strip()
        ver = self.skel_anim_ver_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        if ver is not None:
            ss.anim_version = int(ver)
        ht = self.skel_header_type_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        if ht is not None:
            ss.anim_header_type = int(ht)
        ss.anim_fps = float(self.skel_fps_spin.value())
        ss.flags = self.skel_flags_edit.text().strip()
        metadata.write_skeleton_settings(self.backend, self._current_skel, ss)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _append_log(self, text: str) -> None:
        self.io_log.appendPlainText(text)

    def _report_error(self, title: str, exc: Exception) -> None:
        msg = f"{title}: {exc}"
        self._append_log(msg)
        if self._interactive:
            QtWidgets.QMessageBox.critical(self, title, str(exc))

    def _dialog_defaults(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "qsettings": self._qsettings,
            "default_scale": self.get_default_scale(),
            "default_auto_unit_scale": self.get_auto_unit_scale(),
        }

    def action_new_root(self) -> None:
        existing = scene_layout.find_all_roots(self.backend)
        name = f"rmv2_model_{len(existing)}"
        scale = math3d.resolve_import_scale(
            self.backend,
            self.get_default_scale(),
            self.get_auto_unit_scale(),
        )
        root = scene_layout.new_root(self.backend, name, scale=scale)
        lod0 = scene_layout.new_lod(
            self.backend, root, f"{name}_lod0", level=0, camera_distance=100.0, scale=scale
        )
        self.backend.set_selection([root])
        self.refresh_from_selection()
        self._append_log(
            f"Created RMV2 root '{self.backend.get_node_name(root)}' and LOD '{self.backend.get_node_name(lod0)}'."
        )

    def action_new_lod(self) -> None:
        if self._current_root is None:
            return
        root_name = self.backend.get_node_name(self._current_root)
        children = scene_layout.lod_children(
            self.backend, self._current_root, include_empty=True
        )
        next_level = (max(lvl for lvl, _ in children) + 1) if children else 0
        scale = math3d.resolve_import_scale(
            self.backend,
            self.get_default_scale(),
            self.get_auto_unit_scale(),
        )
        lod_node = scene_layout.new_lod(
            self.backend,
            self._current_root,
            f"{root_name}_lod{next_level}",
            level=next_level,
            camera_distance=metadata.default_camera_distance(next_level),
            scale=scale,
        )
        self.backend.set_selection([lod_node])
        self.refresh_from_selection()

    def action_isolate_best_lod(self) -> None:
        if self._current_root is None:
            return
        lods = scene_layout.lod_children(self.backend, self._current_root)
        scene_layout.show_only_most_detailed_lod(self.backend, lods)

    def action_import_rmv2(self) -> None:
        dlg = ImportRmv2Dialog(
            self,
            default_texture_root=self.get_texture_root(),
            **self._dialog_defaults(),
        )
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        paths = dlg.filepaths()
        opts = dlg.get_options()
        try:
            if len(paths) > 1:
                roots, stats, warnings = import_rmv2.import_files(
                    self.backend, paths, opts
                )
                sel = roots if roots else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                col_suffix = " (+ .collision)" if stats.get("collision") else ""
                cs2_suffix = " (+ _tech.cs2.parsed)" if stats.get("tech_cs2") else ""
                self._append_log(
                    f"Imported {stats['files']} RMV2 files: "
                    f"{stats['lods']} LODs, {stats['meshes']} meshes, "
                    f"{stats['triangles']} tris{col_suffix}{cs2_suffix}."
                )
            else:
                root, stats, warnings = import_rmv2.import_file(
                    self.backend, dlg.filepath(), opts
                )
                sel = [root] if root is not None else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                col_suffix = " (+ .collision)" if stats.get("collision") else ""
                cs2_suffix = (
                    f" (+ _tech.cs2.parsed, {stats.get('tech_cs2_vfx', 0)} VFX)"
                    if stats.get("tech_cs2")
                    else ""
                )
                self._append_log(
                    f"Imported RMV2 '{os.path.basename(dlg.filepath())}': "
                    f"{stats['lods']} LODs, {stats['meshes']} meshes, "
                    f"{stats['triangles']} tris{col_suffix}{cs2_suffix}."
                )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (import_rmv2.Rmv2ImportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Import RMV2 Failed", exc)

    def action_export_rmv2(self) -> None:
        dlg = ExportRmv2Dialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_rmv2.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            col_bytes = int(stats.get("collision_bytes", 0) or 0)
            col_suffix = f" (+ {col_bytes} B .collision)" if col_bytes else ""
            cs2_bytes = int(stats.get("tech_cs2_bytes", 0) or 0)
            cs2_suffix = f" (+ {cs2_bytes} B _tech.cs2.parsed)" if cs2_bytes else ""
            self._append_log(
                f"Exported RMV2 '{os.path.basename(dlg.filepath())}': "
                f"{stats['lods']} LODs, {stats['meshes']} meshes, "
                f"{stats['bytes']} bytes{col_suffix}{cs2_suffix}."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (export_rmv2.ExportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Export RMV2 Failed", exc)

    def action_batch_export_rmv2(self) -> None:
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Directory for Batch Export"
        )
        if not directory:
            return
        try:
            results, warnings = export_rmv2.export_batch(
                self.backend,
                directory,
                {
                    "global_scale": self.get_default_scale(),
                    "auto_unit_scale": self.get_auto_unit_scale(),
                },
            )
            ok_count = sum(1 for _, stats, _ in results if stats is not None)
            self._append_log(
                f"Batch export complete: {ok_count}/{len(results)} roots exported to '{directory}'."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (export_rmv2.ExportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Batch Export Failed", exc)

    def action_import_anim(self) -> None:
        dlg = ImportAnimDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            _, stats, warnings = import_anim.import_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self.refresh_from_selection()
            self._append_log(
                f"Imported Anim '{os.path.basename(dlg.filepath())}': "
                f"{stats['bones']} bones, {stats['frames']} frames "
                f"({'skeleton' if stats['created_skeleton'] else 'clip'})."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (import_anim.AnimImportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Import Anim Failed", exc)

    def action_export_anim(self) -> None:
        dlg = ExportAnimDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_anim.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self._append_log(
                f"Exported Anim '{os.path.basename(dlg.filepath())}': "
                f"{stats['bones']} bones, {stats['frames']} frames, {stats['bytes']} bytes."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (export_anim.AnimExportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Export Anim Failed", exc)

    def action_import_arm(self) -> None:
        dlg = ImportArmDialog(
            self,
            default_texture_root=self.get_texture_root(),
            **self._dialog_defaults(),
        )
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        paths = dlg.filepaths()
        opts = dlg.get_options()
        try:
            if len(paths) > 1:
                roots, stats, warnings = import_arm.import_files(
                    self.backend, paths, opts
                )
                sel = roots if roots else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported {stats['files']} ARM/Rigid files: "
                    f"{stats['meshes']} meshes, {stats['triangles']} tris."
                )
            else:
                root, stats, warnings = import_arm.import_file(
                    self.backend, dlg.filepath(), opts
                )
                sel = [root] if root is not None else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported {stats['container']} '{os.path.basename(dlg.filepath())}': "
                    f"{stats['meshes']} meshes, {stats['triangles']} tris."
                )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (import_arm.ArmImportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Import ARM / Rigid Failed", exc)

    def action_export_arm(self) -> None:
        dlg = ExportArmDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_arm.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self._append_log(
                f"Exported ARM/Rigid '{os.path.basename(dlg.filepath())}': "
                f"{stats['meshes']} meshes, {stats['bytes']} bytes."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (export_arm.ArmExportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Export ARM / Rigid Failed", exc)

    def action_import_vmpf(self) -> None:
        dlg = ImportVmpfDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        paths = dlg.filepaths()
        opts = dlg.get_options()
        try:
            if len(paths) > 1:
                roots, stats, warnings = import_vmpf.import_files(
                    self.backend, paths, opts
                )
                sel = roots if roots else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported {stats['files']} VMPF files: "
                    f"{stats['meshes']} parts, {stats['triangles']} tris."
                )
            else:
                root, stats, warnings = import_vmpf.import_file(
                    self.backend, dlg.filepath(), opts
                )
                sel = [root] if root is not None else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported VMPF '{os.path.basename(dlg.filepath())}': "
                    f"{stats['meshes']} parts, {stats['triangles']} tris."
                )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (import_vmpf.VmpfImportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Import VMPF Failed", exc)

    def action_export_vmpf(self) -> None:
        dlg = ExportVmpfDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_vmpf.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self._append_log(
                f"Exported VMPF '{os.path.basename(dlg.filepath())}': "
                f"{stats['parts']} parts, {stats['bytes']} bytes."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (export_vmpf.VmpfExportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Export VMPF Failed", exc)

    def action_import_vwm(self) -> None:
        dlg = ImportVwmDialog(
            self,
            default_texture_root=self.get_texture_root(),
            **self._dialog_defaults(),
        )
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        paths = dlg.filepaths()
        opts = dlg.get_options()
        try:
            if len(paths) > 1:
                roots, stats, warnings = import_vwm.import_files(
                    self.backend, paths, opts
                )
                sel = roots if roots else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported {stats['files']} VWM unit(s): "
                    f"{stats['lods']} LODs, {stats['meshes']} meshes, {stats['triangles']} tris."
                )
            else:
                root, stats, warnings = import_vwm.import_file(
                    self.backend, dlg.filepath(), opts
                )
                sel = [root] if root is not None else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported VWM '{os.path.basename(dlg.filepath())}': "
                    f"{stats['lods']} LODs, {stats['meshes']} meshes, {stats['triangles']} tris."
                )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (import_vwm.VwmImportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Import VWM Failed", exc)

    def action_export_vwm(self) -> None:
        dlg = ExportVwmDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_vwm.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self._append_log(
                f"Exported VWM '{os.path.basename(dlg.filepath())}': "
                f"{stats['parts']} parts, {stats['attachments']} attachments, {stats['bytes']} bytes."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (export_vwm.VwmExportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Export VWM Failed", exc)

    def action_import_rma(self) -> None:
        dlg = ImportRmaDialog(
            self,
            default_texture_root=self.get_texture_root(),
            **self._dialog_defaults(),
        )
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        paths = dlg.filepaths()
        opts = dlg.get_options()
        try:
            if len(paths) > 1:
                roots, stats, warnings = import_rma.import_files(
                    self.backend, paths, opts
                )
                sel = roots if roots else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported {stats['files']} RMA files: "
                    f"{stats['meshes']} meshes, {stats['bones']} bones, {stats['frames']} max frames."
                )
            else:
                root, stats, warnings = import_rma.import_file(
                    self.backend, dlg.filepath(), opts
                )
                sel = [root] if root is not None else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported RMA '{os.path.basename(dlg.filepath())}': "
                    f"{stats['meshes']} meshes, {stats['bones']} bones, {stats['frames']} frames."
                )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (import_rma.RmaImportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Import RMA Failed", exc)

    def action_export_rma(self) -> None:
        dlg = ExportRmaDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_rma.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self._append_log(
                f"Exported RMA '{os.path.basename(dlg.filepath())}': "
                f"{stats['meshes']} meshes, {stats['frames']} frames, {stats['bytes']} bytes."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (export_rma.RmaExportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Export RMA Failed", exc)

    def action_import_windows_model(self) -> None:
        dlg = ImportWindowsModelDialog(
            self,
            default_texture_root=self.get_texture_root(),
            **self._dialog_defaults(),
        )
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        paths = dlg.filepaths()
        opts = dlg.get_options()
        try:
            if len(paths) > 1:
                roots, stats, warnings = import_windows_model.import_files(
                    self.backend, paths, opts
                )
                sel = roots if roots else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported {stats['files']} Windows Model files: "
                    f"{stats['parts']} parts, {stats['vertices']} verts, "
                    f"{stats['triangles']} tris."
                )
            else:
                root, stats, warnings = import_windows_model.import_file(
                    self.backend, dlg.filepath(), opts
                )
                sel = [root] if root is not None else list(stats.get("nodes", []))
                if sel:
                    self.backend.set_selection(sel)
                self.refresh_from_selection()
                self._append_log(
                    f"Imported Windows Model '{os.path.basename(dlg.filepath())}': "
                    f"{stats['parts']} parts, {stats['vertices']} verts, "
                    f"{stats['triangles']} tris."
                )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (
            import_windows_model.WindowsModelImportError,
            OSError,
            ValueError,
            RuntimeError,
        ) as exc:
            self._report_error("Import Windows Model Failed", exc)

    def action_export_windows_model(self) -> None:
        dlg = ExportWindowsModelDialog(self, **self._dialog_defaults())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_windows_model.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self._append_log(
                f"Exported Windows Model '{os.path.basename(dlg.filepath())}': "
                f"{stats['parts']} parts, {stats['vertices']} verts, {stats['bytes']} bytes."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (
            export_windows_model.WindowsModelExportError,
            OSError,
            ValueError,
            RuntimeError,
        ) as exc:
            self._report_error("Export Windows Model Failed", exc)
