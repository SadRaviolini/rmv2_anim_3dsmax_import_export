"""Dockable PySide6 panel for Total War RMV2 & Anim editing in 3ds Max 2026."""

from __future__ import annotations

import os
from typing import Any

from PySide6 import QtCore, QtWidgets

from .. import (
    export_anim,
    export_rmv2,
    import_anim,
    import_rmv2,
    materials,
    metadata,
    scene_layout,
    skeleton,
)
from ..max_backend import MaxSceneBackend, get_default_backend
from .dialogs import (
    ExportAnimDialog,
    ExportRmv2Dialog,
    ImportAnimDialog,
    ImportRmv2Dialog,
    check_runtime_dependencies,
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
        super().__init__("Total War RMV2 / Anim", parent)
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

        container = QtWidgets.QWidget(self)
        root_layout = QtWidgets.QVBoxLayout(container)
        root_layout.setContentsMargins(6, 6, 6, 6)

        # Header / selection sync bar
        top_bar = QtWidgets.QHBoxLayout()
        self.selection_label = QtWidgets.QLabel("Selection: (none)", container)
        self.refresh_btn = QtWidgets.QPushButton("Refresh Selection", container)
        self.refresh_btn.clicked.connect(self.refresh_from_selection)
        top_bar.addWidget(self.selection_label, 1)
        top_bar.addWidget(self.refresh_btn)
        root_layout.addLayout(top_bar)

        self.tabs = QtWidgets.QTabWidget(container)
        self.tabs.addTab(self._build_io_tab(), "Import / Export")
        self.tabs.addTab(self._build_model_tab(), "Model && LODs")
        self.tabs.addTab(self._build_mesh_tab(), "Mesh && Textures")
        self.tabs.addTab(self._build_skeleton_tab(), "Skeleton && Settings")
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

    def _load_preferences(self) -> None:
        self._syncing = True
        try:
            self.pref_texture_root_edit.setText(self.get_texture_root())
            self.pref_default_scale_spin.setValue(self.get_default_scale())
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
        self._qsettings.sync()

    # ------------------------------------------------------------------
    # Tab builders
    # ------------------------------------------------------------------

    def _build_io_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)

        model_box = QtWidgets.QGroupBox("Models (.rigid_model_v2, v5-v8)", page)
        m_lay = QtWidgets.QVBoxLayout(model_box)
        self.btn_import_rmv2 = QtWidgets.QPushButton("Import .rigid_model_v2...", page)
        self.btn_export_rmv2 = QtWidgets.QPushButton("Export .rigid_model_v2...", page)
        self.btn_batch_export = QtWidgets.QPushButton(
            "Batch Export All Scene Roots...", page
        )
        self.btn_import_rmv2.clicked.connect(self.action_import_rmv2)
        self.btn_export_rmv2.clicked.connect(self.action_export_rmv2)
        self.btn_batch_export.clicked.connect(self.action_batch_export_rmv2)
        m_lay.addWidget(self.btn_import_rmv2)
        m_lay.addWidget(self.btn_export_rmv2)
        m_lay.addWidget(self.btn_batch_export)
        layout.addWidget(model_box)

        anim_box = QtWidgets.QGroupBox("Skeletons && Animations (.anim, v4-v8)", page)
        a_lay = QtWidgets.QVBoxLayout(anim_box)
        self.btn_import_anim = QtWidgets.QPushButton("Import .anim...", page)
        self.btn_export_anim = QtWidgets.QPushButton("Export .anim...", page)
        self.btn_import_anim.clicked.connect(self.action_import_anim)
        self.btn_export_anim.clicked.connect(self.action_export_anim)
        a_lay.addWidget(self.btn_import_anim)
        a_lay.addWidget(self.btn_export_anim)
        layout.addWidget(anim_box)

        self.io_log = QtWidgets.QPlainTextEdit(page)
        self.io_log.setReadOnly(True)
        self.io_log.setPlaceholderText("Import / export summary and warnings appear here.")
        layout.addWidget(self.io_log, 1)
        return page

    def _build_model_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_new_root = QtWidgets.QPushButton("New RMV2 Root", page)
        self.btn_new_lod = QtWidgets.QPushButton("Add LOD Dummy", page)
        self.btn_isolate_lod = QtWidgets.QPushButton("Show Only Best LOD", page)
        self.btn_new_root.clicked.connect(self.action_new_root)
        self.btn_new_lod.clicked.connect(self.action_new_lod)
        self.btn_isolate_lod.clicked.connect(self.action_isolate_best_lod)
        btn_row.addWidget(self.btn_new_root)
        btn_row.addWidget(self.btn_new_lod)
        btn_row.addWidget(self.btn_isolate_lod)
        layout.addLayout(btn_row)

        form = QtWidgets.QFormLayout()
        self.root_name_label = QtWidgets.QLabel("(none)", page)
        form.addRow("Active Root:", self.root_name_label)

        self.root_version_combo = QtWidgets.QComboBox(page)
        for ver in metadata.RMV2_VERSIONS:
            self.root_version_combo.addItem(f"Version {ver}", ver)
        self.root_version_combo.currentIndexChanged.connect(self._on_root_edited)
        form.addRow("RMV2 Version:", self.root_version_combo)

        self.root_skel_edit = QtWidgets.QLineEdit(page)
        self.root_skel_edit.editingFinished.connect(self._on_root_edited)
        form.addRow("Skeleton Name:", self.root_skel_edit)

        self.root_ap_count_label = QtWidgets.QLabel("0", page)
        form.addRow("Attachment Points:", self.root_ap_count_label)
        layout.addLayout(form)

        layout.addWidget(QtWidgets.QLabel("LODs under Active Root:", page))
        self.lod_table = QtWidgets.QTableWidget(0, 4, page)
        self.lod_table.setHorizontalHeaderLabels(
            ["LOD", "Level", "Camera Dist", "Quality"]
        )
        self.lod_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.lod_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.lod_table.itemChanged.connect(self._on_lod_item_changed)
        layout.addWidget(self.lod_table, 1)
        return page

    def _build_mesh_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(inner)

        form = QtWidgets.QFormLayout()
        self.mesh_node_label = QtWidgets.QLabel("(no mesh selected)", inner)
        form.addRow("Selected Mesh:", self.mesh_node_label)

        self.mesh_model_name_edit = QtWidgets.QLineEdit(inner)
        self.mesh_model_name_edit.editingFinished.connect(self._on_mesh_edited)
        form.addRow("Model Name:", self.mesh_model_name_edit)

        self.mesh_vfmt_combo = QtWidgets.QComboBox(inner)
        for key, label, tip in metadata.VERTEX_FORMAT_ITEMS:
            idx = self.mesh_vfmt_combo.count()
            self.mesh_vfmt_combo.addItem(label, key)
            self.mesh_vfmt_combo.setItemData(idx, tip, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.mesh_vfmt_combo.currentIndexChanged.connect(self._on_mesh_edited)
        form.addRow("Vertex Format:", self.mesh_vfmt_combo)

        self.mesh_mat_id_combo = QtWidgets.QComboBox(inner)
        for key, label, tip in metadata.MATERIAL_ID_ITEMS:
            idx = self.mesh_mat_id_combo.count()
            self.mesh_mat_id_combo.addItem(label, key)
            self.mesh_mat_id_combo.setItemData(
                idx, tip, QtCore.Qt.ItemDataRole.ToolTipRole
            )
        self.mesh_mat_id_combo.currentIndexChanged.connect(self._on_mesh_edited)
        form.addRow("Material ID:", self.mesh_mat_id_combo)

        self.mesh_mat_raw_spin = QtWidgets.QSpinBox(inner)
        self.mesh_mat_raw_spin.setRange(0, 65535)
        self.mesh_mat_raw_spin.valueChanged.connect(self._on_mesh_edited)
        form.addRow("Raw Material ID:", self.mesh_mat_raw_spin)

        self.mesh_alpha_combo = QtWidgets.QComboBox(inner)
        for key, label, _ in metadata.ALPHA_MODE_ITEMS:
            self.mesh_alpha_combo.addItem(label, key)
        self.mesh_alpha_combo.currentIndexChanged.connect(self._on_mesh_edited)
        form.addRow("Alpha Mode:", self.mesh_alpha_combo)

        self.mesh_shader_edit = QtWidgets.QLineEdit(inner)
        self.mesh_shader_edit.editingFinished.connect(self._on_mesh_edited)
        form.addRow("Shader Name:", self.mesh_shader_edit)

        self.mesh_tex_dir_edit = QtWidgets.QLineEdit(inner)
        self.mesh_tex_dir_edit.editingFinished.connect(self._on_mesh_edited)
        form.addRow("Texture Directory:", self.mesh_tex_dir_edit)

        self.mesh_matrix_idx_spin = QtWidgets.QSpinBox(inner)
        self.mesh_matrix_idx_spin.setRange(-1, 65535)
        self.mesh_matrix_idx_spin.valueChanged.connect(self._on_mesh_edited)
        form.addRow("Matrix Index:", self.mesh_matrix_idx_spin)

        self.mesh_parent_matrix_idx_spin = QtWidgets.QSpinBox(inner)
        self.mesh_parent_matrix_idx_spin.setRange(-1, 65535)
        self.mesh_parent_matrix_idx_spin.valueChanged.connect(self._on_mesh_edited)
        form.addRow("Parent Matrix Index:", self.mesh_parent_matrix_idx_spin)

        layout.addLayout(form)

        tex_header = QtWidgets.QHBoxLayout()
        tex_header.addWidget(QtWidgets.QLabel("RMV2 Texture Slots:", inner), 1)
        self.btn_tex_add = QtWidgets.QPushButton("Add", inner)
        self.btn_tex_remove = QtWidgets.QPushButton("Remove", inner)
        self.btn_tex_defaults = QtWidgets.QPushButton("Defaults", inner)
        self.btn_tex_preview = QtWidgets.QPushButton("Rebuild Preview", inner)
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
        layout.addLayout(tex_header)

        self.tex_table = QtWidgets.QTableWidget(0, 3, inner)
        self.tex_table.setHorizontalHeaderLabels(["Type", "Raw ID", "Pack Path"])
        self.tex_table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.Stretch
        )
        self.tex_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.tex_table.itemChanged.connect(self._on_texture_item_changed)
        layout.addWidget(self.tex_table, 1)

        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    def _build_skeleton_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(page)

        skel_box = QtWidgets.QGroupBox("Active Skeleton (.anim metadata)", page)
        sform = QtWidgets.QFormLayout(skel_box)
        self.skel_node_label = QtWidgets.QLabel("(none)", page)
        sform.addRow("Skeleton Node:", self.skel_node_label)

        self.skel_name_edit = QtWidgets.QLineEdit(page)
        self.skel_name_edit.editingFinished.connect(self._on_skeleton_edited)
        sform.addRow("Skeleton Name:", self.skel_name_edit)

        self.skel_anim_ver_combo = QtWidgets.QComboBox(page)
        for ver in metadata.ANIM_VERSIONS:
            self.skel_anim_ver_combo.addItem(f"Version {ver}", ver)
        self.skel_anim_ver_combo.currentIndexChanged.connect(self._on_skeleton_edited)
        sform.addRow("Anim Version:", self.skel_anim_ver_combo)

        self.skel_fps_spin = QtWidgets.QDoubleSpinBox(page)
        self.skel_fps_spin.setRange(1.0, 240.0)
        self.skel_fps_spin.setValue(20.0)
        self.skel_fps_spin.valueChanged.connect(self._on_skeleton_edited)
        sform.addRow("Anim FPS:", self.skel_fps_spin)

        self.skel_flags_edit = QtWidgets.QLineEdit(page)
        self.skel_flags_edit.setPlaceholderText("Comma-separated v7+ bone flags")
        self.skel_flags_edit.editingFinished.connect(self._on_skeleton_edited)
        sform.addRow("Anim Flags:", self.skel_flags_edit)

        self.skel_bone_count_label = QtWidgets.QLabel("0", page)
        sform.addRow("Bones:", self.skel_bone_count_label)
        layout.addWidget(skel_box)

        pref_box = QtWidgets.QGroupBox("Tool Settings (persisted via QSettings)", page)
        pform = QtWidgets.QFormLayout(pref_box)

        tex_row = QtWidgets.QHBoxLayout()
        self.pref_texture_root_edit = QtWidgets.QLineEdit(page)
        self.pref_texture_root_edit.editingFinished.connect(self._save_preferences)
        self.pref_texture_root_btn = QtWidgets.QPushButton("Browse...", page)
        self.pref_texture_root_btn.clicked.connect(self._browse_pref_texture_root)
        tex_row.addWidget(self.pref_texture_root_edit, 1)
        tex_row.addWidget(self.pref_texture_root_btn)
        pform.addRow("Texture Root Dir:", tex_row)

        self.pref_default_scale_spin = QtWidgets.QDoubleSpinBox(page)
        self.pref_default_scale_spin.setRange(0.001, 1000.0)
        self.pref_default_scale_spin.setDecimals(4)
        self.pref_default_scale_spin.setSingleStep(0.1)
        self.pref_default_scale_spin.valueChanged.connect(self._save_preferences)
        pform.addRow("Default Scale:", self.pref_default_scale_spin)
        layout.addWidget(pref_box)

        dep_box = QtWidgets.QGroupBox("Runtime Diagnostics", page)
        d_lay = QtWidgets.QVBoxLayout(dep_box)
        ok, msgs = check_runtime_dependencies()
        status = "OK" if ok else "MISSING DEPENDENCIES"
        self.diag_label = QtWidgets.QLabel(f"{status}: " + ", ".join(msgs), page)
        self.diag_label.setWordWrap(True)
        d_lay.addWidget(self.diag_label)
        layout.addWidget(dep_box)

        layout.addStretch(1)
        return page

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
            self._populate_root_widgets()
            self._populate_mesh_widgets()
            self._populate_skeleton_widgets()
        finally:
            self._syncing = False

    def _populate_root_widgets(self) -> None:
        backend = self.backend
        root = self._current_root
        enabled = root is not None
        self.root_version_combo.setEnabled(enabled)
        self.root_skel_edit.setEnabled(enabled)
        self.btn_new_lod.setEnabled(enabled)
        self.lod_table.setEnabled(enabled)
        self.lod_table.setRowCount(0)
        self._lod_nodes = []

        if root is None:
            self.root_name_label.setText("(none)")
            self.root_skel_edit.setText("")
            self.root_ap_count_label.setText("0")
            return

        self.root_name_label.setText(backend.get_node_name(root))
        rs = metadata.read_root_settings(backend, root) or metadata.RootSettings()
        v_idx = self.root_version_combo.findData(
            rs.version, QtCore.Qt.ItemDataRole.UserRole
        )
        if v_idx >= 0:
            self.root_version_combo.setCurrentIndex(v_idx)
        self.root_skel_edit.setText(rs.skeleton_name)
        self.root_ap_count_label.setText(str(len(rs.attach_points)))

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

    def _populate_mesh_widgets(self) -> None:
        backend = self.backend
        node = self._current_mesh
        enabled = node is not None
        for w in (
            self.mesh_model_name_edit,
            self.mesh_vfmt_combo,
            self.mesh_mat_id_combo,
            self.mesh_mat_raw_spin,
            self.mesh_alpha_combo,
            self.mesh_shader_edit,
            self.mesh_tex_dir_edit,
            self.mesh_matrix_idx_spin,
            self.mesh_parent_matrix_idx_spin,
            self.tex_table,
            self.btn_tex_add,
            self.btn_tex_remove,
            self.btn_tex_defaults,
            self.btn_tex_preview,
        ):
            w.setEnabled(enabled)

        self.tex_table.setRowCount(0)
        if node is None:
            self.mesh_node_label.setText("(no mesh selected)")
            self.mesh_model_name_edit.setText("")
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
        self.mesh_mat_raw_spin.setEnabled(ms.material_id == "OTHER")

        a_idx = self.mesh_alpha_combo.findData(
            ms.alpha_mode, QtCore.Qt.ItemDataRole.UserRole
        )
        if a_idx >= 0:
            self.mesh_alpha_combo.setCurrentIndex(a_idx)

        self.mesh_shader_edit.setText(ms.shader_name)
        self.mesh_tex_dir_edit.setText(ms.texture_directory)
        self.mesh_matrix_idx_spin.setValue(int(ms.matrix_index))
        self.mesh_parent_matrix_idx_spin.setValue(int(ms.parent_matrix_index))

        for row, slot in enumerate(ms.textures):
            self.tex_table.insertRow(row)
            combo = QtWidgets.QComboBox(self.tex_table)
            for key, label, _ in metadata.TEXTURE_TYPE_ITEMS:
                combo.addItem(label, key)
            c_idx = combo.findData(slot.texture_type, QtCore.Qt.ItemDataRole.UserRole)
            if c_idx >= 0:
                combo.setCurrentIndex(c_idx)
            combo.currentIndexChanged.connect(self._on_texture_combo_changed)
            self.tex_table.setCellWidget(row, 0, combo)
            raw_item = QtWidgets.QTableWidgetItem(str(slot.type_as_int()))
            path_item = QtWidgets.QTableWidgetItem(slot.path)
            self.tex_table.setItem(row, 1, raw_item)
            self.tex_table.setItem(row, 2, path_item)

    def _populate_skeleton_widgets(self) -> None:
        backend = self.backend
        skel = self._current_skel
        enabled = skel is not None
        for w in (
            self.skel_name_edit,
            self.skel_anim_ver_combo,
            self.skel_fps_spin,
            self.skel_flags_edit,
        ):
            w.setEnabled(enabled)

        if skel is None:
            self.skel_node_label.setText("(none)")
            self.skel_name_edit.setText("")
            self.skel_flags_edit.setText("")
            self.skel_bone_count_label.setText("0")
            return

        self.skel_node_label.setText(backend.get_node_name(skel))
        ss = metadata.read_skeleton_settings(backend, skel) or metadata.SkeletonSettings()
        self.skel_name_edit.setText(ss.skeleton_name)
        v_idx = self.skel_anim_ver_combo.findData(
            ss.anim_version, QtCore.Qt.ItemDataRole.UserRole
        )
        if v_idx >= 0:
            self.skel_anim_ver_combo.setCurrentIndex(v_idx)
        self.skel_fps_spin.setValue(float(ss.anim_fps or 20.0))
        self.skel_flags_edit.setText(ss.flags)
        self.skel_bone_count_label.setText(
            str(len(skeleton.collect_skeleton_bones(backend, skel)))
        )

    # ------------------------------------------------------------------
    # Property writers
    # ------------------------------------------------------------------

    def _on_root_edited(self) -> None:
        if self._syncing or self._current_root is None:
            return
        rs = (
            metadata.read_root_settings(self.backend, self._current_root)
            or metadata.RootSettings()
        )
        ver = self.root_version_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
        if ver is not None:
            rs.version = int(ver)
        rs.skeleton_name = self.root_skel_edit.text().strip()
        metadata.write_root_settings(self.backend, self._current_root, rs)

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
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        ms.model_name = self.mesh_model_name_edit.text().strip()
        ms.vertex_format = str(
            self.mesh_vfmt_combo.currentData(QtCore.Qt.ItemDataRole.UserRole) or "AUTO"
        )
        ms.material_id = str(
            self.mesh_mat_id_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
            or "AUTO"
        )
        ms.material_id_raw = int(self.mesh_mat_raw_spin.value())
        self.mesh_mat_raw_spin.setEnabled(ms.material_id == "OTHER")
        ms.alpha_mode = str(
            self.mesh_alpha_combo.currentData(QtCore.Qt.ItemDataRole.UserRole)
            or "OPAQUE"
        )
        ms.shader_name = self.mesh_shader_edit.text().strip()
        ms.texture_directory = self.mesh_tex_dir_edit.text().strip()
        ms.matrix_index = int(self.mesh_matrix_idx_spin.value())
        ms.parent_matrix_index = int(self.mesh_parent_matrix_idx_spin.value())
        metadata.write_mesh_settings(self.backend, self._current_mesh, ms)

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
        # Keep Raw ID column synchronized when standard enum selected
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
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        ms.textures_initialized = False
        metadata.ensure_default_textures(ms)
        metadata.write_mesh_settings(self.backend, self._current_mesh, ms)
        self.refresh_from_selection()

    def _on_rebuild_material_preview(self) -> None:
        if self._current_mesh is None:
            return
        ms = metadata.read_mesh_settings(self.backend, self._current_mesh)
        mat = materials.build_material(
            backend=self.backend,
            name=ms.model_name or self.backend.get_node_name(self._current_mesh),
            textures=[(s.type_as_int(), s.path) for s in ms.textures],
            alpha_mode=ms.alpha_mode,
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

    def action_new_root(self) -> None:
        existing = scene_layout.find_all_roots(self.backend)
        name = f"rmv2_model_{len(existing)}"
        root = scene_layout.new_root(self.backend, name)
        lod0 = scene_layout.new_lod(
            self.backend, root, f"{name}_lod0", level=0, camera_distance=100.0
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
        lod_node = scene_layout.new_lod(
            self.backend,
            self._current_root,
            f"{root_name}_lod{next_level}",
            level=next_level,
            camera_distance=metadata.default_camera_distance(next_level),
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
            default_scale=self.get_default_scale(),
            default_texture_root=self.get_texture_root(),
        )
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            root, stats, warnings = import_rmv2.import_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self.backend.set_selection([root])
            self.refresh_from_selection()
            self._append_log(
                f"Imported RMV2 '{os.path.basename(dlg.filepath())}': "
                f"{stats['lods']} LODs, {stats['meshes']} meshes, {stats['triangles']} tris."
            )
            for w in warnings:
                self._append_log(f"  [warn] {w}")
        except (import_rmv2.Rmv2ImportError, OSError, ValueError, RuntimeError) as exc:
            self._report_error("Import RMV2 Failed", exc)

    def action_export_rmv2(self) -> None:
        dlg = ExportRmv2Dialog(self, default_scale=self.get_default_scale())
        if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        try:
            stats, warnings = export_rmv2.export_file(
                self.backend, dlg.filepath(), dlg.get_options()
            )
            self._append_log(
                f"Exported RMV2 '{os.path.basename(dlg.filepath())}': "
                f"{stats['lods']} LODs, {stats['meshes']} meshes, {stats['bytes']} bytes."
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
                self.backend, directory, {"global_scale": self.get_default_scale()}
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
        dlg = ImportAnimDialog(self, default_scale=self.get_default_scale())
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
        dlg = ExportAnimDialog(
            self, backend=self.backend, default_scale=self.get_default_scale()
        )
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
