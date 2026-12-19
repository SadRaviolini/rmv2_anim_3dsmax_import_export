"""3ds Max entry points and singleton dockable UI management."""

from __future__ import annotations

import logging
from typing import Any

from PySide6 import QtCore, QtWidgets

try:
    import shiboken6
except ImportError:  # pragma: no cover - PySide6 ships shiboken6
    shiboken6 = None  # type: ignore[assignment]

from . import (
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
)
from .max_backend import MaxSceneBackend, get_default_backend
from .ui.dialogs import (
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
    check_runtime_dependencies,
)
from .ui.main_panel import TotalWarDockWidget

_LOG = logging.getLogger(__name__)
_DOCK_INSTANCE: TotalWarDockWidget | None = None
_SELECTION_CALLBACK_ID = "TotalWarRMV2SelectionSync"


def _is_qt_valid(obj: Any) -> bool:
    if obj is None:
        return False
    if shiboken6 is not None:
        try:
            return bool(shiboken6.isValid(obj))
        except (RuntimeError, TypeError, AttributeError):
            return False
    return True


def _get_max_main_window() -> QtWidgets.QMainWindow | None:
    """Return 3ds Max's QMainWindow when running inside Max, else None."""
    try:
        import qtmax  # type: ignore[import-not-found]

        win = qtmax.GetQMaxMainWindow()
        if isinstance(win, QtWidgets.QMainWindow):
            return win
        return win  # pragma: no cover - 3ds Max runtime wrapper
    except ImportError:
        return None


def _default_qsettings() -> QtCore.QSettings:
    return QtCore.QSettings("SadRaviolini", "TotalWarRMV2Max2026")


def _read_defaults(
    qsettings: QtCore.QSettings | None = None,
) -> tuple[float, str, bool]:
    qs = qsettings or _default_qsettings()
    try:
        scale = float(qs.value("default_scale", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    tex_root = str(qs.value("texture_root", "") or "")
    raw_auto = qs.value("auto_unit_scale", True)
    if isinstance(raw_auto, bool):
        auto_units = raw_auto
    elif isinstance(raw_auto, str):
        auto_units = raw_auto.strip().lower() not in ("0", "false", "no", "off")
    else:
        auto_units = bool(raw_auto)
    return scale, tex_root, auto_units


def _register_selection_callback() -> None:
    """Subscribe the dock panel to 3ds Max `#selectionSetChanged` when inside Max."""
    try:
        from pymxs import runtime as rt  # type: ignore[import-not-found]

        rt.callbacks.removeScripts(id=rt.name(_SELECTION_CALLBACK_ID))
        rt.callbacks.addScript(
            rt.name("selectionSetChanged"),
            (
                'python.execute "'
                "import max_rmv2.startup; "
                'max_rmv2.startup._notify_selection_changed()"'
            ),
            id=rt.name(_SELECTION_CALLBACK_ID),
        )
    except (ImportError, RuntimeError, AttributeError) as exc:
        _LOG.debug("Selection callback unavailable outside 3ds Max: %s", exc)


def _notify_selection_changed() -> None:
    if _is_qt_valid(_DOCK_INSTANCE):
        assert _DOCK_INSTANCE is not None
        _DOCK_INSTANCE.refresh_from_selection()


def open_tool_panel(
    parent: QtWidgets.QWidget | None = None,
    *,
    backend: MaxSceneBackend | None = None,
    qsettings: QtCore.QSettings | None = None,
    interactive: bool = True,
) -> TotalWarDockWidget:
    """Open or focus the singleton dockable Total War RMV2/Anim panel."""
    global _DOCK_INSTANCE

    ok, msgs = check_runtime_dependencies()
    if not ok:
        raise RuntimeError("Missing runtime dependencies: " + "; ".join(msgs))

    host_win = parent if parent is not None else _get_max_main_window()

    dock: TotalWarDockWidget | None = None
    if isinstance(host_win, QtWidgets.QMainWindow):
        existing = host_win.findChild(QtWidgets.QDockWidget, "TotalWarRMV2Dock")
        if isinstance(existing, TotalWarDockWidget) and _is_qt_valid(existing):
            dock = existing
    if (
        dock is None
        and _is_qt_valid(_DOCK_INSTANCE)
        and (host_win is None or _DOCK_INSTANCE.parent() is host_win)  # type: ignore[union-attr]
    ):
        dock = _DOCK_INSTANCE

    if dock is None:
        dock = TotalWarDockWidget(
            parent=host_win,
            backend=backend,
            qsettings=qsettings,
            interactive=interactive,
        )
        if isinstance(host_win, QtWidgets.QMainWindow):
            host_win.addDockWidget(
                QtCore.Qt.DockWidgetArea.RightDockWidgetArea, dock
            )
        else:
            dock.setFloating(True)
        _register_selection_callback()
    else:
        if backend is not None:
            dock.backend = backend
        else:
            dock.refresh_from_selection()

    _DOCK_INSTANCE = dock
    dock.show()
    dock.raise_()
    dock.activateWindow()
    return dock


def run_import_rmv2(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
    *,
    qsettings: QtCore.QSettings | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.rigid_model_v2` dialog and run the importer if accepted."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    qs = qsettings or _default_qsettings()
    scale, tex_root, auto_units = _read_defaults(qs)
    dlg = ImportRmv2Dialog(
        host,
        backend=active_backend,
        qsettings=qs,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
        default_texture_root=tex_root,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    paths = dlg.filepaths()
    opts = dlg.get_options()
    if len(paths) > 1:
        result: tuple[Any, dict[str, Any], list[str]] = import_rmv2.import_files(
            active_backend, paths, opts
        )
    else:
        result = import_rmv2.import_file(active_backend, dlg.filepath(), opts)
    _notify_selection_changed()
    return result


def run_export_rmv2(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.rigid_model_v2` dialog and run the exporter if accepted."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _, auto_units = _read_defaults()
    dlg = ExportRmv2Dialog(
        host,
        backend=active_backend,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_rmv2.export_file(active_backend, dlg.filepath(), dlg.get_options())


def run_import_anim(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
    *,
    qsettings: QtCore.QSettings | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.anim` dialog and run the importer if accepted."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    qs = qsettings or _default_qsettings()
    scale, _, auto_units = _read_defaults(qs)
    dlg = ImportAnimDialog(
        host,
        backend=active_backend,
        qsettings=qs,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    result = import_anim.import_file(active_backend, dlg.filepath(), dlg.get_options())
    _notify_selection_changed()
    return result


def run_export_anim(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.anim` dialog and run the exporter if accepted."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _, auto_units = _read_defaults()
    dlg = ExportAnimDialog(
        host,
        backend=active_backend,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_anim.export_file(active_backend, dlg.filepath(), dlg.get_options())


def run_import_arm(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
    *,
    qsettings: QtCore.QSettings | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.animatable_rigid_model` / `.rigid_model` dialog and import."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    qs = qsettings or _default_qsettings()
    scale, tex_root, auto_units = _read_defaults(qs)
    dlg = ImportArmDialog(
        host,
        backend=active_backend,
        qsettings=qs,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
        default_texture_root=tex_root,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    result = import_arm.import_file(active_backend, dlg.filepath(), dlg.get_options())
    _notify_selection_changed()
    return result


def run_export_arm(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.animatable_rigid_model` / `.rigid_model` dialog and export."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _, auto_units = _read_defaults()
    dlg = ExportArmDialog(
        host,
        backend=active_backend,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_arm.export_file(active_backend, dlg.filepath(), dlg.get_options())


def run_import_vmpf(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
    *,
    qsettings: QtCore.QSettings | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.variant_part_mesh` dialog and import."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    qs = qsettings or _default_qsettings()
    scale, _, auto_units = _read_defaults(qs)
    dlg = ImportVmpfDialog(
        host,
        backend=active_backend,
        qsettings=qs,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    result = import_vmpf.import_file(active_backend, dlg.filepath(), dlg.get_options())
    _notify_selection_changed()
    return result


def run_export_vmpf(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.variant_part_mesh` dialog and export."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _, auto_units = _read_defaults()
    dlg = ExportVmpfDialog(
        host,
        backend=active_backend,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_vmpf.export_file(active_backend, dlg.filepath(), dlg.get_options())


def run_import_vwm(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
    *,
    qsettings: QtCore.QSettings | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.variant_weighted_mesh` dialog and import."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    qs = qsettings or _default_qsettings()
    scale, tex_root, auto_units = _read_defaults(qs)
    dlg = ImportVwmDialog(
        host,
        backend=active_backend,
        qsettings=qs,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
        default_texture_root=tex_root,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    result = import_vwm.import_file(active_backend, dlg.filepath(), dlg.get_options())
    _notify_selection_changed()
    return result


def run_export_vwm(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.variant_weighted_mesh` dialog and export."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _, auto_units = _read_defaults()
    dlg = ExportVwmDialog(
        host,
        backend=active_backend,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_vwm.export_file(active_backend, dlg.filepath(), dlg.get_options())


def run_import_rma(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
    *,
    qsettings: QtCore.QSettings | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.rigid_model_animation` dialog and import."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    qs = qsettings or _default_qsettings()
    scale, tex_root, auto_units = _read_defaults(qs)
    dlg = ImportRmaDialog(
        host,
        backend=active_backend,
        qsettings=qs,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
        default_texture_root=tex_root,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    result = import_rma.import_file(active_backend, dlg.filepath(), dlg.get_options())
    _notify_selection_changed()
    return result


def run_export_rma(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.rigid_model_animation` dialog and export."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _, auto_units = _read_defaults()
    dlg = ExportRmaDialog(
        host,
        backend=active_backend,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_rma.export_file(active_backend, dlg.filepath(), dlg.get_options())


def run_import_windows_model(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
    *,
    qsettings: QtCore.QSettings | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.windows_model` dialog and import."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    qs = qsettings or _default_qsettings()
    scale, tex_root, auto_units = _read_defaults(qs)
    dlg = ImportWindowsModelDialog(
        host,
        backend=active_backend,
        qsettings=qs,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
        default_texture_root=tex_root,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    paths = dlg.filepaths()
    opts = dlg.get_options()
    if len(paths) > 1:
        result: tuple[Any, dict[str, Any], list[str]] = (
            import_windows_model.import_files(active_backend, paths, opts)
        )
    else:
        result = import_windows_model.import_file(
            active_backend, dlg.filepath(), opts
        )
    _notify_selection_changed()
    return result


def run_export_windows_model(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.windows_model` dialog and export."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _, auto_units = _read_defaults()
    dlg = ExportWindowsModelDialog(
        host,
        backend=active_backend,
        default_scale=scale,
        default_auto_unit_scale=auto_units,
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_windows_model.export_file(
        active_backend, dlg.filepath(), dlg.get_options()
    )


def run_batch_export_rmv2(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> list[tuple[str, dict[str, Any] | None, list[str]]] | None:
    """Prompt for an output folder and batch export every RMV2 Root in the scene."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    directory = QtWidgets.QFileDialog.getExistingDirectory(
        host, "Select Output Directory for Batch Export"
    )
    if not directory:
        return None
    scale, _, auto_units = _read_defaults()
    results, _warnings = export_rmv2.export_batch(
        active_backend,
        directory,
        {"global_scale": scale, "auto_unit_scale": auto_units},
    )
    return results


open_import_arm = run_import_arm
open_export_arm = run_export_arm
open_import_vmpf = run_import_vmpf
open_export_vmpf = run_export_vmpf
open_import_vwm = run_import_vwm
open_export_vwm = run_export_vwm
open_import_rma = run_import_rma
open_export_rma = run_export_rma
open_import_windows_model = run_import_windows_model
open_export_windows_model = run_export_windows_model
