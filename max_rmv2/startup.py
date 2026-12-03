"""3ds Max entry points and singleton dockable UI management."""

from __future__ import annotations

import logging
from typing import Any

from PySide6 import QtCore, QtWidgets

try:
    import shiboken6
except ImportError:  # pragma: no cover - PySide6 ships shiboken6
    shiboken6 = None  # type: ignore[assignment]

from . import export_anim, export_rmv2, import_anim, import_rmv2
from .max_backend import MaxSceneBackend, get_default_backend
from .ui.dialogs import (
    ExportAnimDialog,
    ExportRmv2Dialog,
    ImportAnimDialog,
    ImportRmv2Dialog,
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


def _read_defaults(qsettings: QtCore.QSettings | None = None) -> tuple[float, str]:
    qs = qsettings or _default_qsettings()
    try:
        scale = float(qs.value("default_scale", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    tex_root = str(qs.value("texture_root", "") or "")
    return scale, tex_root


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
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.rigid_model_v2` dialog and run the importer if accepted."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, tex_root = _read_defaults()
    dlg = ImportRmv2Dialog(
        host, default_scale=scale, default_texture_root=tex_root
    )
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    result = import_rmv2.import_file(active_backend, dlg.filepath(), dlg.get_options())
    _notify_selection_changed()
    return result


def run_export_rmv2(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Open the Export `.rigid_model_v2` dialog and run the exporter if accepted."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _ = _read_defaults()
    dlg = ExportRmv2Dialog(host, default_scale=scale)
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_rmv2.export_file(active_backend, dlg.filepath(), dlg.get_options())


def run_import_anim(
    backend: MaxSceneBackend | None = None,
    parent: QtWidgets.QWidget | None = None,
) -> tuple[Any, dict[str, Any], list[str]] | None:
    """Open the Import `.anim` dialog and run the importer if accepted."""
    active_backend = backend or get_default_backend()
    host = parent if parent is not None else _get_max_main_window()
    scale, _ = _read_defaults()
    dlg = ImportAnimDialog(host, default_scale=scale)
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
    scale, _ = _read_defaults()
    dlg = ExportAnimDialog(host, backend=active_backend, default_scale=scale)
    if dlg.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
        return None
    return export_anim.export_file(active_backend, dlg.filepath(), dlg.get_options())
