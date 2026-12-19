"""Total War model and animation importer/exporter for Autodesk 3ds Max 2026."""

from __future__ import annotations

__version__ = "0.2.0"

from . import (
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
    max_backend,
    mesh_build,
    metadata,
    scene_layout,
    skeleton,
)

__all__ = [
    "__version__",
    "capabilities",
    "export_anim",
    "export_arm",
    "export_rma",
    "export_rmv2",
    "export_vmpf",
    "export_vwm",
    "export_windows_model",
    "import_anim",
    "import_arm",
    "import_rma",
    "import_rmv2",
    "import_vmpf",
    "import_vwm",
    "import_windows_model",
    "materials",
    "math3d",
    "max_backend",
    "mesh_build",
    "metadata",
    "scene_layout",
    "skeleton",
]
