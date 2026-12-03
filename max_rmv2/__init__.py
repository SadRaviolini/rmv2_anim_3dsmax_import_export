"""Total War .rigid_model_v2 (v5-8) and .anim (v4-8) importer/exporter for
Autodesk 3ds Max 2026.
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import (
    export_anim,
    export_rmv2,
    import_anim,
    import_rmv2,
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
    "export_anim",
    "export_rmv2",
    "import_anim",
    "import_rmv2",
    "materials",
    "math3d",
    "max_backend",
    "mesh_build",
    "metadata",
    "scene_layout",
    "skeleton",
]
