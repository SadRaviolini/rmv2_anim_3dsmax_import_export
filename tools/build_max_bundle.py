"""Build the TotalWarRMV2.bundle Autodesk 3ds Max 2025/2026 AppBundle and zip archive."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_NAME = "TotalWarRMV2.bundle"
ZIP_NAME = "TotalWarRMV2-3dsMax2026.zip"


def _ignore_python_artifacts(_directory: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in {
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
        } or name.endswith((".pyc", ".pyo")):
            ignored.add(name)
    return ignored


def build_bundle(output_dir: Path | str | None = None) -> tuple[Path, Path]:
    """Assemble `<output_dir>/TotalWarRMV2.bundle/` and `<output_dir>/TotalWarRMV2-3dsMax2026.zip`.

    Returns `(bundle_dir, zip_path)`.
    """
    out_root = Path(output_dir) if output_dir is not None else REPO_ROOT / "dist"
    out_root.mkdir(parents=True, exist_ok=True)

    bundle_dir = out_root / BUNDLE_NAME
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)

    contents_dir = bundle_dir / "Contents"
    python_dir = contents_dir / "Python"
    macros_dir = contents_dir / "MacroScripts"
    startup_dir = contents_dir / "Post-Start-Up_Scripts"
    docs_dir = contents_dir / "docs"

    contents_dir.mkdir(parents=True, exist_ok=True)
    macros_dir.mkdir(parents=True, exist_ok=True)
    startup_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    bundle_src = REPO_ROOT / "max_bundle"
    shutil.copy2(bundle_src / "PackageContents.xml", bundle_dir / "PackageContents.xml")
    shutil.copy2(
        bundle_src / "MacroScripts" / "TotalWarRMV2.mcr",
        macros_dir / "TotalWarRMV2.mcr",
    )
    shutil.copy2(
        bundle_src / "Post-Start-Up_Scripts" / "TotalWarRMV2_Startup.ms",
        startup_dir / "TotalWarRMV2_Startup.ms",
    )
    shutil.copy2(REPO_ROOT / "docs" / "MAX_2026_GUIDE.md", docs_dir / "MAX_2026_GUIDE.md")

    for pkg in ("tw_formats", "max_rmv2"):
        shutil.copytree(
            REPO_ROOT / pkg,
            python_dir / pkg,
            ignore=_ignore_python_artifacts,
        )

    zip_path = out_root / ZIP_NAME
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(out_root)
                zf.write(file_path, arcname=arcname.as_posix())

    return bundle_dir, zip_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build TotalWarRMV2.bundle and zip archive for 3ds Max 2026."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Destination directory for TotalWarRMV2.bundle and zip (default: ./dist)",
    )
    args = parser.parse_args(argv)
    bundle_dir, zip_path = build_bundle(args.output_dir)
    print(f"Built bundle: {bundle_dir}")
    print(f"Built archive: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
