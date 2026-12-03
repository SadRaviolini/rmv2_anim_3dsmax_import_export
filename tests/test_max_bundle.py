"""Tests for the 3ds Max 2026 AppBundle layout, PackageContents.xml, and zip build."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from tools.build_max_bundle import BUNDLE_NAME, build_bundle

_GUID_RE = re.compile(
    r"^\{[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\}$"
)


def test_build_bundle_structure_and_manifest(tmp_path: Path) -> None:
    bundle_dir, zip_path = build_bundle(tmp_path)

    assert bundle_dir.is_dir()
    assert bundle_dir.name == BUNDLE_NAME
    assert zip_path.is_file()

    manifest = bundle_dir / "PackageContents.xml"
    assert manifest.is_file()

    tree = ET.parse(manifest)
    root = tree.getroot()
    assert root.tag == "ApplicationPackage"
    assert root.attrib["AutodeskProduct"] == "3ds Max"
    assert _GUID_RE.match(root.attrib["ProductCode"])
    assert _GUID_RE.match(root.attrib["UpgradeCode"])

    company = root.find("CompanyDetails")
    assert company is not None
    assert company.attrib.get("Name")

    req = root.find("RuntimeRequirements")
    assert req is not None
    assert req.attrib["Platform"] == "3ds Max"
    assert req.attrib["SeriesMin"] == "2025"
    assert req.attrib["SeriesMax"] == "2026"

    help_rel = root.attrib.get("HelpFile", "")
    assert help_rel
    assert (bundle_dir / help_rel).is_file()

    entries = root.findall(".//ComponentEntry")
    assert len(entries) >= 2
    for entry in entries:
        mod_rel = entry.attrib["ModuleName"]
        assert (bundle_dir / mod_rel).is_file(), f"Missing component: {mod_rel}"

    mcr_text = (
        bundle_dir / "Contents" / "MacroScripts" / "TotalWarRMV2.mcr"
    ).read_text(encoding="utf-8")
    for macro in (
        "TW_OpenPanel",
        "TW_ImportRMV2",
        "TW_ExportRMV2",
        "TW_ImportAnim",
        "TW_ExportAnim",
    ):
        assert f"macroScript {macro}" in mcr_text

    startup_ms = (
        bundle_dir / "Contents" / "Post-Start-Up_Scripts" / "TotalWarRMV2_Startup.ms"
    ).read_text(encoding="utf-8")
    assert "#cuiRegisterMenus" in startup_ms
    assert "global TotalWarRMV2_RegisterMenus" in startup_ms
    assert "global TotalWarRMV2_EnsurePythonPath" in startup_ms
    assert "global fn " not in startup_ms
    assert "return()" not in startup_ms


def test_bundle_python_importable_isolated(tmp_path: Path) -> None:
    bundle_dir, zip_path = build_bundle(tmp_path)
    py_dir = bundle_dir / "Contents" / "Python"
    assert (py_dir / "tw_formats" / "__init__.py").is_file()
    assert (py_dir / "max_rmv2" / "__init__.py").is_file()
    assert not list(py_dir.rglob("*.pyc"))

    env = dict(os.environ)
    env["PYTHONPATH"] = str(py_dir)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(py_dir)!r}); "
                "import tw_formats, max_rmv2, max_rmv2.startup; "
                "ok, _ = max_rmv2.startup.check_runtime_dependencies(); "
                "assert ok"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    assert f"{BUNDLE_NAME}/PackageContents.xml" in names
    assert f"{BUNDLE_NAME}/Contents/MacroScripts/TotalWarRMV2.mcr" in names
    assert (
        f"{BUNDLE_NAME}/Contents/Post-Start-Up_Scripts/TotalWarRMV2_Startup.ms"
        in names
    )
    assert f"{BUNDLE_NAME}/Contents/docs/MAX_2026_GUIDE.md" in names
    assert f"{BUNDLE_NAME}/Contents/Python/max_rmv2/startup.py" in names
    assert f"{BUNDLE_NAME}/Contents/Python/tw_formats/rmv2_format.py" in names
