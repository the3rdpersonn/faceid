"""Build an offline Windows ZIP using the active, working Python 3.12 venv."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
FILES = (
    "app.py", "cam_input.py", "identification.py", "main.py", "preprocessing.py", "scan.py",
    "run.py", "check_setup.py", "START.bat", "requirements.txt", "README.md", "EMBEDDING.md",
    "weights/yolo11s-pose_widerface.pt", "weights/w600k_r50.onnx",
)
PYTHON_FILES = ("python.exe", "python3.dll", "python312.dll", "LICENSE.txt")
VC_FILES = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
PYTHON_PATH = ".\nDLLs\nLib\nLib\\site-packages\n..\nimport site\n"


def runtime_files(vc_runtime):
    base = Path(sys.base_prefix)
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    for name in PYTHON_FILES:
        yield f"python/{name}", base / name
    for name in VC_FILES:
        if not (vc_runtime / name).is_file():
            raise FileNotFoundError(f"Missing x64 redistributable DLL: {vc_runtime / name}")
    for source in sorted(vc_runtime.glob("*.dll")):
        yield f"python/{source.name}", source
    for prefix, folder in (("Lib", base / "Lib"), ("DLLs", base / "DLLs"),
                           ("tcl", base / "tcl"), ("Lib/site-packages", site_packages)):
        for source in sorted(folder.rglob("*")):
            relative = source.relative_to(folder)
            if "__pycache__" in relative.parts or source.suffix in (".pyc", ".pyo"):
                continue
            if prefix == "Lib" and relative.parts[0] in ("site-packages", "ensurepip"):
                continue
            if source.is_file():
                yield f"python/{prefix}/{relative.as_posix()}", source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vc-runtime", type=Path, required=True,
                        help="Visual Studio x64 Microsoft.VC143.CRT redistributable folder")
    args = parser.parse_args()
    if (sys.platform != "win32" or platform.machine() != "AMD64"
            or sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix):
        parser.error("Run this with the project's .venv Python 3.12 on x64 Windows.")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    entries = [(name, ROOT / name) for name in FILES]
    entries.extend(runtime_files(args.vc_runtime))
    for name, source in entries:
        if not source.is_file():
            raise FileNotFoundError(f"Required package file missing: {name}")
    output = ROOT / "dist" / "FaceTest-Windows.zip"
    output.parent.mkdir(exist_ok=True)
    pending = output.with_suffix(".zip.part")
    manifest = {}
    try:
        with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for name, source in entries:
                with source.open("rb") as file:
                    manifest[name] = hashlib.file_digest(file, "sha256").hexdigest()
                archive.write(source, f"FaceTest/{name}")
            name = "python/python312._pth"
            archive.writestr(f"FaceTest/{name}", PYTHON_PATH)
            manifest[name] = hashlib.sha256(PYTHON_PATH.encode()).hexdigest()
            archive.writestr("FaceTest/SHA256SUMS.json", json.dumps(manifest, indent=2) + "\n")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Created {output} ({output.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
