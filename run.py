"""Launch the Windows app with bundled Python or set up a source checkout."""

import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import traceback
import venv

ROOT = Path(__file__).resolve().parent
BUNDLED_PYTHON = ROOT / "python" / "python.exe"
ENV = ROOT / ".venv"
PYTHON = ENV / "Scripts" / "python.exe"
REQUIREMENTS = ROOT / "requirements.txt"
STAMP = ENV / ".face-test-requirements"
MODELS = ("yolo11s-pose_widerface.pt", "w600k_r50.onnx")


def command(args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def prepare():
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        raise RuntimeError("Please install 64-bit Python 3.12 and run START.bat again.")
    for name in MODELS:
        path = ROOT / "weights" / name
        if not path.is_file():
            raise RuntimeError(f"Missing {path}. Extract the complete testing ZIP first.")
    if not PYTHON.is_file():
        print("Creating a local Python environment...", flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    command([PYTHON, "-c", "import sys, struct; assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8"])
    fingerprint = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    if not STAMP.is_file() or STAMP.read_text().strip() != fingerprint:
        print("Installing dependencies. First run needs internet and may take several minutes.", flush=True)
        command([PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-r", REQUIREMENTS])
        command([PYTHON, "-m", "pip", "check"])
        # Write only after a complete install; a failed setup is retried next time.
        STAMP.write_text(fingerprint, encoding="ascii")


def run_app(check):
    interpreter = BUNDLED_PYTHON
    if not interpreter.is_file():
        prepare()
        interpreter = PYTHON
    script = "check_setup.py" if check else "app.py"
    command([interpreter, "-X", "utf8", "-u", ROOT / script])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Test dependencies and both models without opening the camera")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["PYTHONUTF8"] = "1"
    # Keep Ultralytics settings within the extracted package.
    (ROOT / ".config" / "Ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".config")
    if BUNDLED_PYTHON.is_file():
        os.environ["YOLO_OFFLINE"] = "true"
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / "latest.log").open("w", encoding="utf-8") as log:
        # Run setup and app in a child so native-library errors are captured too.
        child_args = [sys.executable, "-X", "utf8", "-u", str(ROOT / "run.py"), "--worker"]
        if args.check:
            child_args.append("--check")
        with subprocess.Popen(child_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", cwd=ROOT) as child:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            return child.wait()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        try:
            run_app("--check" in sys.argv)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    else:
        sys.exit(main())
