"""One-command cross-platform setup (and optional launcher) for Corporate Innovation Text Miner.

Usage:
    python setup.py            # Creates .venv and installs all dependencies
    python setup.py --launch   # Sets up (if needed) and launches the web app
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
REQ_FILE = BASE_DIR / "requirements.txt"


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def venv_streamlit() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "streamlit.exe"
    return VENV_DIR / "bin" / "streamlit"


def run(cmd: list[str]) -> None:
    print(f"> {' '.join(str(c) for c in cmd)}")
    subprocess.check_call(cmd, cwd=str(BASE_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup Corporate Innovation Text Miner")
    parser.add_argument("--launch", action="store_true", help="Launch the Streamlit web app after setup")
    args = parser.parse_args()

    if sys.version_info < (3, 10):
        print(f"ERROR: Python 3.10+ is required (found {sys.version.split()[0]}).")
        sys.exit(1)

    py = venv_python()
    if not py.exists():
        print(f"Creating virtual environment in {VENV_DIR} ...")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])
    else:
        print(f"Using existing virtual environment in {VENV_DIR}")

    print("Upgrading pip and installing dependencies from requirements.txt ...")
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(py), "-m", "pip", "install", "-r", str(REQ_FILE)])

    print("\nSetup complete!")
    print("To start the web app anytime:")
    if os.name == "nt":
        print("  Double-click run_app.bat   OR   run: .venv\\Scripts\\streamlit.exe run app.py")
    else:
        print("  Run: .venv/bin/streamlit run app.py")

    if args.launch:
        st_bin = venv_streamlit()
        run([str(st_bin), "run", str(BASE_DIR / "app.py")])


if __name__ == "__main__":
    main()
