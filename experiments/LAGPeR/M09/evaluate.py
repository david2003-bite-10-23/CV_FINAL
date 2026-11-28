"""Delegate to the guarded workspace entry point."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from visa_workspace.workspace import main

if __name__ == "__main__":
    raise SystemExit(main(['final-eval', "--id", 'L-Z-FULL', *sys.argv[1:]]))
