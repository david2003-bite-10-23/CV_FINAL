"""ViSA v1.5 task commands."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visa_workspace.workspace import main

if __name__ == "__main__":
    raise SystemExit(main())
