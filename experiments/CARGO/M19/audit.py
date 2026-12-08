"""Isolated acceptance for C-Z-AFM-GRL-ALIGN."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from visa_workspace.final_v3.runtime import main

if __name__ == "__main__":
    sys.argv.extend(["--id", "C-Z-AFM-GRL-ALIGN"])
    raise SystemExit(main())
