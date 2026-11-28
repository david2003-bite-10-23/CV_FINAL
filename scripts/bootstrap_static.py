"""Generate the configured model shortcuts and validate lock artifacts."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visa_workspace.spec import ROOT, SPECS, SPEC_SHA, put, sha

SHORTCUTS={"run":"run","train":"train","evaluate":"final-eval","efficiency":"efficiency"}

def main():
    lockfile=ROOT/"docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md"
    if sha(lockfile)!=SPEC_SHA:
        raise SystemExit("Spec checksum differs")
    for key, spec in SPECS.items():
        put(ROOT/"registry/experiments"/f"{key}.json",spec)
        directory=ROOT/"experiments"/spec["dataset"]/spec["model_id"]
        # JSON is valid YAML and serializes without a second config representation.
        put(directory/"experiment.yaml",spec)
        put(directory/"config.yaml",{"pinned_base":f"configs/{spec['dataset']}/visa.yml","matrix_entry":key,
                                     "locked":spec})
        for file, command in SHORTCUTS.items():
            (directory/f"{file}.py").write_text(
                '"""Delegate to the guarded workspace entry point."""\n'
                'from pathlib import Path\nimport sys\n\n'
                'sys.path.insert(0, str(Path(__file__).resolve().parents[3]))\n'
                'from visa_workspace.workspace import main\n\n'
                f'if __name__ == "__main__":\n    raise SystemExit(main([{command!r}, "--id", {key!r}, *sys.argv[1:]]))\n',
                encoding="utf-8", newline="\n")
        (directory/"README.md").write_text(f"# {key} · {spec['label']}\n\n"
            f"[專案首頁](../../../README.md) · [原始結果](../../../results/runs/)\n\n"
            f"檢視固定配置 `python run.py --dry-run`。以工作區契約的身分與認領執行。\n",
            encoding="utf-8", newline="\n")
    put(ROOT/"protocols/v1.5.json",dict(spec_sha256=SPEC_SHA,matrix=SPECS,
        published_results_are_reference=True,official_test_allowlist_required=True))

if __name__=="__main__":
    main()
