"""Summarize actual isolated probes without promoting any formal task."""
from collections import defaultdict

from ..spec import ROOT, V3_SPECS, put, read, sha


def main():
    out = ROOT/".local"/"v3-audit"
    log = out/"smoke_report.md"
    result = {}
    shared = defaultdict(set)
    lines = ["# Final v3 isolated smoke report", "",
             "| Experiment | Batch | Probe | Provenance | AC parity | Inference |",
             "| --- | ---: | --- | --- | --- | --- |"]
    for key,spec in V3_SPECS.items():
        files = sorted((out/key).glob("*/audit.json"), key=lambda p:p.stat().st_mtime, reverse=True)
        selected = next((p for p in files if read(p).get("stage") == "smoke"), None)
        if selected is None:
            lines.append(f"| {key} | {spec['batch']} | PENDING | — | — | — |")
            continue
        probe = read(selected)
        folder = selected.parent
        artifacts = {p.name: sha(p) for p in folder.iterdir() if p.is_file() and p.name != "traceback.txt"}
        result[key] = dict(status=probe["status"], config_sha=probe.get("config_sha256"), artifacts=artifacts,
                           encoder_sha=probe.get("encoder_sha"), spec_sha=probe.get("spec_sha"))
        if probe["status"] == "PHYSICAL_PROBE_PASS":
            shared[spec["dataset"]].add(probe["encoder_sha"])
        lines.append(f"| {key} | {spec['batch']} | {probe['status']} | [{folder.name}]({key}/{folder.name}/audit.json) | "
                     f"{'Recorded' if 'ac_parity.json' in artifacts else 'Pending'} | "
                     f"{'Recorded' if 'inference_probe.json' in artifacts else 'Pending'} |")
    lines += ["", "Encoder E0 identities observed per dataset", "",
              *[f"- {ds} {', '.join(values)}" for ds,values in shared.items()], "",
              "Formal readiness tracks the remaining gates independently in registry/v3/tasks.json."]
    log.write_text("\n".join(lines)+"\n", encoding="utf-8")
    put(out/"smoke_summary.json", result)
    print(log)


if __name__ == "__main__":
    main()
