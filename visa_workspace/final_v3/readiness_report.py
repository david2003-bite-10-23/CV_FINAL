"""Summarize actual isolated probes without promoting any formal task."""
from collections import defaultdict
from pathlib import Path

from ..spec import ROOT, V3_SPECS, put, read, sha


def main():
    out = ROOT/".local"/"v3-audit"
    log = out/"smoke_report.md"
    result = {}
    shared = defaultdict(set)
    heads = defaultdict(set)
    active_sources = {name: sha(Path(__file__).with_name(name)) for name in (
        "runtime.py", "model.py", "trainer.py", "afm.py", "alignment_losses.py", "intra.py", "mapper.py",
        "memory_bank.py")}
    lines = ["# Final v3 isolated smoke report", "",
             "| Experiment | Batch | Probe | Provenance | F16 state parity | Resume | Shared AFM |",
             "| --- | ---: | --- | --- | --- | --- | --- |"]
    for key,spec in V3_SPECS.items():
        files = sorted((out/key).glob("*/audit.json"), key=lambda p:p.stat().st_mtime, reverse=True)
        selected = next((p for p in files if read(p).get("stage") == "smoke"
                        and all(read(p).get("source_sha", {}).get(k) == v for k, v in active_sources.items())), None)
        if selected is None:
            lines.append(f"| {key} | {spec['batch']} | PENDING | — | — | — | — |")
            continue
        probe = read(selected)
        folder = selected.parent
        artifacts = {p.name: sha(p) for p in folder.iterdir() if p.is_file() and p.name != "traceback.txt"}
        result[key] = dict(status=probe["status"], config_sha=probe.get("config_sha256"), artifacts=artifacts,
                           encoder_sha=probe.get("encoder_sha"), spec_sha=probe.get("spec_sha"),
                           head_e0=probe.get("head_e0"), afm_e0=probe.get("afm_e0"),
                           peak_bytes=read(folder/"activation_checkpointing_audit.json", {}).get("allocated"))
        if probe["status"] == "PHYSICAL_PROBE_PASS":
            shared[spec["dataset"]].add(probe["encoder_sha"])
            if "head_e0" in probe:
                heads[spec["dataset"]].add(probe["head_e0"]["H"])
        lines.append(f"| {key} | {spec['batch']} | {probe['status']} | [{folder.name}]({key}/{folder.name}/audit.json) | "
                     f"{'Recorded' if 'ac_parity.json' in artifacts else 'Pending'} | "
                     f"{'Recorded' if 'resume_probe.json' in artifacts else 'Pending'} | "
                     f"{'Recorded' if 'afm_probe.json' in artifacts else '—'} |")
    lines += ["", "Encoder E0 identities observed per dataset", "",
              *[f"- {ds} {', '.join(values)}" for ds,values in shared.items()], "",
              "Common B2 H Head E0 identities observed per dataset", "",
              *[f"- {ds}: {', '.join(sorted(values))}" for ds,values in heads.items()], "",
              "Formal readiness tracks the remaining gates independently in registry/v3/tasks.json."]
    log.write_text("\n".join(lines)+"\n", encoding="utf-8")
    put(out/"smoke_summary.json", result)
    print(log)


if __name__ == "__main__":
    main()
