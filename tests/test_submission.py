import hashlib
import re
import unittest

from visa_workspace.spec import PAPER_SPECS, PROTOCOLS, ROOT, digest, read, sha


class SubmissionTests(unittest.TestCase):
    def test_readme_tables_preserve_pre_cleanup_values(self):
        text = (ROOT/"README.md").read_text(encoding="utf-8")
        for name, proof in read(ROOT/"docs/SUBMISSION_TABLE_LOCK.json").items():
            section = re.split(r"\n#{1,3} ", text.split(f"### {name}\n", 1)[1], maxsplit=1)[0]
            rows = [line.strip() for line in section.splitlines() if line.startswith("|")]
            self.assertEqual(len(rows)-2, proof["rows"], name)
            self.assertEqual(hashlib.sha256("\n".join(rows).encode()).hexdigest(), proof["sha256"], name)
        self.assertNotIn("| 驗收 |", text)
        self.assertNotIn("## 正式實驗的驗證集 Pilot", text)
        self.assertNotIn("READY_FOR_USER_RUN", text)

    def test_paper_writing_tree_excludes_superseded_pilots(self):
        self.assertEqual(list((ROOT/"configs").rglob("pilot_val_*.yml")), [])
        for path in ("research/parts_vadv", "results/historical/v3_validation_pilots.json",
                     "report/tables/config_summary.json", "docs/report_sections.json"):
            self.assertFalse((ROOT/path).exists(), path)
        index = (ROOT/"report/REPORT_DATA.md").read_text(encoding="utf-8")
        self.assertIn("M14 Proposed 768D", index)
        self.assertNotIn("M13", index)

    def test_paper_manifest_binds_original_results_and_weights(self):
        manifest = read(ROOT/"registry/paper_experiments.json")["experiments"]
        self.assertEqual(len(manifest), 19)
        self.assertEqual(sum(row["dataset"] == "CARGO" for row in manifest), 9)
        self.assertEqual({row["experiment_id"] for row in manifest}, set(PAPER_SPECS))
        for row in manifest:
            key = row["experiment_id"]
            spec = PAPER_SPECS[key]
            self.assertEqual(digest(read(ROOT/row["config"])), digest(spec))
            record = row["weight"]
            self.assertRegex(record["revision"], r"^[a-f0-9]{40}$")
            self.assertRegex(record["sha256"], r"^[a-f0-9]{64}$")
            self.assertGreater(record["bytes"], 0)
            evidence = row["evidence"]
            proof = read(ROOT/evidence["artifact_manifest.json"]["path"])
            for name, artifact in evidence.items():
                self.assertEqual(sha(ROOT/artifact["path"]), artifact["sha256"])
                if name in proof["sha256"]:
                    self.assertEqual(artifact["sha256"], proof["sha256"][name])
            metrics = read(ROOT/evidence["plain.json"]["path"])
            self.assertEqual({r["protocol"] for r in metrics}, set(PROTOCOLS[row["dataset"]]))
            self.assertTrue(all(r["run_id"] == row["run_id"] and r["split"] == "official_test"
                                and r["epoch"] == 120 and r["postproc"] == "plain" for r in metrics))
