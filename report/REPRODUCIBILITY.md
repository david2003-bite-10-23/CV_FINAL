# Reproduction

Install the dependencies and copy local.example.yaml to local.yaml. Fill the local data and initialization paths as described in [Environment](../ENVIRONMENT.md). LAGPeR comes from the course Moodle. The [paper experiment manifest](../registry/paper_experiments.json) records the fixed training revision, frozen model, official split fingerprints and original evaluator for each published result.

## A. Official E120 Plain replay

    python -m visa_workspace.final_v3.reproduce --id C-F-AFM-GRL-ALIGN L-F-AFM-GRL-ALIGN --settings local.yaml

This uses anonymous, immutable Hugging Face revisions and validates download size, SHA256, strict loading, train/test split fingerprints and per-protocol query counts. It reports a MATCH only when each Rank-1 and mAP error is below 0.01 percentage points. Legacy replay stops on evaluator fingerprint mismatch. The run's recorded training commit identifies the original code. The v3 replay records both evaluator fingerprints alongside the numerical comparison. Any mismatch remains visible in the replay evidence.

When the current legacy evaluator fingerprint differs, download the original source revision recorded in the experiment manifest and use the separate read-only legacy entry. For LAGPeR M00, [download the pinned source ZIP](https://github.com/david2003-bite-10-23/CV_FINAL/archive/db5fc98aa5f0514ae038a6ee53f0d80a2c76b50d.zip), extract it to original-m00, then run:

    python scripts/reproduce_legacy.py --id L-R0-OFFICIAL --source original-m00 --dataset-root PATH_TO_LAGPER --output .local/m00-replay

Use --verify-source to check the exact recorded evaluator and config without reading images, loading weights or using CUDA. C-R0 and C-F-PV4 are external-source runs. Their recorded evaluator and source still require reconciliation for this checkout.

For a single ID, use --local-weight PATH to reuse a published .safetensors file with the exact recorded size and SHA256.

Add --private-examples to save up to three successful and three failed retrievals per protocol in .local using deterministic seed 0. Keep these images on authorized local storage. Add --benchmark instead to run the retained FP32 256×128 efficiency protocol with zero workers and save a local measurement under .local. Only the records from the locked lab GPU are canonical.

## Retrieval figures

    python scripts/generate_retrieval_examples_lite.py --settings local.yaml --dataset both --random-five
    python scripts/render_retrieval_examples.py --settings local.yaml --dataset both --output .local/retrieval_examples/random5

The existing Random5 generator uses the saved private sample manifests. Use the matching authorized local data and manifests or obtain them from the team. The CARGO panel uses 1,024 sampled gallery images and the LAGPeR panel uses its full 15,533-image gallery. The public repository contains anonymous rankings; photos stay local.

## B. Reproduce training from E0

    python -m visa_workspace.retrain_local --id C-F-AFM-GRL-ALIGN --settings local.yaml --preflight
    python -m visa_workspace.retrain_local --id C-F-AFM-GRL-ALIGN --settings local.yaml

Use any ID in the manifest. The local path checks the actual authorized data and initialization and trains only on official train. Use --resume for the same local checkpoint. It preserves the locked model, solver, AC and AMP behavior. Logs and rolling checkpoints live under .local/submission-training. This local run has a source SHA256 and a separate output folder. Team writes still go through the original fixed Git training refs and registry.

## Known evidence

The original RTX 5070 Ti replay at commit 11bfa08 recorded MATCH for CARGO M14/M15 and LAGPeR M14/M18, maximum discrepancy 0.0002 percentage points. LAGPeR M14 used the results owner's authorized test split. See [submission QA](../SUBMISSION_QA.md) for actual tests run for this cleanup.

## Release ZIP

After the release gates and team review, build the Moodle code ZIP from the immutable reviewed tag:

    git archive --format=zip --prefix=Group2_Code/ -o ../Group2_Code.zip v1.0-submission

Use the release tag's actual SHA and verify the ZIP checksum. The separate course-report PDF is not part of this repository.
