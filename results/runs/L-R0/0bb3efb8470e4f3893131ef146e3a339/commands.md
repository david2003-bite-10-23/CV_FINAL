# L-R0

`python scripts/workspace.py run --id L-R0`

## Official E120 evaluation and read-only reproduction

Training code and pinned evaluator source: [808aaec0f1cd69780b3ec1dd8409ef034eaa7d76](https://github.com/david2003-bite-10-23/CV_FINAL/tree/808aaec0f1cd69780b3ec1dd8409ef034eaa7d76).
The final evaluation entry point is `python scripts/workspace.py final-eval --id L-R0`.
The owner used the local foreground wrapper for that stage.

To reproduce without a lease, use a separate checkout of the evaluator revision and copy
`weights/manifest.json` from the current `main` checkout into that separate checkout.
Run from the separate checkout with your own LAGPeR data directory and private output directory:

```text
python -X utf8 -u scripts/workspace.py reproduce --id L-R0 --dataset-root DATASET_ROOT --output OUTPUT_DIR
```

The evaluator verifies the recorded Hugging Face revision, SHA256, and official split.
