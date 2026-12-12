# Research evidence reproduction

    python -X utf8 scripts/render_research_evidence.py
    python -X utf8 scripts/render_research_evidence.py --verify-only

The first command uses Matplotlib to rebuild four SVGs and summary.csv under .local/research-evidence. The second verifies archived hashes and rebuilds the CSV with the standard library. Neither needs Git, images, weights, or credentials. Compare the generated CSV to the committed summary.csv.

Original diagnostic entries, for appropriately authorized local assets:

    python -X utf8 -u diagnostics/cargo_clustering/top2_weights/run_weights.py --config diagnostics/cargo_clustering/top2_weights/c-r0.yaml --allow-extract --resume
    python -X utf8 -u diagnostics/lagper_usage/run_usage.py --device cuda --resume
    python -X utf8 -u research/sgps_offline/sgps_selection_ablation.py --epoch 120 --resume
    python -X utf8 -u research/sgps_offline/sgps_global_token_ablation.py --epoch 120 --resume
    python -X utf8 -u research/vab_only_pilot/abcd.py --smoke
    python -X utf8 -u research/vab_only_pilot/abcd.py --resume

- [ETGM provenance and hashes](../../research/etgm_usage_allocation/PROVENANCE.md). L-R0 needs the original E120 checkpoint and isolated source revision 808aaec0f1cd69780b3ec1dd8409ef034eaa7d76. The inference-only artifact has a different identity. Keep raw caches private.
- E6/E7 source snapshots are under history/local/C-P-E6/source and history/local/C-P-E7/source. Replay needs the corresponding original FastReID tree, local train-only split, and checkpoint. Check the split and code hashes against the original run manifests.
- [SGPS setup and fixed versions](../../research/sgps_offline/README.md). Base ad95c3a3a0c48b4c1ba720dd8f6e9a91206fc2ac and CLIP-DINOiser a954aae6fb61f5ff18834e50a0c78a2258cd9afb. Use the historical weight and provenance; the official-test utility remains archive-only.
- [VAB setup](../../research/vab_only_pilot/README.md) and [ABCD prerequisites](../../research/vab_only_pilot/ABCD.md). E020 SHA256 94a3713c19b08aa097a54a61d520da8cd77d359e30106a880a42837be39beb2d. Source a477b54efb50a80d7a6927398c506cda7c8da2a9, dirty patch SHA256 53d1e3c001c3ad648f32b450582e66307c51d9734ba671d40f7e6d06f147afab, parser candidate 70425b607d759197c8f8f115c16f00a2e7a5337b. Patch and checkpoint bytes are not bundled. Validate the candidate split and G02 baseline locally first.

All original full diagnostics are NOT_RERUN in this PR. LAGPeR images, per-sample records and artifacts belong in authorized local storage.
