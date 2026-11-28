# E6 parser audit

**Decision. E6 is blocked.** The tested candidate was not selected. Its non-target foreground and part errors on CARGO training crops can guide the selector toward the wrong person. There is no committed parser cache and no revised E6 training run.

The tested candidate was [SegFormer-B2 fine-tuned on ATR](https://huggingface.co/mattmdjaga/segformer_b2_clothes) at revision `584abc1e1d260e23c0fc627c5217a09b2b461046`, with safetensors SHA256 `8f86fd90c567afd4370b3cc3a7e81ed767a632b2832a738331af660acc0c4c68`. The model card links to the [NVIDIA SegFormer license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE), whose linked text limits use to non-commercial purposes. The original labels and coarse mapping are saved in the candidate manifest. Left/right instances are merged before augmentation. Dress and scarf use unknown rather than a fabricated body part. The cited training dataset is ATR. No confirmed evidence of CARGO overlap was found in the model card, and overlap was not independently verified.

[Sapiens2](https://github.com/facebookresearch/sapiens2/blob/main/docs/SEG.md) and [SCHP](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing) were reviewed as possible alternatives from their public documentation. Neither has been tested or selected for these crops.

All 260 audit images were from the 2,250 training IDs, with 20 per camera drawn using seed 0. The 13 camera sheets are in `preflight/parser_candidate`. The qualitative review examined sampled sheets, with examples below. This was an assistant visual review without hand annotations, target masks or a human reviewer score.

| View | Images | Mean predicted foreground | Mean patches above 0.5 | Fewer than 16 before Top-48 exclusion |
|---|---:|---:|---:|---:|
| Aerial | 100 | 25.81% | 53.08 | 5 |
| Ground | 160 | 36.48% | 80.97 | 3 |

- Cam01 panels 05, 06 and 13 show fragmented labels or spread onto adjacent people and road edges in oblique or dark crops.
- Cam03 panels 06 and 18–20 show a mixture of missed regions and masks on several people within one crop. The five-image selector sheet shows the Cam03 SPE path needed 8 fallback additions in the illustrated sample.
- Cam05 examples include incorrect body-region assignments on oblique views and inclusion of neighbouring figures. Cam09 panels 01, 03 and 05 also show adjacent people marked as foreground.
- The measurements are parser proxies. The candidate count is measured before excluding a branch's Top-48 and therefore provides an upper bound on eligible supplements.

The frozen CPU audit took about 314 seconds for parsing, metrics and overlay output under the local workload. The pinned candidate has 27,360,466 parameters. Full-cache build time, full-cache size and end-to-end GPU inference cost are pending. No official test images were read.

The read-only soft-cache loader, resize/flip/pad/crop/erase alignment, 16×16 stride-12 patch pooling, independent INV/SPE selection and complete fallback were tested with fixtures and training-only RGB. The fixture maps were used only for tests. The five-image selector sheet uses actual candidate predictions, and is a diagnostic preview.

A separate offline round-trip test used the pinned local SegFormer weights and 13 real training images, one per camera, with Hugging Face offline mode enabled. After a simulated interruption with four committed rows, the builder inferred only the nine remaining rows. The read-only loader reproduced RGB augmentation and RNG exactly. During ReID, parser calls were disabled, and both branches provided 64 unique indices per image and finite (13, 1536) embeddings. The sample cache was isolated and was rejected when checked against the full training manifest. See [offline cache check](preflight/offline_cache_check.json). The result verifies cache mechanics, while the earlier parser-quality blocker still applies.
