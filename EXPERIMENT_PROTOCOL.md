# Training and evaluation protocol

Training uses only official train, with AMP and activation checkpointing. The locked model specs determine the optimizer, warmup, batch, sampler, initialization and checkpoint policy. Checkpoint recovery verifies source and train split identities. Official test is touched after the weights are fixed to E120.

Formal results report Plain cosine on CARGO ALL, AG, GG and AA and LAGPeR AG, GA and GAG. CARGO team AG is aerial query to ground gallery. The LAGPeR macro Average uses the three protocols. See the [validation provenance](docs/VALIDATION_PROVENANCE.md), [paper run locks](registry/paper_experiments.json) and [local replay procedures](report/REPRODUCIBILITY.md).

The [original operations and historical evaluation variants](https://github.com/david2003-bite-10-23/CV_FINAL/blob/e5b1a76041088c555c176337bf8c759d129ddad6/EXPERIMENT_PROTOCOL.md) remain at the archived revision.
