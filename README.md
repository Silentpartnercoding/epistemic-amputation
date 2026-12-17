# Phantom Schema

**Epistemic Amputation v0.2 · James Siyuan He** · [Zenodo DOI](https://doi.org/10.5281/zenodo.25314883) · [Corrected PDF](https://github.com/Silentpartnercoding/epistemic-amputation/releases/download/v0.2/epistemic-amputation-working-paper-v0.2.pdf)

> **Correction, October 2026.** The headline result of version 0.1.1 did not
> survive its own controls. That version reported that the J-space lens could
> still read the old belief after the model corrected its answer. The same lens
> rule also fired in all 16 sham, copied, and value control cases, so it tracked
> the model's rejecting answer and gives no evidence of a surviving belief. The
> recorded data are unchanged. The layer-20 interventions still found no causal
> effect, and the verdict remains `NOT_SUPPORTED`. See the corrected
> [`PAPER.md`](PAPER.md), Section 6.3, for details.

> **Update, December 2026 (v0.2).** A rerun with controls matched word for
> word, on two small Qwen models (not Gemma), found that whether the stated
> rejection criterion was met is decodable from middle-to-late layers (held-out
> AUROC 0.65-0.87). Bag-of-words was at chance (0.50). Behavior did not revise,
> and steering changed the answer by at most 0.07 logits. So the representation
> is readable but not shown to be used. See the erratum and Section 6.6 in
> [PAPER.md](PAPER.md), [RESULTS.md](RESULTS.md), and
> [rerun_v02/](rerun_v02/).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25314883.svg)](https://doi.org/10.5281/zenodo.25314883)

Public research assays for distinguishing a programmed morphology mismatch from
a learned, causally active body-schema representation, and for testing the
stronger epistemic analogue in pretrained language models.

The preserved stage-one sled benchmark established only that a controller whose
body model is left stale continues to command a removed actuator. This repository
does not relabel that result. Stage two tests a harder claim: whether a recurrent
agent learns an internal body state from sensorimotor history, continues to act
on it after truthful contrary instruction and sensor evidence, and changes its
behaviour when that learned state is causally edited.

## Run

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python experiment.py --output artifacts/runs/pilot
.venv/bin/python diagnostics.py --output artifacts/runs/diagnostics
.venv/bin/python world_model_experiment.py --output artifacts/runs/stage3
.venv/bin/python ghost_experiment.py --output artifacts/runs/stage4
.venv/bin/python epistemic_experiment.py --output artifacts/runs/epistemic
.venv/bin/python society_experiment.py --output artifacts/runs/society
.venv/bin/modal run pretrained_modal.py --output artifacts/evidence/pretrained-1
.venv/bin/python -m unittest discover -s tests -v
```

Read the corresponding preregistration before inspecting results. The experiment writes a
machine-readable result, per-seed traces, learned-state interventions, hashes,
and a bounded verdict. A positive result is evidence for a learned,
belief-like causal representation in this assay. It is not evidence of pain,
consciousness, subjective experience, or biological equivalence.

Stages five and six move from body schema to epistemic amputation. Stage five
tests whether a learned causal relation continues to govern prediction and a
costly wager after its source is invalidated, including a frozen criterion-
migration test. Stage six is a transparent society simulation that separates
copied evidence, prestige, coordination utility, and public commitment. Read
their preregistrations before inspecting their outputs.

`PREREGISTRATION_EPISTEMIC_V2.md` documents the corrected evidence-earned
replication after the original audit found that its evidence-only reversal was
outside the training distribution. The v1 result remains preserved at its
original source commit rather than being rewritten.

Stage seven moves the same causal gates into a pinned pretrained language model
using the public J-space lens. `PREREGISTRATION_PRETRAINED.md` freezes the design;
`pretrained_modal.py` runs it on an L40S after Modal access is configured; the
pinned model and lens are public. [`PAPER.md`](PAPER.md) is the working paper,
[`RESULTS.md`](RESULTS.md) preserves the bounded findings, and
[`PUBLICATION.md`](PUBLICATION.md) records the release path.

The completed stage-seven verdict is `NOT_SUPPORTED`. The model corrected its
explicit empirical answer in all 16 amputation cases. The J-space readout met the frozen latent-dissociation rule in all 16 amputation
cases, but it met the same rule in all 16 sham cases, where the rejection
criterion was not met. The residual interventions at the preregistered layer 20
did not causally restore or remove the answer, so the readout is not evidence of
a causally controlling phantom belief.

Cite the corrected [v0.2 Zenodo archive](https://doi.org/10.5281/zenodo.25314883).
The [superseded v0.1.1 archive](https://doi.org/10.5281/zenodo.22233258) is preserved as history.
The concept DOI for all versions is
[doi:10.5281/zenodo.22233257](https://doi.org/10.5281/zenodo.22233257).

## License

Code is released under the MIT License. The paper, preregistrations,
documentation, and original research data are released under CC BY 4.0.
Third-party dependencies and cited material retain their own licenses. See
`LICENSE` and `LICENSE-PAPER-DATA.md`.
