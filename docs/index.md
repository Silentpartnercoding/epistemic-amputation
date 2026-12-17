# Epistemic Amputation

**James Siyuan He**

**Current release: v0.2** · [Zenodo DOI](https://doi.org/10.5281/zenodo.25314883) · [Corrected PDF](https://github.com/Silentpartnercoding/epistemic-amputation/releases/download/v0.2/epistemic-amputation-working-paper-v0.2.pdf)

## The question

Can a learned belief-like representation survive the exact evidence that was
supposed to defeat it—and continue controlling a model even after the model says
the claim is false?

## What we found

The preregistered Gemma 4/J-space experiment returned **NOT SUPPORTED**. Its original interpretation of the readout was withdrawn: the same rule fired in the sham, copied, and value controls.

- The model explicitly corrected its empirical answer in all 16 decisive-
  evidence cases.
- A J-space lens still detected an old-belief-like pattern in all 16 cases, and
  in all 16 sham cases, where the decisive evidence was absent.
- Directly changing that suspected state changed the answer in 0/16 cases under
  the frozen causal thresholds.

In the v0.2 rerun on two small Qwen models with word-matched controls, the hidden states revealed whether the stated rejection criterion was met. Steering did not establish that the signal drove the answer.

The interesting result is the gap between **reading** and **causing**. A model
can contain a decodable pattern that resembles a hidden belief without that
pattern being the mechanism controlling its decision.

## Why it matters

Interpretability tools are often described as revealing what a model “really
believes.” This study supplies a stricter rule: a readable representation should
not be called a hidden belief unless controlled intervention shows that it
causes the relevant prediction or action.

## Read and reproduce

- [Working paper](https://github.com/Silentpartnercoding/epistemic-amputation/blob/main/PAPER.md)
- [Download the corrected v0.2 PDF](https://github.com/Silentpartnercoding/epistemic-amputation/releases/download/v0.2/epistemic-amputation-working-paper-v0.2.pdf)
- [Preregistered pretrained-model protocol](https://github.com/Silentpartnercoding/epistemic-amputation/blob/main/PREREGISTRATION_PRETRAINED.md)
- [Complete results](https://github.com/Silentpartnercoding/epistemic-amputation/blob/main/RESULTS.md)
- [Machine-readable final verdict](https://github.com/Silentpartnercoding/epistemic-amputation/blob/main/artifacts/evidence/pretrained-1/result.json)
- [Source and all evidence](https://github.com/Silentpartnercoding/epistemic-amputation)
- [Versioned Zenodo archive (v0.2)](https://doi.org/10.5281/zenodo.25314883)
- [Superseded v0.1.1 archive (historical)](https://doi.org/10.5281/zenodo.22233258)

This is a working paper and public research release, not a peer-reviewed claim
about consciousness, subjective experience, or human religion.
