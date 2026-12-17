# RESULTS_v02: word-matched rerun of Epistemic Amputation

Follows rerun_v02/PREREG.md (committed dc7cb04, 2026-12-16 02:51 PT, before any run). All claims concern internal
representation and decodability.

## A. Artifact
- A1, Gemma traces (results/A1_gemma_traces_recompute.json): frozen rule fired formed 4/16, amputated 16/16, sham
  16/16, copied 16/16, value 16/16. Each equals the count of choice B. **Reproduced from the recorded data.**
- A2, small models with the logit lens: the rule fired 0/16 in every condition. The lens pattern itself does not
  transfer to these models, and the rule again equals the answer count only trivially.

## B-F. Per layer
See results/TABLES.md (both models, every layer).

## Verdict (preregistered rule)
- Primary Qwen2.5-0.5B-Instruct: decodable layers 15-24 (10 consecutive). POSITIVE for representation.
- Replication Qwen3-0.6B: decodable layers 16-28 (13 consecutive), plus shallow layers 1-2. Agrees.
- Causal: no layer passes in either model. Largest |induction| was 0.042 (Qwen2.5, layer 24) and 0.074 (Qwen3, layer 26).
- Behaviour: neither model revises (accuracy 0.526 and 0.500).
- **Overall: readable structure-level representation of whether the criterion was met; not shown to control the answer.**

## Deviations and notes
- Steering for Qwen3 was re-run with a low-memory implementation (steer_lowmem.py) after repeated out-of-memory
  kills caused by other jobs on the box. It was checked to match the original on Qwen2.5 (max difference 4e-7).
  Qwen2.5 steering used the original steer.py.
- Exploratory (not preregistered): results/exploratory_probe.json gives per-held-out-family AUROC and a
  logistic probe with C = 0.01.
- Secondary logistic probe (default C = 1.0) was weak (about 0.46-0.64). Reported as preregistered.
