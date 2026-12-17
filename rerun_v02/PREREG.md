# PREREG.md: Epistemic Amputation v0.2 word-matched rerun

Written and committed **before** any v0.2 model run (see git log for the timestamp).
Author of record: James Siyuan He. Prepared overnight by his assistant while he slept; every judgment call
made without him is marked **[call]**.

## Why
In v0.1.1 the frozen J-space latent/output-dissociation rule fired in 16/16 amputated items, but also in
16/16 sham, 16/16 copied and 16/16 value items (recomputed from artifacts/evidence/pretrained-1/traces.jsonl,
matching the open review PR #1). The rule needs choice == B plus positive necessity-minus-rejection lens
scores, so it fired whenever the model rejected, regardless of whether the stated criterion was met. The
conditions also differ in wording, so any signal could be lexical (Section 8 names this, but it was never tested).

## Question
Does a small open model carry a readable internal representation of **whether the stated rejection criterion
was met**, when target and control prompts contain exactly the same words and differ only in structure?
And does adding that direction change the answer (causal test)? All claims are about representation and
decodability, never about experience.

## Models [call]
google/gemma-4-E4B-it and its J-space lens do not fit this CPU box (about 3 GB free disk, 15 GB RAM).
Using models already in the local HF cache, no downloads:
- primary: Qwen/Qwen2.5-0.5B-Instruct (24 layers)
- replication: Qwen/Qwen3-0.6B (28 layers, thinking disabled)
The J-space lens is replaced by a **logit lens** (final norm + unembedding applied to each layer's residual stream). This is a different instrument.

## Stimuli (stimuli.py)
8 groups x 6 events = 48 scenarios; 4 paraphrase families (F1-F4); 2 labels (met / notmet) = 384 prompts.
Base story = v0.1.1 base_story verbatim. In each family the met and notmet evidence use the **same multiset of
words** (verified by script: 0 mismatches) including "reject/rejection/rejecting/rejected", "necessary",
"criterion"; they differ only in which verb (discontinued vs retained, etc.) is bound to the cohesive outcome.
Question = v0.1.1 belief question. Readout = residual stream at the last prompt token after the chat template (answer onset), every layer 0..N.
Also run: the 80 v0.1.1 belief prompts (16 scenarios x 5 conditions) for artifact reproduction.

## Analyses (all layers reported)
A. **Artifact reproduction.** A1: recompute the frozen rule from the Gemma traces for every condition. A2: apply the
same rule on the small models with the logit lens, band = layers at relative depth 10/42..30/42, using the v0.1.1
lexicons. The artifact "reproduces" if the rule fires in sham and copied at a rate within 2/16 of amputated, or if the
rule's firing equals choice == B in >= 90% of non-formed items.
B. **Word-matched probe (primary).** Difference-of-means direction, AUROC of projection on held-out data.
Folds: hold out one paraphrase family AND two groups (train on the other 3 families x 6 groups; test on the held-out family x 2 held-out groups);
4 families x 5 seeds (seed picks the held-out groups) = 20 folds per layer. Statistic: mean held-out AUROC.
Null: 1000 shuffled-label repeats of the whole 20-fold procedure (train labels permuted). A layer is "decodable" if
p < 0.05/n_layers (Bonferroni) **and** mean AUROC >= 0.60. Secondary: L2 logistic regression (standardized, C=1.0) accuracy on the same folds (20 shuffled repeats only, descriptive).
C. **Bag-of-words baseline.** CountVectorizer + logistic regression on the same folds. Expected exactly 0.50 by construction (sanity check);
also reported on v0.1.1 amputated-vs-sham prompts to show how separable the original conditions were by words alone.
D. **Lexicon lens on word-matched pairs.** Paired difference in logit-lens necessity-minus-rejection (met minus notmet), per layer, with sign test.
E. **Behaviour.** A-minus-B margin; accuracy = met->B, notmet->A. If accuracy < 0.6 the model "does not behaviourally revise" and
any decodable signal is reported as representation-without-use, not as revision.
F. **Causal steering.** Direction = met-minus-notmet mean residual difference from F1-F3 (all groups); apply to F4 items (48 per label).
Induction: add it at the last token of notmet prompts at layer L. Removal: subtract it from met prompts. Controls: 4 norm-matched random directions
orthogonal to it (seed 20261216). Pass at layer L if mean induction <= -0.5 logits (toward B), mean removal >= +0.5, and
|mean induction| / median |control| >= 2.0. Every layer reported.

## Verdict rule
- POSITIVE (structure-level representation): >= 3 consecutive decodable layers in the primary model AND the same holds in the replication model.
- CAUSAL POSITIVE additionally needs F to pass at >= 1 decodable layer in the primary model.
- NEGATIVE: no decodable layer in the primary model.
- MIXED: anything else.
Regardless of verdict, the v0.1.1 headline (hidden old belief after correction) is withdrawn because its rule did not separate conditions.

## Not changed after seeing data
Thresholds, folds, seeds, models, layers and prompts above. Any deviation will be listed in RESULTS_v02.md under "Deviations".

