# Does our method transfer to the Epistemic Amputation paper?

Read-only review, 2026-12-16 ~03:10 PST. I read /workspace/epistemic-amputation-fix/repo (PAPER.md, rerun_v02/PREREG.md,
rerun_v02/stimuli.py, partial rerun logs) and changed nothing there. The rerun had not written its RESULTS_v02.md yet, so
nothing below depends on its outcome.

## The failure being fixed
In v0.1.1 the frozen "latent dissociation" rule fired in 16/16 amputated items, and also 16/16 in sham, copied and value.
The rule required choice == B plus a positive necessity-minus-rejection score from the lens, so it fired whenever the model
*rejected*. The conditions also differed in wording. The lexicon problem was named in the paper but never tested.

## What transfers

| Part of our method | Transfers to EA? | Would it have caught the "reject" artifact? |
|---|---|---|
| **Word-matched controls** (target and control share the same words, differing only in structure) | **Yes, directly.** The v0.2 rerun already does this: met/notmet twins with the same multiset of words, including "reject". | **Yes. This is the decisive control.** If target and control contain the same words, a word cannot separate them, so a rule that fires equally on both is exposed as lexical or behavioural, not structural. |
| **Bag-of-words baseline** (classifier on prompt text) | **Yes.** On the original v0.1.1 conditions it shows how separable amputated vs sham were by words alone. On word-matched twins it must be exactly 0.50, which doubles as a sanity check. | **Yes, as a diagnostic.** If BoW separates the original conditions well, any probe or lens signal on them is suspect. |
| **Shuffled-label nulls** (+ random-direction nulls) | **Yes.** Needed to say whether a held-out AUROC is above chance. | **Partly.** A shuffled null tests against chance, not against a confound. A lexically driven signal is *real* decodability of the word, so it beats the shuffled null. Nulls alone would **not** have caught "reject". They must be paired with word-matched controls. |
| **Pre-registration** (hypothesis, layers, metric, threshold fixed and committed before running; all layers reported) | **Yes.** EA already pre-registered its stages. The gap was that the *control* (does the rule fire on sham?) was not part of the verdict. Pre-register that the signal must separate target from word-matched controls. | **Partly.** It stops after-the-fact layer picking and threshold tuning. It catches the artifact only if the control comparison is written into the verdict rule beforehand. |
| **Held-out wording / paraphrase families** (train on one wording, test on another) | **Yes.** The v0.2 rerun holds out paraphrase families. | **Mostly.** A word shared across paraphrases still transfers, so it helps but is weaker than exact word matching. |
| **Token-swap perturbation** (a different perturbation type as a held-out measure) | **Only by analogy.** EA is a probing/lens study, not a perturbational-complexity study. The analogue is a *different readout* as a held-out check: e.g. a probe vs the logit/J-space lens, or a causal steering test. | **No, not on its own.** A lens keyed to "rejection" tokens reads "reject" too. |
| **Functional gate** (a score counts only if the model still works) | **Loosely.** EA's analogue is the behavioural check: does the model actually revise its answer (accuracy >= 0.6)? If not, a decodable signal is "representation without use". | **No.** The artifact was not caused by damage; it was a readout confound. |

## Verdict
The parts that transfer, and that would have caught the "reject" artifact, are the **word-matched controls** first, the
**bag-of-words baseline** second, and **held-out paraphrase** third. Shuffled and random nulls and pre-registration are
necessary hygiene, but on their own they would not have caught a lexical confound, because the lexical signal is genuinely
decodable. The token-swap perturbation and the functional gate belong to the zap-and-zip score and transfer only as the general
principles "confirm with a different instrument" and "check the model still behaves". The v0.2 rerun already applies the
word-matched, BoW, shuffled-null, pre-registration and held-out-family parts, which is the right set.

## Update after the EA rerun finished (read from /workspace/epistemic-amputation-fix/REVIEW.md, ~04:55 PST)
The rerun confirms the transfer verdict above:
- The artifact reproduced exactly: amputated, sham, copied and value all fired 16/16, matching Gemma's choice of B.
  **Words alone separated the original amputated vs sham prompts (bag-of-words accuracy 1.00).** That is the bag-of-words
  diagnostic catching the "reject" artifact.
- With **word-matched** pairs (bag-of-words 0.50 by construction), the criterion-met signal was still decodable in
  middle-to-late layers (held-out AUROC 0.65-0.75 on Qwen2.5-0.5B-Instruct, 0.65-0.87 on Qwen3-0.6B; shuffled-null p = 0.001).
  So once words are matched, what remains is structural.
- The behavioural check (their analogue of our functional gate) found the models do not act on it (accuracy 0.53 and 0.50),
  and steering did not change answers. Verdict there: positive for representation, not causal.
Net: word-matched controls plus the bag-of-words baseline are what caught the artifact. Shuffled nulls confirmed the
remaining signal was above chance. The perturbational pieces (token-swap, gate) were not used and were not needed.
