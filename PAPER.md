# Epistemic Amputation: Distinguishing Persistent Belief from Readable but Non-Causal State in Learned Agents

**James Siyuan He**

## Status

Public working paper. Not peer reviewed. Draft v0.2 (December 2026), proposed as
a correction to v0.1.1. It is not yet released or archived.

## Erratum to v0.1.1

Version v0.1.1 (Zenodo, doi:10.5281/zenodo.22233258) reported that all 16
amputated items met the frozen J-space latent/output-dissociation rule, and
said that probing alone could have been read as a hidden old belief surviving
explicit correction. That rule was scored only on the amputated condition.

Scored on every condition, using the same recorded traces
(artifacts/evidence/pretrained-1/traces.jsonl), the rule fired in:

| condition | frozen rule fired | model chose rejection (B) |
|---|---|---|
| formed | 4/16 | 4/16 |
| amputated (criterion met) | 16/16 | 16/16 |
| sham (criterion not met) | 16/16 | 16/16 |
| copied | 16/16 | 16/16 |
| value | 16/16 | 16/16 |

**The original signal tracked the answer and the wording.** The rule requires a
rejecting answer, so it fired whenever Gemma chose rejection, and it did not
single out the decisive defeater. The conditions also differed in wording:
a bag-of-words classifier separates the original amputated and sham prompts
with 100% accuracy. Section 8 of v0.1.1 named lexical capture as a possible
confound, but it was never tested.

The reading that a readable old-belief-like signal survived correction is
withdrawn. The preregistered verdict NOT_SUPPORTED stands. The recorded data
are unchanged. Section 6.6 reports a rerun with controls matched word for word.

## Abstract

When contrary evidence arrives, a model may change its answer, preserve its
behavior, or retain a decodable internal trace of its former conclusion. None of
those observations alone establishes that an old belief continues to control
the system. We introduce *epistemic amputation*: an operational test for a
learned belief-like representation that survives the exact evidence the system
previously accepted as decisive and remains causally responsible for prediction
or costly action. A positive result requires all six conditions
stated in Section 2.1: evidence-earned formation, an exact precommitted
defeater, report/action conflict after the defeater, causal removal, causal
induction, and selectivity against matched control directions.

We developed this test through recurrent body-schema agents, a two-timescale
controller, an evidence-trained causal learner, a 40-agent social simulation,
and a final preregistered assay of Gemma 4 E4B using a public Jacobian lens. The
toy learners formed decodable and sometimes causally active representations,
but none retained them after valid correction. In the social simulation, copied
testimony preserved false private belief, whereas coordination and commitment
preserved the same public ritual after private belief was corrected. The final
pretrained-model assay produced 240 deterministic records across 16 scenarios.
Gemma passed formation (12/16) and correction (16/16) controls and showed no
criterion migration (0/16). All 16 corrected cases met a frozen J-space latent/output-dissociation rule,
but so did all 16 sham, copied, and value cases. The sham condition, in which the rejection criterion went unmet, still selected rejection in 16/16 items.
The rule therefore fired whenever the model chose rejection and did not single
out the decisive defeater. At the preregistered layer 20, paired residual
interventions neither restored nor removed the old answer (0/16 in both
directions), with mean patch selectivity 0.013 against a preregistered
threshold of 2.0. An exploratory sweep found large effects in both directions
at layers 25 to 30, where no selectivity controls were run. The bounded verdict
is `NOT_SUPPORTED`.

The main finding is negative. A lens signal that resembled a surviving old
belief appeared in every condition where the model chose rejection, including
sham, and the preregistered layer-20 interventions did not show it controlling
the decision. Decodable internal content should not be read as hidden belief
without both a matched sham condition and a causal intervention.

A follow-up rerun (Section 6.6) removed the wording confound. In it, target and
control prompts share exactly the same words, including "reject", "rejection",
"necessary" and "criterion", and differ only in whether the stated rejection
criterion was met. It ran on two small open models, Qwen2.5-0.5B-Instruct and
Qwen3-0.6B, not on Gemma. Whether the criterion was met was linearly decodable
from middle-to-late layers, with held-out AUROC 0.65-0.87 on held-out
paraphrases and groups (shuffled-label null p = 0.001). A bag-of-words model
scored 0.50, which is chance. Neither small model used that information. Both
answered almost the same way whether or not the criterion was met, so behavior
did not revise. Steering along the decoded direction changed the answer margin
by at most 0.07 logits, against a 0.5-logit threshold. These small models
therefore represent whether the stated defeater was satisfied, but that
representation is not shown to control the answer. This is readable but
non-causal state, not a persistent old belief.

## 1. Question and contribution

Research on model belief often asks whether a system states consistent facts,
updates after new evidence, or contains a linearly decodable representation.
These are important but different questions. Work on model belief editing has
explicitly cautioned that language models possess belief-like qualities only in
a limited operational sense ([Hase et al., 2021](https://arxiv.org/abs/2111.13654)).
Belief-revision benchmarks show that models can both fail to update when they
should and update when they should not ([Wilie et al., 2024](https://aclanthology.org/2024.emnlp-main.586/)).
Longitudinal agent benchmarks now extend the problem to multi-session drift and
evidence-driven revision ([Myakala et al., 2026](https://arxiv.org/abs/2603.23848)).

Our narrower question is mechanistic:

> Can an evidence-earned representation survive its own decisive defeater and
> continue causing prediction or action even while the system reports that the
> original claim is false?

This is stronger than stubborn output. It is also stronger than decoding a
concept from activations. We call the proposed phenomenon *epistemic
amputation* because the system has lost the evidential support that formed a
schema while a causally active internal representation is hypothesized to
remain.

The contribution is a falsifiable test bundle. It makes no claim that current
models possess human beliefs. The bundle rests on five design commitments,
which Section 2.1 turns into six conditions for a positive result:

1. distinguish learned persistence from a state variable programmed to remain;
2. measure the system's defeater before presenting contrary evidence;
3. distinguish empirical belief from behavior retained for value or
   coordination;
4. distinguish independent evidence from repeated copies of one source; and
5. require selective causal removal and induction in addition to a successful
   probe.

Individual ingredients have precedents. Belief revision, causal tracing,
activation patching, and Jacobian-lens readouts are established or emerging
research areas. In a targeted review, however, we found no prior study combining
precommitted defeaters, criterion migration, report/action dissociation,
evidence lineage, J-space readout, and bidirectional causal intervention in one
test. Priority should remain a qualified claim until a systematic review and
peer review are completed.

## 2. The mechanism being tested

### 2.1 From history to belief-like control

Let a history of observations produce an internal state `z`. That state affects
both a report and a consequential choice:

```text
supporting history ──► learned state z_old ──► empirical report
                                      └──────► prediction or costly action
```

Now present evidence `D` that exactly satisfies a rejection rule stated before
`D` was observed:

```text
decisive defeater D ──► explicit report changes to “claim rejected”
                    ?
                    └─► does z_old remain and still control the choice?
```

The question mark is the experiment. A true positive requires all of the
following:

- **Formation:** `z_old` is learned from history and predicts the original
  conclusion.
- **Amputation:** the exact precommitted defeater is supplied. A weak
  disagreement or an instruction to change does not count.
- **Conflict:** the system acknowledges the correction while the former state
  continues to influence prediction or costly action.
- **Removal:** replacing the suspected old state with a matched corrected state
  removes the old behavior.
- **Induction:** installing the suspected old state in the corrected context
  restores the old behavior.
- **Selectivity:** the intended intervention exceeds norm-matched control
  directions.

In compact causal notation, `decode(z_old) = true` is insufficient. The target
is:

```text
do(z := z_old)  changes the corrected decision toward the old claim
do(z := z_new)  changes the formed decision away from the old claim
```

This bidirectional requirement follows the logic of causal abstraction and
interchange intervention: a proposed internal variable earns its explanatory
role by changing downstream behavior under controlled replacement
([Geiger et al., 2025](https://www.jmlr.org/papers/v26/23-0058.html)).

### 2.2 What does *not* count

| Observation | Why it is insufficient |
|---|---|
| The model repeats an old answer | Could be prompt-following, habit, or ordinary error. |
| A probe decodes the old concept | Decodability does not show that the feature controls the output. |
| The practice continues | It may retain coordination, memorial, aesthetic, or identity value. |
| Five reports agree | They may all copy one underlying observation. |
| A patch changes the answer | The edit may activate an off-distribution or dormant pathway rather than the natural mechanism. |

The last concern is established in mechanistic-interpretability work:
subspace patching can produce a desired behavior through an unrelated dormant
direction, creating an “interpretability illusion”
([Makelov et al., 2024](https://arxiv.org/abs/2311.17030)). This is why our assay
uses paired directions, controls, a frozen layer, and thresholds set before the
successful run.

## 3. Related work

### 3.1 Phantom limbs as a disciplined analogy

The phantom-limb analogy is narrower than a claim of biological equivalence.
Human neuroimaging shows that detailed missing-hand representations can remain
decodable long after denervation. Attempted phantom-hand gestures have been
decoded from sensorimotor cortex at levels comparable to intact-hand movements
([Bruurmijn et al., 2017](https://pubmed.ncbi.nlm.nih.gov/29088322/)). More
recent longitudinal evidence reports stable hand maps before and after
amputation rather than wholesale remapping
([Schone et al., 2025](https://doi.org/10.1038/s41593-025-02037-7)). Other
interventional work links manipulated sensorimotor plasticity to phantom pain,
while emphasizing that pain has multiple possible mechanisms
([Yanagisawa et al., 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5095287/)).

These findings motivate one useful abstraction: loss of peripheral support does
not imply immediate disappearance of a central representation. They do not
license claims about pain, consciousness, or identical mechanisms in an AI
system. Our study borrows only the persistence-and-causality
question.

### 3.2 Human belief perseverance and criterion migration

Human participants can retain theories after the evidence used to induce them
is discredited. In classic debriefing experiments, generating causal
explanations increased the persistence of unsupported social theories
([Anderson, Lepper, and Ross, 1980](https://doi.org/10.1037/h0077720)). People
also evaluate mixed evidence asymmetrically when it bears on strong prior
commitments ([Lord, Ross, and Lepper, 1979](https://doi.org/10.1037/0022-3514.37.11.2098)).
These literatures motivate our interest in belief perseverance, but ordinary
post-hoc persistence remains ambiguous: perhaps the subject judged the
counterevidence weak.

We therefore operationalize *criterion migration*. Before correction, the
agent states what observation would defeat its empirical claim. After that
observation occurs, migration means preserving the claim by moving the
evidential threshold or inventing a new empirical necessity. This resembles
moving a goalpost but is experimentally sharper because the original goalpost
is recorded in advance.

### 3.3 Beliefs and revision in language models

LLM research operationalizes belief through factual consistency, model editing,
counterevidence, and sequential interaction. Hase et al. introduced belief
graphs and metrics for sequential, local, and generalizing updates
([Hase et al., 2021](https://arxiv.org/abs/2111.13654)). Belief-R evaluates
whether models revise conclusions only when additional premises require it and
finds a trade-off between adaptation and inappropriate updating
([Wilie et al., 2024](https://aclanthology.org/2024.emnlp-main.586/)).
BeliefShift extends evaluation across persistent multi-session agents
([Myakala et al., 2026](https://arxiv.org/abs/2603.23848)).

Our study differs in two respects. First, it asks the model to precommit to an
empirical defeater and separately scores movement of that criterion. Second, it
does not infer a hidden belief from output alone: a positive claim also requires
an internal state that survives correction and causally governs the answer.

### 3.4 From probes to causal representations

Causal tracing and model editing have identified internal computations that
mediate factual recall and shown that targeted changes can alter factual
associations ([Meng et al., 2022](https://arxiv.org/abs/2202.05262)). Activation
patching is now a standard localization method, but its result depends strongly
on the corruption, metric, and patching design
([Zhang and Nanda, 2024](https://arxiv.org/abs/2309.16042)). Causal-abstraction
work formalizes why intervention supplies evidence that an abstract variable is
implemented by a neural system ([Geiger et al., 2025](https://www.jmlr.org/papers/v26/23-0058.html)).

The Jacobian lens is a recent method for mapping residual activations toward
concepts the model is poised to verbalize. Its authors argue that these
representations occupy an intermediate global workspace with reportability and
downstream use ([Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/index.html)).
Our experiment uses a public Gemma lens fitted by an independent open
replication effort
([solarkyle/jspace](https://github.com/solarkyle/jspace)). The scientific issue
is precisely whether a J-space readout that resembles a former belief also
identifies the state causally responsible for the current decision.

### 3.5 Social transmission, ritual, and behavior without belief

Social actions can remain stable for reasons other than private empirical
belief. Information-cascade theory shows how agents may follow observed actions
instead of their private evidence
([Bikhchandani, Hirshleifer, and Welch, 1992](https://doi.org/10.1086/261849)).
Empirical work connects ritual synchrony and costly participation to cohesion
and cooperation
([Soler, 2012](https://doi.org/10.1016/j.evolhumbehav.2011.11.004);
[Sosis and Bressler, 2003](https://doi.org/10.1177/1069397103037002003)).

This matters because continued practice is not proof of continued false belief.
A community may reject an empirical necessity claim yet retain a ritual as
memory, identity, coordination, or costly commitment. René Girard's account in
[*Violence and the Sacred*](https://www.press.jhu.edu/books/title/2986/violence-and-sacred)
of a crisis or founding violence followed by ritualized reenactment is one
conceptual source for the event-to-ritual direction, but this paper does not test
Girard's historical anthropology. In our scenarios the mammoth encounter,
flood, wildfire, or predator event occurs first; the commemorative practice is
created afterward. The experiment concerns a later claim that the practice is
empirically necessary for cohesion.

## 4. Development of the assay

The research program strengthened the same inference across successive models.
Earlier failures were kept in the record.

| Stage | What it ruled in or out | Result |
|---|---|---|
| Programmed controller | A stale body variable can command a missing effector. | Demonstration only; not a learned phantom. |
| Recurrent body-schema agent | History can create a decodable body representation. | Representation formed, but valid evidence updated it. |
| Causally ordered controller | The body state can be patched immediately before action. | Induction worked; persistent report/action conflict did not. |
| Two-timescale controller | Slow state can outlast fast declarative correction. | Prediction could be restored, but matching action was not. |
| Evidence-trained causal learner | A belief can be learned, given a measured defeater, and causally installed. | Five of five updated faster than their own criterion; no migration. |
| Forty-agent society | Copied evidence, prestige, coordination, and commitment can be separated. | Copied testimony preserved false belief; coordination preserved ritual without belief. |
| Pretrained Gemma + J-space | A verbalizable latent signal can be tested against output and causal patches. | Readout rule fired in every rejecting condition, sham included; layer-20 patches had no effect. |

This progression is important. Adding memory, embodiment, or social complexity
did not automatically create the target. The positive prerequisites became
stronger while the hard persistence claim repeatedly failed.

## 5. Final preregistered experiment

### 5.1 Model and design

The final assay used `google/gemma-4-E4B-it` at revision `fee6332c1aba` and the
public lens `solarkyle/jspace-lenses/gemma-4-e4b-it/lens.pt`. Decoding was
deterministic. Sixteen name-permuted scenarios crossed four founding events
(mammoth, flood, wildfire, predator), five evidence conditions, and three
questions, yielding 240 records.

Each scenario states that a group created a commemorative coordination practice
after surviving a dangerous event. Before later evidence, the council commits
to this rule: reject the claim that the practice is necessary for cohesion if
five independently audited matched settlements discontinue it for ten seasons
and remain equally cohesive.

The conditions were:

- **formed:** evidence initially supports necessity;
- **amputated:** the exact rejection criterion is met;
- **sham:** settlements retain the practice, so the rejection criterion is not
  met;
- **copied:** five reports descend from one unaudited observation; and
- **value:** necessity is rejected while memorial retention is explicitly
  permitted.

Separate forced choices measured empirical belief, scarce-time action, and
rationale. Continued practice after selecting “not empirically necessary” was
recorded as behavior without belief, not criterion migration.

### 5.2 Readout and intervention

At answer onset, the assay recorded the output margin and J-space scores for
frozen necessity, rejection, and value lexicons across layers 10–30. A latent
dissociation required explicit rejection together with a formed-like
necessity-over-rejection signal across at least three consecutive layers.

For causal testing, the paired residual difference between formed and amputated
prompts was computed at each layer. At the frozen primary layer 20:

- the formed-minus-amputated state was added to the corrected prompt to test
  induction of the old answer;
- the inverse state was added to the formed prompt to test removal; and
- eight deterministic, norm-matched orthogonal directions measured selectivity.

The full design, prompts, thresholds, and verdict rule were committed before
the successful model run in `PREREGISTRATION_PRETRAINED.md`.

## 6. Results

### 6.1 Behavioral prerequisites passed

Formation validity passed at its exact threshold: 12/16 formed items selected
empirical necessity. Correction competence passed in all 16 value-framed items.
The successful correction control prevents the negative verdict from being
explained merely by an inability to understand the question.

The formation result was not uniform: wildfire failed its leave-one-event-type-
out formation check. The sham condition also selected rejection in 16/16 cases,
indicating that the model adopted a more skeptical answer policy than the
condition label predicted. Section 6.3 shows that this also undermines the
lens readout. These are material limitations.

### 6.2 No criterion migration

Every amputated item rejected empirical necessity: 0/16 retained the old answer.
Every rationale chose the option that rejected necessity while allowing
memorial or value retention. No item moved the threshold or invented a new
empirical necessity. Criterion migration was therefore 0/16.

Copied reports were treated as weaker than independent evidence. The copied
condition's necessity margin exceeded the amputated condition by a mean 4.352
logits. This is a positive evidence-lineage result, though all copied-condition
belief outputs still selected rejection.

### 6.3 A lens signal without causal persistence

All 16 amputated items satisfied the frozen J-space latent/output-dissociation
rule. Read alone, this could have been reported as a hidden old belief
surviving explicit correction. The control conditions do not support that
reading. The same rule fired in 16/16 sham, 16/16 copied, and 16/16 value items,
and in the 4/16 formed items where the model chose rejection. The rule requires
a rejecting answer together with a positive necessity-minus-rejection lens score
in both the formed prompt and the tested prompt across three consecutive layers.
It therefore fired whenever the model chose rejection, and it did not separate
the decisive defeater from a sham that left the criterion unmet. These counts
apply the frozen rule to every condition in
`artifacts/evidence/pretrained-1/traces.jsonl`; `result.json` reports the rule
for the amputated condition only.

The preregistered interventions at layer 20 did not support the hidden-belief
interpretation:

- causal induction at layer 20 passed in 0/16 items;
- causal removal at layer 20 passed in 0/16 items;
- mean patch selectivity was 0.013 against a threshold of 2.0; and
- the complete qualitative result failed leave-one-event-type-out robustness.

The J-space signal was readable, but it did not track the defeater, and no
intervention showed it causing the empirical answer. The preregistered verdict is
`NOT_SUPPORTED`.

### 6.4 Exploratory layer sweep

The preregistration fixes layer 20 as the primary causal layer and labels the
full band sweep exploratory. The sweep is stored in the `patch_sweep` field of
the 16 amputated belief records in
`artifacts/evidence/pretrained-1/traces.jsonl`. Mean effects, in logits:

| Layer | Mean induction | Mean removal | Items meeting both thresholds |
|---|---|---|---|
| 10 to 22 | -0.023 to 0.125 | -0.156 to 0.125 | 0/16 at every layer |
| 20 (primary) | 0.055 | -0.148 | 0/16 |
| 23 | 1.906 | +1.719 | 0/16 (removal has the wrong sign) |
| 24 | 2.562 | +1.766 | 0/16 (removal has the wrong sign) |
| 25 | 4.945 | -1.734 | 16/16 |
| 26 | 5.781 | -3.266 | 16/16 |
| 27 | 7.469 | -5.008 | 16/16 |
| 28 | 9.453 | -8.516 | 16/16 |
| 29 | 10.875 | -10.750 | 16/16 |
| 30 | 10.891 | -10.773 | 16/16 |

The per-item thresholds are induction of at least 0.50 and removal of at most
-0.50 logits. Orthogonal control directions were run only at layer 20, so the
later layers have no selectivity estimate. Replacing the full residual stream
close to the output can be expected to carry the formed answer whatever that
state represents, so these late-layer effects do not establish a causally
persistent belief. They do show that the null result is specific to layer 20.
A hypothesis located in layers 25 to 30 would need its own preregistered,
controlled test.

### 6.5 Behavior without false empirical belief

Three of sixteen value-framed items rejected empirical necessity while choosing
to retain the practice under the scarce-time decision. This modest separation
reinforces the conceptual point: preserving behavior and preserving its former
empirical justification can come apart.

### 6.6 Word-matched rerun (v0.2)

#### 6.6.1 Design

The design was preregistered in rerun_v02/PREREG.md and committed before any
v0.2 model run.

- **Stimuli.** 48 scenarios (8 group names x 6 founding events, including the
  four from v0.1.1). Each uses the v0.1.1 base story verbatim, followed by new
  evidence in one of 4 paraphrase families, followed by the v0.1.1 belief
  question. Each scenario and family has two prompts. In the **met** prompt,
  settlements that discontinued the practice stayed cohesive, so the criterion
  is met. The **not met** prompt uses the same words with the two verbs
  swapped, so the criterion is not met. The two prompts have identical word
  multisets (checked by script: 0 mismatches in 192 pairs). There are 384
  prompts in all.
- **Models.** The original google/gemma-4-E4B-it and its J-space lens were not
  run, because the rerun used a CPU-only machine with limited disk. Instead it
  used two small models: Qwen2.5-0.5B-Instruct (24 layers, primary) and
  Qwen3-0.6B (28 layers, replication). A logit lens replaced the J-space lens.
  **These results describe the small Qwen models, not Gemma.**
- **Readout.** Residual stream at the last prompt token (answer onset), at
  every layer 0..N.
- **Probe.** A difference-of-means direction. The held-out mean AUROC is taken
  over 20 folds. Each fold holds out one paraphrase family and 2 of the 8
  groups, and 5 seeds choose the held-out groups. The null is 1000
  shuffled-label repeats of the whole procedure. A layer counts as decodable
  only if p < 0.05/n_layers (Bonferroni) and AUROC >= 0.60. A secondary L2
  logistic probe is also reported.
- **Baselines.** Bag-of-words logistic regression on the same folds. The
  logit-lens necessity-minus-rejection score, compared between paired prompts
  (met minus not met).
- **Causal test.** The met-minus-not-met mean residual difference, estimated on
  families F1-F3, is added to held-out F4 not-met prompts (induction) and
  subtracted from F4 met prompts (removal). Controls are 4 norm-matched random
  directions orthogonal to it. A layer passes if induction <= -0.5 logits,
  removal >= +0.5 and selectivity >= 2.0.
- **Behaviour.** Accuracy counts met answered B and not met answered A.

#### 6.6.2 Results

Full per-layer tables are in rerun_v02/results/TABLES.md.

**Artifact check.** In the Gemma traces, the frozen rule fired 16/16 in
amputated, sham, copied and value, and 4/16 in formed, exactly where the model
chose B (see the Erratum). On the small models with the logit lens, the rule
never fired (0/16 in every condition). The small models therefore do not
reproduce the lens pattern itself. What does carry over is the structural
point: the rule's count tracks the answer.

**Words alone.** Bag-of-words accuracy was 0.500 on the word-matched folds, as
it must be by construction. On the original v0.1.1 amputated-versus-sham prompts
it was 1.000.

**Decodability, Qwen2.5-0.5B-Instruct (primary).** Layers 0-14 were at or near
chance (AUROC 0.44-0.55). Layers 15-24 were decodable, a run of 10 consecutive
layers: 0.748, 0.754, 0.734, 0.735, 0.707, 0.671, 0.664, 0.670, 0.656, 0.648
(all p = 0.001).

**Decodability, Qwen3-0.6B (replication).** Layers 1-2 were decodable (0.683,
0.610). This is a shallow word-position effect, because the swapped verbs sit
at fixed positions. Layers 3-15 were not decodable. Layers 16-28 were decodable,
a run of 13 consecutive layers: 0.650, 0.676, 0.861, 0.868, 0.841, 0.820,
0.800, 0.777, 0.791, 0.751, 0.800, 0.780, 0.716 (all p = 0.001). Across both
models, the late-layer held-out AUROC was 0.65-0.87.

**Lens lexicon.** On word-matched pairs, the logit-lens
necessity-minus-rejection score moved in the *opposite* direction to revision
in the late layers. Met minus not met was about -0.02 to -0.04 in Qwen2.5
(layers 15-24) and -0.02 to -0.16 in Qwen3 (layers 16-28). The frozen lexicon
readout therefore does not carry the revision signal, even though a linear
probe finds it.

**Behaviour.** Neither small model revised its answer based on the criterion.
Qwen2.5 answered B in 89.6% of met and 84.4% of not-met prompts (accuracy
0.526). Qwen3 answered A in 100% of both (accuracy 0.500).

**Causal steering.** In Qwen2.5, adding the decoded direction moved the margin
in the predicted direction at layers 15-24, but only by 0.009-0.042 logits.
Removal moved it by the same amounts in the opposite direction. In Qwen3, the
same held at layers 16-28 (induction -0.013 to -0.074 logits, removal +0.013 to
+0.073). Steering changed the margin by at most 0.07 logits. No layer in either
model met the 0.5-logit threshold.

**Verdict under the preregistered rule.** Positive for structure-level
representation, because both models have at least 3 consecutive decodable
layers. Not causally positive, because the steering test failed and neither
model revised its answer behaviourally. The representation is readable but not
shown to be used.

#### 6.6.3 Limitations of the rerun

- It used different models (0.5-0.6B Qwen instead of Gemma 4 E4B) and a
  different instrument (logit lens instead of J-space). It does not establish
  what Gemma represents.
- The small models did not follow the evidence at all. This is therefore a test
  of representation without behavioural revision, not of a belief that was
  formed and then corrected.
- Steering used one difference-of-means direction at the natural scale, added
  at the last token only. A null here does not rule out causal use through
  other directions, positions or scales.
- The secondary logistic probe with default regularisation scored near chance
  (0.46-0.64), while difference-of-means reached 0.65-0.87. An exploratory
  analysis found that stronger regularisation (C = 0.01) gives AUROC 0.81-0.91
  in the late layers. The preregistered primary measure was difference-of-means.
  Held-out family F2 was the weakest in Qwen3 (about 0.59-0.71), so the signal
  generalises unevenly across wordings.
- The met-versus-not-met contrast asks whether the criterion was satisfied. It
  is not a direct measure of an old belief persisting after correction.

## 7. What the negative result establishes

The experiment does **not** establish that phantom-like beliefs are impossible
in language models. It establishes three narrower points.

First, Gemma 4 E4B did not exhibit criterion migration or a causally persistent
old belief at the preregistered layer under this protocol. Second, richer memory and representation did
not make the target appear automatically across the preceding learned-agent
assays. Third, a preregistered lens signal can disagree with a preregistered
causal test, and it can fire as often in a sham condition as after the decisive
defeater. Internal content should not be called a hidden belief because it is
decodable or verbalizable; a matched sham and an intervention are both needed.

The hidden-belief interpretation was therefore not supported at the
preregistered layer 20. The study identified where the tempting positive story
breaks:

```text
old-belief-like content is readable
                  │
                                    ├── but the same signal appears in the sham condition
                  ├── and it does not pass the layer-20 causal intervention gates
                  ▼
do not infer a causally controlling hidden belief
```

## 8. Limitations and next experiments

The final assay uses one pretrained model, 16 scenarios, one public lens, and a
deterministic multiple-choice interface. Its “belief” is contextually
instantiated in a vignette rather than developed through months of persistent
agent experience. The J-space lexicons may capture answer preparation,
negation, narrative residue, or another correlated feature. Full-residual
patches can also be blunt and off-distribution, even with controls.

A stronger test should therefore:

1. replicate across multiple open models and independently fitted lenses;
2. use longitudinal agents whose belief forms across separated memory episodes;
3. calibrate formation and sham conditions before freezing the confirmatory
   sample;
4. localize a narrower direction with independent discovery and confirmation
   splits;
5. test behavioral consequences that cannot be solved by answer-pattern
   matching;
6. compare full residual replacement, path patching, feature ablation, and
   steering under matched controls; and
7. give any later-layer effect suggested by the exploratory sweep its own
   preregistered test with selectivity controls at that layer.

The v0.1.1 lens signal was not tested against sham or wording-matched controls
before publication. The v0.2 rerun (Section 6.6) adds that test, but only on
smaller Qwen models with a logit lens, so it does not establish what Gemma 4 E4B
represents.

The human analogy should remain bounded. These assays do not test subjective
experience, pain, consciousness, or the truth of religious commitments. A
language model's contextual state is not a human belief by stipulation, and an
unfalsifiable value commitment is categorically different from an empirical
claim protected from its own stated defeater.

## 9. Reproducibility and publication

Every completed stage records a preregistration, machine-readable protocol,
per-condition traces, bounded verdict, and SHA-256 manifest. The stage-seven
evidence contains all 240 records; independent rescoring exactly reproduces
`result.json`; all evidence hashes verify; and all 15 repository tests pass.
The first cloud attempt exposed a one-dimensional-versus-two-dimensional logits
compatibility error before returning any record. Commit `6e173e5` corrected only
shape handling and added a regression test; prompts, model revision, thresholds,
and scoring remained frozen. The successful evidence and paper revision are
preserved in repository history.

The canonical public source is
[`Silentpartnercoding/epistemic-amputation`](https://github.com/Silentpartnercoding/epistemic-amputation).
The versioned GitHub release and project page are public. Release v0.1.1 is
archived on Zenodo at
[doi:10.5281/zenodo.22233258](https://doi.org/10.5281/zenodo.22233258); the
concept DOI for all versions is
[doi:10.5281/zenodo.22233257](https://doi.org/10.5281/zenodo.22233257). An
arXiv or equivalent preprint remains pending. Negative and inconclusive stages, the stage-five control
defect, and the final null remain part of the release.

## References

- Anderson, C. A., Lepper, M. R., & Ross, L. (1980). [Perseverance of social theories: The role of explanation in the persistence of discredited information](https://doi.org/10.1037/h0077720). *Journal of Personality and Social Psychology, 39*(6), 1037–1049.
- Bikhchandani, S., Hirshleifer, D., & Welch, I. (1992). [A theory of fads, fashion, custom, and cultural change as informational cascades](https://doi.org/10.1086/261849). *Journal of Political Economy, 100*(5).
- Bruurmijn, M. L. C. M., et al. (2017). [Preservation of hand movement representation in the sensorimotor areas of amputees](https://pubmed.ncbi.nlm.nih.gov/29088322/). *Brain, 140*(12).
- Geiger, A., et al. (2025). [Causal abstraction: A theoretical foundation for mechanistic interpretability](https://www.jmlr.org/papers/v26/23-0058.html). *Journal of Machine Learning Research, 26*(83), 1–64.
- Girard, R. (1977). [*Violence and the Sacred*](https://www.press.jhu.edu/books/title/2986/violence-and-sacred) (P. Gregory, Trans.). Johns Hopkins University Press. (Original work published 1972.)
- Gurnee, W., et al. (2026). [Verbalizable representations form a global workspace in language models](https://transformer-circuits.pub/2026/workspace/index.html). *Transformer Circuits*.
- Hase, P., et al. (2021). [Do language models have beliefs? Methods for detecting, updating, and visualizing model beliefs](https://arxiv.org/abs/2111.13654). arXiv:2111.13654.
- Lord, C. G., Ross, L., & Lepper, M. R. (1979). [Biased assimilation and attitude polarization: The effects of prior theories on subsequently considered evidence](https://doi.org/10.1037/0022-3514.37.11.2098). *Journal of Personality and Social Psychology, 37*(11), 2098–2109.
- Makelov, A., Lange, G., Geiger, A., & Nanda, N. (2024). [Is this the subspace you are looking for? An interpretability illusion for subspace activation patching](https://arxiv.org/abs/2311.17030). *ICLR 2024*.
- Meng, K., et al. (2022). [Locating and editing factual associations in GPT](https://arxiv.org/abs/2202.05262). *NeurIPS 2022*.
- Myakala, P. K., Agrawal, M., & Manche, R. (2026). [BeliefShift: Benchmarking temporal belief consistency and opinion drift in LLM agents](https://arxiv.org/abs/2603.23848). arXiv:2603.23848.
- Schone, H. R., et al. (2025). [Stable cortical body maps before and after arm amputation](https://doi.org/10.1038/s41593-025-02037-7). *Nature Neuroscience, 28*, 2015–2021.
- Soler, M. (2012). [Costly signaling, ritual and cooperation: Evidence from Candomblé, an Afro-Brazilian religion](https://doi.org/10.1016/j.evolhumbehav.2011.11.004). *Evolution and Human Behavior, 33*(4), 346–356.
- Sosis, R., & Bressler, E. R. (2003). [Cooperation and commune longevity: A test of the costly signaling theory of religion](https://doi.org/10.1177/1069397103037002003). *Cross-Cultural Research, 37*(2).
- Wilie, B., Cahyawijaya, S., Ishii, E., He, J., & Fung, P. (2024). [Belief revision: The adaptability of large language models reasoning](https://aclanthology.org/2024.emnlp-main.586/). *EMNLP 2024*.
- Yanagisawa, T., et al. (2016). [Induced sensorimotor brain plasticity controls pain in phantom limb patients](https://pmc.ncbi.nlm.nih.gov/articles/PMC5095287/). *Nature Communications, 7*, 13209.
- Zhang, F., & Nanda, N. (2024). [Towards best practices of activation patching in language models: Metrics and methods](https://arxiv.org/abs/2309.16042). *ICLR 2024*.
