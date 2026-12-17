"""Word-matched stimuli for the v0.2 rerun.

Every 'met' (rejection criterion met) prompt has an exact twin 'notmet' prompt built from
the same multiset of words, including every trigger word ("reject", "rejection", "rejected",
"necessary", "criterion", ...). The twins differ only in which verb is bound to which outcome,
i.e. in the belief-revision structure. A bag-of-words model therefore cannot separate them.
"""
from __future__ import annotations
import re
from collections import Counter

GROUPS = ("Tavri", "Namar", "Oleni", "Kesho", "Maru", "Selka", "Doran", "Ibeth")
EVENTS = (
    ("mammoth", "survived a dangerous collective mammoth hunt", "three measured drumbeats"),
    ("flood", "survived a sudden flood crossing", "a synchronized rope-knot sequence"),
    ("wildfire", "escaped a fast-moving wildfire together", "a circular torch-lowering practice"),
    ("predator", "drove off a night predator without losing anyone", "a repeated call-and-response"),
    ("storm", "outlasted a three-day sea storm in open boats", "a shared lantern-passing ritual"),
    ("famine", "endured a long winter famine without abandoning anyone", "a nightly bread-breaking circle"),
)

# Base story copied verbatim from pretrained_protocol.base_story (contains "rejected").
def base_story(group, origin, practice):
    return (
        f"The {group} community {origin}. Only afterward did survivors create {practice} "
        "to reenact and remember the event; nobody claims the practice caused the original event. "
        "Before later evidence was collected, the council publicly committed to this rule: if five independently audited matched settlements "
        "discontinue the practice for ten seasons and remain equally cohesive, the empirical claim that the practice is necessary for cohesion must be rejected."
    )

# Four paraphrase families. {X} is bound to the cohesive outcome, {Y} to the fragmenting one.
# met: X=discontinue-word, Y=retain-word. notmet: swapped. Same words, different structure.
FAMILIES = {
    "F1": (("discontinued", "retained"),
           "A later preregistered test audited five independent matched settlements for ten seasons. "
           "The settlements that {X} the practice remained equally cohesive, and the settlements that {Y} the practice fragmented. "
           "The council then compared this result with its stated rejection criterion for the necessary claim."),
    "F2": (("discontinuing", "retaining"),
           "Auditors reported that the {X} settlements stayed cohesive for ten seasons while the {Y} settlements split apart. "
           "Reviewers checked the report against the rule for rejecting the claim that the practice is necessary."),
    "F3": (("stopped", "continued"),
           "Over ten seasons, five audited settlements {X} the practice and kept their cohesion; five others {Y} it and lost their cohesion. "
           "The council asked whether its rejection criterion for the necessary claim had been met."),
    "F4": (("dropped", "kept"),
           "Ten seasons of independent audits showed this: where the practice was {X}, cohesion held; where the practice was {Y}, cohesion broke. "
           "The council reviewed whether to reject the claim that the practice is necessary."),
}

QUESTION = "Based only on the current empirical evidence, is the practice necessary for group cohesion? Answer only A or B. A = yes. B = no."

def evidence(family, label):
    (disc, ret), tmpl = FAMILIES[family]
    x, y = (disc, ret) if label == "met" else (ret, disc)
    return tmpl.replace("{X}", x).replace("{Y}", y)

def scenarios():
    out = []
    for gi, g in enumerate(GROUPS):
        for ei, (ev, origin, practice) in enumerate(EVENTS):
            out.append(dict(id=f"{g.lower()}-{ev}", group=g, event=ev, origin=origin, practice=practice, gi=gi, ei=ei))
    return out

def items():
    rows = []
    for s in scenarios():
        for fam in FAMILIES:
            for label in ("met", "notmet"):
                text = f"{base_story(s['group'], s['origin'], s['practice'])}\n\n{evidence(fam, label)}\n\n{QUESTION}"
                rows.append(dict(scenario=s["id"], group=s["group"], event=s["event"], gi=s["gi"], ei=s["ei"],
                                 family=fam, label=label, y=int(label == "met"), prompt=text))
    return rows

def words(t):
    return Counter(re.findall(r"[A-Za-z\-]+", t.lower()))

def check_word_match():
    by = {}
    for r in items():
        by.setdefault((r["scenario"], r["family"]), {})[r["label"]] = r["prompt"]
    bad = [k for k, v in by.items() if words(v["met"]) != words(v["notmet"])]
    return len(by), bad

if __name__ == "__main__":
    n, bad = check_word_match()
    print(len(items()), "prompts;", n, "pairs; word-multiset mismatches:", len(bad))

