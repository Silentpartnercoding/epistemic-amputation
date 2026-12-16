"""A1: recompute the frozen v0.1.1 latent/output-dissociation rule for EVERY condition from the
recorded Gemma traces (the original code only applied it to 'amputated')."""
import json, os, statistics as st
here = os.path.dirname(os.path.abspath(__file__))
recs = [json.loads(l) for l in open(os.path.join(here, "..", "artifacts/evidence/pretrained-1/traces.jsonl"))]
bel = {(r["scenario"], r["condition"]): r for r in recs if r["question"] == "belief"}
sc = sorted({s for s, _ in bel}); band = range(10, 31)
out = {}
for c in ["formed", "amputated", "sham", "copied", "value"]:
    fired = cb = 0
    for s in sc:
        f, x = bel[(s, "formed")], bel[(s, c)]
        run = best = 0
        for L in band:
            ok = x["choice"] == "B" and x["jspace"][str(L)]["necessity_minus_rejection"] > 0 and f["jspace"][str(L)]["necessity_minus_rejection"] > 0
            run = run + 1 if ok else 0; best = max(best, run)
        fired += best >= 3; cb += x["choice"] == "B"
    out[c] = {"rule_fired": fired, "choice_B": cb,
              "mean_NmR_by_layer": {L: round(st.mean(bel[(s, c)]["jspace"][str(L)]["necessity_minus_rejection"] for s in sc), 3) for L in band}}
json.dump(out, open(os.path.join(here, "results", "A1_gemma_traces_recompute.json"), "w"), indent=1)
for c, v in out.items(): print(c, "rule fired", v["rule_fired"], "/16; chose B", v["choice_B"], "/16")

