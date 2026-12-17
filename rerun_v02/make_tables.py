"""Build per-layer tables (markdown) from analysis.json + steer.json for each model."""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
out = []
for name in ["qwen2.5-0.5b-instruct", "qwen3-0.6b"]:
    d = os.path.join(here, "results", name)
    a = json.load(open(f"{d}/analysis.json"))
    st = {r["layer"]: r for r in json.load(open(f"{d}/steer.json"))} if os.path.exists(f"{d}/steer.json") else {}
    b = a["behaviour"]
    out.append(f"### {name} ({a['n_layers']} layers)\n")
    out.append(f"Behaviour: accuracy {b['accuracy']:.3f}; answered B (no) in {b['frac_B_met']:.1%} of met and {b['frac_B_notmet']:.1%} of not-met prompts; "
               f"mean A-B margin met {b['mean_margin_met']:.2f}, not-met {b['mean_margin_notmet']:.2f}.\n")
    out.append(f"Bag-of-words, word-matched folds: {a['bow_wordmatched_acc']:.3f}. Bag-of-words, v0.1.1 amputated vs sham (4-fold CV): {a['bow_orig_amputated_vs_sham_cv_acc']:.3f}.\n")
    out.append(f"Decodable layers (prereg rule): {a['decodable_layers']} (longest consecutive run {a['longest_consecutive_decodable']}).\n")
    art = a["artifact_logit_lens"]
    out.append("v0.1.1 rule with logit lens, band " + f"{art['band'][0]}-{art['band'][-1]}: " + "; ".join(
        f"{c} fired {art[c]['rule_fired']}/16 (chose B {art[c]['choice_B']}/16)" for c in ["formed", "amputated", "sham", "copied", "value"]) + "\n")
    out.append("| layer | DoM AUROC | null 99th pct | p | logreg acc | lens NmR met-notmet | decodable | induction | removal | selectivity | causal pass |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in a["layers"]:
        s = st.get(r["layer"], {})
        f = lambda k, fmt="{:.3f}": (fmt.format(s[k]) if k in s else "")
        out.append(f"| {r['layer']} | {r['dom_auc']:.3f} | {r['null_p99']:.3f} | {r['p']:.4f} | {r['logreg_acc']:.3f} | "
                   f"{r.get('lens_nmr_met_minus_notmet', float('nan')):.3f} | {'yes' if r['decodable'] else 'no'} | "
                   f"{f('induction')} | {f('removal')} | {f('selectivity', '{:.2f}')} | {('yes' if s.get('pass') else 'no') if s else ''} |")
    out.append("")
open(os.path.join(here, "results", "TABLES.md"), "w").write("\n".join(out))
print("\n".join(out))

