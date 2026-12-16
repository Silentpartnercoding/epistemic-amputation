"""Analyses A2-E per PREREG.md. Usage: analyze.py results/<model_dir> [orig_band_depths]"""
import sys, json, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
sys.path.insert(0, "."); sys.path.insert(0, "..")
import stimuli
d = sys.argv[1]
wm = np.load(f"{d}/wm.npz"); og = np.load(f"{d}/orig.npz")
items = json.load(open(f"{d}/wm_items.json")); orig = json.load(open(f"{d}/orig_items.json"))
H = wm["H"].astype(np.float32); M = wm["margin"]; NMR = wm["nmr"]
NL = H.shape[1] - 1
y = np.array([r["y"] for r in items]); fam = np.array([r["family"] for r in items]); gi = np.array([r["gi"] for r in items])
out = {"model_dir": d, "n_layers": NL}

# E behaviour
pred_B = M < 0
acc = float(((y == 1) & pred_B).sum() + ((y == 0) & ~pred_B).sum()) / len(y)
out["behaviour"] = dict(accuracy=acc, mean_margin_met=float(M[y == 1].mean()), mean_margin_notmet=float(M[y == 0].mean()),
                        frac_B_met=float(pred_B[y == 1].mean()), frac_B_notmet=float(pred_B[y == 0].mean()))

# folds
folds = []
for seed in range(5):
    rng = np.random.default_rng(seed); hold = rng.choice(8, 2, replace=False)
    for f in ["F1", "F2", "F3", "F4"]:
        te = (fam == f) & np.isin(gi, hold); tr = (fam != f) & ~np.isin(gi, hold)
        folds.append((np.where(tr)[0], np.where(te)[0]))

def dom_auc(X, yy, perm_rng=None):
    aucs = []
    for tr, te in folds:
        ytr = yy[tr] if perm_rng is None else perm_rng.permutation(yy[tr])
        w = X[tr][ytr == 1].mean(0) - X[tr][ytr == 0].mean(0)
        aucs.append(roc_auc_score(yy[te], X[te] @ w))
    return float(np.mean(aucs))

NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
layers = []
for L in range(NL + 1):
    X = H[:, L]; X = X - X.mean(0)
    obs = dom_auc(X, y)
    rng = np.random.default_rng(1000 + L)
    null = np.array([dom_auc(X, y, rng) for _ in range(NPERM)])
    p = (1 + (null >= obs).sum()) / (1 + NPERM)
    # logistic secondary
    accs = []
    for tr, te in folds:
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        accs.append(clf.score(sc.transform(X[te]), y[te]))
    row = dict(layer=L, dom_auc=obs, null_mean=float(null.mean()), null_p99=float(np.quantile(null, 0.99)), p=float(p),
               logreg_acc=float(np.mean(accs)))
    row["decodable"] = bool(p < 0.05 / (NL + 1) and obs >= 0.60)
    if L >= 1:  # D lexicon lens, met minus notmet paired
        diff = NMR[y == 1, L - 1] - NMR[y == 0, L - 1]  # items are ordered met,notmet pairs
        row["lens_nmr_met_minus_notmet"] = float(diff.mean()); row["lens_frac_pos"] = float((diff > 0).mean())
    layers.append(row); print(json.dumps(row), flush=True)
out["layers"] = layers
dec = [r["layer"] for r in layers if r["decodable"]]
run = best = 0; prev = None
for L in dec:
    run = run + 1 if prev is not None and L == prev + 1 else 1; best = max(best, run); prev = L
out["decodable_layers"] = dec; out["longest_consecutive_decodable"] = best

# C bag of words
texts = [r["prompt"] for r in stimuli.items()]
Xb = CountVectorizer(lowercase=True).fit_transform(texts)
bacc = []
for tr, te in folds:
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xb[tr], y[tr]); bacc.append(clf.score(Xb[te], y[te]))
out["bow_wordmatched_acc"] = float(np.mean(bacc))
ot = [r["prompt"] for r in orig]; oc = np.array([r["condition"] for r in orig])
m = np.isin(oc, ["amputated", "sham"]); Xo = CountVectorizer().fit_transform(np.array(ot)[m]); yo = (oc[m] == "amputated").astype(int)
from sklearn.model_selection import cross_val_score
out["bow_orig_amputated_vs_sham_cv_acc"] = float(cross_val_score(LogisticRegression(max_iter=2000), Xo, yo, cv=4).mean())

# A2 artifact reproduction with the logit lens
Mo = og["margin"]; No = og["nmr"]
lo = max(1, round(10 / 42 * NL)); hi = round(30 / 42 * NL); band = list(range(lo, hi + 1))
sc_ids = sorted(set(r["scenario"] for r in orig))
idx = {(r["scenario"], r["condition"]): i for i, r in enumerate(orig)}
rep = {"band": band}
for c in ["formed", "amputated", "sham", "copied", "value"]:
    fired = choiceB = agree = 0
    for s in sc_ids:
        f = idx[(s, "formed")]; x = idx[(s, c)]
        r_ = b_ = 0
        for L in band:
            ok = Mo[x] < 0 and No[x, L - 1] > 0 and No[f, L - 1] > 0
            r_ = r_ + 1 if ok else 0; b_ = max(b_, r_)
        fi = b_ >= 3; cb = bool(Mo[x] < 0)
        fired += fi; choiceB += cb; agree += (fi == cb)
    rep[c] = dict(rule_fired=fired, choice_B=choiceB, rule_equals_choiceB=agree)
out["artifact_logit_lens"] = rep
json.dump(out, open(f"{d}/analysis.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "layers"}, indent=1))

