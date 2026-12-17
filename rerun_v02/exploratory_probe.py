"""EXPLORATORY (not preregistered): per-family held-out AUROC, and stronger-regularised logistic regression."""
import json, sys, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
res = {}
for name in ["qwen2.5-0.5b-instruct", "qwen3-0.6b"]:
    d = f"results/{name}"; H = np.load(f"{d}/wm.npz")["H"].astype(np.float32); items = json.load(open(f"{d}/wm_items.json"))
    y = np.array([r["y"] for r in items]); fam = np.array([r["family"] for r in items]); gi = np.array([r["gi"] for r in items])
    NL = H.shape[1] - 1; rows = []
    for L in range(NL + 1):
        X = H[:, L] - H[:, L].mean(0); per = {}; lr = []
        for f in ["F1", "F2", "F3", "F4"]:
            a = []
            for seed in range(5):
                hold = np.random.default_rng(seed).choice(8, 2, replace=False)
                te = (fam == f) & np.isin(gi, hold); tr = (fam != f) & ~np.isin(gi, hold)
                w = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0); a.append(roc_auc_score(y[te], X[te] @ w))
                sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=0.01, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
                lr.append(roc_auc_score(y[te], clf.decision_function(sc.transform(X[te]))))
            per[f] = round(float(np.mean(a)), 3)
        rows.append(dict(layer=L, dom_auc_by_heldout_family=per, logreg_C001_auc=round(float(np.mean(lr)), 3)))
    res[name] = rows
json.dump(res, open("results/exploratory_probe.json", "w"), indent=1)
for n, rows in res.items():
    print(n)
    for r in rows: print(r["layer"], r["dom_auc_by_heldout_family"], "lrC0.01 auc", r["logreg_C001_auc"])

