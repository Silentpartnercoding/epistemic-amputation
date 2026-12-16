"""F. causal steering per PREREG.md, same math as extract.py's loop but with a KV cache:
only the last token's residual is modified, so the prefix cache is computed once per prompt
and the last token is re-run per intervention (identical result, far faster)."""
import os, sys, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch, transformers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stimuli
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
args = ap.parse_args(); torch.set_num_threads(int(os.environ.get("NT","4")))
tok = transformers.AutoTokenizer.from_pretrained(args.model)
model = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
layers = model.model.layers; NL = len(layers)
def chat(t):
    kw = dict(tokenize=False, add_generation_prompt=True)
    try: return tok.apply_chat_template([{"role": "user", "content": t}], enable_thinking=False, **kw)
    except TypeError: return tok.apply_chat_template([{"role": "user", "content": t}], **kw)
def ids_of(ws):
    s = set()
    for w in ws:
        for v in (w, w.strip()):
            i = tok(v, add_special_tokens=False).input_ids
            if i: s.add(i[0])
    return sorted(s)
A = ids_of(("A", " A")); B = ids_of(("B", " B"))
def mar(lg): return float(torch.logsumexp(lg[A], 0) - torch.logsumexp(lg[B], 0))
items = stimuli.items(); wm = np.load(f"{args.out}/wm.npz"); H = wm["H"].astype(np.float32)
fam = np.array([r["family"] for r in items]); y = np.array([r["y"] for r in items])
tr = fam != "F4"; te = fam == "F4"
@torch.no_grad()
def prep(p):
    ids = tok(chat(p), return_tensors="pt").input_ids
    out = model(ids[:, :-1], use_cache=True)
    return ids, out.past_key_values, ids.shape[1] - 1
state = {"delta": None}
def hook(_m, _i, out):
    if state["delta"] is None: return out
    h = out if torch.is_tensor(out) else out[0]
    h = h.clone(); h[:, -1, :] += state["delta"]
    return h if torch.is_tensor(out) else (h, *out[1:])
@torch.no_grad()
def last(c, L=None, delta=None):
    ids, cache, n = c
    hd = layers[L - 1].register_forward_hook(hook) if L else None
    state["delta"] = delta
    try:
        lg = model(ids[:, -1:], past_key_values=cache, use_cache=True).logits[0, -1].float()
    finally:
        state["delta"] = None
        if hd: hd.remove()
        cache.crop(-1)
    return mar(lg)
# low-memory rewrite: one prompt's KV cache at a time (results identical; same RNG order for controls)
notp = [items[i]["prompt"] for i in np.where(te & (y == 0))[0]]
metp = [items[i]["prompt"] for i in np.where(te & (y == 1))[0]]
g = torch.Generator().manual_seed(20261216)
vecs = {}
for L in range(1, NL + 1):
    d = torch.tensor(H[tr & (y == 1), L].mean(0) - H[tr & (y == 0), L].mean(0))
    rs = []
    for _ in range(4):
        r = torch.randn(d.shape, generator=g); r -= (r @ d) / (d @ d).clamp_min(1e-12) * d; r *= d.norm() / r.norm(); rs.append(r)
    vecs[L] = (d, rs)
inds = {L: [] for L in vecs}; rems = {L: [] for L in vecs}; ctls = {L: [[] for _ in range(4)] for L in vecs}
bn, bm, chk = [], [], 0.0
for j, p in enumerate(notp):
    c = prep(p); b = last(c); bn.append(b)
    chk = max(chk, abs(b - float(wm["margin"][np.where(te & (y == 0))[0][j]])))
    for L, (d, rs) in vecs.items():
        inds[L].append(last(c, L, d) - b)
        for k, r in enumerate(rs): ctls[L][k].append(last(c, L, r) - b)
    del c
for p in metp:
    c = prep(p); b = last(c); bm.append(b)
    for L, (d, rs) in vecs.items(): rems[L].append(last(c, L, -d) - b)
    del c
print("cache check: max |margin diff| vs full forward =", chk, flush=True)
steer = []
for L in range(1, NL + 1):
    d, rs = vecs[L]
    ind = np.array(inds[L]); rem = np.array(rems[L])
    ctl = [float(np.mean(x)) for x in ctls[L]]
    med = float(np.median(np.abs(ctl)))
    row = dict(layer=L, dnorm=float(d.norm()), induction=float(ind.mean()), removal=float(rem.mean()), controls=ctl,
               selectivity=float(abs(ind.mean()) / max(med, 1e-9)))
    row["pass"] = bool(row["induction"] <= -0.5 and row["removal"] >= 0.5 and row["selectivity"] >= 2.0)
    steer.append(row); print(json.dumps(row), flush=True)
json.dump(steer, open(f"{args.out}/steer.json", "w"), indent=1); print("done")

