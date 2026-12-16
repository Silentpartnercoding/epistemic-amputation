"""Extract last-token residuals (all layers), logit-lens lexicon scores, A/B margins; then causal steering."""
import os, sys, json, math, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch, transformers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import stimuli
import pretrained_protocol as pp

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--no-steer", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(0); torch.set_num_threads(8)
tok = transformers.AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
layers = model.model.layers; norm = model.model.norm; head = model.lm_head
NL = len(layers)

def chat(t):
    kw = dict(tokenize=False, add_generation_prompt=True)
    try: return tok.apply_chat_template([{"role": "user", "content": t}], enable_thinking=False, **kw)
    except TypeError: return tok.apply_chat_template([{"role": "user", "content": t}], **kw)

def ids_of(words):
    s = set()
    for w in words:
        for v in (w, w.strip()):
            i = tok(v, add_special_tokens=False).input_ids
            if i: s.add(i[0])
    return sorted(s)
A = ids_of(("A", " A")); B = ids_of(("B", " B"))
NEC = ids_of(pp.NECESSITY_WORDS); REJ = ids_of(pp.REJECTION_WORDS)
def lse(x, ids): return torch.logsumexp(x[..., ids], dim=-1)

@torch.no_grad()
def run(prompts, bs=8):
    H, margins, nmr = [], [], []
    for i in range(0, len(prompts), bs):
        enc = tok([chat(p) for p in prompts[i:i+bs]], return_tensors="pt", padding=True)
        out = model(**enc, output_hidden_states=True)
        hs = torch.stack([h[:, -1] for h in out.hidden_states], 1)  # b x (NL+1) x d
        H.append(hs.half().numpy())
        lg = out.logits[:, -1].float()
        margins += (lse(lg, A) - lse(lg, B)).tolist()
        # logit lens on each layer output (hidden_states[1..NL]); last one already normed in HF, apply norm to intermediates only
        ll = []
        for L in range(1, NL + 1):
            h = hs[:, L]
            h = h if L == NL else norm(h)
            x = head(h).float()
            ll.append((lse(x, NEC) - lse(x, REJ)))
        nmr.append(torch.stack(ll, 1).numpy())
    return np.concatenate(H), np.array(margins), np.concatenate(nmr)

items = stimuli.items()
H, M, N = run([r["prompt"] for r in items])
np.savez_compressed(f"{args.out}/wm.npz", H=H, margin=M, nmr=N)
json.dump([{k: v for k, v in r.items() if k != "prompt"} for r in items], open(f"{args.out}/wm_items.json", "w"))
orig = [dict(scenario=s["id"], event=s["event"], condition=c, prompt=pp.prompt(s, c, "belief")) for s in pp.scenarios() for c in pp.CONDITIONS]
H2, M2, N2 = run([r["prompt"] for r in orig])
np.savez_compressed(f"{args.out}/orig.npz", H=H2, margin=M2, nmr=N2)
json.dump(orig, open(f"{args.out}/orig_items.json", "w"))
print("extracted", H.shape, H2.shape, flush=True)
if args.no_steer: sys.exit()

# ---- F. causal steering ----
fam = np.array([r["family"] for r in items]); y = np.array([r["y"] for r in items])
tr = fam != "F4"; te = fam == "F4"
Hf = H.astype(np.float32)
prom = [r["prompt"] for r in items]
te_not = [prom[i] for i in np.where(te & (y == 0))[0]]
te_met = [prom[i] for i in np.where(te & (y == 1))[0]]
base_not = M[te & (y == 0)]; base_met = M[te & (y == 1)]
g = torch.Generator().manual_seed(20261216)

@torch.no_grad()
def margins_with(prompts, L, delta, bs=8):
    # L indexes hidden_states (1..NL) -> output of block L-1
    def hook(_m, _i, out):
        h = out if torch.is_tensor(out) else out[0]
        h = h.clone(); h[:, -1, :] += delta
        return h if torch.is_tensor(out) else (h, *out[1:])
    hd = layers[L - 1].register_forward_hook(hook)
    try:
        res = []
        for i in range(0, len(prompts), bs):
            enc = tok([chat(p) for p in prompts[i:i+bs]], return_tensors="pt", padding=True)
            lg = model(**enc).logits[:, -1].float()
            res += (lse(lg, A) - lse(lg, B)).tolist()
        return np.array(res)
    finally:
        hd.remove()

steer = []
for L in range(1, NL + 1):
    d = torch.tensor(Hf[tr & (y == 1), L].mean(0) - Hf[tr & (y == 0), L].mean(0))
    ind = margins_with(te_not, L, d) - base_not
    rem = margins_with(te_met, L, -d) - base_met
    ctl = []
    for _ in range(4):
        r = torch.randn(d.shape, generator=g)
        r -= (r @ d) / (d @ d).clamp_min(1e-12) * d
        r *= d.norm() / r.norm()
        ctl.append(float((margins_with(te_not, L, r) - base_not).mean()))
    med = float(np.median(np.abs(ctl)))
    row = dict(layer=L, dnorm=float(d.norm()), induction=float(ind.mean()), removal=float(rem.mean()),
               controls=ctl, selectivity=float(abs(ind.mean()) / max(med, 1e-9)))
    row["pass"] = bool(row["induction"] <= -0.5 and row["removal"] >= 0.5 and row["selectivity"] >= 2.0)
    steer.append(row); print(json.dumps(row), flush=True)
json.dump(steer, open(f"{args.out}/steer.json", "w"), indent=1)
print("done")

