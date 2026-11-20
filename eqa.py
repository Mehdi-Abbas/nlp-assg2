"""DS5007 NLP A2 - Extractive QA on SQuAD 1.1 (CPU-friendly). Author: Mehdi Abbas (25K-7601).

Approaches
  A1  small Transformer encoder trained from scratch (two heads: start / end)
  A2  fine-tuned pretrained DistilBERT
  A3  DistilBERT with overlapping windows (sliding window, stride) vs. truncation

Usage:  python eqa.py <experiment>   (see EXPERIMENTS at the bottom)
Results are appended to results/results.jsonl, checkpoints go to checkpoints/.
"""
import collections, json, math, os, re, string, sys, time
import numpy as np
import torch, torch.nn as nn
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, AutoConfig

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)
os.makedirs("results", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)
PRE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "distilbert")  # local copy of distilbert-base-uncased
tok = AutoTokenizer.from_pretrained(PRE)

# ---------------------------------------------------------------- data
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
def _read(fn):
    rows = []
    for art in json.load(open(os.path.join(DATA, fn), encoding="utf-8"))["data"]:
        for p in art["paragraphs"]:
            for q in p["qas"]:
                rows.append({"id": q["id"], "context": p["context"], "question": q["question"],
                             "answers": {"text": [a["text"] for a in q["answers"]],
                                         "answer_start": [a["answer_start"] for a in q["answers"]]}})
    return Dataset.from_list(rows)

def load(n_train, n_val, seed=0):
    """Official SQuAD v1.1 JSON (data/train-v1.1.json, data/dev-v1.1.json), random subsets."""
    tr = _read("train-v1.1.json").shuffle(seed=seed).select(range(n_train))
    va = _read("dev-v1.1.json").shuffle(seed=seed).select(range(n_val))
    return tr[:], va[:]   # plain dicts of lists

def prep_train(ex, max_len, stride, window):
    """Tokenise (question, context). window=False -> truncate context to max_len;
    window=True -> overlapping windows of max_len with `stride` overlap."""
    enc = tok(ex["question"], ex["context"], truncation="only_second", max_length=max_len,
              stride=stride if window else 0, return_overflowing_tokens=window,
              return_offsets_mapping=True, padding="max_length")
    smap = enc["overflow_to_sample_mapping"] if window else list(range(len(ex["question"])))
    S, E = [], []
    for i, offs in enumerate(enc["offset_mapping"]):
        a = ex["answers"][smap[i]]
        sc = a["answer_start"][0]; ec = sc + len(a["text"][0])
        seq = enc.sequence_ids(i)
        cs = seq.index(1); ce = len(seq) - 1 - seq[::-1].index(1)
        if offs[cs][0] > sc or offs[ce][1] < ec:      # answer not inside this window
            S.append(0); E.append(0); continue
        s = cs
        while s <= ce and offs[s][0] <= sc: s += 1
        e = ce
        while e >= cs and offs[e][1] >= ec: e -= 1
        S.append(s - 1); E.append(e + 1)
    enc["start_positions"], enc["end_positions"], enc["smap"] = S, E, smap
    return enc

def prep_eval(ex, max_len, stride, window):
    enc = tok(ex["question"], ex["context"], truncation="only_second", max_length=max_len,
              stride=stride if window else 0, return_overflowing_tokens=window,
              return_offsets_mapping=True, padding="max_length")
    smap = enc["overflow_to_sample_mapping"] if window else list(range(len(ex["question"])))
    for i in range(len(enc["input_ids"])):
        seq = enc.sequence_ids(i)
        enc["offset_mapping"][i] = [o if seq[k] == 1 else None for k, o in enumerate(enc["offset_mapping"][i])]
    enc["smap"] = smap
    return enc

def to_tensors(enc, keys):
    return {k: torch.tensor(enc[k]) for k in keys}

# ---------------------------------------------------------------- metrics (official SQuAD v1.1)
def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())
def f1(p, g):
    p, g = norm(p).split(), norm(g).split()
    c = collections.Counter(p) & collections.Counter(g); ns = sum(c.values())
    if ns == 0: return 0.0
    pr, rc = ns / len(p), ns / len(g); return 2 * pr * rc / (pr + rc)
def em(p, g): return float(norm(p) == norm(g))
def score(preds, exs):
    E = F = 0
    for p, ex in zip(preds, [dict(zip(exs, v)) for v in zip(*exs.values())]):
        E += max(em(p, g) for g in ex["answers"]["text"]); F += max(f1(p, g) for g in ex["answers"]["text"])
    return 100 * E / len(exs["id"]), 100 * F / len(exs["id"])

# ---------------------------------------------------------------- models
class ScratchQA(nn.Module):
    """Small Transformer encoder (from scratch) + start/end linear heads."""
    def __init__(self, vocab, d=192, layers=3, heads=4, ff=768, max_len=384, drop=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0); self.pos = nn.Embedding(max_len, d)
        self.seg = nn.Embedding(2, d); self.ln = nn.LayerNorm(d); self.drop = nn.Dropout(drop)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True), layers)
        self.start = nn.Linear(d, 1); self.end = nn.Linear(d, 1)   # two prediction heads
    def forward(self, input_ids, attention_mask, token_type_ids=None, **_):
        p = torch.arange(input_ids.size(1), device=input_ids.device)[None]
        x = self.drop(self.ln(self.emb(input_ids) + self.pos(p) + self.seg(token_type_ids)))
        h = self.enc(x, src_key_padding_mask=(attention_mask == 0))
        return self.start(h).squeeze(-1), self.end(h).squeeze(-1)

def make_model(kind):
    if kind == "scratch": return ScratchQA(tok.vocab_size)
    if os.path.exists(os.path.join(PRE, "model.safetensors")): return AutoModelForQuestionAnswering.from_pretrained(PRE)
    return AutoModelForQuestionAnswering.from_config(AutoConfig.from_pretrained(PRE))   # weights come from the checkpoint

def logits(model, kind, b):
    if kind == "scratch": return model(**b)
    o = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]); return o.start_logits, o.end_logits

# ---------------------------------------------------------------- train / eval
def train(model, kind, tr_enc, epochs, bs, lr, log):
    keys = ["input_ids", "attention_mask", "token_type_ids", "start_positions", "end_positions"]
    T = to_tensors(tr_enc, keys); n = len(T["input_ids"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.06 * steps), max(0.0, (steps - s) / (0.94 * steps))))
    ce = nn.CrossEntropyLoss(); hist = []; t0 = time.time(); step = 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n); tot = 0; cnt = 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; b = {k: v[idx] for k, v in T.items()}
            # trim padding in batch for speed
            L = int(b["attention_mask"].sum(1).max()); b = {k: (v[:, :L] if v.dim() == 2 else v) for k, v in b.items()}
            s, e = logits(model, kind, b)
            loss = (ce(s, b["start_positions"]) + ce(e, b["end_positions"])) / 2
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(idx); cnt += len(idx); step += 1
            if step % 50 == 0: print(f"  ep{ep} step{step}/{steps} loss {tot/cnt:.3f} {time.time()-t0:.0f}s", flush=True)
        hist.append({"epoch": ep + 1, "train_loss": tot / cnt, "elapsed": time.time() - t0}); log(hist[-1])
        yield hist
    return

@torch.no_grad()
def predict(model, kind, va, max_len, stride, window, bs=64, max_ans=30, return_val_loss=False):
    enc = prep_eval(va, max_len, stride, window)
    T = to_tensors(enc, ["input_ids", "attention_mask", "token_type_ids"]); n = len(T["input_ids"])
    model.eval(); SL, EL = [], []
    for i in range(0, n, bs):
        b = {k: v[i:i + bs] for k, v in T.items()}
        L = int(b["attention_mask"].sum(1).max()); b = {k: v[:, :L] for k, v in b.items()}
        s, e = logits(model, kind, b)
        pad = max_len - L; SL.append(torch.nn.functional.pad(s, (0, pad), value=-1e4)); EL.append(torch.nn.functional.pad(e, (0, pad), value=-1e4))
    SL = torch.cat(SL).numpy(); EL = torch.cat(EL).numpy()
    best = {}
    for i in range(n):
        j = enc["smap"][i]; offs = enc["offset_mapping"][i]
        for s in np.argsort(SL[i])[-20:][::-1]:
            for e in np.argsort(EL[i])[-20:][::-1]:
                if offs[s] is None or offs[e] is None or e < s or e - s + 1 > max_ans: continue
                sc = SL[i][s] + EL[i][e]
                if j not in best or sc > best[j][0]:
                    best[j] = (sc, va["context"][j][offs[s][0]:offs[e][1]])
    return [best.get(j, (0, ""))[1] for j in range(len(va["id"]))]

def val_loss(model, kind, va, max_len, stride, window):
    enc = prep_train(va, max_len, stride, window)
    T = to_tensors(enc, ["input_ids", "attention_mask", "token_type_ids", "start_positions", "end_positions"])
    model.eval(); ce = nn.CrossEntropyLoss(); tot = 0
    with torch.no_grad():
        for i in range(0, len(T["input_ids"]), 64):
            b = {k: v[i:i + 64] for k, v in T.items()}
            L = int(b["attention_mask"].sum(1).max()); sp, ep_ = b["start_positions"], b["end_positions"]
            b = {k: v[:, :L] for k, v in b.items() if v.dim() == 2}; b["start_positions"], b["end_positions"] = sp, ep_
            s, e = logits(model, kind, b)
            tot += ((ce(s, b["start_positions"]) + ce(e, b["end_positions"])) / 2).item() * len(b["input_ids"])
    return tot / len(T["input_ids"])

def run(name, kind, n_train, n_val=1000, epochs=2, bs=32, lr=5e-5, max_len=384, stride=128,
        window=False, eval_max_len=None, eval_window=None, save=True):
    """Train one configuration and log EM/F1/time. eval_* let us evaluate with a different input length."""
    print(f"\n=== {name} ===", flush=True)
    tr, va = load(n_train, n_val)
    t0 = time.time(); tr_enc = prep_train(tr, max_len, stride, window)
    model = make_model(kind); nparams = sum(p.numel() for p in model.parameters())
    epoch_log = []
    for hist in train(model, kind, tr_enc, epochs, bs, lr, lambda h: None):
        vl = val_loss(model, kind, va, max_len, stride, window)
        preds = predict(model, kind, va, max_len, stride, window)
        e, f = score(preds, va); hist[-1].update(val_loss=vl, EM=e, F1=f); print("  ", hist[-1], flush=True)
    train_time = time.time() - t0
    em_, f1_ = hist[-1]["EM"], hist[-1]["F1"]
    rec = dict(name=name, kind=kind, n_train=n_train, epochs=epochs, max_len=max_len, window=window, stride=stride,
               params=nparams, train_time_s=train_time, EM=em_, F1=f1_, history=hist)
    if save: torch.save(model.state_dict(), f"checkpoints/{name}.pt")
    # optional re-evaluation at another input length / mode (truncation study)
    for (ml, w) in (eval_max_len or []):
        t1 = time.time(); p = predict(model, kind, va, ml, stride, w); e, f = score(p, va)
        rec.setdefault("eval_variants", []).append(dict(max_len=ml, window=w, EM=e, F1=f, infer_s=time.time() - t1))
        print(f"   eval max_len={ml} window={w}: EM {e:.1f} F1 {f:.1f}", flush=True)
    rec["final_preds"] = predict(model, kind, va, max_len, stride, window)
    rec["val_ids"] = va["id"]
    with open("results/results.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
    return model

# ---------------------------------------------------------------- experiments
NV = 300   # validation questions (CPU budget)
EXPERIMENTS = {
    # Approach 1: small Transformer from scratch (windowed input), data size 3k vs 10k
    "scratch": lambda: [run(f"scratch_{n}", "scratch", n, n_val=NV, epochs=ep, bs=16, lr=1e-3, max_len=192, window=True, stride=48)
                        for n, ep in ((3000, 5), (10000, 4))],
    # Approach 2: fine-tune pretrained DistilBERT, data size 500 / 2000 (truncate at 256), also eval at shorter lengths
    "ft": lambda: [run(f"distilbert_{n}", "bert", n, n_val=NV, epochs=2, bs=16, lr=5e-5, max_len=256, window=False,
                       eval_max_len=[(128, False), (64, False)] if n == 2000 else None) for n in (500, 2000)],
    "ft2000": lambda: [run("distilbert_2000", "bert", 2000, n_val=NV, epochs=2, bs=8, max_len=256, window=False,
                           eval_max_len=[(128, False), (64, False)])],
    # Approach 3: truncation vs overlapping windows at short max_len=128 (same data)
    "window": lambda: [run("distilbert_trunc128", "bert", 1000, n_val=NV, epochs=2, bs=8, max_len=128, window=False),
                       run("distilbert_win128", "bert", 1000, n_val=NV, epochs=2, bs=8, max_len=128, window=True, stride=32)],
}
if __name__ == "__main__":
    EXPERIMENTS[sys.argv[1]]()
