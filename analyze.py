"""Builds tables, graphs and error analysis from results/results.jsonl."""
import json, re, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eqa

R = [json.loads(l) for l in open("colab_out/results/results.jsonl")]
by = {r["name"]: r for r in R}
import os; os.makedirs("figures", exist_ok=True); os.makedirs("results_final", exist_ok=True)

# ---- main table
rows = []
for r in R:
    rows.append([r["name"], r["kind"], f'{r["params"]/1e6:.1f}M', r["n_train"], r["epochs"], r["max_len"],
                 "window" if r["window"] else "truncate", f'{r["EM"]:.1f}', f'{r["F1"]:.1f}', f'{r["train_time_s"]/60:.1f}'])
hdr = ["run", "model", "params", "train Qs", "epochs", "max_len", "long ctx", "EM", "F1", "time (min)"]
with open("results_final/table_main.md", "w") as f:
    f.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
    for x in rows: f.write("| " + " | ".join(map(str, x)) + " |\n")
print(open("results_final/table_main.md").read())

# ---- truncation table (re-evaluation of the same model at shorter input lengths)
trunc = []
for r in R:
    if r.get("eval_variants"):
        trunc.append((r["name"], r["max_len"], r["EM"], r["F1"]))
        for v in r["eval_variants"]: trunc.append((r["name"], v["max_len"], v["EM"], v["F1"]))
with open("results_final/table_truncation.md", "w") as f:
    f.write("| model | eval max_len | EM | F1 |\n|---|---|---|---|\n")
    for t in trunc: f.write(f"| {t[0]} | {t[1]} | {t[2]:.1f} | {t[3]:.1f} |\n")
print(open("results_final/table_truncation.md").read())

# ---- figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for r in R:
    ep = [h["epoch"] for h in r["history"]]
    ax[0].plot(ep, [h["train_loss"] for h in r["history"]], marker="o", label=r["name"])
    ax[1].plot(ep, [h["val_loss"] for h in r["history"]], marker="o", label=r["name"])
    ax[2].plot(ep, [h["F1"] for h in r["history"]], marker="o", label=r["name"])
for a, t in zip(ax, ["Training loss", "Validation loss", "Validation F1"]): a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=.3)
ax[2].legend(fontsize=7); plt.tight_layout(); plt.savefig("figures/curves.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
names = [r["name"] for r in R]; x = range(len(R))
ax[0].bar(x, [r["EM"] for r in R], .4, label="EM"); ax[0].bar([i + .4 for i in x], [r["F1"] for r in R], .4, label="F1")
ax[0].set_xticks([i + .2 for i in x]); ax[0].set_xticklabels(names, rotation=60, ha="right", fontsize=7); ax[0].legend(); ax[0].set_title("EM / F1")
ax[1].bar(x, [r["train_time_s"] / 60 for r in R]); ax[1].set_xticks(list(x)); ax[1].set_xticklabels(names, rotation=60, ha="right", fontsize=7); ax[1].set_title("Training time (min)")
ax[2].scatter([r["train_time_s"] / 60 for r in R], [r["F1"] for r in R])
for r in R: ax[2].annotate(r["name"], (r["train_time_s"] / 60, r["F1"]), fontsize=6)
ax[2].set_xlabel("train time (min)"); ax[2].set_ylabel("F1"); ax[2].set_title("Accuracy vs cost")
plt.tight_layout(); plt.savefig("figures/comparison.png", dpi=150); plt.close()

if trunc:
    plt.figure(figsize=(5, 3.5))
    for n in sorted({t[0] for t in trunc}):
        pts = sorted((t[1], t[3]) for t in trunc if t[0] == n)
        plt.plot(*zip(*pts), marker="o", label=n)
    plt.xlabel("max input length at inference"); plt.ylabel("F1"); plt.grid(alpha=.3); plt.legend(fontsize=7); plt.title("Effect of truncation")
    plt.tight_layout(); plt.savefig("figures/truncation.png", dpi=150); plt.close()

# ---- error analysis on best model
best = max(R, key=lambda r: r["F1"])
_, va = eqa.load(best["n_train"], len(best["final_preds"]))
assert list(va["id"]) == list(best["val_ids"]), "validation subset mismatch"
print("val ids match")
ids = dict(zip(best["val_ids"], range(len(best["val_ids"]))))
def qtype(gold):
    if re.fullmatch(r"[\d,.\s%$]+|.*\b(1[0-9]{3}|20[0-9]{2})\b.*", gold) and re.search(r"\d", gold):
        return "date" if re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b|january|february|march|april|may|june|july|august|september|october|november|december", gold.lower()) else "number"
    if len(gold.split()) >= 4: return "long (>=4 words)"
    if len(gold.split()) >= 2 and gold[0].isupper(): return "name (multi-word)"
    if gold[:1].isupper(): return "name (single)"
    return "other"
stat = collections.defaultdict(lambda: [0, 0, 0.0])
errs = []
for i in range(len(va["id"])):
    g = va["answers"][i]["text"][0]; p = best["final_preds"][i]
    t = qtype(g); e = max(eqa.em(p, a) for a in va["answers"][i]["text"]); f = max(eqa.f1(p, a) for a in va["answers"][i]["text"])
    stat[t][0] += 1; stat[t][1] += e; stat[t][2] += f
    if e == 0: errs.append((i, g, p, f, t))
with open("results_final/table_by_type.md", "w") as f:
    f.write(f"Best model: {best['name']}\n\n| gold answer type | n | EM | F1 |\n|---|---|---|---|\n")
    for t, (n, e, fs) in sorted(stat.items()): f.write(f"| {t} | {n} | {100*e/n:.1f} | {100*fs/n:.1f} |\n")
print(open("results_final/table_by_type.md").read())

def reason(ctx, q, g, p, f):
    gn, pn = eqa.norm(g), eqa.norm(p)
    if not pn: return "no valid span predicted"
    if gn in pn: return "over-long span: prediction contains the gold answer plus extra words"
    if pn in gn: return "under-long span: prediction is only part of a multi-word answer"
    if f > 0: return "partial overlap: boundary error on the span"
    if p in ctx and re.search(r"\d", g) and not re.search(r"\d", p): return "numeric/date question answered with a non-numeric span"
    if re.search(r"\d", g) and re.search(r"\d", p): return "wrong number/date: another figure in the paragraph was chosen (distractor)"
    return "wrong entity: model picked a different span of the same type (distractor / insufficient reasoning)"
errs.sort(key=lambda x: (x[4], x[0]))
chosen, seen = [], collections.Counter()
for e in errs:                                    # diversify over answer types
    if seen[e[4]] < 3: chosen.append(e); seen[e[4]] += 1
for e in errs:
    if len(chosen) >= 14: break
    if e not in chosen: chosen.append(e)
with open("results_final/error_analysis.md", "w", encoding="utf-8") as f:
    f.write(f"# Error analysis ({best['name']}) - {len(errs)} of {len(va['id'])} questions have EM=0\n\n")
    for k, (i, g, p, fs, t) in enumerate(chosen[:14], 1):
        f.write(f"**{k}. [{t}]** Q: {va['question'][i]}  \nGold: `{g}` | Predicted: `{p}` | F1={fs:.2f}  \nContext: ...{va['context'][i][max(0, va['answers'][i]['answer_start'][0]-120):va['answers'][i]['answer_start'][0]+len(g)+80]}...  \nReason: {reason(va['context'][i], va['question'][i], g, p, fs)}\n\n")
print(open("results_final/error_analysis.md", encoding="utf-8").read())
