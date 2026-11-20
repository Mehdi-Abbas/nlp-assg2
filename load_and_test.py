"""DS5007 NLP A2 - Mehdi Abbas (25K-7601)
Load a saved checkpoint and answer a question (or evaluate on a SQuAD dev subset).

Examples
  python load_and_test.py --ckpt colab_out/checkpoints/distilbert_20000.pt --kind bert \
      --context "Alan Turing was a British mathematician. He introduced the Turing machine in 1936." \
      --question "In which year did Alan Turing introduce the Turing machine?"
  python load_and_test.py --ckpt colab_out/checkpoints/distilbert_20000.pt --kind bert --eval 200
Use --kind scratch for scratch_*.pt (needs --max_len 192 --window).  Requires data/ and distilbert/ (see README).
"""
import argparse, torch, eqa
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="bert", choices=["bert", "scratch"])
ap.add_argument("--context"); ap.add_argument("--question"); ap.add_argument("--eval", type=int, default=0)
ap.add_argument("--max_len", type=int, default=384); ap.add_argument("--stride", type=int, default=128); ap.add_argument("--window", action="store_true")
a = ap.parse_args()
m = eqa.make_model(a.kind); m.load_state_dict(torch.load(a.ckpt, map_location="cpu")); m.eval()
if a.context:
    ex = {"id": ["x"], "context": [a.context], "question": [a.question], "answers": [{"text": [""], "answer_start": [0]}]}
    print("Answer:", eqa.predict(m, a.kind, ex, a.max_len, a.stride, a.window)[0])
if a.eval:
    _, va = eqa.load(1000, a.eval)
    p = eqa.predict(m, a.kind, va, a.max_len, a.stride, a.window); print("EM %.1f  F1 %.1f" % eqa.score(p, va))
