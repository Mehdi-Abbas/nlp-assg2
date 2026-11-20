# DS5007 NLP (Fall 2026) - Assignment 2: Extractive QA on SQuAD 1.1
**Mehdi Abbas (25K-7601)**

Three approaches were compared on SQuAD 1.1: (1) a small Transformer trained from scratch, (2) fine-tuned DistilBERT,
(3) DistilBERT with overlapping windows vs. truncation. Final results (1,000 dev questions): best model `distilbert_20000`, EM 69.7 / F1 79.6.

## Folder contents
| Path | What it is |
|---|---|
| `DS5007_A2_Report.pdf` | Technical report (6 pages): problem, dataset, approaches, results, error analysis, conclusions |
| `DS5007_A2_colab.ipynb` | Executed Colab notebook (T4 GPU) that produced all results, with outputs |
| `eqa.py` | Source code: data loading, models, training, windowing, prediction, official EM/F1 |
| `load_and_test.py` | Loads a checkpoint, answers a question or scores dev questions |
| `analyze.py` | Rebuilds tables, figures and error analysis from `colab_out/results/results.jsonl` |
| `colab_out/checkpoints/*.pt` | Trained weights (7 runs, see table below) |
| `colab_out/results/results.jsonl` | Per-run EM, F1, per-epoch train/validation loss, timings, predictions |
| `figures/` | Training/validation curves, comparison chart, truncation plot |
| `results_final/` | Result tables (`table_*.md`) and `error_analysis.md` (14 wrong predictions with reasons) |
| `data/` | Official SQuAD 1.1 `train-v1.1.json`, `dev-v1.1.json` |
| `distilbert/` | Tokenizer vocabulary and config of `distilbert-base-uncased` (no weights; they are inside the checkpoints) |

## Checkpoints and results (1,000 dev questions, one Colab T4)
| Checkpoint | Model | Train Qs | Input | EM | F1 | Train time |
|---|---|---|---|---|---|---|
| `scratch_5000.pt` | scratch Transformer (7.3M) | 5,000 | 192, windows | 2.7 | 7.8 | 1.5 min |
| `scratch_20000.pt` | scratch Transformer (7.3M) | 20,000 | 192, windows | 4.9 | 12.4 | 4.3 min |
| `distilbert_2000.pt` | DistilBERT (66.4M) | 2,000 | 384, truncate | 32.5 | 44.4 | 3.1 min |
| `distilbert_5000.pt` | DistilBERT | 5,000 | 384, truncate | 44.2 | 55.6 | 5.6 min |
| `distilbert_20000.pt` | DistilBERT | 20,000 | 384, truncate | 69.7 | 79.6 | 19.8 min |
| `distilbert_trunc128.pt` | DistilBERT | 10,000 | 128, truncate | 47.9 | 57.3 | 3.8 min |
| `distilbert_win128.pt` | DistilBERT | 10,000 | 128, windows (stride 32) | 61.8 | 72.7 | 7.6 min |

## Loading and testing a model
Requirements: Python 3, `pip install torch transformers datasets`. Run from this folder (CPU is fine).

    # answer one question
    python load_and_test.py --ckpt colab_out/checkpoints/distilbert_20000.pt --kind bert \
        --context "Alan Turing was a British mathematician and computer scientist. He introduced the concept of the Turing machine in 1936." \
        --question "In which year did Alan Turing introduce the Turing machine?"
    # -> Answer: 1936

    # score N dev questions (a subset of the report's 1,000-question dev subset, so numbers differ slightly)
    python load_and_test.py --ckpt colab_out/checkpoints/distilbert_20000.pt --kind bert --eval 200

Settings per checkpoint (must match how the model was trained):
- `distilbert_2000/5000/20000.pt`: defaults (`--kind bert --max_len 384`)
- `distilbert_trunc128.pt`: `--max_len 128`
- `distilbert_win128.pt`: `--max_len 128 --stride 32 --window`
- `scratch_*.pt`: `--kind scratch --max_len 192 --stride 48 --window`

## Reproducing the experiments
- **Colab (used for the reported results):** open `DS5007_A2_colab.ipynb`, set the runtime to T4 GPU, run all cells. Results and checkpoints are saved to Google Drive (`MyDrive/nlp_a2`); finished runs are skipped if you re-run after a disconnect. The notebook embeds a GPU-adapted copy of `eqa.py`.
- **Tables, figures, error analysis:** `python analyze.py` (uses `colab_out/results/results.jsonl`, writes `figures/` and `results_final/`).

## Notes
- All numbers are single-seed, from subsets of the training data (2k-20k of 87.6k questions) and a fixed random 1,000-question dev subset (about +/-1.5 points of noise).
- `eqa.py` in this folder builds DistilBERT from `distilbert/config.json` when the pre-trained weights file is absent, because the weights are loaded from the checkpoint. Training from `eqa.py` locally needs the original `model.safetensors` of `distilbert-base-uncased` in `distilbert/` (or use the Colab notebook, which downloads it).
