| run | model | params | train Qs | epochs | max_len | long ctx | EM | F1 | time (min) |
|---|---|---|---|---|---|---|---|---|---|
| distilbert_2000 | bert | 66.4M | 2000 | 2 | 384 | truncate | 32.5 | 44.4 | 3.1 |
| distilbert_5000 | bert | 66.4M | 5000 | 2 | 384 | truncate | 44.2 | 55.6 | 5.6 |
| distilbert_20000 | bert | 66.4M | 20000 | 2 | 384 | truncate | 69.7 | 79.6 | 19.8 |
| distilbert_trunc128 | bert | 66.4M | 10000 | 2 | 128 | truncate | 47.9 | 57.3 | 3.8 |
| distilbert_win128 | bert | 66.4M | 10000 | 2 | 128 | window | 61.8 | 72.7 | 7.6 |
| scratch_5000 | scratch | 7.3M | 5000 | 8 | 192 | window | 2.7 | 7.8 | 1.5 |
| scratch_20000 | scratch | 7.3M | 20000 | 8 | 192 | window | 4.9 | 12.4 | 4.3 |
