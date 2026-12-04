# 10M-Transformer

A small decoder-only transformer, written from scratch in JAX/Flax NNX, that learns multi-digit integer addition. It is then used as a test bed for **compute-optimal scaling (IsoFLOP) experiments**, comparing a dense MLP against a top-k **Mixture-of-Experts** feed-forward layer.

The name comes from the base configuration in `config.py` (`L=6, D=384`), which has roughly 10M parameters and is trained on exhaustive 3-digit addition. The scaling sweeps use 10-digit addition and a ladder of models from about 13k to 10M non-embedding parameters.

## The task

Each example is a fixed-width string of the form `a+b=c`. Operands are right-aligned and leading zeros become spaces:

```
'      4821+  93017722=   93022543'
```

- Vocabulary: 13 tokens (`0`–`9`, `+`, `=`, space).
- Sequence length: `3n + 3` for `n`-digit operands; the answer has `n + 1` digits.
- Loss: next-token cross-entropy, masked so that only the **answer tokens** count (`make_mask` in `config.py`).

There are two data sources:

| Function | Used by | Description |
|---|---|---|
| `gen_data` (`data_gen.py`) | `train.py`, `evaluation.py` | Lists every `a+b` pair for small `n`, shuffles them and holds out 5% as a test split. |
| `sample_batch` (`data_gen.py`) | pilot and sweeps | A jitted sampler that draws random `n`-digit operands on the fly and computes the sum digit by digit with `lax.scan`. |

## Model

`transformer.py` holds the model:

- Learned token and positional embeddings
- Pre-LayerNorm blocks with causal multi-head attention (head dim 16 by default) and a GELU feed-forward layer (`F = 4D`)
- Final LayerNorm and an untied output head
- AdamW (β = 0.9/0.95, weight decay 0.1), global-norm clipping at 1.0, and a warmup-cosine schedule (5% warmup, decaying to 10% of the peak learning rate)

**MoE variant** (`arch="moe"`): every MLP is replaced by `E` experts (default 8) with a softmax router and top-k gating (default k=1, with gates renormalised when k>1). Tokens are sorted by expert and dispatched with `jax.lax.ragged_dot`, so nothing is padded and no capacity factor is needed. A Switch-style load-balancing loss (`E · Σ fᵢ·pᵢ`, weighted by `aux_factor=0.01`) is added to the training loss.

## Repository layout

| File | Purpose |
|---|---|
| `config.py` | `make_config(...)` builds a config dict; `Config` holds the base ~10M model |
| `tokenizer.py` | Character-level tokenizer for the 13-token vocabulary |
| `data_gen.py` | Exhaustive dataset and on-the-fly batch sampler (`python data_gen.py` self-checks the sampler) |
| `transformer.py` | Model, MoE layer, loss, optimizer and jitted train step |
| `train.py` | Trains the base model on exhaustive addition and saves a checkpoint |
| `checkpoint.py` | Orbax save and load into `checkpoints/` |
| `evaluation.py` | Greedy autoregressive decoding, exact-match accuracy broken down by number of carries, and a list of failures |
| `sweep.py` | `train_run` (one token-budgeted run), parameter counting, CSV and JSON logging |
| `pilot.py` | Pilot runs: 3 model sizes × 2 learning rates at 50M tokens |
| `run_sweep.py` | IsoFLOP sweep over a model-size ladder and a set of compute budgets |
| `run_all.sh` | Queues the dense and MoE sweeps (written for Colab) |
| `train_checkpoints.py` | Retrains and saves the compute-optimal runs (1e13–1e15) |
| `eval_length.py` | Length-extrapolation eval of those checkpoints on shorter operands |
| `transfer_sub.py` | Addition -> subtraction transfer: fine-tuned checkpoints vs scratch |
| `eval_compute.py` | Accuracy vs compute, error by answer position and by longest carry chain |
| `test_resize.py` | Checks that growing the vocab of a checkpoint keeps its logits |
| `test_moe.py` | Tests for the MoE layer |
| `plots.py` | Builds the figures in `figures/` from the files in `results/` |
| `results/` | `runs.csv` (all sweep runs) and `pilot/*.json` (pilot loss curves) |

## Setup

```bash
pip install -r requirements.txt   # flax, optax, orbax-checkpoint, pandas, matplotlib
```

JAX is installed as a dependency of Flax. For GPU or TPU support, install the matching `jax[cuda]` or `jax[tpu]` wheel.

## Usage

### Train and evaluate the base model

```bash
python train.py        # 3-digit addition, 2 epochs; saves checkpoints/addition/
python evaluation.py   # exact-match accuracy on the held-out split, broken down by carry count
```

### Tests

```bash
python test_moe.py
```

The tests check that:

- the `ragged_dot` MoE matches a dense einsum reference for k=1 and k=2
- the router receives gradients
- parameter counts are correct
- loss goes down in short smoke-training runs for both architectures

### Scaling experiments

```bash
python pilot.py                        # pilot curves -> results/pilot/
DRY_RUN=1 python run_sweep.py          # print the sweep plan and an estimated runtime
ARCH=dense python run_sweep.py         # run the dense sweep -> results/runs.csv
ARCH=moe   python run_sweep.py         # run the MoE sweep
python plots.py                        # draw figures/ and print fitted valleys
```

`run_sweep.py` is configured with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ARCH` | `dense` | `dense` or `moe` |
| `SEED` | `0` | Seed for the run |
| `BUDGETS` | `3e12,1e13,3e13,1e14,3e14,1e15` | Compute budgets C, in FLOPs |
| `MAX_TOKENS` | `4e8` | Skip runs that would need more tokens than this |
| `DRY_RUN` | unset | Set to `1` to print the plan and exit |

For each `(L, D)` on the ladder and each budget C, the token count is `C / (6N)`. Runs with fewer than 200 steps, or with more tokens than `MAX_TOKENS`, are skipped. The learning rate follows a power law in N, `3e-3 · (N / 56k)^-0.276`, clipped to the range [7e-4, 3e-3]. This rule came from the pilot runs. The sweep can be resumed: runs already logged in `results/runs.csv` are skipped.

### Checkpoints and length eval

```bash
export CKPT_DIR=/kaggle/working/checkpoints   # default: ./checkpoints
SMOKE=1 python train_checkpoints.py           # quick check: dense C=1e13, 300 steps -> smoke_* checkpoint
SMOKE=1 python eval_length.py                 # quick check on the smoke checkpoint (50 samples per case)
python train_checkpoints.py                   # retrain the 6 compute-optimal runs -> results_ckpt/retrain.csv
python eval_length.py                         # -> results_ckpt/length_eval.csv and length_eval.png
```

`train_checkpoints.py` takes the lowest-loss run of `results/runs.csv` for each arch (dense, MoE) and each C in {1e13, 1e14, 1e15}. It retrains each one with the sweep's config, learning rate, token count and eval set, and saves it as `{arch}_C{C:.0e}_L{L}_D{D}`. Checkpoints that already exist are skipped, so the script can be rerun after a timeout. `retrain.csv` compares each new loss with the sweep loss. Results from a different device can differ somewhat (a CPU retrain of dense 1e13 gave 1.6× the sweep loss).

`eval_length.py` tests 10-digit-trained models on operands with exactly k digits (k = 1..10; the leading digit is 1–9 when k > 1), written in the same 10-digit format (`sample_batch_k` in `data_gen.py`). Case `kk` gives both operands k digits. Case `k10` gives `a` k digits and `b` 10 digits. Each case uses 2,000 fixed problems (set with `N_SAMPLES`) and greedy decoding. The CSV holds:

- `exact`: exact-match accuracy of the answer string
- `value`: value accuracy, where the answer counts as correct if it equals the true sum as an integer (leading spaces and leading zeros are treated the same)
- `pad_only_frac`: the fraction of exact-match failures whose value is still correct (only the padding is wrong)
- `pos0`–`pos10`: per-position accuracy, where `pos0` is the most significant answer position

The plot shows both metrics. Five failures per model are printed.

### Run 2: transfer from addition to subtraction

```bash
python test_resize.py                         # resized checkpoints give the same logits (dense and MoE)
SMOKE=1 python train_checkpoints.py           # if no smoke checkpoint exists yet
SMOKE=1 python transfer_sub.py                # quick check: dense C=1e13, 300 steps, 200 eval problems
python transfer_sub.py                        # 6 checkpoints x {finetune, scratch, finetune_mixed} -> results_ckpt/sub_transfer*
TOKENS=60e6 python transfer_sub.py            # token budget per run (default 30e6)
PLOT_ONLY=1 python transfer_sub.py            # only redraw sub_transfer.png from the csv and curves json
```

The tokenizer gains `-` (id 13, vocab 14). `sample_batch_sub` draws `a-b=c` problems with `a >= b` in the same 10-digit format. For each of the 6 checkpoints, `transfer_sub.py` trains two models on subtraction with the same config, seed, learning rate and token budget:

- `finetune` starts from the addition checkpoint, resized with `checkpoint.load_resized`. The `-` embedding is a copy of the `+` embedding, and the new output-head column is 0.
- `scratch` starts from a new vocab-14 model.
- `finetune_mixed` starts like `finetune`, but each training row is addition or subtraction with probability 1/2 (`sample_batch_mixed`), so it sees about half as many subtraction tokens.

Both get a fresh optimizer and LR schedule. `sub_transfer.csv` has one row per model and init. It holds the final subtraction eval loss, the exact-match and value accuracy on 2,000 fixed problems, and the tokens needed to first reach eval loss 1e-1, 1e-2 and 1e-3. For both fine-tuned inits it also has the addition exact-match accuracy before and after training. The loss curves are in `sub_transfer_curves.json`; fine-tuned curves also have a zero-shot point at 0 tokens. They are plotted in `sub_transfer.png` against total training tokens (finetune solid, scratch dashed, finetune_mixed dotted). The top row shows the raw curves for the first 10M tokens. The bottom row shows all tokens with a rolling median over 5 points. The y-axis is clipped at 20. A scratch run that several budgets share (same arch, L and D, e.g. MoE L2 D48 at 1e13 and 1e14) is drawn once in black. Rows already in the CSV are skipped, so the script can be rerun after a disconnect. Fine-tuned models are not saved.

### Run 3: accuracy vs compute and error by answer digit

```bash
BUDGETS=3e12,3e13,3e14 python train_checkpoints.py   # 6 more compute-optimal checkpoints (default BUDGETS=1e13,1e14,1e15)
python data_gen.py                                    # sampler self-checks, including the carry-chain sampler
SMOKE=1 python eval_compute.py                        # quick check on the smoke checkpoint (500 problems, 50 per chain length)
python eval_compute.py                                # every {arch}_C{C}_L{L}_D{D} checkpoint in CKPT_DIR -> results_ckpt/compute_eval*
PLOT_ONLY=1 python eval_compute.py                    # only redraw the three plots from the CSVs
```

`eval_compute.py` evaluates every checkpoint in `CKPT_DIR` with greedy decoding. Models already in the CSV are skipped. It writes two CSVs:

- `compute_eval.csv` has one row per model, measured on 20,000 fixed random 10-digit problems (`sample_batch`, key 777). It holds exact-match and value accuracy, per-token accuracy over the 11 answer positions, per-position accuracy (`pos0` = most significant), exact-match accuracy by number of carries (`carries0`–`carries10`), the eval loss on the same problems, and the sweep loss from `results/runs.csv`.
- `compute_eval_chains.csv` has exact-match accuracy for each longest carry chain L = 0..10, with 1,000 problems per L from `sample_batch_chain`. A carry chain is a run of consecutive columns that each produce a carry.

The plots (`compute_eval.png`, `compute_eval_positions.png`, `compute_eval_chains.png`) show error rates on log axes. An error rate of 0 is drawn at 1/n with a hollow marker.

Two conventions to keep in mind when reading results:

- **N** means *active* non-embedding parameters. For MoE, `N_total` also counts the inactive experts.
- Reported loss is the answer-token cross-entropy on 20k held-out sampled problems.

## Results

The sweep covers 10-digit addition at six compute budgets from 3e12 to 1e15 FLOPs, with 106 runs logged in `results/runs.csv`.

![IsoFLOP profiles, dense](figures/isoflop_dense.png)

For each budget, `plots.py` fits a parabola in log-log space around the loss minimum. Runs that never leave the initial loss plateau (loss ≥ 0.5, shown as hollow markers) are excluded from the fit. The fitted minima give:

| | N_opt scaling | D_opt scaling |
|---|---|---|
| Dense | N_opt ∝ C^0.58 | D_opt ∝ C^0.42 |
| MoE (8 experts, top-1) | N_opt ∝ C^0.56 | — |

![Dense vs MoE](figures/dense_vs_moe.png)

- **Dense** has the lower loss at most budgets. At 1e15 FLOPs the best dense run (L=4, D=176, about 1.5M parameters) reaches a loss of about 8e-5.
- **MoE** is ahead in the middle of the range (around 3e13 FLOPs). At higher budgets its loss stops improving as fast. At the same active-parameter count, its compute-optimal models are smaller than the dense ones.
- **Throughput:** on the smallest models, MoE trains more slowly per token.

Other figures:

- `figures/isoflop_moe.png`: IsoFLOP profiles for the MoE runs
- `figures/pilot_curves.png`: loss-vs-tokens curves from the pilot runs that set the learning rate

## Notes

- `CKPT_DIR` (env var, default `./checkpoints`) sets where checkpoints go. `LOG` in `run_all.sh` contains a Google Drive path. Change it before running elsewhere.
- Positional information comes only from learned absolute embeddings. RoPE is listed as a TODO in `AttentionBlock`.
