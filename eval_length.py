import os
import jax
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import make_config
from data_gen import sample_batch_k
from evaluation import generate
from tokenizer import Tokenizer
from train_checkpoints import best_runs, ckpt_name, N_DIGITS
import checkpoint

SMOKE     = os.environ.get("SMOKE") == "1"
N_SAMPLES = int(os.environ.get("N_SAMPLES", 50 if SMOKE else 2000))
SEED      = 2024
PREFIX    = "results_ckpt/smoke_" if SMOKE else "results_ckpt/"
CASES     = {"kk": lambda k: (k, k), "k10": lambda k: (k, N_DIGITS)}   # (a) both k digits, (b) a k, b 10
COLORS    = {1e13: "#257de0", 1e14: "#f47230", 1e15: "#00b894"}
STYLES    = {"dense": "-", "moe": "--"}
SPACE     = 12                                                     # tokenizer id of " "


def test_batch(case, k):
    """Same problems for every model: key depends only on (case, k)."""
    key = jax.random.fold_in(jax.random.key(SEED), 100 * list(CASES).index(case) + k)
    return sample_batch_k(key, N_SAMPLES, N_DIGITS, *CASES[case](k))


def value_correct(pred, true):
    """Answer field equal as an integer: leading spaces count as zeros, anything else must be a digit."""
    leading = np.cumsum(pred != SPACE, axis=1) == 0
    valid = ((pred <= 9) | leading).all(axis=1) & ~leading.all(axis=1)
    return valid & (np.where(leading, 0, pred) == np.where(true == SPACE, 0, true)).all(axis=1)


def eval_model(model, cfg, tok, label):
    p = 2 * N_DIGITS + 2
    rows, fails = [], []
    for case in CASES:
        for k in range(1, N_DIGITS + 1):
            data = np.asarray(test_batch(case, k))
            pred = np.asarray(generate(model, cfg, data))
            pos_ok = pred[:, p:] == data[:, p:]                  # (n, n_digits + 1), most significant first
            exact = pos_ok.all(axis=1)
            value = value_correct(pred[:, p:], data[:, p:])
            n_fail = (~exact).sum()
            rows.append({"case": case, "k_a": CASES[case](k)[0], "k_b": CASES[case](k)[1], "k": k,
                         "n": len(data), "exact": exact.mean(), "value": value.mean(),
                         "pad_only_frac": (value & ~exact).sum() / n_fail if n_fail else np.nan,
                         **{f"pos{i}": v for i, v in enumerate(pos_ok.mean(axis=0))}})
            fails += [(case, k, tok.decode(t), tok.decode(q), v)
                      for t, q, v in zip(data[~exact], pred[~exact], value[~exact])]

    print(f"--- {label}: {len(fails)} failures")
    rng = np.random.default_rng(0)
    for i in rng.choice(len(fails), min(5, len(fails)), replace=False):
        case, k, t, q, v = fails[i]
        print(f"  {case:>3} k={k:<2} true: {t!r}  pred: {q!r}" + ("  [padding only]" if v else ""))
    return rows


def plot(df, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    titles = {"kk": "(a) a and b both k digits", "k10": "(b) a k digits, b 10 digits"}
    metrics = {"exact": "exact-match accuracy", "value": "value accuracy\n(leading spaces = zeros)"}
    for row, metric in zip(axes, metrics):
        row[0].set_ylabel(metrics[metric])
        for ax, case in zip(row, CASES):
            for (arch, C, L, D), g in df[df.case == case].groupby(["arch", "C", "L", "D_model"], sort=True):
                ax.plot(g.k, g[metric], STYLES[arch], color=COLORS.get(C, "#555555"), lw=2, marker="o", ms=4,
                        label=f"{arch} C={C:.0e} (L{L} D{D})")
    for ax in axes.flat:
        ax.set_xticks(range(1, N_DIGITS + 1))
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax, case in zip(axes[0], CASES):
        ax.set_title(titles[case], fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("operand digits k")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Length extrapolation to shorter operands (trained on 10-digit)", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    tok = Tokenizer()
    runs = best_runs()
    if SMOKE:
        runs = [r for r in runs if r.arch == "dense" and r.C == 1e13]
    print(f"CKPT_DIR={checkpoint.CKPT_DIR}  n={N_SAMPLES} per case  smoke={SMOKE}")

    rows = []
    for r in runs:
        arch, C, L, D = r.arch, float(r.C), int(r.L), int(r.D_model)
        name = ("smoke_" if SMOKE else "") + ckpt_name(arch, C, L, D)
        if not os.path.isdir(os.path.join(checkpoint.CKPT_DIR, name, "model")):
            print(f"missing checkpoint {name}, skipping")
            continue
        cfg = make_config(L, D, max_digits=N_DIGITS, arch=arch, seed=0, lr=float(r.lr))
        model = checkpoint.load_model(cfg, name=name)
        meta = {"model": name, "arch": arch, "C": C, "L": L, "D_model": D, "N": int(r.N)}
        rows += [{**meta, **row} for row in eval_model(model, cfg, tok, name)]

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(PREFIX), exist_ok=True)
    df.to_csv(PREFIX + "length_eval.csv", index=False)
    plot(df, PREFIX + "length_eval.png")
    print(df.pivot_table(index="k", columns=["model", "case"], values=["exact", "value", "pad_only_frac"])
          .round(3).to_string())
