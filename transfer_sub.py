import csv, json, os, time
import jax
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from config import make_config, make_mask
from data_gen import sample_batch, sample_batch_sub, sample_batch_mixed
from evaluation import generate
from eval_length import value_correct, COLORS
from sweep import train_run
from transformer import jitted_loss
from train_checkpoints import best_runs, ckpt_name, N_DIGITS
import checkpoint

SMOKE      = os.environ.get("SMOKE") == "1"
PLOT_ONLY  = os.environ.get("PLOT_ONLY") == "1"   # only redraw the plot from the csv and curves json
TOKENS     = int(float(os.environ.get("TOKENS", 30e6)))
N_EVAL     = 200 if SMOKE else 20_000          # subtraction eval set for the loss curve
N_TEST     = 200 if SMOKE else 2_000           # problems for accuracy
N_CURVE    = 100                               # about this many curve points per run
THRESHOLDS = [1e-1, 1e-2, 1e-3]
INITS      = {"finetune": "-", "scratch": "--", "finetune_mixed": ":"}   # init -> line style
SHARED_COLOR = "#222222"                         # scratch curve shared by several budgets
KEY_COLOR    = "#9a9a9a"                         # line-style entries in the legend
PREFIX     = "results_ckpt/smoke_sub_transfer" if SMOKE else "results_ckpt/sub_transfer"
FIELDS     = ["model", "arch", "C", "L", "D_model", "N", "init", "tokens", "steps", "sub_loss",
              "sub_exact", "sub_value", "add_exact_before", "add_exact_after"] \
             + [f"tokens_to_{t:g}" for t in THRESHOLDS] + ["wall_s"]


def accuracy(model, cfg, data):
    """Exact-match and value accuracy of greedy answers."""
    p = 2 * N_DIGITS + 2
    pred = np.asarray(generate(model, cfg, data))[:, p:]
    true = np.asarray(data)[:, p:]
    return (pred == true).all(axis=1).mean(), value_correct(pred, true).mean()


def tokens_to(curve, t):
    return next((tok for tok, loss in curve if loss <= t), np.nan)


def done_keys(path=PREFIX + ".csv"):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["model"], r["init"]) for r in csv.DictReader(f)}


def log_row(row, path=PREFIX + ".csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def smooth(c, k=5):
    """Rolling median over k curve points; the zero-shot point (0 tokens) is kept as is."""
    n0 = int(c[0, 0] == 0)
    med = pd.Series(c[n0:, 1]).rolling(k, center=True, min_periods=1).median().to_numpy()
    return np.concatenate([c[:n0], np.column_stack([c[n0:, 0], med])])


def plot(df, curves, path, zoom=10e6, y_max=20):
    """Top row: first `zoom` tokens, raw. Bottom row: all tokens, rolling median."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    shared = {}                                   # scratch runs shared by several budgets (same arch, L, D): draw once
    for (arch, L, D), g in df[df.init == "scratch"].groupby(["arch", "L", "D_model"]):
        if len(g) > 1:
            shared[(arch, L, D)] = g.index[0]
    for row, smoothed in zip(axes, [False, True]):
        for ax, arch in zip(row, ["dense", "moe"]):
            for i, r in df[df.arch == arch].iterrows():
                is_shared = r.init == "scratch" and (arch, r.L, r.D_model) in shared
                if is_shared and shared[(arch, r.L, r.D_model)] != i:
                    continue
                c = np.array(curves[f"{r.model}/{r.init}"], dtype=float)
                c = smooth(c) if smoothed else c
                ax.plot(c[:, 0], c[:, 1], INITS[r.init], lw=2,
                        color=SHARED_COLOR if is_shared else COLORS.get(r.C, SHARED_COLOR))
            ax.set_yscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:g}M"))
            ax.grid(alpha=0.3, lw=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        max_tok = max(df.tokens.max(), 1)
        for ax, arch in zip(row, ["dense", "moe"]):
            if smoothed:
                ax.set_xlim(0, max_tok)
                ax.set_title(f"{arch}: all tokens (rolling median of 5 points)", fontsize=11)
                ax.set_xlabel("training tokens")
            else:
                ax.set_xlim(0, min(zoom, max_tok))
                ax.set_title(f"{arch}: first {min(zoom, max_tok) / 1e6:g}M tokens", fontsize=11)
        row[0].set_ylabel("subtraction eval loss")
    axes[0, 0].set_ylim(top=y_max)                 # clips the zero-shot point if it is above y_max

    handles = [Line2D([], [], color=COLORS[C], lw=2, label=f"C={C:.0e}") for C in sorted(set(df.C)) if C in COLORS] \
            + [Line2D([], [], color=KEY_COLOR, lw=2, ls=ls, label=i) for i, ls in INITS.items()] \
            + [Line2D([], [], color=SHARED_COLOR, lw=2, ls=INITS["scratch"], label=f"scratch (L{L} D{D})")
               for L, D in sorted({(L, D) for _, L, D in shared})]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7), fontsize=8, frameon=False)
    fig.suptitle("Addition -> subtraction: fine-tuned (pure or 50% addition mixed) vs scratch", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)


def replot(prefix=PREFIX):
    df = pd.read_csv(prefix + ".csv")
    plot(df, json.load(open(prefix + "_curves.json")), prefix + ".png")
    print(f"wrote {prefix}.png ({len(df)} runs)")


if __name__ == "__main__":
    if PLOT_ONLY:
        replot()
        raise SystemExit
    runs = best_runs()
    if SMOKE:
        runs = [r for r in runs if r.arch == "dense" and r.C == 1e13]
    eval_data = sample_batch_sub(jax.random.key(54321), N_EVAL, N_DIGITS)
    sub_test = sample_batch_sub(jax.random.key(98765), N_TEST, N_DIGITS)
    add_test = sample_batch(jax.random.key(24680), N_TEST, N_DIGITS)
    curves_path = PREFIX + "_curves.json"
    curves = json.load(open(curves_path)) if os.path.exists(curves_path) else {}
    done = done_keys()
    print(f"CKPT_DIR={checkpoint.CKPT_DIR}  {len(runs)} models  smoke={SMOKE}")

    for r in runs:
        arch, C, L, D = r.arch, float(r.C), int(r.L), int(r.D_model)
        name = ("smoke_" if SMOKE else "") + ckpt_name(arch, C, L, D)
        cfg13 = make_config(L, D, max_digits=N_DIGITS, arch=arch, seed=0, lr=float(r.lr))
        cfg = {**cfg13, "vocab_size": 14}
        T = cfg["seq_len"] - 1
        tokens = 300 * cfg["B"] * T if SMOKE else TOKENS
        eval_every = max(1, tokens // (cfg["B"] * T) // N_CURVE)

        for init in INITS:
            finetune = init.startswith("finetune")
            if (name, init) in done:
                print(f"skip {name}/{init} (already in csv)")
                continue
            if finetune:
                if not os.path.isdir(os.path.join(checkpoint.CKPT_DIR, name, "model")):
                    print(f"missing checkpoint {name}, skipping {init}")
                    continue
                model = checkpoint.load_resized(cfg13, name, vocab_size=14)
                add_before = accuracy(model, cfg, add_test)[0]
            else:
                model, add_before = None, np.nan
            loss0 = float(jitted_loss(model, eval_data[:4096, :-1], eval_data[:4096, 1:], make_mask(cfg))[0]) \
                if model is not None else np.nan          # zero-shot loss, curve point at 0 tokens

            t0 = time.time()
            res, model, _ = train_run(cfg, n_tokens=tokens, eval_data=eval_data, eval_every=eval_every,
                                      init_model=model, return_model=True,
                                      sampler=sample_batch_mixed if init == "finetune_mixed" else sample_batch_sub)
            dt = time.time() - t0
            curve = ([(0, loss0)] if finetune else []) + res["curve"]
            sub_exact, sub_value = accuracy(model, cfg, sub_test)
            row = {"model": name, "arch": arch, "C": C, "L": L, "D_model": D, "N": res["N"], "init": init,
                   "tokens": res["D"], "steps": res["steps"], "sub_loss": res["loss"],
                   "sub_exact": sub_exact, "sub_value": sub_value, "add_exact_before": add_before,
                   "add_exact_after": accuracy(model, cfg, add_test)[0] if finetune else np.nan,
                   **{f"tokens_to_{t:g}": tokens_to(curve, t) for t in THRESHOLDS}, "wall_s": round(dt, 1)}
            log_row(row)
            curves[f"{name}/{init}"] = curve
            with open(curves_path, "w") as f:
                json.dump(curves, f)
            print(f"{name}/{init}: sub loss={res['loss']:.3e} exact={sub_exact:.3f} value={sub_value:.3f} "
                  f"add {add_before:.3f}->{row['add_exact_after']:.3f} "
                  f"tok->1e-2={row['tokens_to_0.01']:,.0f} ({dt / 60:.1f} min)", flush=True)

    if os.path.exists(PREFIX + ".csv"):
        replot()
        df = pd.read_csv(PREFIX + ".csv")
        print(df[["model", "init", "sub_loss", "sub_exact", "sub_value", "add_exact_before", "add_exact_after"]
                 + [f"tokens_to_{t:g}" for t in THRESHOLDS]].to_string())
