import csv, os, re
import jax
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from config import make_config, make_mask
from data_gen import sample_batch, sample_batch_chain
from evaluation import generate, n_carries
from eval_length import value_correct, STYLES, SPACE
from sweep import eval_full, n_params, RESULTS
from train_checkpoints import N_DIGITS
import checkpoint

SMOKE    = os.environ.get("SMOKE") == "1"
PLOT_ONLY = os.environ.get("PLOT_ONLY") == "1"  # only redraw the plots from the CSVs
N_RANDOM = 500 if SMOKE else 20_000           # random 10-digit problems (sample_batch, key 777)
N_CHAIN  = 50 if SMOKE else 1_000             # problems per longest carry chain L = 0..10
PREFIX   = "results_ckpt/smoke_compute_eval" if SMOKE else "results_ckpt/compute_eval"
NAME_RE  = re.compile(r"^(smoke_)?(dense|moe)_C(\d+e[+-]\d+)_L(\d+)_D(\d+)$")
N_POS    = N_DIGITS + 1                       # answer positions, pos0 = most significant
FIELDS   = ["model", "arch", "C", "L", "D_model", "N", "n", "exact", "value", "token_acc"] \
           + [f"pos{i}" for i in range(N_POS)] + [f"carries{k}" for k in range(N_DIGITS + 1)] \
           + ["loss", "sweep_loss"]
# one blue ramp, light = small budget; 6 steps leave 1e14/3e14 close in lightness, so each C also has its own marker
C_COLORS  = {3e12: "#84b9f3", 1e13: "#519ced", 3e13: "#257de0", 1e14: "#1b64be", 3e14: "#1757ac", 1e15: "#0e3d7e"}
C_MARKERS = {3e12: "o", 1e13: "s", 3e13: "^", 1e14: "D", 3e14: "v", 1e15: "P"}
M_COLORS = {"exact": "#257de0", "token": "#f47230"}
ZERO_NOTE = "hollow marker: 0 errors, plotted at 1/n"


def find_checkpoints():
    """(name, arch, C, L, D) for each checkpoint in CKPT_DIR; smoke_* only with SMOKE=1."""
    found = []
    for name in sorted(os.listdir(checkpoint.CKPT_DIR)) if os.path.isdir(checkpoint.CKPT_DIR) else []:
        m = NAME_RE.match(name)
        if m and bool(m.group(1)) == SMOKE and os.path.isdir(os.path.join(checkpoint.CKPT_DIR, name, "model")):
            found.append((name, m.group(2), float(m.group(3)), int(m.group(4)), int(m.group(5))))
    return found


def sweep_loss(runs, arch, C, L, D):
    r = runs[(runs.arch == arch) & np.isclose(runs.C, C) & (runs.L == L) & (runs.D_model == D)
             & (runs.max_digits == N_DIGITS) & (runs.seed == 0)]
    return float(r.loss.iloc[0]) if len(r) else np.nan


def predict(model, cfg, data, chunk=5000):
    """Greedy answers (n, N_POS) for the problems in data."""
    p = 2 * N_DIGITS + 2
    return np.concatenate([np.asarray(generate(model, cfg, data[i:i + chunk]))[:, p:]
                           for i in range(0, len(data), chunk)])


def operands(data):
    digits = np.where(data == SPACE, 0, data).astype(np.int64)
    w = 10 ** np.arange(N_DIGITS - 1, -1, -1, dtype=np.int64)
    return digits[:, :N_DIGITS] @ w, digits[:, N_DIGITS + 1:2 * N_DIGITS + 1] @ w


def eval_model(model, cfg, rand_data, chain_data):
    p = 2 * N_DIGITS + 2
    data = np.asarray(rand_data)
    pred, true = predict(model, cfg, data), data[:, p:]
    pos_ok = pred == true
    exact = pos_ok.all(axis=1)
    carries = n_carries(*operands(data), N_DIGITS)
    row = {"n": len(data), "exact": exact.mean(), "value": value_correct(pred, true).mean(),
           "token_acc": pos_ok.mean(), **{f"pos{i}": v for i, v in enumerate(pos_ok.mean(axis=0))},
           **{f"carries{k}": exact[carries == k].mean() if (carries == k).any() else np.nan
              for k in range(N_DIGITS + 1)},
           "loss": eval_full(model, rand_data[:, :-1], rand_data[:, 1:], make_mask(cfg))[0]}
    chains = [{"chain": L, "n": len(d), "exact": (predict(model, cfg, np.asarray(d)) == np.asarray(d)[:, p:]).all(axis=1).mean()}
              for L, d in enumerate(chain_data)]
    return row, chains


def log_rows(rows, fields, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def err_line(ax, x, err, n, color, ls="-", marker="o", label=None):
    """Error rate on a log axis; a 0 is drawn at 1/n with a hollow marker."""
    x, err = np.asarray(x, float), np.asarray(err, float)
    zero = err == 0
    y = np.where(zero, 1 / n, err)
    ax.plot(x, y, ls, color=color, lw=2, label=label)
    ax.scatter(x[~zero], y[~zero], color=color, marker=marker, s=24, zorder=3)
    ax.scatter(x[zero], y[zero], facecolors="white", edgecolors=color, marker=marker, s=36, lw=1.5, zorder=3)


def style(ax):
    ax.grid(alpha=0.3, lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def zero_handle():
    return Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555", label=ZERO_NOTE)


def plot_compute(df, path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for arch, g in df.groupby("arch"):
        g = g.sort_values("C")
        err_line(ax, g.C, 1 - g.exact, g.n.iloc[0], M_COLORS["exact"], STYLES[arch])
        err_line(ax, g.C, 1 - g.token_acc, g.n.iloc[0] * N_POS, M_COLORS["token"], STYLES[arch], marker="s")
        for _, r in g.iterrows():
            err, color, marker = 1 - r.exact, C_COLORS.get(r.C, "#555555"), "o" if arch == "dense" else "^"
            y = err if err > 0 else 1 / r.n                       # 0 errors: hollow marker at 1/n
            ax2.scatter(r.loss, y, marker=marker, s=40, zorder=3, lw=1.5,
                        color=color if err > 0 else "white", edgecolors=color)
            ax2.annotate(f"{r.C:.0e}", (r.loss, y), xytext=(5, 3), textcoords="offset points", fontsize=7)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("compute budget C (FLOPs)"), ax.set_ylabel("error rate")
    ax.set_title("Error rate vs compute", fontsize=11)
    ax.legend(handles=[Line2D([], [], color=M_COLORS["exact"], marker="o", label="exact-match error (1 - exact)"),
                       Line2D([], [], color=M_COLORS["token"], marker="s", label="per-token error"),
                       Line2D([], [], color="#555555", ls=STYLES["dense"], label="dense"),
                       Line2D([], [], color="#555555", ls=STYLES["moe"], label="MoE"), zero_handle()],
              fontsize=7, frameon=False)
    ys = np.where(df.exact < 1, 1 - df.exact, 1 / df.n)
    lo, hi = min(df.loss.min(), ys.min()) / 2, max(df.loss.max(), ys.max()) * 2
    ax2.plot([lo, hi], [lo, hi], ":", color="#9a9a9a", lw=1.5, zorder=1)
    ax2.set_xscale("log"), ax2.set_yscale("log")
    ax2.set_xlabel("eval loss (answer-token cross-entropy)"), ax2.set_ylabel("exact-match error (1 - exact)")
    ax2.set_title("Exact-match error vs eval loss (labels: C)", fontsize=11)
    ax2.legend(handles=[Line2D([], [], ls="", marker=m, color="#555555", label=a) for a, m in [("dense", "o"), ("MoE", "^")]]
               + [Line2D([], [], ls=":", color="#9a9a9a", lw=1.5, label="y = x"), zero_handle()],
               fontsize=7, frameon=False)
    for a in (ax, ax2):
        style(a)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_per_C(df, x_cols, x, n_col, xlabel, xticklabels, title, path):
    """One panel per arch, one error-rate line per C (log y)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, arch in zip(axes, ["dense", "moe"]):
        for C, g in df[df.arch == arch].groupby("C"):
            color = C_COLORS.get(C, "#555555")
            err, n = 1 - g[x_cols].iloc[0].to_numpy(float), g[n_col].iloc[0]     # one model per (arch, C)
            err_line(ax, x, err, n, color, marker=C_MARKERS.get(C, "o"), label=f"C={C:.0e}")
        ax.set_yscale("log")
        ax.set_xticks(x, xticklabels)
        ax.set_xlabel(xlabel)
        ax.set_title(arch, fontsize=11)
        style(ax)
    axes[0].set_ylabel("error rate")
    handles = [Line2D([], [], color=C_COLORS.get(C, "#555555"), marker=C_MARKERS.get(C, "o"), lw=2, label=f"C={C:.0e}")
               for C in sorted(set(df.C))] + [zero_handle()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)


def replot(prefix=PREFIX):
    """Draw the three plots from the CSVs."""
    df = pd.read_csv(prefix + ".csv").sort_values(["arch", "C"])
    ch = pd.read_csv(prefix + "_chains.csv")
    plot_compute(df, prefix + ".png")
    pos = [f"pos{i}" for i in range(N_POS)]
    plot_per_C(df, pos, np.arange(N_POS), "n", "answer position (pos0 = most significant)",
               [str(i) for i in range(N_POS)], f"Error rate by answer position ({ZERO_NOTE})",
               prefix + "_positions.png")
    chains_wide = ch.pivot_table(index=["model", "arch", "C"], columns="chain", values="exact", aggfunc="first").reset_index()
    chains_wide.columns = [c if isinstance(c, str) else f"chain{c}" for c in chains_wide.columns]
    chains_wide["n"] = ch.groupby("model").n.first().reindex(chains_wide.model).to_numpy()
    plot_per_C(chains_wide, [f"chain{L}" for L in range(N_DIGITS + 1)], np.arange(N_DIGITS + 1), "n",
               "longest carry chain L", [str(L) for L in range(N_DIGITS + 1)],
               f"Error rate by longest carry chain ({ZERO_NOTE})", prefix + "_chains.png")
    print(df[["model", "exact", "value", "token_acc", "loss", "sweep_loss"]].to_string())


if __name__ == "__main__":
    if PLOT_ONLY:
        replot()
        raise SystemExit
    runs = pd.read_csv(RESULTS)
    ckpts = find_checkpoints()
    done = set(pd.read_csv(PREFIX + ".csv").model) if os.path.exists(PREFIX + ".csv") else set()
    rand_data = sample_batch(jax.random.key(777), N_RANDOM, N_DIGITS)
    chain_data = [sample_batch_chain(jax.random.fold_in(jax.random.key(778), L), N_CHAIN, N_DIGITS, L)
                  for L in range(N_DIGITS + 1)]
    print(f"CKPT_DIR={checkpoint.CKPT_DIR}  {len(ckpts)} checkpoints  smoke={SMOKE}")

    for name, arch, C, L, D in ckpts:
        if name in done:
            print(f"skip {name} (already in csv)")
            continue
        cfg = make_config(L, D, max_digits=N_DIGITS, arch=arch, seed=0)
        model = checkpoint.load_model(cfg, name=name)
        meta = {"model": name, "arch": arch, "C": C, "L": L, "D_model": D}
        row, chains = eval_model(model, cfg, rand_data, chain_data)
        row = {**meta, "N": n_params(model, cfg)[0], **row, "sweep_loss": sweep_loss(runs, arch, C, L, D)}
        log_rows([{**meta, **c} for c in chains], list(meta) + ["chain", "n", "exact"], PREFIX + "_chains.csv")
        log_rows([row], FIELDS, PREFIX + ".csv")         # written last: a model counts as done only after both
        print(f"{name}: exact={row['exact']:.4f} value={row['value']:.4f} token={row['token_acc']:.5f} "
              f"loss={row['loss']:.3e} sweep={row['sweep_loss']:.3e} "
              "chain exact L=0..10: " + " ".join(f"{c['exact']:.2f}" for c in chains), flush=True)

    if os.path.exists(PREFIX + ".csv"):
        replot()
