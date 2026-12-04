import csv, os, time
import jax
import pandas as pd
from config import make_config
from data_gen import sample_batch
from sweep import train_run, RESULTS
import checkpoint

N_DIGITS = 10
BUDGETS  = [float(x) for x in os.environ.get("BUDGETS", "1e13,1e14,1e15").split(",")]
ARCHS    = ["dense", "moe"]
SMOKE    = os.environ.get("SMOKE") == "1"
OUT      = "results_ckpt/smoke_retrain.csv" if SMOKE else "results_ckpt/retrain.csv"
FIELDS   = ["arch", "C", "L", "D_model", "N", "tokens", "loss", "sweep_loss", "ratio", "wall_s"]


def ckpt_name(arch, C, L, D):
    return f"{arch}_C{C:.0e}_L{L}_D{D}"


def best_runs(path=RESULTS):
    """Lowest-loss row of runs.csv for each (arch, C) in ARCHS x BUDGETS."""
    df = pd.read_csv(path)
    df = df[df.arch.isin(ARCHS) & df.C.isin(BUDGETS) & (df.max_digits == N_DIGITS) & (df.seed == 0)]
    best = df.loc[df.groupby(["arch", "C"]).loss.idxmin()]
    return [r for _, r in best.iterrows()]


def log_row(row, path=OUT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    runs = best_runs()
    if SMOKE:
        runs = [r for r in runs if r.arch == "dense" and r.C == 1e13]
    eval_data = sample_batch(jax.random.key(12345), 20_000, N_DIGITS)
    print(f"CKPT_DIR={checkpoint.CKPT_DIR}  {len(runs)} runs  smoke={SMOKE}")

    for r in runs:
        arch, C, L, D = r.arch, float(r.C), int(r.L), int(r.D_model)
        name = ("smoke_" if SMOKE else "") + ckpt_name(arch, C, L, D)
        path = os.path.join(checkpoint.CKPT_DIR, name)
        if os.path.isdir(os.path.join(path, "model")) and os.path.isdir(os.path.join(path, "optimizer")):
            print(f"skip {name} (checkpoint exists)")
            continue
        cfg = make_config(L, D, max_digits=N_DIGITS, arch=arch, seed=0, lr=float(r.lr))
        tokens = 300 * cfg["B"] * (cfg["seq_len"] - 1) if SMOKE else int(r.D)

        t0 = time.time()
        res, model, optimizer = train_run(cfg, n_tokens=tokens, eval_data=eval_data, return_model=True)
        dt = time.time() - t0
        checkpoint.save(model, optimizer, name=name)

        row = {"arch": arch, "C": C, "L": L, "D_model": D, "N": res["N"], "tokens": res["D"],
               "loss": res["loss"], "sweep_loss": float(r.loss), "ratio": res["loss"] / float(r.loss),
               "wall_s": round(dt, 1)}
        log_row(row)
        print(f"{name}: N={res['N']:,} tokens={res['D']:,} loss={res['loss']:.3e} "
              f"sweep={r.loss:.3e} ratio={row['ratio']:.3f} ({dt / 60:.1f} min)", flush=True)
