"""Walk-forward comparison of forecasting methods on Nemetschek (NEM.DE).

Every model gets the same job: standing at a past date, using only data up to
that date, forecast the close 20 trading days later. Repeated over the last 30
non-overlapping 20-day windows, then once more from today.

Models
  coin flip        P(up) = 0.5, no price range
  bootstrap        random walk: resample the last 400 real daily log returns
  GARCH(1,1)-t     zero-drift random walk whose volatility follows recent swings
  Chronos-Bolt     Amazon's general time-series foundation model (close only)
  Kronos ctx400    Kronos-small, 400-day context (same setup as kronos_nemetschek.py)
  Kronos ctx120    Kronos-small, 120-day context (old price levels drop out)

Scores
  Brier        (P(up) - outcome)^2, coin flip = 0.25, lower is better
  hit rate     share of windows where P(up) > 0.5 matched the real direction
  coverage     share of windows where the real price landed inside p10-p90 (want ~80%)
  width        average p10-p90 width as % of the starting price (narrower is better *if* coverage holds)
  q-loss       mean pinball loss over the 10%..90% quantiles, % of price (lower is better);
               rewards ranges that are both well-calibrated and tight

Outputs: results/comparison.txt, results/comparison.png
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kronos_nemetschek import load_data, load_predictor  # noqa: E402

HORIZON = 20
N_WINDOWS = 30
KRONOS_PATHS = 40
SIM_PATHS = 2000
BOOT_WINDOW = 400
SEED = 7
QS = np.round(np.arange(0.1, 0.91, 0.1), 2)
RESULTS = os.path.join(HERE, "results")
CACHE = os.path.join(RESULTS, ".cache")
LOG_PATH = os.path.join(RESULTS, "comparison.txt")
PLOT_PATH = os.path.join(RESULTS, "comparison.png")
os.makedirs(CACHE, exist_ok=True)
_log = open(LOG_PATH, "w")


def log(msg=""):
    print(msg, flush=True)
    _log.write(msg + "\n")
    _log.flush()


# ---------------------------------------------------------------- models
# Each model: f(df_up_to_origin, origin_tag) -> array of simulated final closes
# (or, for Chronos, the 9 quantiles; see summarize()).

def coin_flip(hist, tag):
    return None


def bootstrap(hist, tag):
    rng = np.random.default_rng(SEED)
    r = np.diff(np.log(hist["close"].values))[-BOOT_WINDOW:]
    draws = rng.choice(r, size=(SIM_PATHS, HORIZON), replace=True)
    return hist["close"].iloc[-1] * np.exp(draws.sum(axis=1))


def garch(hist, tag):
    from arch import arch_model
    r = 100 * np.diff(np.log(hist["close"].values))
    res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    fc = res.forecast(horizon=HORIZON, method="simulation", simulations=SIM_PATHS,
                      reindex=False, random_state=np.random.RandomState(SEED))
    sims = fc.simulations.values[-1]  # (paths, horizon) in % log returns
    return hist["close"].iloc[-1] * np.exp(sims.sum(axis=1) / 100)


_chronos = None


def chronos_bolt(hist, tag):
    global _chronos
    if _chronos is None:
        from chronos import BaseChronosPipeline
        _chronos = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")
    ctx = torch.tensor(hist["close"].values[-400:], dtype=torch.float32)
    q, _ = _chronos.predict_quantiles(ctx, prediction_length=HORIZON, quantile_levels=list(QS))
    return {"quantiles": q[0, -1, :].numpy()}


_kronos = None


def make_kronos(context):
    def run(hist, tag):
        global _kronos
        path = os.path.join(CACHE, f"kronos{context}_{tag}_{KRONOS_PATHS}.npy")
        if os.path.exists(path):
            return np.load(path)
        if _kronos is None:
            _kronos, _ = load_predictor()
        ctx = hist.iloc[-context:][["open", "high", "low", "close", "volume", "amount"]]
        x_ts = pd.Series(ctx.index)
        y_ts = pd.Series(pd.bdate_range(ctx.index[-1] + pd.offsets.BDay(1), periods=HORIZON))
        torch.manual_seed(SEED)
        # predict_batch on copies of the same series: each copy is its own sampled
        # path (sample_count=1, so nothing is averaged together)
        out = _kronos.predict_batch([ctx] * KRONOS_PATHS, [x_ts] * KRONOS_PATHS, [y_ts] * KRONOS_PATHS,
                                    pred_len=HORIZON, T=1.0, top_p=0.9, sample_count=1, verbose=False)
        finals = np.array([o["close"].iloc[-1] for o in out])
        np.save(path, finals)
        return finals
    return run


MODELS = {
    "coin flip": coin_flip,
    "bootstrap": bootstrap,
    "GARCH(1,1)-t": garch,
    "Chronos-Bolt": chronos_bolt,
    "Kronos ctx400": make_kronos(400),
    "Kronos ctx120": make_kronos(120),
}


# ---------------------------------------------------------------- scoring

def summarize(out, last):
    """-> P(up), 9 quantiles of the final close (None for coin flip)."""
    if out is None:
        return 0.5, None
    if isinstance(out, dict):  # quantile forecast (Chronos)
        q = np.maximum.accumulate(out["quantiles"])
        # P(close <= last) by linear interpolation of the quantile curve, linear tails
        if last <= q[0]:
            slope = (QS[1] - QS[0]) / max(q[1] - q[0], 1e-9)
            cdf = QS[0] - (q[0] - last) * slope
        elif last >= q[-1]:
            slope = (QS[-1] - QS[-2]) / max(q[-1] - q[-2], 1e-9)
            cdf = QS[-1] + (last - q[-1]) * slope
        else:
            cdf = np.interp(last, q, QS)
        return float(np.clip(1 - cdf, 0.01, 0.99)), q
    return float((out > last).mean()), np.quantile(out, QS)


def pinball(q, y, last):
    loss = [max(a * (y - qi), (a - 1) * (y - qi)) for a, qi in zip(QS, q)]
    return 100 * np.mean(loss) / last


def main():
    df = load_data()
    n = len(df)
    origins = [n - k * HORIZON for k in range(N_WINDOWS, 0, -1)]
    log(f"NEM.DE {n} daily bars {df.index[0].date()} -> {df.index[-1].date()}")
    log(f"Walk-forward: {N_WINDOWS} non-overlapping {HORIZON}-day windows, "
        f"{df.index[origins[0] - 1].date()} -> {df.index[-1].date()}")
    log(f"Kronos {KRONOS_PATHS} paths/window, bootstrap & GARCH {SIM_PATHS} paths/window")
    log()

    rows = []
    for w, o in enumerate(origins, 1):
        hist = df.iloc[:o]
        last = hist["close"].iloc[-1]
        real = df["close"].iloc[o + HORIZON - 1]
        tag = str(hist.index[-1].date())
        line = f"[{w:2d}/{N_WINDOWS}] {tag}  {last:7.2f} -> {real:7.2f} ({real / last - 1:+6.1%})  P(up):"
        for name, fn in MODELS.items():
            t0 = time.time()
            p_up, q = summarize(fn(hist, tag), last)
            rows.append(dict(window=w, date=hist.index[-1], model=name, start=last, real=real,
                             p_up=p_up, up=float(real > last),
                             p10=q[0] if q is not None else np.nan,
                             p90=q[-1] if q is not None else np.nan,
                             qloss=pinball(q, real, last) if q is not None else np.nan,
                             secs=time.time() - t0))
            line += f" {name.split()[0][:7]} {p_up:.2f}"
        log(line)
    res = pd.DataFrame(rows)

    log()
    log("=" * 96)
    log(f"{'model':<15}{'Brier':>7}{'± se':>7}{'vs coin':>9}{'hit rate':>10}{'coverage':>10}"
        f"{'width':>8}{'q-loss':>8}{'sec/win':>9}")
    log("-" * 96)
    table = {}
    for name in MODELS:
        r = res[res.model == name]
        b = (r.p_up - r.up) ** 2
        se = b.std(ddof=1) / np.sqrt(len(b)) if name != "coin flip" else 0.0
        hit = ((r.p_up > 0.5) == (r.up == 1)).mean() if name != "coin flip" else np.nan
        cov = ((r.real >= r.p10) & (r.real <= r.p90)).mean() if r.p10.notna().all() else np.nan
        width = (100 * (r.p90 - r.p10) / r.start).mean()
        table[name] = dict(brier=b.mean(), se=se, hit=hit, cov=cov, width=width, qloss=r.qloss.mean())
        fmt = lambda v, f: ("—" if pd.isna(v) else format(v, f))  # noqa: E731
        log(f"{name:<15}{b.mean():>7.3f}{fmt(se if se else np.nan, '.3f'):>7}"
            f"{fmt(b.mean() - 0.25, '+.3f'):>9}{fmt(hit, '.0%'):>10}{fmt(cov, '.0%'):>10}"
            f"{fmt(width, '.1f') + ('%' if not pd.isna(width) else ''):>8}{fmt(r.qloss.mean(), '.2f'):>8}"
            f"{r.secs.mean():>9.1f}")
    log("-" * 96)
    real_up = res[res.model == "coin flip"].up.mean()
    log(f"Real outcome: up in {int(real_up * N_WINDOWS)}/{N_WINDOWS} windows. "
        f"Brier/q-loss: lower is better. Coverage target ~80%.")
    log("'± se' is the standard error of the Brier score: a gap to 0.25 smaller than ~2 se is luck-sized.")
    log()

    # ------------------------------------------------ verdicts
    log("Verdicts")
    for name, t in table.items():
        if name == "coin flip":
            continue
        gap = 0.25 - t["brier"]
        if gap > 2 * t["se"]:
            v = "beats the coin flip (clearly)"
        elif gap >= 0:
            v = "slightly better than a coin flip, but within noise"
        elif gap >= -2 * t["se"]:
            v = "slightly worse than a coin flip, within noise"
        else:
            v = "clearly WORSE than a coin flip"
        log(f"  {name:<15} direction: {v}; range coverage {t['cov']:.0%}")
    best_q = min((t["qloss"], n_) for n_, t in table.items() if not pd.isna(t["qloss"]))
    log(f"  Best price range (lowest q-loss): {best_q[1]}")
    log()

    # ------------------------------------------------ forecasts from today
    last = df["close"].iloc[-1]
    log(f"What each model says now (from {df.index[-1].date()}, close {last:.2f}, {HORIZON} trading days):")
    log(f"  {'model':<15}{'P(up)':>7}{'p10':>9}{'p50':>9}{'p90':>9}")
    now = {}
    for name, fn in MODELS.items():
        p_up, q = summarize(fn(df, str(df.index[-1].date())), last)
        now[name] = (p_up, q)
        if q is None:
            log(f"  {name:<15}{p_up:>7.2f}{'—':>9}{'—':>9}{'—':>9}")
        else:
            log(f"  {name:<15}{p_up:>7.2f}{q[0]:>9.2f}{q[4]:>9.2f}{q[-1]:>9.2f}")
    log()
    log("Not investment advice. 30 windows is still a small sample for one stock.")

    plot(res, table, now, last, df.index[-1])
    log(f"Plot saved to {os.path.relpath(PLOT_PATH, HERE)}")


def plot(res, table, now, last, today):
    names = list(MODELS)
    colors = {"coin flip": "#9ca3af", "bootstrap": "#60a5fa", "GARCH(1,1)-t": "#34d399",
              "Chronos-Bolt": "#c084fc", "Kronos ctx400": "#facc15", "Kronos ctx120": "#fb923c"}
    bg, fg, grid = "#14161f", "#e5e7eb", "#2a2d3a"
    fig = plt.figure(figsize=(15, 10), dpi=120)
    fig.patch.set_facecolor(bg)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.38, wspace=0.28)

    def style(ax, title):
        ax.set_facecolor(bg)
        ax.set_title(title, color=fg, loc="left", fontsize=11)
        ax.tick_params(colors="#bbb", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#444")
        ax.grid(color=grid, lw=0.6, axis="y")

    ax = fig.add_subplot(gs[0, 0])
    v = [table[n]["brier"] for n in names]
    e = [2 * table[n]["se"] for n in names]
    ax.barh(names, v, xerr=e, color=[colors[n] for n in names], ecolor="#888", capsize=3)
    ax.axvline(0.25, color="white", ls="--", lw=1)
    ax.invert_yaxis()
    style(ax, "Brier score of P(up)  (lower = better, dashed = coin flip)")
    ax.grid(color=grid, lw=0.6, axis="x")

    ax = fig.add_subplot(gs[0, 1])
    m = [n for n in names if not pd.isna(table[n]["cov"])]
    ax.barh(m, [100 * table[n]["cov"] for n in m], color=[colors[n] for n in m])
    ax.axvline(80, color="white", ls="--", lw=1)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    style(ax, "Real price inside p10–p90 (%)  (target 80)")
    ax.grid(color=grid, lw=0.6, axis="x")

    ax = fig.add_subplot(gs[0, 2])
    ax.barh(m, [table[n]["qloss"] for n in m], color=[colors[n] for n in m])
    ax.invert_yaxis()
    style(ax, "Quantile loss, % of price  (lower = better)")
    ax.grid(color=grid, lw=0.6, axis="x")

    ax = fig.add_subplot(gs[1, :2])
    for n in names[1:]:
        r = res[res.model == n]
        ax.plot(r.date, r.p_up, marker="o", ms=3, lw=1.2, color=colors[n], label=n)
    r = res[res.model == "coin flip"]
    ax.scatter(r.date, r.up, marker="s", s=28, color="white", zorder=5, label="what happened (1 = up)")
    ax.axhline(0.5, color="#666", ls=":")
    ax.set_ylim(-0.05, 1.05)
    style(ax, "P(up) per window vs reality")
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, facecolor="#1d2030",
                    edgecolor="#444", fontsize=9)
    for t in leg.get_texts():
        t.set_color(fg)

    ax = fig.add_subplot(gs[1, 2])
    m = [n for n in names if now[n][1] is not None]
    for i, n in enumerate(m):
        q = now[n][1]
        ax.plot([q[0], q[-1]], [i, i], color=colors[n], lw=6, solid_capstyle="butt", alpha=0.6)
        ax.plot(q[4], i, "o", color="white", ms=5)
        ax.text(q[-1], i, f"  P(up) {now[n][0]:.2f}", color=fg, va="center", fontsize=9)
    ax.axvline(last, color="white", ls="--", lw=1)
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels(m)
    ax.invert_yaxis()
    ax.margins(x=0.35)
    style(ax, f"Now: p10–p50–p90 in {HORIZON} days (EUR)")
    ax.grid(color=grid, lw=0.6, axis="x")

    fig.suptitle(f"Nemetschek (NEM.DE): {N_WINDOWS}-window walk-forward, {HORIZON}-day horizon · data to {today.date()}",
                 color="white", fontsize=13, x=0.01, ha="left")
    fig.savefig(PLOT_PATH, facecolor=bg, bbox_inches="tight")


if __name__ == "__main__":
    main()
