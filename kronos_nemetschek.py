"""Kronos Monte Carlo forecast for Nemetschek (NEM.DE, Xetra).

1. Walk-forward test on the last 8 non-overlapping 20-day windows (50 paths each).
2. Live forecast: 200 paths, 20 trading days ahead, from the last 400 bars.

Outputs: results/nemetschek.txt (log) and results/nemetschek_kronos.png (plot).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yfinance as yf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "Kronos"))
from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402

TICKER = "NEM.DE"
CONTEXT = 400
HORIZON = 20
N_PATHS = 200
WF_WINDOWS = 8
WF_PATHS = 50
TARGET_PCT = 0.05
STOP_PCT = 0.05
SEED = 42
RESULTS = os.path.join(HERE, "results")
LOG_PATH = os.path.join(RESULTS, "nemetschek.txt")
PLOT_PATH = os.path.join(RESULTS, "nemetschek_kronos.png")

_log = None


def log(msg=""):
    print(msg, flush=True)
    if _log is not None:
        _log.write(msg + "\n")
        _log.flush()


def load_data():
    raw = yf.download(TICKER, period="5y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
    df = df.dropna()
    df = df[df["volume"] > 0]  # drop non-trading / empty bars
    df["amount"] = df["close"] * df["volume"]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df.astype(float)


def pick_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_predictor():
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    device = pick_device()
    return KronosPredictor(model, tokenizer, device=device, max_context=512), device


def sample_paths(predictor, ctx, n_paths):
    """Return array (n_paths, HORIZON, 6) of separate sampled futures."""
    x_ts = pd.Series(ctx.index)
    y_idx = pd.bdate_range(ctx.index[-1] + pd.offsets.BDay(1), periods=HORIZON)
    y_ts = pd.Series(y_idx)
    out = []
    for _ in range(n_paths):
        pred = predictor.predict(
            df=ctx[["open", "high", "low", "close", "volume", "amount"]],
            x_timestamp=x_ts,
            y_timestamp=y_ts,
            pred_len=HORIZON,
            T=1.0,
            top_p=0.9,
            sample_count=1,
            verbose=False,
        )
        out.append(pred.values)
    return np.stack(out), y_idx


def first_hit(closes, entry):
    """Per path: +1 target first, -1 stop first, 0 neither (daily closes)."""
    up, dn = entry * (1 + TARGET_PCT), entry * (1 - STOP_PCT)
    res = np.zeros(len(closes), dtype=int)
    for i, path in enumerate(closes):
        for c in path:
            if c >= up:
                res[i] = 1
                break
            if c <= dn:
                res[i] = -1
                break
    return res


def walk_forward(predictor, df):
    log(f"=== Walk-forward: last {WF_WINDOWS} non-overlapping {HORIZON}-day windows, {WF_PATHS} paths each ===")
    log(f"{'origin':<12}{'last close':>11}{'P(up)':>7}{'p10':>9}{'p50':>9}{'p90':>9}{'real':>9}{'up?':>5}{'in band':>9}")
    n = len(df)
    briers, inside, hits = [], [], []
    for k in range(WF_WINDOWS, 0, -1):
        origin = n - k * HORIZON  # first forecast bar index
        ctx = df.iloc[origin - CONTEXT:origin]
        real = df["close"].iloc[origin + HORIZON - 1]
        last = ctx["close"].iloc[-1]
        paths, _ = sample_paths(predictor, ctx, WF_PATHS)
        final = paths[:, -1, 3]
        p_up = float((final > last).mean())
        p10, p50, p90 = np.percentile(final, [10, 50, 90])
        went_up = real > last
        brier = (p_up - float(went_up)) ** 2
        in_band = p10 <= real <= p90
        briers.append(brier)
        inside.append(in_band)
        hits.append((p_up > 0.5) == went_up)
        log(f"{str(ctx.index[-1].date()):<12}{last:>11.2f}{p_up:>7.2f}{p10:>9.2f}{p50:>9.2f}{p90:>9.2f}"
            f"{real:>9.2f}{'yes' if went_up else 'no':>5}{'yes' if in_band else 'no':>9}")
    b = float(np.mean(briers))
    cov = float(np.mean(inside))
    log()
    log(f"Brier score P(up): {b:.4f}   (coin flip = 0.2500, lower is better)")
    log(f"Verdict: {'BEAT' if b < 0.25 else 'DID NOT BEAT'} the coin flip "
        f"(skill score {1 - b / 0.25:+.1%})")
    log(f"Direction hit rate (P(up)>0.5): {np.mean(hits):.0%} ({int(np.sum(hits))}/{WF_WINDOWS})")
    log(f"Real price inside p10-p90: {cov:.0%} ({int(np.sum(inside))}/{WF_WINDOWS}), target ~80%")
    log()
    return b, cov


def forecast(predictor, df):
    ctx = df.iloc[-CONTEXT:]
    last = ctx["close"].iloc[-1]
    log(f"=== Forecast: {N_PATHS} paths, {HORIZON} trading days from {ctx.index[-1].date()} ===")
    t0 = time.time()
    paths, y_idx = sample_paths(predictor, ctx, N_PATHS)
    closes = paths[:, :, 3]
    final = closes[:, -1]
    p_up = float((final > last).mean())
    p10, p50, p90 = np.percentile(final, [10, 50, 90])
    hit = first_hit(closes, last)
    tgt, stp, nei = (hit == 1).mean(), (hit == -1).mean(), (hit == 0).mean()
    log(f"Last close        : {last:.2f} EUR ({ctx.index[-1].date()})")
    log(f"Horizon end       : {y_idx[-1].date()}")
    log(f"P(up)             : {p_up:.3f}   P(down): {1 - p_up:.3f}")
    log(f"Final price p10   : {p10:.2f}  ({p10 / last - 1:+.1%})")
    log(f"Final price p50   : {p50:.2f}  ({p50 / last - 1:+.1%})")
    log(f"Final price p90   : {p90:.2f}  ({p90 / last - 1:+.1%})")
    log(f"Target +5% ({last * (1 + TARGET_PCT):.2f}) hit first: {tgt:.1%}")
    log(f"Stop   -5% ({last * (1 - STOP_PCT):.2f}) hit first: {stp:.1%}")
    log(f"Neither within {HORIZON} days          : {nei:.1%}")
    log(f"(sampling took {time.time() - t0:.0f}s)")
    return ctx, closes, y_idx, dict(last=last, p_up=p_up, p10=p10, p50=p50, p90=p90, tgt=tgt, stp=stp)


def plot(df, closes, y_idx, s, wf):
    hist = df["close"].iloc[-60:]
    last_date = hist.index[-1]
    x_future = [last_date] + list(y_idx)
    fig, ax = plt.subplots(figsize=(13, 7), dpi=130)
    fig.patch.set_facecolor("#14161f")
    ax.set_facecolor("#14161f")
    for path in closes:
        ax.plot(x_future, np.r_[s["last"], path], color="#d9d24a", alpha=0.12, lw=0.8)
    ax.fill_between(y_idx, np.percentile(closes, 10, axis=0), np.percentile(closes, 90, axis=0),
                    color="#d9d24a", alpha=0.12, label="p10–p90")
    ax.plot(x_future, np.r_[s["last"], np.median(closes, axis=0)], color="#ffffff", lw=1.8, label="median path")
    ax.plot(hist.index, hist.values, color="#7fb3ff", lw=2, label="NEM.DE close (last 60 days)")
    up, dn = s["last"] * (1 + TARGET_PCT), s["last"] * (1 - STOP_PCT)
    ax.axhline(up, color="#4ade80", ls="--", lw=1.3)
    ax.axhline(dn, color="#f87171", ls="--", lw=1.3)
    ax.text(hist.index[1], up, f" target +5%  {up:.2f}  (first {s['tgt']:.0%})", color="#4ade80", va="bottom", fontsize=10)
    ax.text(hist.index[1], dn, f" stop −5%  {dn:.2f}  (first {s['stp']:.0%})", color="#f87171", va="top", fontsize=10)
    ax.axvline(last_date, color="#888", lw=0.8, ls=":")
    ax.set_title(
        f"Nemetschek (NEM.DE) — Kronos-small Monte Carlo, {len(closes)} paths × {HORIZON} trading days\n"
        f"P(up) {s['p_up']:.2f} · p10 {s['p10']:.2f} · p50 {s['p50']:.2f} · p90 {s['p90']:.2f}   |   "
        f"walk-forward Brier {wf[0]:.3f} vs 0.250 · p10–p90 coverage {wf[1]:.0%}",
        color="white", fontsize=11, loc="left")
    ax.set_ylabel("EUR", color="white")
    ax.tick_params(colors="#ccc")
    for sp in ax.spines.values():
        sp.set_color("#444")
    ax.grid(color="#2a2d3a", lw=0.6)
    leg = ax.legend(loc="upper left", facecolor="#1d2030", edgecolor="#444")
    for t in leg.get_texts():
        t.set_color("white")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, facecolor=fig.get_facecolor())
    log(f"Plot saved to {os.path.relpath(PLOT_PATH, HERE)}")


def main():
    global _log
    os.makedirs(RESULTS, exist_ok=True)
    _log = open(LOG_PATH, "w")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    df = load_data()
    log(f"{TICKER}: {len(df)} daily bars {df.index[0].date()} -> {df.index[-1].date()}")
    predictor, device = load_predictor()
    log(f"Model: NeoQuasar/Kronos-small + Kronos-Tokenizer-base on {device}, context {CONTEXT} bars")
    log()
    wf = walk_forward(predictor, df)
    _, closes, y_idx, stats = forecast(predictor, df)
    plot(df, closes, y_idx, stats, wf)
    log()
    log("Not investment advice. Closes-only first-hit logic; walk-forward sample is small (8 windows).")


if __name__ == "__main__":
    main()
