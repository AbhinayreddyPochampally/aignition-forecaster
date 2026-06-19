"""
Prediction step. Loads the pickled artifact + generated features and writes
probabilistic revenue and ROAS forecasts to OUTPUT_PATH.

Output schema (tidy long form, one metric-quantile row per segment x horizon):
    level          total | channel | campaign_type | campaign
    channel        channel name or ALL
    campaign_type  type name or ALL
    campaign       campaign name or ALL
    horizon_days   30 | 60 | 90
    metric         revenue | roas
    p10, p50, p90  probabilistic forecast (80% central interval)
    regime         stable | q4_transition
    confidence     high | medium | low

NOTE: the exact column contract is "announced at launch". This long format is a
documented, easily-remapped default; see docs/TECHNICAL.md.
"""
import argparse
import os
import pickle
import sys
import numpy as np
import pandas as pd

import forecast_stat as fc

RECENT_DAYS = 90
ROAS_CAP = 50.0


def _subframe(df, name):
    if name == "TOTAL":
        return df
    if ":" in name:
        ch, ct = name.split(":", 1)
        return df[(df.channel == ch) & (df.campaign_type == ct)]
    return df[df.channel == name]


def _confidence(regime, n_obs):
    if regime == 1 or n_obs < 120:
        return "low"
    return "high" if n_obs >= 300 else "medium"


def _roas_rows(rev, spend_p50):
    if spend_p50 < 1.0:
        return None
    return (min(rev[0] / spend_p50, ROAS_CAP),
            min(rev[1] / spend_p50, ROAS_CAP),
            min(rev[2] / spend_p50, ROAS_CAP))


def forecast_segment(model, df, name, last_date, horizons, conf):
    rev_series = fc.to_daily(_subframe(df, name), "revenue")
    spd_series = fc.to_daily(_subframe(df, name), "spend")
    rows = []
    for H in horizons:
        rp10, rp50, rp90, regime = model["rev"].forecast(rev_series, H, last_date, conf)
        sp10, sp50, sp90, _ = model["spend"].forecast(spd_series, H, last_date, conf)
        confidence = _confidence(regime, model["rev"].n_obs)
        regime_lbl = "q4_transition" if regime else "stable"
        rows.append((H, "revenue", rp10, rp50, rp90, regime_lbl, confidence))
        roas = _roas_rows((rp10, rp50, rp90), sp50)
        if roas:
            rows.append((H, "roas", roas[0], roas[1], roas[2], regime_lbl, confidence))
    return rows


def emit(level, channel, ctype, campaign, seg_rows, out):
    for (H, metric, p10, p50, p90, regime, conf) in seg_rows:
        rnd = 2 if metric == "roas" else 0
        out.append({
            "level": level, "channel": channel, "campaign_type": ctype,
            "campaign": campaign, "horizon_days": H, "metric": metric,
            "p10": round(p10, rnd), "p50": round(p50, rnd), "p90": round(p90, rnd),
            "regime": regime, "confidence": conf,
        })


def campaign_rows(df, channel, ch_rows, last_date, horizons, out):
    """Allocate the channel forecast down to campaigns by recent revenue share."""
    sub = df[(df.channel == channel) & (df.date > last_date - pd.Timedelta(days=RECENT_DAYS))]
    if sub.empty:
        return
    rev_share = sub.groupby("campaign")["revenue"].sum()
    tot = rev_share.sum()
    if tot <= 0:
        return
    rev_share = rev_share / tot
    spend_recent = sub.groupby("campaign")["spend"].sum()
    rev_by_h = {H: (p10, p50, p90)
                for (H, m, p10, p50, p90, rg, cf) in ch_rows if m == "revenue"}
    regime_by_h = {H: rg for (H, m, p10, p50, p90, rg, cf) in ch_rows if m == "revenue"}
    for camp, share in rev_share.items():
        if share < 0.01:
            continue
        seg_rows = []
        for H in horizons:
            if H not in rev_by_h:
                continue
            p10, p50, p90 = (v * share for v in rev_by_h[H])
            seg_rows.append((H, "revenue", p10, p50, p90, regime_by_h[H], "low"))
            sp = spend_recent.get(camp, 0.0) * (H / RECENT_DAYS)
            roas = _roas_rows((p10, p50, p90), sp)
            if roas:
                seg_rows.append((H, "roas", roas[0], roas[1], roas[2], regime_by_h[H], "low"))
        ctype = sub[sub.campaign == camp]["campaign_type"].iloc[0]
        emit("campaign", channel, ctype, camp, seg_rows, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="./features.csv")
    ap.add_argument("--model", default="./pickle/model.pkl")
    ap.add_argument("--output", default="./output/predictions.csv")
    args = ap.parse_args()

    np.random.seed(11)
    df = pd.read_csv(args.features, parse_dates=["date"])
    with open(args.model, "rb") as f:
        art = pickle.load(f)
    horizons, conf = art["horizons"], art["conf"]
    last_date = df["date"].max()

    out = []
    for name, model in art["segments"].items():
        rows = forecast_segment(model, df, name, last_date, horizons, conf)
        if name == "TOTAL":
            emit("total", "ALL", "ALL", "ALL", rows, out)
        elif ":" in name:
            ch, ct = name.split(":", 1)
            emit("campaign_type", ch, ct, "ALL", rows, out)
        else:
            emit("channel", name, "ALL", "ALL", rows, out)
            campaign_rows(df, name, rows, last_date, horizons, out)

    res = pd.DataFrame(out).sort_values(
        ["level", "channel", "campaign_type", "campaign", "horizon_days", "metric"])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    res.to_csv(args.output, index=False)
    print(f"[predict] wrote {args.output}  ({len(res)} forecast rows, as-of {last_date.date()})")


if __name__ == "__main__":
    sys.path.insert(0, "src")
    main()
