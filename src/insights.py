"""
AI-assisted causal insight layer.

Separate from run.sh (the scored pipeline stays offline/deterministic). Insights
are an interactive/demo feature that MAY call an LLM.

Design:
  1. build_evidence(...)  -> a structured, deterministic "evidence brief", weighted
     by MATERIALITY (revenue share) so the story leads with what matters.
  2. rule_based_summary(...) -> a grounded, causal narrative. Always works offline.
  3. llm_summary(...) -> sends the evidence brief to an LLM (OpenAI / Anthropic) for
     richer prose; on any error it falls back to (2).

The LLM only NARRATES facts we computed; it never invents numbers.

Run:  python src/insights.py --features features.csv --model pickle/model.pkl \
                             --predictions output/predictions.csv --out output/insights.md
"""
import argparse
import json
import os
import sys
import pandas as pd

import forecast as fc

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _recent_trend(df, channel, last_date, days=30):
    """% change in daily revenue, last `days` vs the prior `days`."""
    sub = df[df.channel == channel]
    cur = sub[sub.date > last_date - pd.Timedelta(days=days)]["revenue"].sum()
    prev = sub[(sub.date <= last_date - pd.Timedelta(days=days)) &
               (sub.date > last_date - pd.Timedelta(days=2 * days))]["revenue"].sum()
    if prev <= 0:
        return None
    return round(100 * (cur - prev) / prev, 1)


def _trailing(df, channel, last_date, days):
    sub = df[df.channel == channel]
    return float(sub[sub.date > last_date - pd.Timedelta(days=days)]["revenue"].sum())


def build_evidence(pred, art, df):
    """Deterministic evidence brief, weighted by MATERIALITY (revenue share) so the
    narrative leads with what actually matters, not the loudest small number."""
    last_date = df["date"].max()
    H = max(art["horizons"])
    ev = {"as_of": str(last_date.date()), "horizon_days": H, "horizons": list(art["horizons"]),
          "channels": {}, "segments": []}

    tot = pred[(pred.level == "total") & (pred.metric == "revenue")].set_index("horizon_days")
    ev["total_revenue"] = {int(h): {"p10": r.p10, "p50": r.p50, "p90": r.p90,
                                    "regime": r.regime, "confidence": r.confidence}
                           for h, r in tot.iterrows()}
    total = float(tot.loc[H, "p50"]) if H in tot.index else float(tot["p50"].iloc[-1])

    for ch in sorted(df["channel"].unique()):
        row = pred[(pred.level == "channel") & (pred.channel == ch) &
                   (pred.metric == "revenue") & (pred.horizon_days == H)]
        if row.empty:
            continue
        r = row.iloc[0]
        trail = _trailing(df, ch, last_date, H)
        ev["channels"][ch] = {
            "rev_p50": round(r.p50), "rev_p10": round(r.p10), "rev_p90": round(r.p90),
            "share_pct": round(100 * r.p50 / total, 1) if total else 0,
            "confidence": r.confidence,
            "trend_30d_pct": _recent_trend(df, ch, last_date),
            "fc_vs_recent_pct": round(100 * (r.p50 - trail) / trail, 1) if trail > 0 else None,
        }

    typ = pred[(pred.level == "campaign_type") & (pred.metric == "revenue") & (pred.horizon_days == H)]
    typ_rev = {f"{r.channel}:{r.campaign_type}": float(r.p50) for _, r in typ.iterrows()}
    for name, model in art["segments"].items():
        c = model.get("curve")
        if not c or name == "TOTAL":
            continue
        rev = typ_rev.get(name)
        ev["segments"].append({
            "segment": name, "marginal_roas": c["marginal_roas"], "avg_roas": c["avg_roas"],
            "elasticity": c["b"], "headroom": c["headroom"],
            "rev_p50": round(rev) if rev is not None else None,
            "share_pct": round(100 * rev / total, 1) if (rev and total) else None,
            "increasing_returns_flag": c["b"] > 1.05,
        })
    ev["segments"].sort(key=lambda s: s["marginal_roas"], reverse=True)

    chs = ev["channels"]
    dom = max(chs, key=lambda c: chs[c]["share_pct"]) if chs else None
    risks = [(c, chs[c]) for c in chs
             if chs[c]["share_pct"] >= 15 and (chs[c].get("fc_vs_recent_pct") or 0) < -8]
    risks.sort(key=lambda x: x[1].get("fc_vs_recent_pct") or 0)
    opps = [s for s in ev["segments"] if s["headroom"] == "scale up"
            and not s["increasing_returns_flag"] and (s["share_pct"] or 0) >= 5]
    ev["headline"] = {
        "dominant_channel": dom,
        "dominant_share_pct": chs[dom]["share_pct"] if dom else None,
        "key_risk": risks[0][0] if risks else None,
        "key_risk_fc_pct": risks[0][1].get("fc_vs_recent_pct") if risks else None,
        "key_opportunity": opps[0]["segment"] if opps else None,
        "key_opportunity_roas": opps[0]["marginal_roas"] if opps else None,
    }
    return ev


def rule_based_summary(ev) -> str:
    H = ev.get("horizon_days", max(ev["horizons"]))
    t = ev["total_revenue"][H]
    hl = ev["headline"]
    chs = ev["channels"]
    L = [f"## Revenue outlook - next {H} days (as of {ev['as_of']})\n"]
    L.append(f"Blended revenue is projected at **${t['p50']:,.0f}** "
             f"(80% range ${t['p10']:,.0f}-${t['p90']:,.0f}), regime **{t['regime']}**, "
             f"confidence **{t['confidence']}**.")
    if t["regime"] == "q4_transition":
        L.append("\n> Q4 holiday regime - historical error widens 3-4x here; treat the "
                 "range as a planning band, not a commitment.")

    L.append("\n## What's driving it\n")
    if hl["dominant_channel"]:
        d = hl["dominant_channel"]; dc = chs[d]; dirn = dc.get("fc_vs_recent_pct")
        move = "tracking its recent run-rate" if dirn is None else \
            f"forecast ~{abs(dirn):.0f}% {'below' if dirn < 0 else 'above'} its recent run-rate"
        tail = " - the main swing factor in this forecast" if abs(dirn or 0) >= 8 else ""
        L.append(f"{d} is the engine of the business (~{dc['share_pct']:.0f}% of revenue) and is {move}{tail}.")
    if hl["key_risk"]:
        L.append(f"\n**Key risk -** {hl['key_risk']} is softening "
                 f"({hl['key_risk_fc_pct']:.0f}% vs its recent run-rate). Because it is the largest "
                 f"channel, that decline dominates the downside of the range; everything else is second-order.")

    if hl["key_opportunity"]:
        L.append(f"\n**Where to lean -** {hl['key_opportunity']} still returns "
                 f"~{hl['key_opportunity_roas']}x on the next dollar and is not yet saturated, "
                 f"so it can absorb budget to offset the softness while holding ROAS.")
    pull = [s for s in ev["segments"] if s["headroom"] == "pull back"]
    if pull:
        items = ", ".join(f"{s['segment']} ({s['marginal_roas']}x)" for s in pull[:3])
        L.append(f"\n**Trim -** {items}: the next dollar here is below break-even.")

    noisy = [s for s in ev["segments"] if s.get("increasing_returns_flag") and s["headroom"] == "scale up"]
    if noisy:
        L.append(f"\n_Caveat: {noisy[0]['segment']} shows elasticity > 1 (apparent increasing "
                 f"returns) - almost certainly small-sample noise on a minor segment; don't over-scale "
                 f"it on that signal alone._")

    moves = [(c, chs[c]["trend_30d_pct"]) for c in chs
             if chs[c]["share_pct"] >= 10 and chs[c].get("trend_30d_pct") is not None
             and abs(chs[c]["trend_30d_pct"]) >= 15]
    if moves:
        L.append("\n## Recent shifts worth watching\n")
        for c, pct in moves:
            L.append(f"- {c} ({chs[c]['share_pct']:.0f}% of revenue) {'up' if pct > 0 else 'down'} "
                     f"{abs(pct):.0f}% in the last 30 days.")
    return "\n".join(L)


def llm_summary(ev, provider="auto") -> str:
    """Send the evidence brief to an LLM for narration; fall back to rule-based."""
    brief = json.dumps(ev, indent=2)
    prompt = (
        "You are a senior performance-marketing analyst briefing an e-commerce client. "
        "Using ONLY the JSON evidence brief, write a concise CAUSAL narrative (<=180 words).\n"
        "Rules:\n"
        "1) Weight everything by materiality (share_pct). A big % move on a 1%-of-revenue "
        "channel is noise; a small move on the dominant channel is the story. Lead with the "
        "dominant channel.\n"
        "2) Explain WHY the outlook is what it is - use fc_vs_recent_pct and trend_30d_pct to "
        "say which channels are accelerating or softening, and connect that to the total.\n"
        "3) Name the single biggest RISK and the single biggest MATERIAL opportunity (a scale-up "
        "segment with strong marginal_roas AND meaningful share_pct - not a tiny one).\n"
        "4) If a segment has increasing_returns_flag=true, treat its ROAS as likely small-sample "
        "noise and caveat it rather than recommending it.\n"
        "5) End with ONE concrete budget move, tied to holding the ROAS floor. "
        "Do not invent numbers; cite the figures given.\n\n"
        f"EVIDENCE:\n{brief}"
    )
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    try:
        if provider in ("auto", "openai") and os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            client = OpenAI()
            r = client.chat.completions.create(
                model=model, max_tokens=600,
                messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content.strip()
        if provider in ("auto", "anthropic") and os.getenv("ANTHROPIC_API_KEY"):
            import anthropic
            client = anthropic.Anthropic()
            msg = client.messages.create(
                model="claude-sonnet-4-5", max_tokens=600,
                messages=[{"role": "user", "content": prompt}])
            return msg.content[0].text
    except Exception as e:
        return rule_based_summary(ev) + f"\n\n_(LLM narration unavailable: {e}; used rule-based fallback.)_"
    return rule_based_summary(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="./features.csv")
    ap.add_argument("--model", default="./pickle/model.pkl")
    ap.add_argument("--predictions", default="./output/predictions.csv")
    ap.add_argument("--out", default="./output/insights.md")
    ap.add_argument("--use-llm", action="store_true", help="call an LLM if a key is set")
    args = ap.parse_args()

    import pickle
    df = pd.read_csv(args.features, parse_dates=["date"])
    pred = pd.read_csv(args.predictions)
    with open(args.model, "rb") as f:
        art = pickle.load(f)

    ev = build_evidence(pred, art, df)
    text = llm_summary(ev) if args.use_llm else rule_based_summary(ev)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    with open(args.out.replace(".md", "_evidence.json"), "w") as f:
        json.dump(ev, f, indent=2)
    print(f"[insights] wrote {args.out}")


if __name__ == "__main__":
    sys.path.insert(0, "src")
    main()
