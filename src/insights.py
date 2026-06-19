"""
AI-assisted causal insight layer.

IMPORTANT: this module is deliberately SEPARATE from run.sh. The scored pipeline
(run.sh) is fully offline and deterministic. Insights are an interactive/demo
feature that MAY call an LLM, so they never run during automated scoring.

Design:
  1. build_evidence(...)  -> a structured, deterministic "evidence brief": the
     facts a marketer needs (forecast ranges, channel mix, marginal ROAS,
     headroom, regime/confidence, anomalies). No model guessing here.
  2. rule_based_summary(...) -> a grounded narrative composed from the evidence.
     Always works, no network. This is the offline fallback and the safety net.
  3. llm_summary(...) -> sends the evidence brief to an LLM (OpenAI / Anthropic /
     Gemini) for a richer narrative; on any error it falls back to (2).

The LLM only ever NARRATES facts we computed; it is not asked to invent numbers.
That keeps the "prediction with conviction" property: every claim is traceable
to the forecast or the response curves.

Run:  python src/insights.py --features features.csv --model pickle/model.pkl \
                             --predictions output/predictions.csv --out output/insights.md
"""
import argparse
import json
import os
import sys
import pandas as pd

import forecast as fc

# Load a local .env (OPENAI_API_KEY=...) if python-dotenv is available. The key is
# NEVER hardcoded or committed; .env is git-ignored. Falls back silently if absent.
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _recent_trend(df, channel, last_date, days=30):
    """% change in daily revenue, last `days` vs the prior `days` (anomaly signal)."""
    sub = df[df.channel == channel]
    cur = sub[sub.date > last_date - pd.Timedelta(days=days)]["revenue"].sum()
    prev = sub[(sub.date <= last_date - pd.Timedelta(days=days)) &
               (sub.date > last_date - pd.Timedelta(days=2 * days))]["revenue"].sum()
    if prev <= 0:
        return None
    return round(100 * (cur - prev) / prev, 1)


def build_evidence(pred, art, df):
    last_date = df["date"].max()
    ev = {"as_of": str(last_date.date()), "horizons": art["horizons"], "channels": {}, "segments": []}

    tot = pred[(pred.level == "total") & (pred.metric == "revenue")].set_index("horizon_days")
    ev["total_revenue"] = {int(h): {"p10": r.p10, "p50": r.p50, "p90": r.p90,
                                    "regime": r.regime, "confidence": r.confidence}
                           for h, r in tot.iterrows()}

    for ch in sorted(df["channel"].unique()):
        row = pred[(pred.level == "channel") & (pred.channel == ch) &
                   (pred.metric == "revenue") & (pred.horizon_days == 90)]
        if row.empty:
            continue
        r = row.iloc[0]
        ev["channels"][ch] = {
            "rev90_p50": r.p50, "rev90_p10": r.p10, "rev90_p90": r.p90,
            "confidence": r.confidence,
            "trend_30d_pct": _recent_trend(df, ch, last_date),
        }

    # segment economics from the fitted curves
    for name, model in art["segments"].items():
        c = model.get("curve")
        if not c or name == "TOTAL":
            continue
        ev["segments"].append({
            "segment": name, "marginal_roas": c["marginal_roas"],
            "avg_roas": c["avg_roas"], "elasticity": c["b"], "headroom": c["headroom"],
        })
    ev["segments"].sort(key=lambda s: s["marginal_roas"], reverse=True)
    return ev


def rule_based_summary(ev) -> str:
    L = []
    h = max(ev["horizons"])
    t = ev["total_revenue"][h]
    L.append(f"## Forecast summary (as of {ev['as_of']})\n")
    L.append(f"Over the next {h} days, blended revenue is projected at "
             f"**${t['p50']:,.0f}** (80% interval ${t['p10']:,.0f}-${t['p90']:,.0f}). "
             f"Forecast regime: **{t['regime']}**, confidence **{t['confidence']}**.")
    if t["regime"] == "q4_transition":
        L.append("\n> ⚠️ This window enters the Q4 holiday regime, where historical "
                 "error widens 3-4x. Treat the range as a planning band, not a commitment.")

    # winners / losers by marginal economics
    scale = [s for s in ev["segments"] if s["headroom"] == "scale up"][:3]
    pull = [s for s in ev["segments"] if s["headroom"] == "pull back"]
    L.append("\n## Where the next dollar works hardest\n")
    if scale:
        items = ", ".join(f"{s['segment']} (marginal ROAS {s['marginal_roas']}x)" for s in scale)
        L.append(f"Headroom to scale efficiently: {items}. These segments are "
                 f"under-saturated (elasticity near 1), so added spend largely holds ROAS.")
    if pull:
        items = ", ".join(f"{s['segment']} ({s['marginal_roas']}x)" for s in pull)
        L.append(f"\nPull back / fix: {items} - the next dollar here returns below "
                 f"break-even (ROAS < 1).")

    # trend anomalies
    moves = [(ch, d["trend_30d_pct"]) for ch, d in ev["channels"].items()
             if d.get("trend_30d_pct") is not None and abs(d["trend_30d_pct"]) >= 20]
    if moves:
        L.append("\n## Notable recent shifts (last 30d vs prior 30d)\n")
        for ch, pct in moves:
            arrow = "up" if pct > 0 else "down"
            L.append(f"- {ch} revenue {arrow} {abs(pct):.0f}% - worth investigating before reallocating.")

    # one concrete recommendation
    if scale and pull:
        L.append(f"\n## Recommended move\n")
        L.append(f"Shift budget from {pull[0]['segment']} toward {scale[0]['segment']} "
                 f"(marginal ROAS {scale[0]['marginal_roas']}x vs {pull[0]['marginal_roas']}x). "
                 f"Re-run the budget simulation to size the move against the ROAS floor.")
    return "\n".join(L)


def llm_summary(ev, provider="auto") -> str:
    """Send the evidence brief to an LLM for narration; fall back to rule-based.

    OpenAI is the primary provider (set OPENAI_API_KEY in your environment or .env).
    Anthropic is supported as an alternative. The model only NARRATES the supplied
    figures; it is not asked to compute anything.
    """
    brief = json.dumps(ev, indent=2)
    prompt = (
        "You are a senior performance-marketing analyst. Using ONLY the facts in "
        "the JSON evidence brief below, write a concise causal narrative (<=200 words) "
        "explaining the revenue/ROAS outlook, why it is moving, which segments to scale "
        "or cut, and the main risk. Do not invent numbers; cite the figures given.\n\n"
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
    except Exception as e:  # network/SDK/key problems -> deterministic fallback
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
