"""
Budget-response layer: how revenue reacts to spend, per segment.

Model: a constant-elasticity (power) curve  revenue = a * spend^b  estimated in
log-log space with MONTH fixed effects so seasonal demand is not mis-attributed
to spend (Q4 has high spend AND high organic demand). b<1 => diminishing returns.

Outputs the marketer-facing economics:
  - elasticity b           : curvature of the response (saturation)
  - avg_roas at typical spend
  - marginal_roas          : ROAS on the NEXT dollar = b * avg_roas
  - headroom verdict        : scale up / near limit / pull back

The fitted (a, b) per segment also let us SIMULATE revenue at a user-supplied
future budget, which feeds the budget-scenario forecasts.
"""
import numpy as np
import pandas as pd


def fit_curve(df_segment: pd.DataFrame) -> dict | None:
    """Fit revenue = a*spend^b with month controls on weekly aggregates."""
    d = df_segment.copy()
    d["wk"] = d["date"].dt.to_period("W")
    w = d.groupby("wk").agg(rev=("revenue", "sum"), spend=("spend", "sum"))
    w = w[(w.spend > 0) & (w.rev > 0)].copy()
    if len(w) < 12:
        return None
    w["mo"] = w.index.to_timestamp().month
    x = np.log(w.spend.values)
    y = np.log(w.rev.values)
    M = pd.get_dummies(w["mo"], prefix="mo").values.astype(float)
    X = np.hstack([np.ones((len(w), 1)), x.reshape(-1, 1), M[:, 1:]])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    r2 = 1 - ((y - yhat) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
    b = float(beta[1])
    base = float(beta[0] + np.mean(M[:, 1:] @ beta[2:]))
    a = float(np.exp(base))
    typ_spend = float(np.median(w.spend))
    avg_roas = a * typ_spend ** (b - 1)
    marg_roas = b * avg_roas
    verdict = ("scale up" if marg_roas > 1.5 else
               "near limit" if marg_roas > 1.0 else "pull back")
    return {
        "a": a, "b": round(b, 3), "r2": round(float(r2), 2),
        "typical_weekly_spend": round(typ_spend),
        "avg_roas": round(avg_roas, 2),
        "marginal_roas": round(marg_roas, 2),
        "headroom": verdict, "n_weeks": int(len(w)),
    }


def simulate_revenue(curve: dict, weekly_spend: float) -> float:
    """Predict weekly revenue at a hypothetical spend using the fitted curve."""
    if curve is None or weekly_spend <= 0:
        return 0.0
    return float(curve["a"] * weekly_spend ** curve["b"])


def simulate_scenario(curves: dict, budgets: dict, days: int = 30) -> pd.DataFrame:
    """
    Given fitted curves and a {segment: total_budget_for_window} mapping, return
    expected revenue / ROAS per segment for the planning window.
    """
    weeks = days / 7.0
    rows = []
    for seg, budget in budgets.items():
        curve = curves.get(seg)
        wk_spend = budget / weeks if weeks else 0.0
        wk_rev = simulate_revenue(curve, wk_spend)
        rev = wk_rev * weeks
        rows.append({
            "segment": seg, "budget": round(budget),
            "exp_revenue": round(rev),
            "exp_roas": round(rev / budget, 2) if budget else 0.0,
            "marginal_roas": curve["marginal_roas"] if curve else None,
            "headroom": curve["headroom"] if curve else "unknown",
        })
    return pd.DataFrame(rows)
