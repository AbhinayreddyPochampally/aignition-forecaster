"""
Ingestion + normalization for the AIgnition forecasting utility.

Reads whatever channel CSVs are present in the data/ folder and maps each to a
common normalized schema. Channel is detected from the column signature, NOT the
filename, so the held-out test set can rename files and we still route correctly.

Normalized schema (one row = one campaign-day):
    date          datetime64
    channel       {'Google','Meta','Bing'}
    campaign_id   str
    campaign      str   (campaign name)
    campaign_type str   (unified taxonomy: Search/PerformanceMax/Shopping/...)
    brand         {'TM','NTM','NA'}   (trademark vs non-trademark intent)
    revenue       float (attribution source of truth, per brief)
    spend         float
"""
import glob
import os
import re
import pandas as pd

# Unified campaign-type taxonomy across platforms.
_TYPE_MAP = {
    "SEARCH": "Search", "Search": "Search",
    "PERFORMANCE_MAX": "PerformanceMax", "PerformanceMax": "PerformanceMax",
    "SHOPPING": "Shopping", "Shopping": "Shopping",
    "DISPLAY": "Display", "Audience": "Display",
    "VIDEO": "Video",
    "DEMAND_GEN": "DemandGen",
}


def _brand_flag(name: str) -> str:
    """TM = trademark/brand, NTM = non-trademark/prospecting (NetElixir convention)."""
    n = str(name).upper()
    if "_TM_" in n or n.endswith("_TM"):
        return "TM"
    if "_NTM_" in n or "NTM" in n:
        return "NTM"
    return "NA"


def _meta_type(name: str) -> str:
    """Meta encodes funnel stage in the name rather than a type column."""
    n = str(name).lower()
    for key, lab in [("remarketing", "Remarketing"), ("prospecting", "Prospecting"),
                     ("generic", "Generic")]:
        if key in n:
            return lab
    return "Meta_Other"


def _read_google(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(df["segments_date"]),
        "channel": "Google",
        "campaign_id": df["campaign_id"].astype(str),
        "campaign": df["campaign_name"].astype(str),
        "campaign_type": df["campaign_advertising_channel_type"].map(_TYPE_MAP)
                            .fillna(df["campaign_advertising_channel_type"]),
        "brand": df["campaign_name"].map(_brand_flag),
        "revenue": pd.to_numeric(df["metrics_conversions_value"], errors="coerce"),
        "spend": pd.to_numeric(df["metrics_cost_micros"], errors="coerce") / 1e6,
    })


def _read_meta(df: pd.DataFrame) -> pd.DataFrame:
    # Meta's 'conversion' column carries conversion VALUE (revenue), not a count:
    # values are non-integer up to ~26k and value/spend ratios read as ROAS.
    return pd.DataFrame({
        "date": pd.to_datetime(df["date_start"]),
        "channel": "Meta",
        "campaign_id": df["campaign_id"].astype(str),
        "campaign": df["campaign_name"].astype(str),
        "campaign_type": df["campaign_name"].map(_meta_type),
        "brand": df["campaign_name"].map(_brand_flag),
        "revenue": pd.to_numeric(df["conversion"], errors="coerce"),
        "spend": pd.to_numeric(df["spend"], errors="coerce"),
    })


def _read_bing(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(df["TimePeriod"]),
        "channel": "Bing",
        "campaign_id": df["CampaignId"].astype(str),
        "campaign": df["CampaignName"].astype(str),
        "campaign_type": df["CampaignType"].map(_TYPE_MAP).fillna(df["CampaignType"]),
        "brand": df["CampaignName"].map(_brand_flag),
        "revenue": pd.to_numeric(df["Revenue"], errors="coerce"),
        "spend": pd.to_numeric(df["Spend"], errors="coerce"),
    })


def _detect_and_read(path: str):
    cols = set(pd.read_csv(path, nrows=0).columns)
    df = pd.read_csv(path)
    if {"segments_date", "campaign_advertising_channel_type"} <= cols:
        return _read_google(df)
    if {"date_start", "conversion", "cpc"} <= cols:
        return _read_meta(df)
    if {"TimePeriod", "Revenue", "CampaignType"} <= cols:
        return _read_bing(df)
    return None  # unknown file -> skip rather than crash


def load_normalized(data_dir: str) -> pd.DataFrame:
    """Load every recognizable channel CSV in data_dir into the common schema."""
    frames = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        part = _detect_and_read(path)
        if part is not None and len(part):
            frames.append(part)
    if not frames:
        raise FileNotFoundError(f"No recognizable channel CSVs found in {data_dir!r}")
    df = pd.concat(frames, ignore_index=True)
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic, documented cleaning. Attribution values are left as the source of truth."""
    df = df.dropna(subset=["date"]).copy()
    for c in ("revenue", "spend"):
        df[c] = df[c].fillna(0.0).clip(lower=0.0)  # no negative spend/revenue
    # collapse accidental duplicate (campaign, date) rows
    df = (df.groupby(["channel", "campaign_id", "campaign", "campaign_type", "brand", "date"],
                     as_index=False)[["revenue", "spend"]].sum())
    return df.sort_values("date").reset_index(drop=True)


def validate(df: pd.DataFrame) -> dict:
    """Campaign-consistency checks surfaced to the user (brief: 'validate campaign consistency')."""
    report = {}
    report["rows"] = int(len(df))
    report["date_min"] = str(df["date"].min().date())
    report["date_max"] = str(df["date"].max().date())
    report["channels"] = sorted(df["channel"].unique())
    report["n_campaigns"] = int(df["campaign_id"].nunique())
    # per-campaign date coverage (actual days / span)
    cov = []
    for _, g in df.groupby("campaign_id"):
        span = (g["date"].max() - g["date"].min()).days + 1
        cov.append(g["date"].nunique() / max(span, 1))
    report["median_date_coverage"] = round(float(pd.Series(cov).median()), 3)
    report["zero_revenue_share"] = round(float((df["revenue"] == 0).mean()), 3)
    return report
