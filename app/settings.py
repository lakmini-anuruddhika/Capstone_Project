"""Paths, thresholds, and display labels for the investigation console."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_GLOB = str(ROOT / "reports" / "results_*.csv")

SCORES_PATH = PROCESSED_DIR / "scores_tx.parquet"
ACCOUNTS_PATH = PROCESSED_DIR / "scores_acct.parquet"

# Critical matches the operating threshold used across the console.
CRITICAL_RISK_MIN = 95.0
HIGH_RISK_MIN = 80.0
MEDIUM_RISK_MIN = 50.0

COLOUR_CRITICAL = "#922B21"
COLOUR_HIGH = "#B9770E"
COLOUR_MEDIUM = "#1A5276"
COLOUR_LOW = "#1E8449"
COLOUR_LEGITIMATE = "#5D6D7E"
COLOUR_VOLUME = "#D5D8DC"
COLOUR_NAVY = "#1B4F72"

RISK_BAND_COLOURS = {
    "Critical": COLOUR_CRITICAL,
    "High": COLOUR_HIGH,
    "Medium": COLOUR_MEDIUM,
    "Low": COLOUR_LOW,
}

TRANSACTION_COLUMNS = [
    "tx_id",
    "timestamp",
    "from_id",
    "to_id",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "risk_score",
    "risk_band",
    "is_laundering",
]

ACCOUNT_PREVIEW = 500
TABLE_PREVIEW_ROWS = 1000
DOWNLOAD_ROW_CAP = 50_000
CHART_SAMPLE_CAP = 20_000
ENTITY_CHART_CAP = 2_000
NETWORK_NEIGHBOUR_CAP = 25
