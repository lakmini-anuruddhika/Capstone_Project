import numpy as np
import pandas as pd
from src.common import load_config, set_seed, pdir

COLS = ["timestamp", "from_bank", "from_account", "to_bank", "to_account",
        "amount_received", "receiving_currency", "amount_paid",
        "payment_currency", "payment_format", "is_laundering"]


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    df = pd.read_csv(cfg["raw_path"])
    assert df.shape[1] == 11, "Unexpected column count - check the CSV variant"
    df.columns = COLS  # raw file has two columns both called 'Account'

    print("Rows:", len(df))
    print("Nulls per column:\n", df.isna().sum()[lambda s: s > 0])
    print("Exact duplicate rows (kept - repeated payments can be legitimate):",
          df.duplicated().sum())

    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if cfg.get("max_rows"):
        df = df.head(cfg["max_rows"]).copy()

    df["tx_id"] = np.arange(len(df))
    df["from_id"] = df["from_bank"].astype(str) + "_" + df["from_account"].astype(str)
    df["to_id"] = df["to_bank"].astype(str) + "_" + df["to_account"].astype(str)

    df["log_amount"] = np.log1p(df["amount_paid"])
    df["hour"] = df["timestamp"].dt.hour
    df["dow"] = df["timestamp"].dt.dayofweek
    df["cross_currency"] = (df["receiving_currency"] != df["payment_currency"]).astype(int)
    df["cross_bank"] = (df["from_bank"] != df["to_bank"]).astype(int)
    df["payment_format_code"] = df["payment_format"].astype("category").cat.codes
    df["currency_code"] = df["payment_currency"].astype("category").cat.codes

    n = len(df)
    i1 = int(n * cfg["split"]["train"])
    i2 = int(n * (cfg["split"]["train"] + cfg["split"]["val"]))
    idx = np.arange(n)
    df["split"] = np.where(idx < i1, "train", np.where(idx < i2, "val", "test"))

    print("\nLaundering rate per split:")
    print(df.groupby("split")["is_laundering"].agg(["size", "sum", "mean"]))
    for s, g in df.groupby("split"):
        if g["is_laundering"].sum() == 0:
            print(f"WARNING: no positives in {s} split")

    out = pdir(cfg) / "clean.parquet"
    df.to_parquet(out, index=False)
    print("Saved", out)


if __name__ == "__main__":
    main()
