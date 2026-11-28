import numpy as np
import pandas as pd
from src.common import load_config, set_seed, pdir, ACCT_COLS


def account_table(train: pd.DataFrame) -> pd.DataFrame:
    out = train.groupby("from_id").agg(out_cnt=("amount_paid", "size"),
                                       out_sum=("amount_paid", "sum"),
                                       out_cp=("to_id", "nunique"))
    inn = train.groupby("to_id").agg(in_cnt=("amount_received", "size"),
                                     in_sum=("amount_received", "sum"),
                                     in_cp=("from_id", "nunique"))
    acc = out.join(inn, how="outer").fillna(0)
    acc["out_avg"] = acc["out_sum"] / acc["out_cnt"].replace(0, np.nan)
    acc["in_avg"] = acc["in_sum"] / acc["in_cnt"].replace(0, np.nan)
    acc[["out_avg", "in_avg"]] = acc[["out_avg", "in_avg"]].fillna(0)
    acc["io_ratio"] = (acc["out_sum"] + 1) / (acc["in_sum"] + 1)
    acc.index.name = "account"
    return acc[ACCT_COLS]


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    P = pdir(cfg)
    df = pd.read_parquet(P / "clean.parquet")

    # causal sender-history features (rows already sorted by time)
    df["sender_prev_txn_count"] = df.groupby("from_id").cumcount()
    secs = df.groupby("from_id")["timestamp"].diff().dt.total_seconds()
    df["sender_log_secs_since_prev"] = np.log1p(secs.clip(lower=0)).fillna(-1)

    acc = account_table(df[df["split"] == "train"])
    acc.to_parquet(P / "accounts.parquet")

    s = acc.add_prefix("sender_")
    r = acc.add_prefix("receiver_")
    df = df.merge(s, left_on="from_id", right_index=True, how="left")
    df = df.merge(r, left_on="to_id", right_index=True, how="left")
    df["sender_seen"] = df["sender_out_cnt"].notna().astype(int)
    df["receiver_seen"] = df["receiver_in_cnt"].notna().astype(int)
    fill_cols = [c for c in df.columns if c.startswith(("sender_", "receiver_"))]
    df[fill_cols] = df[fill_cols].fillna(0)

    df.to_parquet(P / "features.parquet", index=False)
    print("Saved features:", df.shape)


if __name__ == "__main__":
    main()
