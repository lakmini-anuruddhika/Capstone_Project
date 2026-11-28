import numpy as np
import pandas as pd
from src.common import load_config, pdir
from src.evaluation.metrics import precision_at_k
from sklearn.metrics import average_precision_score


def main():
    cfg = load_config(); P = pdir(cfg)
    df = pd.read_parquet(P / "features.parquet",
                         columns=["tx_id", "timestamp", "from_id", "to_id", "amount_paid",
                                  "payment_currency", "payment_format", "is_laundering", "split"])
    te = df[df.split == "test"].merge(pd.read_parquet(P / "scores_baselines.parquet"), on="tx_id")
    parts = [te["p_XGBoost"].rank(pct=True)]
    gnn_path = P / "scores_gnn.parquet"
    if gnn_path.exists():
        te = te.merge(pd.read_parquet(gnn_path), on="tx_id", how="left")
        parts.append(te["p_GraphSAGE"].rank(pct=True))
    # hybrid = average percentile rank of XGBoost (+ GraphSAGE if available)
    te["risk_score"] = 100 * np.mean(parts, axis=0)

    y = te["is_laundering"].values
    rep = {"model": "Hybrid_rank_avg" if len(parts) > 1 else "XGBoost_rank",
           "PR_AUC": average_precision_score(y, te["risk_score"]),
           "P@100": precision_at_k(y, te["risk_score"].values, 100),
           "P@1000": precision_at_k(y, te["risk_score"].values, 1000)}
    pd.DataFrame([rep]).to_csv("reports/results_hybrid.csv", index=False)
    print(rep)

    te["high"] = (te["risk_score"] >= 95).astype(int)
    long = pd.concat([
        te[["from_id", "risk_score", "high", "is_laundering"]].rename(columns={"from_id": "account"}),
        te[["to_id", "risk_score", "high", "is_laundering"]].rename(columns={"to_id": "account"})])
    acct = long.groupby("account").agg(max_risk=("risk_score", "max"),
                                       mean_risk=("risk_score", "mean"),
                                       n_tx=("risk_score", "size"),
                                       n_high=("high", "sum"),
                                       n_laundering_labelled=("is_laundering", "sum")) \
        .sort_values("max_risk", ascending=False).reset_index()
    te.sort_values("risk_score", ascending=False).to_parquet(P / "scores_tx.parquet", index=False)
    acct.to_parquet(P / "scores_acct.parquet", index=False)
    print("Saved scores_tx / scores_acct")


if __name__ == "__main__":
    main()
