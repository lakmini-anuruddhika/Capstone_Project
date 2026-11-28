import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from pathlib import Path
from src.common import load_config, pdir


def savefig(name, fdir):
    plt.tight_layout()
    plt.savefig(fdir / name, dpi=150)
    plt.close()


def main():
    cfg = load_config()
    P = pdir(cfg)
    fdir = Path(cfg["figures_dir"]); fdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(P / "features.parquet")
    acc = pd.read_parquet(P / "accounts.parquet")
    y = df["is_laundering"]

    # 1 class balance
    y.value_counts().plot(kind="bar", logy=True, title="Class balance (log scale)")
    savefig("01_class_balance.png", fdir)

    # 2 amount distribution by label
    plt.figure()
    for lab, g in df.groupby("is_laundering"):
        plt.hist(g["log_amount"], bins=60, alpha=0.5, density=True,
                 label="laundering" if lab else "legit")
    plt.xlabel("log(1 + amount paid)"); plt.legend(); plt.title("Amount distribution")
    savefig("02_amount_by_label.png", fdir)

    # 3 laundering rate by payment format / hour / day of week
    for col, fn in [("payment_format", "03_rate_by_format.png"),
                    ("hour", "04_rate_by_hour.png"),
                    ("dow", "05_rate_by_dow.png")]:
        df.groupby(col)["is_laundering"].mean().plot(kind="bar", title=f"Laundering rate by {col}")
        savefig(fn, fdir)

    # 4 degree distributions (train-period)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(np.log1p(acc["out_cp"]), bins=50); ax[0].set_title("log(1+ out-degree)")
    ax[1].hist(np.log1p(acc["in_cp"]), bins=50); ax[1].set_title("log(1+ in-degree)")
    savefig("06_degree_distribution.png", fdir)

    # 5 correlation heatmap of numeric features
    cols = ["log_amount", "hour", "dow", "cross_currency", "cross_bank",
            "sender_prev_txn_count", "sender_out_cp", "receiver_in_cp", "is_laundering"]
    corr = df[cols].corr()
    plt.figure(figsize=(7, 6)); plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(cols)), cols, rotation=90); plt.yticks(range(len(cols)), cols)
    plt.colorbar(); plt.title("Correlation heatmap")
    savefig("07_correlation.png", fdir)

    # 6 sub-graph around one known laundering transaction
    pos = df[df["is_laundering"] == 1]
    if len(pos):
        row = pos.sample(1, random_state=cfg["seed"]).iloc[0]
        a, b = row["from_id"], row["to_id"]
        sub = df[df["from_id"].isin([a, b]) | df["to_id"].isin([a, b])].head(60)
        agg = sub.groupby(["from_id", "to_id"])["is_laundering"].max().reset_index()
        G = nx.DiGraph()
        for _, r in agg.iterrows():
            G.add_edge(r["from_id"], r["to_id"], lab=int(r["is_laundering"]))
        colors = ["red" if G[u][v]["lab"] else "gray" for u, v in G.edges]
        plt.figure(figsize=(8, 6))
        nx.draw_networkx(G, pos=nx.spring_layout(G, seed=cfg["seed"]), node_size=80,
                         font_size=5, edge_color=colors, arrows=True)
        plt.title("Neighbourhood of a laundering transaction (red = laundering)")
        savefig("08_subgraph_example.png", fdir)

    print(df.isna().sum()[lambda s: s > 0])
    print("EDA figures saved to", fdir)


if __name__ == "__main__":
    main()
