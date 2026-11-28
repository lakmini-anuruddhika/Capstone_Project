import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch_geometric.nn import SAGEConv
from src.common import load_config, set_seed, pdir, ACCT_COLS, TXN_FEATURES
from src.evaluation.metrics import full_report

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EdgeSAGE(nn.Module):
    def __init__(self, in_dim, edge_dim, hid):
        super().__init__()
        self.c1, self.c2 = SAGEConv(in_dim, hid), SAGEConv(hid, hid)
        self.head = nn.Sequential(nn.Linear(2 * hid + edge_dim, hid), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hid, 1))

    def embed(self, x, edge_index):
        h = F.relu(self.c1(x, edge_index))
        return F.relu(self.c2(h, edge_index))

    def score(self, h, s, d, ef):
        return self.head(torch.cat([h[s], h[d], ef], dim=1)).squeeze(-1)


def main():
    cfg = load_config(); g = cfg["gnn"]; set_seed(cfg["seed"])
    epochs = g.get("fb_epochs", 30)
    bs = g.get("fb_batch", 200_000)          # number of TARGET edges per optimiser step
    P = pdir(cfg)
    print("Device:", dev)
    df = pd.read_parquet(P / "features.parquet",
                         columns=["tx_id", "from_id", "to_id", "split", "is_laundering"] + TXN_FEATURES)
    acc = pd.read_parquet(P / "accounts.parquet")

    ids = pd.Index(pd.unique(pd.concat([df["from_id"], df["to_id"]])))
    src = torch.tensor(ids.get_indexer(df["from_id"]), dtype=torch.long)
    dst = torch.tensor(ids.get_indexer(df["to_id"]), dtype=torch.long)
    y_np = df["is_laundering"].values.astype(np.float32)
    split = df["split"].values
    print(f"{len(ids):,} accounts (nodes), {len(df):,} transactions (edges)")

    xn = np.log1p(acc.reindex(ids).fillna(0)[ACCT_COLS].values.astype(np.float32))
    xn = (xn - xn.mean(0)) / (xn.std(0) + 1e-6)
    x = torch.tensor(xn).to(dev)

    ef = df[TXN_FEATURES].values.astype(np.float32)
    trm = split == "train"
    ef = (ef - ef[trm].mean(0)) / (ef[trm].std(0) + 1e-6)
    ef = torch.tensor(ef)
    y = torch.tensor(y_np)

    def edge_index(mask):
        m = torch.tensor(mask)
        return torch.stack([src[m], dst[m]]).to(dev)

    ei_train = edge_index(trm)
    ei_val = edge_index(split != "test")
    ei_test = edge_index(np.ones(len(df), bool))

    rng = np.random.default_rng(cfg["seed"])
    tr_idx = np.where(trm)[0]
    pos, neg = tr_idx[y_np[tr_idx] == 1], tr_idx[y_np[tr_idx] == 0]
    neg = rng.choice(neg, size=min(len(neg), max(g["max_train_edges"] - len(pos), 1)), replace=False)
    tr_t = np.concatenate([pos, neg])
    va_idx, te_idx = np.where(split == "val")[0], np.where(split == "test")[0]

    model = EdgeSAGE(x.shape[1], ef.shape[1], g["hidden"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=g.get("fb_lr", 0.003))
    posw = torch.tensor(min((y_np[tr_t] == 0).sum() / max((y_np[tr_t] == 1).sum(), 1), 50.0), device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=posw)

    @torch.no_grad()
    def predict(ei, idx):
        model.eval(); h = model.embed(x, ei); out = []
        for i in range(0, len(idx), 500_000):
            b = torch.tensor(idx[i:i + 500_000])
            out.append(torch.sigmoid(model.score(h, src[b].to(dev), dst[b].to(dev),
                                                 ef[b].to(dev))).cpu().numpy())
        return np.concatenate(out)

    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr_t); tot = 0
        for i in range(0, len(perm), bs):
            b = torch.tensor(perm[i:i + bs])
            opt.zero_grad()
            h = model.embed(x, ei_train)                    # full-graph message passing
            logit = model.score(h, src[b].to(dev), dst[b].to(dev), ef[b].to(dev))
            loss = lossf(logit, y[b].to(dev))
            loss.backward(); opt.step(); tot += loss.item()
        ap = average_precision_score(y_np[va_idx], predict(ei_val, va_idx))
        print(f"epoch {ep+1}/{epochs} loss={tot:.3f} val PR-AUC={ap:.4f}", flush=True)
        if ap > best:
            best = ap; best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, "models/graphsage.pt")
    pv, pt = predict(ei_val, va_idx), predict(ei_test, te_idx)
    rep = full_report("GraphSAGE", y_np[va_idx], pv, y_np[te_idx], pt)
    print(rep)
    pd.DataFrame([rep]).to_csv("reports/results_gnn.csv", index=False)
    pd.DataFrame({"tx_id": df["tx_id"].values[te_idx], "p_GraphSAGE": pt}) \
        .to_parquet(P / "scores_gnn.parquet", index=False)


if __name__ == "__main__":
    main()