import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.common import load_config, set_seed, pdir, model_feature_cols
from src.evaluation.metrics import full_report


def main():
    cfg = load_config(); set_seed(cfg["seed"]); seed = cfg["seed"]
    P = pdir(cfg)
    df = pd.read_parquet(P / "features.parquet")
    cols = model_feature_cols()
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    ytr = tr["is_laundering"].values
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)

    tr_s = tr.sample(min(len(tr), cfg["rf_train_sample"]), random_state=seed)
    models = {
        "Rule_amount": None,
        "LogReg": make_pipeline(StandardScaler(),
                                LogisticRegression(class_weight="balanced", max_iter=300)),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=12, n_jobs=-1,
                                               class_weight="balanced_subsample",
                                               random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1,
                                 subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                                 tree_method="hist", eval_metric="aucpr",
                                 random_state=seed, n_jobs=-1),
    }
    rows, preds = [], {"tx_id": te["tx_id"].values}
    for name, m in models.items():
        t0 = time.time()
        if name == "Rule_amount":              # naive floor: bigger amount = riskier
            pv, pt = va["log_amount"].values, te["log_amount"].values
        else:
            Xy = (tr, ytr) if name == "XGBoost" else (tr_s, tr_s["is_laundering"].values)
            m.fit(Xy[0][cols], Xy[1])
            pv, pt = m.predict_proba(va[cols])[:, 1], m.predict_proba(te[cols])[:, 1]
            if name == "XGBoost":
                (P.parent.parent / "models").mkdir(exist_ok=True)
                joblib.dump(m, "models/xgb.joblib")
        rep = full_report(name, va["is_laundering"].values, pv, te["is_laundering"].values, pt)
        rep["train_seconds"] = round(time.time() - t0, 1)
        rows.append(rep); preds[f"p_{name}"] = pt
        print(rep)

    res = pd.DataFrame(rows)
    res.to_csv("reports/results_baselines.csv", index=False)
    pd.DataFrame(preds).to_parquet(P / "scores_baselines.parquet", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
