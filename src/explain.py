import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from src.common import load_config, pdir, model_feature_cols


def main():
    cfg = load_config(); P = pdir(cfg)
    df = pd.read_parquet(P / "features.parquet")
    te = df[df.split == "test"].sample(5000, random_state=cfg["seed"], replace=False) \
        if (df.split == "test").sum() > 5000 else df[df.split == "test"]
    model = joblib.load("models/xgb.joblib")
    sv = shap.TreeExplainer(model).shap_values(te[model_feature_cols()])
    shap.summary_plot(sv, te[model_feature_cols()], show=False)
    plt.tight_layout(); plt.savefig(f"{cfg['figures_dir']}/09_shap_summary.png", dpi=150)
    print("Saved SHAP summary")


if __name__ == "__main__":
    main()
