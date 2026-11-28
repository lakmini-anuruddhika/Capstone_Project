# AML Transaction Network Detector (CS5998)

Investigation-support system: transaction-level ML + graph deep learning (GraphSAGE) on
synthetic AML data. Scores prioritise cases for analysts; they are not legal findings.

## Run order (from repo root)
```bash
pip install -r requirements.txt
# put HI-Small_Trans.csv (IBM AML, Kaggle ealtman2019) in data/raw/
# https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml
python -m src.data.preprocess
python -m src.features.build_features
python -m src.eda
python -m src.models.baselines
python -m src.models.gnn
python -m src.scoring.risk_score
python -m src.explain
streamlit run app/streamlit_app.py
```
Set `max_rows` in `configs/config.yaml` to develop on a subset. Seed = 42.
Architecture diagram source: `docs/architecture.mmd` (render at mermaid.live).
