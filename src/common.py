import random
from pathlib import Path
import numpy as np
import yaml

ACCT_COLS = ["out_cnt", "in_cnt", "out_sum", "in_sum", "out_cp", "in_cp",
             "out_avg", "in_avg", "io_ratio"]

TXN_FEATURES = ["log_amount", "hour", "dow", "cross_currency", "cross_bank",
                "payment_format_code", "currency_code",
                "sender_prev_txn_count", "sender_log_secs_since_prev"]


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def model_feature_cols():
    return (TXN_FEATURES
            + [f"sender_{c}" for c in ACCT_COLS]
            + [f"receiver_{c}" for c in ACCT_COLS]
            + ["sender_seen", "receiver_seen"])


def pdir(cfg):
    p = Path(cfg["processed_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p
