from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fraud_graph_pipeline import read_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--accounts", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()

    accounts, edges, labels, cols = read_inputs(args.accounts, args.edges, args.labels)
    edge_times = pd.concat(
        [
            edges[[cols.src, cols.tx_time]].rename(columns={cols.src: "account_id"}),
            edges[[cols.dst, cols.tx_time]].rename(columns={cols.dst: "account_id"}),
        ],
        ignore_index=True,
    )
    first_tx = edge_times.groupby("account_id", sort=False)[cols.tx_time].min()
    acc = accounts[[cols.account_id, cols.label]].copy()
    acc.columns = ["account_id", "label"]
    acc["first_tx_time"] = acc["account_id"].map(first_tx)

    print("time_range", edges[cols.tx_time].min(), edges[cols.tx_time].max())
    print("labels_total", acc["label"].value_counts().sort_index().to_dict())
    print("no_trade_by_label", acc[acc["first_tx_time"].isna()]["label"].value_counts().sort_index().to_dict())
    for q in [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        cutoff = edges[cols.tx_time].quantile(q)
        train = acc["first_tx_time"].notna() & (acc["first_tx_time"] <= cutoff) & (acc["label"] != 2)
        test = acc["first_tx_time"].notna() & (acc["first_tx_time"] > cutoff) & (acc["label"] != 2)
        print(
            "split",
            q,
            cutoff,
            "train",
            int(train.sum()),
            "train_pos",
            int((train & (acc["label"] == 1)).sum()),
            "test",
            int(test.sum()),
            "test_pos",
            int((test & (acc["label"] == 1)).sum()),
        )


if __name__ == "__main__":
    main()
