from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fraud_graph_pipeline import (  # noqa: E402
    RANDOM_SEED,
    build_features,
    evaluate_scores,
    feature_columns,
    read_inputs,
    train_graphsage_base_model,
)


def first_transaction_time(accounts: pd.DataFrame, edges: pd.DataFrame, cols) -> pd.Series:
    edge_times = pd.concat(
        [
            edges[[cols.src, cols.tx_time]].rename(columns={cols.src: "account_id"}),
            edges[[cols.dst, cols.tx_time]].rename(columns={cols.dst: "account_id"}),
        ],
        ignore_index=True,
    )
    return edge_times.groupby("account_id", sort=False)[cols.tx_time].min()


def align_feature_matrix(reference_cols: List[str], features: pd.DataFrame) -> np.ndarray:
    aligned = features.copy()
    for col in reference_cols:
        if col not in aligned.columns:
            aligned[col] = 0.0
    return aligned[reference_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)


def train_predict_tabular_models(
    train_features: pd.DataFrame,
    predict_features: pd.DataFrame,
    train_mask: np.ndarray,
    graph_score_train: np.ndarray,
    graph_score_predict: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    cols = feature_columns(train_features)
    x_train_all = align_feature_matrix(cols, train_features)
    x_pred_all = align_feature_matrix(cols, predict_features)
    x_train = x_train_all[train_mask]
    y_train = train_features.loc[train_mask, "target_suspect"].to_numpy(dtype=int)
    pos = max(int(y_train.sum()), 1)
    neg = max(len(y_train) - pos, 1)
    scale_pos_weight = neg / pos

    models = [
        (
            "logistic",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED),
            ),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=350,
                max_depth=8,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                max_iter=160,
                learning_rate=0.04,
                max_leaf_nodes=12,
                l2_regularization=0.1,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "xgboost",
            XGBClassifier(
                n_estimators=260,
                max_depth=2,
                learning_rate=0.04,
                subsample=0.90,
                colsample_bytree=0.90,
                min_child_weight=1.0,
                reg_lambda=2.0,
                objective="binary:logistic",
                eval_metric="aucpr",
                tree_method="hist",
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
    ]

    train_base = []
    pred_base = []
    model_names = []
    for name, model in models:
        model.fit(x_train, y_train)
        train_base.append(model.predict_proba(x_train)[:, 1])
        pred_base.append(model.predict_proba(x_pred_all)[:, 1])
        model_names.append(name)

    train_base.append(graph_score_train[train_mask])
    pred_base.append(graph_score_predict)
    model_names.append("graphsage")

    train_base_x = np.vstack(train_base).T
    pred_base_x = np.vstack(pred_base).T
    meta_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED),
    )
    meta_model.fit(train_base_x, y_train)
    precision_score = meta_model.predict_proba(pred_base_x)[:, 1]
    recall_score = np.maximum.reduce([precision_score, *pred_base])

    out = predict_features[["account_id", "label_raw", "target_suspect", "is_victim_label"]].copy()
    out["precision_score"] = precision_score
    out["recall_score"] = recall_score
    for name, values in zip(model_names, pred_base):
        out[f"p_{name}"] = values
    model_info = {
        "feature_count": len(cols),
        "base_learners": model_names,
        "train_positive": int(y_train.sum()),
        "train_negative": int(len(y_train) - y_train.sum()),
    }
    return out, model_info


def positive_ranks(scores: pd.DataFrame, score_col: str, mask: np.ndarray) -> List[int]:
    subset = scores.loc[mask].copy()
    subset = subset.sort_values(score_col, ascending=False).reset_index(drop=True)
    ranks = np.where(subset["target_suspect"].to_numpy(dtype=int) == 1)[0]
    return [int(r + 1) for r in ranks]


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-split validation for fraud graph model.")
    parser.add_argument("--accounts", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "time_split_validation_20260708")
    parser.add_argument("--cutoff-quantile", type=float, default=0.70)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    accounts, edges, labels, cols = read_inputs(args.accounts, args.edges, args.labels)
    cutoff = edges[cols.tx_time].quantile(args.cutoff_quantile)
    first_tx = first_transaction_time(accounts, edges, cols)
    account_time = accounts[[cols.account_id, cols.label]].copy()
    account_time.columns = ["account_id", "label"]
    account_time["first_tx_time"] = account_time["account_id"].map(first_tx)
    account_time["is_time_train"] = account_time["first_tx_time"].notna() & (account_time["first_tx_time"] <= cutoff) & (account_time["label"] != 2)
    account_time["is_time_test"] = account_time["first_tx_time"].notna() & (account_time["first_tx_time"] > cutoff) & (account_time["label"] != 2)

    train_edges = edges[edges[cols.tx_time] <= cutoff].copy()
    future_edges = edges[edges[cols.tx_time] > cutoff].copy()

    print(f"cutoff={cutoff}")
    print("building historical-at-cutoff features")
    historical_features = build_features(accounts, train_edges, cols)
    historical_features = historical_features.merge(
        account_time[["account_id", "first_tx_time", "is_time_train", "is_time_test"]],
        on="account_id",
        how="left",
    )
    train_mask = historical_features["is_time_train"].fillna(False).to_numpy(dtype=bool)
    test_mask = historical_features["is_time_test"].fillna(False).to_numpy(dtype=bool)

    from sklearn.model_selection import StratifiedKFold

    y_all = historical_features["target_suspect"].to_numpy(dtype=int)
    trainable_mask = train_mask & (historical_features["label_raw"].to_numpy(dtype=int) != 2)
    y_train = y_all[trainable_mask]
    n_splits = max(2, min(2, int(y_train.sum()), int((y_train == 0).sum())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    graph_oof, graph_full = train_graphsage_base_model(historical_features, train_edges, cols, y_all, trainable_mask, skf)
    graph_train_like = np.zeros(len(historical_features), dtype=np.float64)
    graph_train_like[trainable_mask] = graph_oof

    historical_scores, model_info = train_predict_tabular_models(
        historical_features,
        historical_features,
        train_mask,
        graph_train_like,
        graph_full,
    )

    print("building future-window behavior features")
    future_features = build_features(accounts, future_edges, cols)
    future_features = future_features.merge(
        account_time[["account_id", "first_tx_time", "is_time_train", "is_time_test"]],
        on="account_id",
        how="left",
    )
    future_scores, _ = train_predict_tabular_models(
        historical_features,
        future_features,
        train_mask,
        graph_train_like,
        graph_full,
    )

    def eval_block(scores: pd.DataFrame, score_col: str, mask: np.ndarray) -> Dict[str, object]:
        y = scores.loc[mask, "target_suspect"].to_numpy(dtype=int)
        s = scores.loc[mask, score_col].to_numpy(dtype=float)
        out = evaluate_scores(y, s)
        out["positive_ranks"] = positive_ranks(scores, score_col, mask)
        return out

    metrics: Dict[str, object] = {
        "cutoff_quantile": args.cutoff_quantile,
        "cutoff_time": str(cutoff),
        "time_range_min": str(edges[cols.tx_time].min()),
        "time_range_max": str(edges[cols.tx_time].max()),
        "no_trade_accounts_by_label": {
            str(k): int(v)
            for k, v in account_time[account_time["first_tx_time"].isna()]["label"].value_counts().sort_index().items()
        },
        "train_accounts": int(train_mask.sum()),
        "train_suspects": int((train_mask & (historical_features["target_suspect"].to_numpy(dtype=int) == 1)).sum()),
        "test_accounts": int(test_mask.sum()),
        "test_suspects": int((test_mask & (historical_features["target_suspect"].to_numpy(dtype=int) == 1)).sum()),
        "model_info": model_info,
        "strict_historical_precision_score": eval_block(historical_scores, "precision_score", test_mask),
        "strict_historical_recall_score": eval_block(historical_scores, "recall_score", test_mask),
        "future_window_behavior_precision_score": eval_block(future_scores, "precision_score", test_mask),
        "future_window_behavior_recall_score": eval_block(future_scores, "recall_score", test_mask),
    }

    historical_scores.loc[test_mask].sort_values("recall_score", ascending=False).to_csv(
        args.output_dir / "strict_historical_test_scores.csv", index=False, encoding="utf-8-sig"
    )
    future_scores.loc[test_mask].sort_values("recall_score", ascending=False).to_csv(
        args.output_dir / "future_window_behavior_test_scores.csv", index=False, encoding="utf-8-sig"
    )
    account_time.to_csv(args.output_dir / "account_time_split.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "time_split_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 时间切分验证报告",
        "",
        f"- 切分点：{cutoff}（交易时间 {args.cutoff_quantile:.0%} 分位点）",
        f"- 训练账户：{metrics['train_accounts']}，训练嫌疑人：{metrics['train_suspects']}",
        f"- 未来测试账户：{metrics['test_accounts']}，未来测试嫌疑人：{metrics['test_suspects']}",
        f"- 无交易账户标签分布：{metrics['no_trade_accounts_by_label']}",
        "",
        "## 严格历史特征测试",
        f"- precision_score ROC-AUC：{metrics['strict_historical_precision_score']['roc_auc_approx']:.4f}",
        f"- precision_score PR-AUC：{metrics['strict_historical_precision_score']['pr_auc_approx']:.4f}",
        f"- precision_score 正样本排名：{metrics['strict_historical_precision_score']['positive_ranks']}",
        f"- recall_score ROC-AUC：{metrics['strict_historical_recall_score']['roc_auc_approx']:.4f}",
        f"- recall_score PR-AUC：{metrics['strict_historical_recall_score']['pr_auc_approx']:.4f}",
        f"- recall_score 正样本排名：{metrics['strict_historical_recall_score']['positive_ranks']}",
        "",
        "## 未来窗口行为诊断",
        f"- precision_score ROC-AUC：{metrics['future_window_behavior_precision_score']['roc_auc_approx']:.4f}",
        f"- precision_score PR-AUC：{metrics['future_window_behavior_precision_score']['pr_auc_approx']:.4f}",
        f"- precision_score 正样本排名：{metrics['future_window_behavior_precision_score']['positive_ranks']}",
        f"- recall_score ROC-AUC：{metrics['future_window_behavior_recall_score']['roc_auc_approx']:.4f}",
        f"- recall_score PR-AUC：{metrics['future_window_behavior_recall_score']['pr_auc_approx']:.4f}",
        f"- recall_score 正样本排名：{metrics['future_window_behavior_recall_score']['positive_ranks']}",
        "",
        "## 重要说明",
        "- 59 个嫌疑人中有 56 个没有交易时间，无法进入基于交易时间的严格时间切分。",
        "- 时间测试集中只有 1 个有交易嫌疑人，因此 ROC-AUC/PR-AUC 只能作为诊断信号，不能作为稳定泛化结论。",
        "- 严格历史特征测试表示只使用切分点之前的交易行为预测未来首次出现交易的账户。",
        "- 未来窗口行为诊断表示用早期账户训练模型，再看模型是否能识别后期窗口中的行为模式。",
    ]
    (args.output_dir / "time_split_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
