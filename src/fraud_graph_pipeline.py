from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_ACCOUNTS = DEFAULT_DATA_DIR / "accounts.xlsx"
DEFAULT_EDGES = DEFAULT_DATA_DIR / "transactions.xlsx"
DEFAULT_LABELS = DEFAULT_DATA_DIR / "labels.xlsx"

RANDOM_SEED = 20260708
LABEL_DERIVED_TOKENS = ("label", "target", "suspect", "victim")


@dataclass
class ColumnMap:
    account_id: str
    label: str
    account_age: str
    region: str
    customer_type: str
    src: str
    dst: str
    tx_time: str
    amount: str
    label_account_id: str
    label_type: str


@dataclass
class PathEdge:
    src: int
    dst: int
    time: pd.Timestamp
    amount: float


@dataclass
class CandidatePath:
    nodes: Tuple[int, ...]
    fitness: float = 0.0


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_utf8_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def detect_columns(accounts: pd.DataFrame, edges: pd.DataFrame, labels: pd.DataFrame) -> ColumnMap:
    return ColumnMap(
        account_id=accounts.columns[0],
        label=accounts.columns[1],
        account_age=accounts.columns[2],
        region=accounts.columns[3],
        customer_type=accounts.columns[4],
        src=edges.columns[0],
        dst=edges.columns[1],
        tx_time=edges.columns[2],
        amount=edges.columns[3],
        label_account_id=labels.columns[0],
        label_type=labels.columns[1],
    )


def read_inputs(accounts_path: Path, edges_path: Path, labels_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ColumnMap]:
    log("读取账户表、交易边表和风险标签表")
    accounts = normalize_columns(pd.read_excel(accounts_path))
    edges = normalize_columns(pd.read_excel(edges_path))
    labels = normalize_columns(pd.read_excel(labels_path))
    cols = detect_columns(accounts, edges, labels)

    accounts[cols.account_id] = accounts[cols.account_id].astype(int)
    accounts[cols.label] = accounts[cols.label].astype(int)
    accounts[cols.account_age] = pd.to_numeric(accounts[cols.account_age], errors="coerce")
    accounts[cols.region] = accounts[cols.region].astype(str)
    accounts[cols.customer_type] = accounts[cols.customer_type].astype(str)

    edges[cols.src] = edges[cols.src].astype(int)
    edges[cols.dst] = edges[cols.dst].astype(int)
    edges[cols.amount] = pd.to_numeric(edges[cols.amount], errors="coerce")
    edges[cols.tx_time] = pd.to_datetime(edges[cols.tx_time], format="%Y%m%d %H:%M:%S", errors="coerce")

    labels[cols.label_account_id] = labels[cols.label_account_id].astype(int)
    labels[cols.label_type] = labels[cols.label_type].astype(str)
    return accounts, edges, labels, cols


def validate_data(accounts: pd.DataFrame, edges: pd.DataFrame, labels: pd.DataFrame, cols: ColumnMap) -> Dict[str, object]:
    log("执行数据校验")
    account_ids = set(accounts[cols.account_id].dropna().astype(int))
    edge_ids = set(edges[cols.src].dropna().astype(int)).union(set(edges[cols.dst].dropna().astype(int)))
    report = {
        "account_rows": int(len(accounts)),
        "edge_rows": int(len(edges)),
        "label_rows": int(len(labels)),
        "account_label_counts": {str(k): int(v) for k, v in accounts[cols.label].value_counts(dropna=False).sort_index().items()},
        "label_type_counts": {str(k): int(v) for k, v in labels[cols.label_type].value_counts(dropna=False).items()},
        "edge_unique_accounts": int(len(edge_ids)),
        "edge_accounts_missing_from_account_table": int(len(edge_ids - account_ids)),
        "accounts_without_edges": int(len(account_ids - edge_ids)),
        "time_parse_nulls": int(edges[cols.tx_time].isna().sum()),
        "time_min": str(edges[cols.tx_time].min()),
        "time_max": str(edges[cols.tx_time].max()),
        "amount_nulls": int(edges[cols.amount].isna().sum()),
        "negative_amount_rows": int((edges[cols.amount] < 0).sum()),
        "self_loop_rows": int((edges[cols.src] == edges[cols.dst]).sum()),
        "duplicate_edge_rows": int(edges.duplicated().sum()),
        "amount_min": float(edges[cols.amount].min()),
        "amount_median": float(edges[cols.amount].median()),
        "amount_p95": float(edges[cols.amount].quantile(0.95)),
        "amount_p99": float(edges[cols.amount].quantile(0.99)),
        "amount_max": float(edges[cols.amount].max()),
    }
    return report


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def aggregate_side(edges: pd.DataFrame, key: str, amount: str, prefix: str) -> pd.DataFrame:
    gb = edges.groupby(key, sort=False)
    out = gb[amount].agg(["count", "sum", "mean", "median", "max", "std"]).reset_index()
    out.columns = [
        "account_id",
        f"{prefix}_tx_count",
        f"{prefix}_amount_sum",
        f"{prefix}_amount_mean",
        f"{prefix}_amount_median",
        f"{prefix}_amount_max",
        f"{prefix}_amount_std",
    ]
    out[f"{prefix}_amount_std"] = out[f"{prefix}_amount_std"].fillna(0)
    return out


def count_unique_counterparties(edges: pd.DataFrame, account_col: str, other_col: str, prefix: str) -> pd.DataFrame:
    out = edges.groupby(account_col, sort=False)[other_col].nunique().reset_index()
    out.columns = ["account_id", f"{prefix}_unique_counterparties"]
    return out


def daily_burst_features(edges: pd.DataFrame, cols: ColumnMap) -> pd.DataFrame:
    log("计算交易爆发强度特征")
    tmp = edges[[cols.src, cols.dst, cols.tx_time, cols.amount]].copy()
    tmp["date"] = tmp[cols.tx_time].dt.date
    out_parts = []
    for account_col, prefix in [(cols.src, "out"), (cols.dst, "in")]:
        daily = tmp.groupby([account_col, "date"], sort=False).agg(
            daily_count=(cols.amount, "count"),
            daily_amount=(cols.amount, "sum"),
        ).reset_index()
        agg = daily.groupby(account_col, sort=False).agg(
            max_daily_count=("daily_count", "max"),
            mean_daily_count=("daily_count", "mean"),
            max_daily_amount=("daily_amount", "max"),
        ).reset_index()
        agg.columns = [
            "account_id",
            f"{prefix}_max_daily_count",
            f"{prefix}_mean_daily_count",
            f"{prefix}_max_daily_amount",
        ]
        out_parts.append(agg)

    result = out_parts[0].merge(out_parts[1], on="account_id", how="outer")
    return result.fillna(0)


def fast_transfer_features(edges: pd.DataFrame, cols: ColumnMap, max_hours: int = 24) -> pd.DataFrame:
    log("计算快进快出特征")
    incoming = edges[[cols.dst, cols.tx_time, cols.amount]].rename(
        columns={cols.dst: "account_id", cols.tx_time: "in_time", cols.amount: "in_amount"}
    )
    outgoing = edges[[cols.src, cols.tx_time, cols.amount]].rename(
        columns={cols.src: "account_id", cols.tx_time: "out_time", cols.amount: "out_amount"}
    )

    out_times: Dict[int, np.ndarray] = {}
    out_amounts: Dict[int, np.ndarray] = {}
    for account_id, g in outgoing.sort_values("out_time").groupby("account_id", sort=False):
        out_times[int(account_id)] = g["out_time"].values.astype("datetime64[ns]")
        out_amounts[int(account_id)] = g["out_amount"].astype(float).to_numpy()

    rows = []
    limit_ns = np.timedelta64(max_hours, "h")
    for account_id, g in incoming.sort_values("in_time").groupby("account_id", sort=False):
        aid = int(account_id)
        times = out_times.get(aid)
        amounts = out_amounts.get(aid)
        if times is None or len(times) == 0:
            rows.append((aid, 0, 0.0, 0.0))
            continue
        fast_count = 0
        matched_amount = 0.0
        total_in_amount = float(g["in_amount"].clip(lower=0).sum())
        for in_time, in_amount in zip(g["in_time"].values.astype("datetime64[ns]"), g["in_amount"].astype(float).to_numpy()):
            idx = np.searchsorted(times, in_time, side="left")
            if idx < len(times) and times[idx] - in_time <= limit_ns:
                fast_count += 1
                matched_amount += max(0.0, min(float(in_amount), float(amounts[idx])))
        rows.append((aid, fast_count, fast_count / max(len(g), 1), matched_amount / max(total_in_amount, 1.0)))
    return pd.DataFrame(rows, columns=["account_id", "fast_transfer_count", "fast_transfer_ratio", "fast_transfer_amount_ratio"])


def pagerank_numpy(edges: pd.DataFrame, account_ids: Sequence[int], src_col: str, dst_col: str, damping: float = 0.85, iterations: int = 40) -> pd.DataFrame:
    log("计算 PageRank 图结构特征")
    id_to_idx = {int(a): i for i, a in enumerate(account_ids)}
    n = len(account_ids)
    out_degree = np.zeros(n, dtype=np.float64)
    src_idx = edges[src_col].map(id_to_idx).to_numpy()
    dst_idx = edges[dst_col].map(id_to_idx).to_numpy()
    valid = pd.notna(src_idx) & pd.notna(dst_idx)
    src_idx = src_idx[valid].astype(np.int64)
    dst_idx = dst_idx[valid].astype(np.int64)
    np.add.at(out_degree, src_idx, 1.0)
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    base = (1.0 - damping) / n
    for _ in range(iterations):
        new_rank = np.full(n, base, dtype=np.float64)
        contrib = rank[src_idx] / np.maximum(out_degree[src_idx], 1.0)
        np.add.at(new_rank, dst_idx, damping * contrib)
        dangling_sum = rank[out_degree == 0].sum()
        new_rank += damping * dangling_sum / n
        rank = new_rank / new_rank.sum()
    return pd.DataFrame({"account_id": account_ids, "pagerank": rank})


def neighbor_risk_features(accounts: pd.DataFrame, edges: pd.DataFrame, cols: ColumnMap) -> pd.DataFrame:
    log("计算邻居风险比例特征")
    labels = accounts.set_index(cols.account_id)[cols.label].to_dict()
    tmp = edges[[cols.src, cols.dst]].copy()
    tmp["dst_is_suspect"] = tmp[cols.dst].map(lambda x: 1 if labels.get(int(x), 0) == 1 else 0)
    tmp["dst_is_victim"] = tmp[cols.dst].map(lambda x: 1 if labels.get(int(x), 0) == 2 else 0)
    tmp["src_is_suspect"] = tmp[cols.src].map(lambda x: 1 if labels.get(int(x), 0) == 1 else 0)
    tmp["src_is_victim"] = tmp[cols.src].map(lambda x: 1 if labels.get(int(x), 0) == 2 else 0)

    out = tmp.groupby(cols.src, sort=False).agg(
        out_neighbor_suspect_ratio=("dst_is_suspect", "mean"),
        out_neighbor_victim_ratio=("dst_is_victim", "mean"),
    ).reset_index().rename(columns={cols.src: "account_id"})
    inc = tmp.groupby(cols.dst, sort=False).agg(
        in_neighbor_suspect_ratio=("src_is_suspect", "mean"),
        in_neighbor_victim_ratio=("src_is_victim", "mean"),
    ).reset_index().rename(columns={cols.dst: "account_id"})
    return out.merge(inc, on="account_id", how="outer").fillna(0)


def amount_pattern_features(edges: pd.DataFrame, cols: ColumnMap) -> pd.DataFrame:
    log("计算小额拆分和大额集中特征")
    amount = edges[cols.amount].astype(float)
    small_cutoff = float(amount[amount > 0].quantile(0.25))
    large_cutoff = float(amount[amount > 0].quantile(0.95))
    tmp = edges[[cols.src, cols.dst, cols.amount]].copy()
    tmp["is_small"] = (tmp[cols.amount] > 0) & (tmp[cols.amount] <= small_cutoff)
    tmp["is_large"] = tmp[cols.amount] >= large_cutoff
    out = tmp.groupby(cols.src, sort=False).agg(
        out_small_split_count=("is_small", "sum"),
        out_small_split_ratio=("is_small", "mean"),
        out_large_count=("is_large", "sum"),
        out_large_ratio=("is_large", "mean"),
    ).reset_index().rename(columns={cols.src: "account_id"})
    inc = tmp.groupby(cols.dst, sort=False).agg(
        in_small_count=("is_small", "sum"),
        in_small_ratio=("is_small", "mean"),
        in_large_concentrated_count=("is_large", "sum"),
        in_large_concentrated_ratio=("is_large", "mean"),
    ).reset_index().rename(columns={cols.dst: "account_id"})
    return out.merge(inc, on="account_id", how="outer").fillna(0)


def time_window_features(edges: pd.DataFrame, cols: ColumnMap) -> pd.DataFrame:
    log("计算时间窗交易特征")
    tmp = edges[[cols.src, cols.dst, cols.tx_time, cols.amount]].dropna().copy()
    tmp["month"] = tmp[cols.tx_time].dt.to_period("M").astype(str)
    tmp["half_month"] = (
        tmp[cols.tx_time].dt.to_period("M").astype(str)
        + "_H"
        + np.where(tmp[cols.tx_time].dt.day <= 15, "1", "2")
    )
    min_time = tmp[cols.tx_time].min()
    max_time = tmp[cols.tx_time].max()
    span = max(max_time - min_time, pd.Timedelta(days=1))
    recent_start = min_time + span * 0.75

    parts = []
    for account_col, prefix in [(cols.src, "out"), (cols.dst, "in")]:
        base = tmp.groupby(account_col, sort=False).agg(
            active_months=("month", "nunique"),
            active_half_months=("half_month", "nunique"),
            first_tx_time=(cols.tx_time, "min"),
            last_tx_time=(cols.tx_time, "max"),
        ).reset_index()
        base.columns = [
            "account_id",
            f"{prefix}_active_months",
            f"{prefix}_active_half_months",
            f"{prefix}_first_tx_time",
            f"{prefix}_last_tx_time",
        ]

        recent = tmp[tmp[cols.tx_time] >= recent_start].groupby(account_col, sort=False).agg(
            recent_count=(cols.amount, "count"),
            recent_amount=(cols.amount, "sum"),
        ).reset_index()
        recent.columns = ["account_id", f"{prefix}_recent_count", f"{prefix}_recent_amount"]

        monthly = tmp.groupby([account_col, "month"], sort=False).agg(
            monthly_count=(cols.amount, "count"),
            monthly_amount=(cols.amount, "sum"),
        ).reset_index()
        growth = monthly.sort_values([account_col, "month"]).groupby(account_col, sort=False).agg(
            first_month_count=("monthly_count", "first"),
            last_month_count=("monthly_count", "last"),
            first_month_amount=("monthly_amount", "first"),
            last_month_amount=("monthly_amount", "last"),
        ).reset_index()
        growth.columns = [
            "account_id",
            f"{prefix}_first_month_count",
            f"{prefix}_last_month_count",
            f"{prefix}_first_month_amount",
            f"{prefix}_last_month_amount",
        ]
        part = base.merge(recent, on="account_id", how="left").merge(growth, on="account_id", how="left")
        parts.append(part)

    result = parts[0].merge(parts[1], on="account_id", how="outer")
    for prefix in ["out", "in"]:
        first = pd.to_datetime(result[f"{prefix}_first_tx_time"])
        last = pd.to_datetime(result[f"{prefix}_last_tx_time"])
        result[f"{prefix}_activity_span_days"] = (last - first).dt.total_seconds().fillna(0) / 86400.0
        result[f"{prefix}_recency_days"] = (max_time - last).dt.total_seconds().fillna(9999) / 86400.0
        result[f"{prefix}_count_growth"] = safe_div(
            result[f"{prefix}_last_month_count"] + 1.0, result[f"{prefix}_first_month_count"] + 1.0
        ).fillna(0)
        result[f"{prefix}_amount_growth"] = safe_div(
            result[f"{prefix}_last_month_amount"] + 1.0, result[f"{prefix}_first_month_amount"] + 1.0
        ).fillna(0)
        result = result.drop(columns=[f"{prefix}_first_tx_time", f"{prefix}_last_tx_time"])
    return result.fillna(0)


def weighted_pagerank_numpy(
    edges: pd.DataFrame,
    account_ids: Sequence[int],
    src_col: str,
    dst_col: str,
    amount_col: str,
    damping: float = 0.85,
    iterations: int = 40,
) -> pd.DataFrame:
    log("计算加权 PageRank 图结构特征")
    id_to_idx = {int(a): i for i, a in enumerate(account_ids)}
    n = len(account_ids)
    src_idx = edges[src_col].map(id_to_idx).to_numpy()
    dst_idx = edges[dst_col].map(id_to_idx).to_numpy()
    weights = np.log1p(edges[amount_col].clip(lower=0).to_numpy(dtype=np.float64))
    valid = pd.notna(src_idx) & pd.notna(dst_idx)
    src_idx = src_idx[valid].astype(np.int64)
    dst_idx = dst_idx[valid].astype(np.int64)
    weights = weights[valid]
    out_weight = np.zeros(n, dtype=np.float64)
    np.add.at(out_weight, src_idx, weights)
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    base = (1.0 - damping) / n
    for _ in range(iterations):
        new_rank = np.full(n, base, dtype=np.float64)
        contrib = rank[src_idx] * weights / np.maximum(out_weight[src_idx], 1e-12)
        np.add.at(new_rank, dst_idx, damping * contrib)
        dangling_sum = rank[out_weight <= 1e-12].sum()
        new_rank += damping * dangling_sum / n
        rank = new_rank / new_rank.sum()
    return pd.DataFrame({"account_id": account_ids, "weighted_pagerank": rank})


def component_and_hop_features(accounts: pd.DataFrame, edges: pd.DataFrame, cols: ColumnMap) -> pd.DataFrame:
    log("计算弱连通分量和多跳风险邻居特征")
    labels = accounts.set_index(cols.account_id)[cols.label].astype(int).to_dict()
    account_ids = accounts[cols.account_id].astype(int).tolist()
    parent = {int(a): int(a) for a in account_ids}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    adjacency: Dict[int, set] = defaultdict(set)
    for s, d in edges[[cols.src, cols.dst]].itertuples(index=False, name=None):
        s, d = int(s), int(d)
        union(s, d)
        adjacency[s].add(d)
        adjacency[d].add(s)

    comp_members: Dict[int, List[int]] = defaultdict(list)
    for account_id in account_ids:
        comp_members[find(int(account_id))].append(int(account_id))
    rows = []
    for account_id in account_ids:
        root = find(int(account_id))
        members = comp_members[root]
        other_members = [a for a in members if a != int(account_id)]
        component_stats = {
            "component_size": len(members),
            "component_other_size": len(other_members),
            "component_suspect_ratio": sum(labels.get(a, 0) == 1 for a in other_members) / max(len(other_members), 1),
            "component_victim_ratio": sum(labels.get(a, 0) == 2 for a in other_members) / max(len(other_members), 1),
        }
        visited = {int(account_id)}
        frontier = {int(account_id)}
        hop_stats = {}
        for hop in [1, 2, 3]:
            nxt = set()
            for node in frontier:
                nxt.update(adjacency.get(node, set()))
            nxt -= visited
            visited |= nxt
            frontier = nxt
            hop_stats[f"hop{hop}_neighbor_count"] = len(nxt)
            hop_stats[f"hop{hop}_suspect_ratio"] = sum(labels.get(a, 0) == 1 for a in nxt) / max(len(nxt), 1)
            hop_stats[f"hop{hop}_victim_ratio"] = sum(labels.get(a, 0) == 2 for a in nxt) / max(len(nxt), 1)
        rows.append({"account_id": int(account_id), **component_stats, **hop_stats})
    return pd.DataFrame(rows).fillna(0)


def build_features(accounts: pd.DataFrame, edges: pd.DataFrame, cols: ColumnMap) -> pd.DataFrame:
    log("生成账户级特征")
    base = accounts[[cols.account_id, cols.label, cols.account_age, cols.region, cols.customer_type]].copy()
    base.columns = ["account_id", "label_raw", "account_age_months", "region_code", "customer_type"]
    base["target_suspect"] = (base["label_raw"] == 1).astype(int)
    base["is_victim_label"] = (base["label_raw"] == 2).astype(int)
    base["is_corporate"] = base["customer_type"].str.contains("对公", na=False).astype(int)
    base["region_code_num"] = pd.to_numeric(base["region_code"], errors="coerce").fillna(-1)
    region_freq = base["region_code"].map(base["region_code"].value_counts(normalize=True))
    base["region_frequency"] = region_freq.astype(float)

    clean_edges = edges.dropna(subset=[cols.tx_time, cols.amount]).copy()
    parts = [
        aggregate_side(clean_edges, cols.src, cols.amount, "out"),
        aggregate_side(clean_edges, cols.dst, cols.amount, "in"),
        count_unique_counterparties(clean_edges, cols.src, cols.dst, "out"),
        count_unique_counterparties(clean_edges, cols.dst, cols.src, "in"),
        daily_burst_features(clean_edges, cols),
        fast_transfer_features(clean_edges, cols),
        amount_pattern_features(clean_edges, cols),
        time_window_features(clean_edges, cols),
        pagerank_numpy(clean_edges, base["account_id"].astype(int).tolist(), cols.src, cols.dst),
        weighted_pagerank_numpy(clean_edges, base["account_id"].astype(int).tolist(), cols.src, cols.dst, cols.amount),
        neighbor_risk_features(accounts, clean_edges, cols),
        component_and_hop_features(accounts, clean_edges, cols),
    ]

    features = base.copy()
    for part in parts:
        features = features.merge(part, on="account_id", how="left")
    features = features.fillna(0)

    features["total_degree"] = features["out_tx_count"] + features["in_tx_count"]
    features["unique_counterparties"] = features["out_unique_counterparties"] + features["in_unique_counterparties"]
    features["net_in_amount"] = features["in_amount_sum"] - features["out_amount_sum"]
    features["in_out_amount_ratio"] = safe_div(features["in_amount_sum"] + 1.0, features["out_amount_sum"] + 1.0).fillna(0)
    features["out_in_count_ratio"] = safe_div(features["out_tx_count"] + 1.0, features["in_tx_count"] + 1.0).fillna(0)
    features["burst_count"] = features[["out_max_daily_count", "in_max_daily_count"]].max(axis=1)
    features["burst_amount"] = features[["out_max_daily_amount", "in_max_daily_amount"]].max(axis=1)
    features["neighbor_suspect_ratio"] = features[
        ["out_neighbor_suspect_ratio", "in_neighbor_suspect_ratio"]
    ].max(axis=1)
    features["neighbor_victim_ratio"] = features[
        ["out_neighbor_victim_ratio", "in_neighbor_victim_ratio"]
    ].max(axis=1)
    features["has_transactions"] = (features["total_degree"] > 0).astype(int)
    features["is_no_trade_account"] = (features["total_degree"] == 0).astype(int)
    features["is_low_trade_account"] = ((features["total_degree"] > 0) & (features["total_degree"] <= 6)).astype(int)
    features["active_months"] = features[["out_active_months", "in_active_months"]].max(axis=1)
    features["recent_tx_count"] = features["out_recent_count"] + features["in_recent_count"]
    features["recent_amount"] = features["out_recent_amount"] + features["in_recent_amount"]
    features["activity_span_days"] = features[["out_activity_span_days", "in_activity_span_days"]].max(axis=1)
    features["min_recency_days"] = features[["out_recency_days", "in_recency_days"]].min(axis=1)
    features["max_count_growth"] = features[["out_count_growth", "in_count_growth"]].max(axis=1)
    features["max_amount_growth"] = features[["out_amount_growth", "in_amount_growth"]].max(axis=1)
    return features


def feature_columns(df: pd.DataFrame) -> List[str]:
    exclude = {"account_id", "label_raw", "target_suspect", "is_victim_label", "region_code", "customer_type"}
    return [
        c
        for c in df.columns
        if c not in exclude
        and not any(token in c.lower() for token in LABEL_DERIVED_TOKENS)
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def feature_leakage_audit(df: pd.DataFrame, selected_cols: Sequence[str]) -> Dict[str, object]:
    numeric_candidates = [
        c
        for c in df.columns
        if c not in {"account_id", "region_code", "customer_type"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    blocked = sorted(
        c for c in numeric_candidates if any(token in c.lower() for token in LABEL_DERIVED_TOKENS)
    )
    violations = sorted(
        c for c in selected_cols if any(token in c.lower() for token in LABEL_DERIVED_TOKENS)
    )
    return {
        "policy": "Model inputs must not contain current labels or fields derived from suspect/victim labels.",
        "blocked_tokens": list(LABEL_DERIVED_TOKENS),
        "numeric_candidate_count": len(numeric_candidates),
        "selected_model_feature_count": len(selected_cols),
        "blocked_label_derived_features": blocked,
        "selected_model_features": list(selected_cols),
        "violations": violations,
        "passed": len(violations) == 0,
    }


def behavior_rule_score(features: pd.DataFrame) -> np.ndarray:
    rule_cols = [
        c
        for c in [
            "fast_transfer_ratio",
            "fast_transfer_amount_ratio",
            "in_small_ratio",
            "in_large_concentrated_ratio",
            "out_large_ratio",
            "burst_count",
            "burst_amount",
            "weighted_pagerank",
            "total_degree",
        ]
        if c in features.columns
    ]
    if not rule_cols:
        return np.zeros(len(features), dtype=np.float64)
    ranked = features[rule_cols].replace([np.inf, -np.inf], np.nan).fillna(0).rank(pct=True)
    return ranked.mean(axis=1).to_numpy(dtype=np.float64)


def standardize_train_apply(x: np.ndarray, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None):
    if mean is None:
        mean = np.nanmean(x, axis=0)
    if std is None:
        std = np.nanstd(x, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (np.nan_to_num(x) - mean) / std, mean, std


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def train_weighted_logistic(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    lr: float = 0.05,
    epochs: int = 900,
    l2: float = 0.01,
) -> Tuple[np.ndarray, float]:
    n, p = x.shape
    w = np.zeros(p, dtype=np.float64)
    b = 0.0
    if sample_weight is None:
        sample_weight = np.ones(n)
    sw = sample_weight.astype(np.float64)
    sw = sw / max(sw.mean(), 1e-12)
    for epoch in range(epochs):
        pred = sigmoid(x @ w + b)
        err = (pred - y) * sw
        grad_w = (x.T @ err) / n + l2 * w
        grad_b = float(err.mean())
        step = lr / math.sqrt(1.0 + epoch / 100.0)
        w -= step * grad_w
        b -= step * grad_b
    return w, b


def predict_logistic(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return sigmoid(x @ w + b)


def stratified_folds(y: np.ndarray, n_splits: int = 5) -> List[np.ndarray]:
    rng = np.random.default_rng(RANDOM_SEED)
    folds = [[] for _ in range(n_splits)]
    for cls in [0, 1]:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for i, value in enumerate(idx):
            folds[i % n_splits].append(int(value))
    return [np.array(sorted(f), dtype=int) for f in folds]


def make_sample_weight(y: np.ndarray) -> np.ndarray:
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - pos, 1)
    w = np.ones(len(y), dtype=np.float64)
    w[y == 1] = neg / pos
    return w


def train_stacking_model(
    features: pd.DataFrame,
    edges: Optional[pd.DataFrame] = None,
    cols_map: Optional[ColumnMap] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    log("训练账户风险模型和 Stacking 融合")
    try:
        return train_sklearn_xgboost_stacking_model(features, edges, cols_map)
    except Exception as exc:
        log(f"增强模型不可用，回退到纯 numpy 模型：{exc}")

    cols = feature_columns(features)
    x_raw = features[cols].to_numpy(dtype=np.float64)
    x_log = np.sign(x_raw) * np.log1p(np.abs(x_raw))
    y = features["target_suspect"].to_numpy(dtype=np.float64)
    folds = stratified_folds(y.astype(int), 5)
    oof_base = np.zeros((len(y), 3), dtype=np.float64)

    variants = [
        ("linear_raw", x_raw, 0.04, 900, 0.015),
        ("linear_log", x_log, 0.05, 900, 0.010),
        ("linear_graph_focus", x_log[:, [i for i, c in enumerate(cols) if any(k in c for k in ["pagerank", "neighbor", "degree", "fast", "burst", "ratio"])]], 0.05, 900, 0.012),
    ]

    final_models = []
    for model_idx, (name, x_variant, lr, epochs, l2) in enumerate(variants):
        log(f"训练基础模型：{name}")
        for val_idx in folds:
            train_mask = np.ones(len(y), dtype=bool)
            train_mask[val_idx] = False
            x_train, mean, std = standardize_train_apply(x_variant[train_mask])
            x_val, _, _ = standardize_train_apply(x_variant[val_idx], mean, std)
            sw = make_sample_weight(y[train_mask])
            w, b = train_weighted_logistic(x_train, y[train_mask], sw, lr=lr, epochs=epochs, l2=l2)
            oof_base[val_idx, model_idx] = predict_logistic(x_val, w, b)
        x_all, mean, std = standardize_train_apply(x_variant)
        sw_all = make_sample_weight(y)
        w, b = train_weighted_logistic(x_all, y, sw_all, lr=lr, epochs=epochs, l2=l2)
        final_models.append((name, x_variant, mean, std, w, b))

    meta_x, meta_mean, meta_std = standardize_train_apply(oof_base)
    meta_w, meta_b = train_weighted_logistic(meta_x, y, make_sample_weight(y), lr=0.08, epochs=700, l2=0.005)
    oof_stack = predict_logistic(meta_x, meta_w, meta_b)

    full_base = np.zeros_like(oof_base)
    for model_idx, (_, x_variant, mean, std, w, b) in enumerate(final_models):
        x_all, _, _ = standardize_train_apply(x_variant, mean, std)
        full_base[:, model_idx] = predict_logistic(x_all, w, b)
    full_meta, _, _ = standardize_train_apply(full_base, meta_mean, meta_std)
    full_score = predict_logistic(full_meta, meta_w, meta_b)

    scored = features[["account_id", "label_raw", "target_suspect", "is_victim_label"]].copy()
    scored["risk_score"] = full_score
    scored["oof_risk_score"] = oof_stack
    scored["p_linear_raw"] = full_base[:, 0]
    scored["p_linear_log"] = full_base[:, 1]
    scored["p_graph_focus"] = full_base[:, 2]
    scored["risk_rank"] = scored["risk_score"].rank(method="first", ascending=False).astype(int)
    scored = scored.sort_values("risk_score", ascending=False).reset_index(drop=True)

    raw_coef = final_models[1][4]
    importance = pd.DataFrame({"feature": cols, "importance": np.abs(raw_coef[: len(cols)])})
    importance["signed_weight"] = raw_coef[: len(cols)]
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)

    metrics = evaluate_scores(y.astype(int), oof_stack)
    metrics["model_note"] = (
        "Pure numpy weighted logistic base models with OOF stacking. "
        "This is a runnable fallback for environments without sklearn/xgboost/torch."
    )
    metrics["positive_class"] = "label_raw == 1"
    return scored, importance, metrics


def train_sklearn_xgboost_stacking_model(
    features: pd.DataFrame,
    edges: Optional[pd.DataFrame] = None,
    cols_map: Optional[ColumnMap] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    from xgboost import XGBClassifier

    log("检测到 sklearn/xgboost，使用增强 Stacking 模型")
    cols = feature_columns(features)
    x_raw = features[cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    x_log = np.sign(x_raw) * np.log1p(np.abs(x_raw))
    y_all = features["target_suspect"].to_numpy(dtype=int)
    train_mask = features["label_raw"].to_numpy(dtype=int) != 2
    y = y_all[train_mask]
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - pos, 1)
    scale_pos_weight = neg / pos

    models = [
        (
            "logistic",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=RANDOM_SEED,
                ),
            ),
            x_log,
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=350,
                max_depth=8,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
            x_raw,
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                max_iter=260,
                learning_rate=0.035,
                max_leaf_nodes=16,
                l2_regularization=0.08,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
            x_raw,
        ),
        (
            "xgboost",
            XGBClassifier(
                n_estimators=420,
                max_depth=3,
                learning_rate=0.035,
                subsample=0.88,
                colsample_bytree=0.88,
                min_child_weight=2.0,
                reg_lambda=2.0,
                reg_alpha=0.1,
                objective="binary:logistic",
                eval_metric="aucpr",
                tree_method="hist",
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            x_raw,
        ),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    graphsage_oof, graphsage_full = train_graphsage_base_model(features, edges, cols_map, y_all, train_mask, skf)
    oof_base = np.zeros((len(y), len(models) + 1), dtype=np.float64)
    full_base = np.zeros((len(y_all), len(models) + 1), dtype=np.float64)
    fitted_models = []

    for model_idx, (name, model, x_variant) in enumerate(models):
        log(f"训练增强基础模型：{name}")
        x_trainable = x_variant[train_mask]
        fold_preds = []
        for train_idx, val_idx in skf.split(x_trainable, y):
            fitted = clone_estimator(model)
            fitted.fit(x_trainable[train_idx], y[train_idx])
            oof_base[val_idx, model_idx] = fitted.predict_proba(x_trainable[val_idx])[:, 1]
            fold_preds.append(fitted)
        final_model = clone_estimator(model)
        final_model.fit(x_trainable, y)
        full_base[:, model_idx] = final_model.predict_proba(x_variant)[:, 1]
        fitted_models.append((name, final_model, x_variant, fold_preds))

    graphsage_idx = len(models)
    oof_base[:, graphsage_idx] = graphsage_oof
    full_base[:, graphsage_idx] = graphsage_full

    meta_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED),
    )
    meta_oof = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in skf.split(oof_base, y):
        fold_meta = clone_estimator(meta_model)
        fold_meta.fit(oof_base[train_idx], y[train_idx])
        meta_oof[val_idx] = fold_meta.predict_proba(oof_base[val_idx])[:, 1]
    meta_model.fit(oof_base, y)
    full_score = meta_model.predict_proba(full_base)[:, 1]

    static_cols = [
        c
        for c in [
            "account_age_months",
            "is_corporate",
            "region_frequency",
            "is_no_trade_account",
            "is_low_trade_account",
            "has_transactions",
        ]
        if c in features.columns
    ]
    static_x = features[static_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    static_oof, static_full = train_static_recall_model(static_x, y_all, train_mask, skf)
    similarity_oof, similarity_full = static_similarity_recall(static_x, y_all, train_mask, skf, NearestNeighbors)
    graph_cols = [
        c
        for c in cols
        if any(k in c for k in ["hop", "component", "pagerank", "neighbor", "degree", "weighted"])
    ]
    graph_x = features[graph_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64) if graph_cols else x_raw
    graph_oof, graph_full = train_graph_recall_model(graph_x, y_all, train_mask, skf, scale_pos_weight)
    victim_oof_all, victim_full_all, suspect_mc_full = train_multiclass_auxiliary(x_raw, features["label_raw"].to_numpy(dtype=int), skf)

    scored = features[["account_id", "label_raw", "target_suspect", "is_victim_label"]].copy()
    scored["precision_score"] = full_score
    scored["static_recall_score"] = static_full
    scored["similarity_recall_score"] = similarity_full
    scored["graph_recall_score"] = graph_full
    scored["p_graphsage"] = graphsage_full
    scored["victim_probability"] = victim_full_all
    scored["multiclass_suspect_probability"] = suspect_mc_full
    scored["suspect_minus_victim_score"] = np.clip(suspect_mc_full - 0.35 * victim_full_all, 0.0, 1.0)
    recall_full = np.maximum.reduce(
        [
            full_score,
            static_full,
            similarity_full,
            graph_full,
            graphsage_full,
            scored["suspect_minus_victim_score"].to_numpy(dtype=np.float64),
        ]
    )
    scored["recall_score"] = recall_full
    scored["risk_score"] = scored["precision_score"]
    scored["oof_risk_score"] = np.nan
    scored.loc[train_mask, "oof_risk_score"] = meta_oof
    scored["oof_precision_score"] = np.nan
    scored.loc[train_mask, "oof_precision_score"] = meta_oof
    scored["oof_static_recall_score"] = np.nan
    scored.loc[train_mask, "oof_static_recall_score"] = static_oof
    scored["oof_similarity_recall_score"] = np.nan
    scored.loc[train_mask, "oof_similarity_recall_score"] = similarity_oof
    scored["oof_graph_recall_score"] = np.nan
    scored.loc[train_mask, "oof_graph_recall_score"] = graph_oof
    scored["oof_graphsage_score"] = np.nan
    scored.loc[train_mask, "oof_graphsage_score"] = graphsage_oof
    scored["oof_victim_probability"] = victim_oof_all
    recall_oof = np.maximum.reduce([meta_oof, static_oof, similarity_oof, graph_oof, graphsage_oof])
    scored["oof_recall_score"] = np.nan
    scored.loc[train_mask, "oof_recall_score"] = recall_oof
    for model_idx, (name, _, _, _) in enumerate(fitted_models):
        scored[f"p_{name}"] = full_base[:, model_idx]
    scored["precision_rank"] = scored["precision_score"].rank(method="first", ascending=False).astype(int)
    scored["recall_rank"] = scored["recall_score"].rank(method="first", ascending=False).astype(int)
    scored["risk_rank"] = scored["precision_rank"]
    scored = scored.sort_values("recall_score", ascending=False).reset_index(drop=True)

    importance = enhanced_feature_importance(cols, fitted_models)
    metrics = evaluate_scores(y, meta_oof)
    recall_metrics = evaluate_scores(y, recall_oof)
    for key, value in recall_metrics.items():
        metrics[f"recall_score_{key}"] = value
    all_rank_metrics = evaluate_scores(y_all, recall_full)
    metrics["all_accounts_hits_at_20"] = all_rank_metrics["hits_at_20"]
    metrics["all_accounts_recall_at_20"] = all_rank_metrics["recall_at_20"]
    metrics["all_accounts_hits_at_100"] = all_rank_metrics["hits_at_100"]
    metrics["all_accounts_recall_at_100"] = all_rank_metrics["recall_at_100"]
    metrics["pr_auc_sklearn"] = float(average_precision_score(y, meta_oof))
    metrics["roc_auc_sklearn"] = float(roc_auc_score(y, meta_oof))
    metrics["recall_score_pr_auc"] = float(average_precision_score(y, recall_oof))
    metrics["recall_score_roc_auc"] = float(roc_auc_score(y, recall_oof))
    rule_oof = behavior_rule_score(features)[train_mask]
    baseline_specs = [
        ("behavior_rule", rule_oof),
        ("logistic_regression", oof_base[:, 0]),
        ("graphsage", graphsage_oof),
        ("stacking_precision", meta_oof),
        ("recall_fusion", recall_oof),
    ]
    baseline_rows = []
    for model_name, model_score in baseline_specs:
        row = {"model": model_name}
        row.update(evaluate_scores(y, model_score))
        baseline_rows.append(row)
    metrics["baseline_comparison"] = baseline_rows
    metrics["label_leakage_audit"] = feature_leakage_audit(features, cols)
    metrics.update(group_recall_metrics(features.loc[train_mask].copy(), y, meta_oof, recall_oof))
    metrics["model_note"] = "Label-clean recall-optimized sklearn/xgboost/GraphSAGE stacking with static fallback, KNN similarity, graph recall, and multiclass victim auxiliary scoring."
    metrics["positive_class"] = "label_raw == 1"
    metrics["training_population"] = "label_raw in {0, 1}; victims(label_raw=2) excluded from supervised fitting and scored only for explanation/link analysis"
    return scored, importance, metrics


def clone_estimator(model):
    from sklearn.base import clone

    return clone(model)


def train_static_recall_model(
    static_x: np.ndarray,
    y_all: np.ndarray,
    train_mask: np.ndarray,
    skf,
) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = y_all[train_mask]
    x_trainable = static_x[train_mask]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=500,
            max_depth=6,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED + 11,
            n_jobs=-1,
        ),
    )
    oof = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in skf.split(x_trainable, y):
        fitted = clone_estimator(model)
        fitted.fit(x_trainable[train_idx], y[train_idx])
        oof[val_idx] = fitted.predict_proba(x_trainable[val_idx])[:, 1]
    final_model = clone_estimator(model)
    final_model.fit(x_trainable, y)
    full = final_model.predict_proba(static_x)[:, 1]
    return oof, full


def static_similarity_recall(
    static_x: np.ndarray,
    y_all: np.ndarray,
    train_mask: np.ndarray,
    skf,
    nearest_neighbors_cls,
    k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    y = y_all[train_mask]
    x_trainable = static_x[train_mask]
    oof = np.zeros(len(y), dtype=np.float64)

    def score_with_reference(x_ref: np.ndarray, x_target: np.ndarray) -> np.ndarray:
        if len(x_ref) == 0:
            return np.zeros(len(x_target), dtype=np.float64)
        nn = nearest_neighbors_cls(n_neighbors=min(k, len(x_ref)), metric="euclidean")
        nn.fit(x_ref)
        dist, _ = nn.kneighbors(x_target)
        mean_dist = dist.mean(axis=1)
        return 1.0 / (1.0 + mean_dist)

    for train_idx, val_idx in skf.split(x_trainable, y):
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(x_trainable[train_idx]))
        x_val = scaler.transform(imputer.transform(x_trainable[val_idx]))
        pos_ref = x_train[y[train_idx] == 1]
        neg_ref = x_train[y[train_idx] == 0]
        pos_score = score_with_reference(pos_ref, x_val)
        neg_score = score_with_reference(neg_ref, x_val)
        oof[val_idx] = pos_score / np.maximum(pos_score + neg_score, 1e-12)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(x_trainable))
    x_all = scaler.transform(imputer.transform(static_x))
    pos_ref = x_train[y == 1]
    neg_ref = x_train[y == 0]
    pos_score = score_with_reference(pos_ref, x_all)
    neg_score = score_with_reference(neg_ref, x_all)
    full = pos_score / np.maximum(pos_score + neg_score, 1e-12)
    return oof, full


def train_graph_recall_model(
    graph_x: np.ndarray,
    y_all: np.ndarray,
    train_mask: np.ndarray,
    skf,
    scale_pos_weight: float,
) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    y = y_all[train_mask]
    x_trainable = graph_x[train_mask]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        XGBClassifier(
            n_estimators=260,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.92,
            colsample_bytree=0.92,
            min_child_weight=1.0,
            reg_lambda=1.5,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_SEED + 22,
            n_jobs=-1,
        ),
    )
    oof = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in skf.split(x_trainable, y):
        fitted = clone_estimator(model)
        fitted.fit(x_trainable[train_idx], y[train_idx])
        oof[val_idx] = fitted.predict_proba(x_trainable[val_idx])[:, 1]
    final_model = clone_estimator(model)
    final_model.fit(x_trainable, y)
    full = final_model.predict_proba(graph_x)[:, 1]
    return oof, full


def graphsage_feature_columns(features: pd.DataFrame) -> List[str]:
    blocked_names = {"account_id", "region_code", "customer_type"}
    return [
        c
        for c in features.columns
        if c not in blocked_names
        and not any(token in c.lower() for token in LABEL_DERIVED_TOKENS)
        and pd.api.types.is_numeric_dtype(features[c])
    ]


def train_graphsage_base_model(
    features: pd.DataFrame,
    edges: Optional[pd.DataFrame],
    cols_map: Optional[ColumnMap],
    y_all: np.ndarray,
    train_mask: np.ndarray,
    skf,
) -> Tuple[np.ndarray, np.ndarray]:
    if edges is None or cols_map is None:
        log("GraphSAGE skipped: transaction edges were not provided.")
        return np.zeros(int(train_mask.sum()), dtype=np.float64), np.zeros(len(features), dtype=np.float64)

    try:
        import torch
        import torch.nn.functional as F
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import average_precision_score
        from sklearn.preprocessing import StandardScaler
        from torch_geometric.nn import SAGEConv
        from torch_geometric.utils import coalesce
    except Exception as exc:
        log(f"GraphSAGE skipped: torch/torch_geometric is unavailable ({exc}).")
        return np.zeros(int(train_mask.sum()), dtype=np.float64), np.zeros(len(features), dtype=np.float64)

    graph_cols = graphsage_feature_columns(features)
    if not graph_cols:
        log("GraphSAGE skipped: no non-label numeric node features were found.")
        return np.zeros(int(train_mask.sum()), dtype=np.float64), np.zeros(len(features), dtype=np.float64)

    class GraphSageBinary(torch.nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.35):
            super().__init__()
            self.conv1 = SAGEConv(in_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
            self.out = torch.nn.Linear(hidden_dim, 1)
            self.dropout = dropout

        def forward(self, x, edge_index):
            h = self.conv1(x, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = self.conv2(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            return self.out(h).squeeze(-1)

    rng_state = torch.get_rng_state()
    torch.manual_seed(RANDOM_SEED)
    try:
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    except Exception:
        pass

    account_ids = features["account_id"].astype(int).tolist()
    id_to_idx = {account_id: idx for idx, account_id in enumerate(account_ids)}
    edge_src = edges[cols_map.src].map(id_to_idx)
    edge_dst = edges[cols_map.dst].map(id_to_idx)
    valid = edge_src.notna() & edge_dst.notna()
    src_idx = edge_src[valid].astype(int).to_numpy(dtype=np.int64)
    dst_idx = edge_dst[valid].astype(int).to_numpy(dtype=np.int64)
    if len(src_idx) == 0:
        log("GraphSAGE skipped: no valid graph edges after account alignment.")
        torch.set_rng_state(rng_state)
        return np.zeros(int(train_mask.sum()), dtype=np.float64), np.zeros(len(features), dtype=np.float64)

    amount_values = pd.to_numeric(edges.loc[valid, cols_map.amount], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    edge_frame = pd.DataFrame({"src": src_idx, "dst": dst_idx, "amount": amount_values})
    top_per_side = 12
    out_top = edge_frame.sort_values("amount", ascending=False).groupby("src", sort=False).head(top_per_side)
    in_top = edge_frame.sort_values("amount", ascending=False).groupby("dst", sort=False).head(top_per_side)
    edge_frame = pd.concat([out_top, in_top], ignore_index=True).drop_duplicates(["src", "dst"])
    src_idx = edge_frame["src"].to_numpy(dtype=np.int64)
    dst_idx = edge_frame["dst"].to_numpy(dtype=np.int64)
    src_bidirectional = np.concatenate([src_idx, dst_idx, np.arange(len(features), dtype=np.int64)])
    dst_bidirectional = np.concatenate([dst_idx, src_idx, np.arange(len(features), dtype=np.int64)])
    edge_index = torch.tensor(np.vstack([src_bidirectional, dst_bidirectional]), dtype=torch.long)
    edge_index = coalesce(edge_index)

    x_raw = features[graph_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    y_tensor = torch.tensor(y_all.astype(np.float32), dtype=torch.float32)
    trainable_nodes = np.flatnonzero(train_mask)
    y_trainable = y_all[train_mask]
    oof = np.zeros(len(trainable_nodes), dtype=np.float64)

    def fit_predict(train_nodes_np: np.ndarray, val_nodes_np: Optional[np.ndarray], seed_offset: int) -> Tuple[np.ndarray, Optional[float]]:
        torch.manual_seed(RANDOM_SEED + seed_offset)
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train_fit = imputer.fit_transform(x_raw[train_nodes_np])
        scaler.fit(x_train_fit)
        x_all_scaled = scaler.transform(imputer.transform(x_raw)).astype(np.float32)
        x_tensor = torch.tensor(x_all_scaled, dtype=torch.float32)
        train_nodes = torch.tensor(train_nodes_np, dtype=torch.long)
        val_nodes = torch.tensor(val_nodes_np, dtype=torch.long) if val_nodes_np is not None else None
        model = GraphSageBinary(x_tensor.shape[1], hidden_dim=16, dropout=0.30)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
        train_y = y_all[train_nodes_np]
        pos = max(int(train_y.sum()), 1)
        neg = max(len(train_y) - pos, 1)
        pos_weight = torch.tensor([neg / pos], dtype=torch.float32)
        best_state = None
        best_score = -np.inf
        stale = 0
        max_epochs = 18 if val_nodes_np is not None else 24
        patience = 4

        for _ in range(max_epochs):
            model.train()
            optimizer.zero_grad()
            logits = model(x_tensor, edge_index)
            loss = F.binary_cross_entropy_with_logits(logits[train_nodes], y_tensor[train_nodes], pos_weight=pos_weight)
            loss.backward()
            optimizer.step()

            if val_nodes is None:
                continue

            model.eval()
            with torch.no_grad():
                val_logits = model(x_tensor, edge_index)[val_nodes]
                val_prob = torch.sigmoid(val_logits).cpu().numpy()
            val_y = y_all[val_nodes_np]
            if len(np.unique(val_y)) > 1:
                score = float(average_precision_score(val_y, val_prob))
            else:
                score = -float(F.binary_cross_entropy_with_logits(val_logits, y_tensor[val_nodes]).item())
            if score > best_score + 1e-6:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(x_tensor, edge_index)).cpu().numpy().astype(np.float64)
        return probs, best_score if val_nodes_np is not None else None

    log(f"Training GraphSAGE base learner with {len(graph_cols)} strict non-label node features and {edge_index.shape[1]} message-passing edges.")
    fold_scores = []
    for fold_id, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(y_trainable)), y_trainable), start=1):
        train_nodes_np = trainable_nodes[train_idx]
        val_nodes_np = trainable_nodes[val_idx]
        probs, score = fit_predict(train_nodes_np, val_nodes_np, fold_id)
        oof[val_idx] = probs[val_nodes_np]
        if score is not None and np.isfinite(score):
            fold_scores.append(score)
    if fold_scores:
        log(f"GraphSAGE mean fold PR-AUC: {float(np.mean(fold_scores)):.4f}")

    full_probs, _ = fit_predict(trainable_nodes, None, 99)
    torch.set_rng_state(rng_state)
    return oof, full_probs


def train_multiclass_auxiliary(
    x_raw: np.ndarray,
    labels: np.ndarray,
    skf_binary,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=350,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=RANDOM_SEED + 33,
            n_jobs=-1,
        ),
    )
    oof_victim = np.full(len(labels), np.nan, dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED + 33)
    for train_idx, val_idx in skf.split(x_raw, labels):
        fitted = clone_estimator(model)
        fitted.fit(x_raw[train_idx], labels[train_idx])
        proba = fitted.predict_proba(x_raw[val_idx])
        class_to_pos = {int(c): i for i, c in enumerate(fitted.classes_)}
        if 2 in class_to_pos:
            oof_victim[val_idx] = proba[:, class_to_pos[2]]
        else:
            oof_victim[val_idx] = 0.0
    final_model = clone_estimator(model)
    final_model.fit(x_raw, labels)
    proba_full = final_model.predict_proba(x_raw)
    class_to_pos = {int(c): i for i, c in enumerate(final_model.classes_)}
    victim_full = proba_full[:, class_to_pos[2]] if 2 in class_to_pos else np.zeros(len(labels))
    suspect_full = proba_full[:, class_to_pos[1]] if 1 in class_to_pos else np.zeros(len(labels))
    return oof_victim, victim_full, suspect_full


def group_recall_metrics(features_train: pd.DataFrame, y: np.ndarray, precision_score: np.ndarray, recall_score: np.ndarray) -> Dict[str, object]:
    metrics: Dict[str, object] = {}
    groups = {
        "no_trade": features_train["total_degree"].to_numpy(dtype=float) == 0,
        "low_trade": (features_train["total_degree"].to_numpy(dtype=float) > 0)
        & (features_train["total_degree"].to_numpy(dtype=float) <= 6),
        "active_trade": features_train["total_degree"].to_numpy(dtype=float) > 6,
    }
    for name, mask in groups.items():
        if mask.sum() == 0 or y[mask].sum() == 0:
            continue
        p_metrics = evaluate_scores(y[mask], precision_score[mask])
        r_metrics = evaluate_scores(y[mask], recall_score[mask])
        metrics[f"{name}_num_accounts"] = int(mask.sum())
        metrics[f"{name}_num_suspects"] = int(y[mask].sum())
        metrics[f"{name}_precision_score_recall_at_100"] = p_metrics["recall_at_100"]
        metrics[f"{name}_recall_score_recall_at_100"] = r_metrics["recall_at_100"]
        metrics[f"{name}_recall_score_recall_at_500"] = r_metrics["recall_at_500"]
    return metrics


def enhanced_feature_importance(cols: List[str], fitted_models: List[Tuple[str, object, np.ndarray, list]]) -> pd.DataFrame:
    scores = np.zeros(len(cols), dtype=np.float64)
    signed = np.zeros(len(cols), dtype=np.float64)
    contributors = 0
    for name, model, _, _ in fitted_models:
        estimator = model
        if hasattr(model, "named_steps") and "logisticregression" in model.named_steps:
            coef = model.named_steps["logisticregression"].coef_[0]
            scores += np.abs(coef)
            signed += coef
            contributors += 1
        elif hasattr(estimator, "feature_importances_"):
            scores += np.asarray(estimator.feature_importances_, dtype=np.float64)
            contributors += 1
    if contributors:
        scores = scores / contributors
        signed = signed / max(contributors, 1)
    return (
        pd.DataFrame({"feature": cols, "importance": scores, "signed_weight": signed})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_scores(y: np.ndarray, score: np.ndarray) -> Dict[str, object]:
    order = np.argsort(-score)
    y_sorted = y[order]
    positives = max(int(y.sum()), 1)
    out: Dict[str, object] = {
        "num_accounts": int(len(y)),
        "num_suspects": int(y.sum()),
        "base_rate": float(y.mean()),
    }
    for k in [20, 50, 100, 200, 500]:
        kk = min(k, len(y))
        hit = int(y_sorted[:kk].sum())
        out[f"precision_at_{k}"] = float(hit / kk)
        out[f"recall_at_{k}"] = float(hit / positives)
        out[f"hits_at_{k}"] = hit
    top5_count = max(1, int(math.ceil(len(y) * 0.05)))
    top5_hits = int(y_sorted[:top5_count].sum())
    out["top5_percent_count"] = top5_count
    out["top5_percent_hits"] = top5_hits
    out["top5_percent_recall"] = float(top5_hits / positives)
    out["pr_auc_approx"] = float(average_precision(y, score))
    out["roc_auc_approx"] = float(roc_auc(y, score))
    return out


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(-score)
    y_sorted = y[order]
    total_pos = y_sorted.sum()
    if total_pos == 0:
        return 0.0
    cum_pos = np.cumsum(y_sorted)
    precision = cum_pos / (np.arange(len(y_sorted)) + 1)
    return float((precision * y_sorted).sum() / total_pos)


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    pos = score[y == 1]
    neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    ranks = pd.Series(score).rank(method="average").to_numpy()
    pos_ranks = ranks[y == 1].sum()
    return float((pos_ranks - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def build_adjacency(
    edges: pd.DataFrame,
    scores: pd.DataFrame,
    cols: ColumnMap,
    max_edges_per_node: int = 60,
) -> Tuple[Dict[int, List[PathEdge]], Dict[int, List[PathEdge]], Dict[int, float], Dict[int, int]]:
    log("构建遗传算法使用的邻接表")
    score_map = scores.set_index("account_id")["risk_score"].to_dict()
    label_map = scores.set_index("account_id")["label_raw"].to_dict()
    tmp = edges.dropna(subset=[cols.tx_time, cols.amount]).copy()
    tmp["dst_risk"] = tmp[cols.dst].map(score_map).fillna(0)
    tmp["edge_priority"] = np.log1p(tmp[cols.amount].clip(lower=0)) + tmp["dst_risk"] * 10
    tmp = tmp.sort_values([cols.src, "edge_priority"], ascending=[True, False])
    capped = tmp.groupby(cols.src, sort=False).head(max_edges_per_node)

    adjacency: Dict[int, List[PathEdge]] = defaultdict(list)
    reverse: Dict[int, List[PathEdge]] = defaultdict(list)
    for row in capped[[cols.src, cols.dst, cols.tx_time, cols.amount]].itertuples(index=False, name=None):
        s, d, t, a = int(row[0]), int(row[1]), row[2], float(row[3])
        edge = PathEdge(s, d, t, a)
        adjacency[s].append(edge)
        reverse[d].append(edge)
    for s in adjacency:
        adjacency[s].sort(key=lambda e: (e.time, -e.amount))
    return adjacency, reverse, {int(k): float(v) for k, v in score_map.items()}, {int(k): int(v) for k, v in label_map.items()}


def edge_lookup(adjacency: Dict[int, List[PathEdge]]) -> Dict[Tuple[int, int], PathEdge]:
    lookup = {}
    for s, edges in adjacency.items():
        best_by_dst: Dict[int, PathEdge] = {}
        for e in edges:
            current = best_by_dst.get(e.dst)
            if current is None or e.amount > current.amount:
                best_by_dst[e.dst] = e
        for d, e in best_by_dst.items():
            lookup[(s, d)] = e
    return lookup


def is_valid_path(nodes: Sequence[int], lookup: Dict[Tuple[int, int], PathEdge]) -> bool:
    if len(nodes) < 2 or len(set(nodes)) != len(nodes):
        return False
    return all((int(a), int(b)) in lookup for a, b in zip(nodes[:-1], nodes[1:]))


def path_edges(nodes: Sequence[int], lookup: Dict[Tuple[int, int], PathEdge]) -> List[PathEdge]:
    return [lookup[(int(a), int(b))] for a, b in zip(nodes[:-1], nodes[1:])]


def fitness(
    nodes: Sequence[int],
    lookup: Dict[Tuple[int, int], PathEdge],
    risk_score: Dict[int, float],
    amount_p95: float,
) -> float:
    if not is_valid_path(nodes, lookup):
        return -1e9
    edges = path_edges(nodes, lookup)
    node_risks = np.array([risk_score.get(int(n), 0.0) for n in nodes], dtype=float)
    amounts = np.array([max(0.0, e.amount) for e in edges], dtype=float)
    times = [e.time for e in edges]
    time_inversions = sum(1 for a, b in zip(times[:-1], times[1:]) if b < a)
    if len(times) > 1:
        span_hours = max((max(times) - min(times)).total_seconds() / 3600.0, 0.0)
    else:
        span_hours = 0.0
    compact_score = 1.0 / (1.0 + span_hours / 24.0)
    amount_score = float(np.log1p(amounts).mean() / max(math.log1p(max(amount_p95, 1.0)), 1.0))
    amount_score = min(amount_score, 2.0)
    fast_turnover_score = 1.0 if len(times) > 1 and span_hours <= 24.0 else 0.0
    amount_concentration = float(amounts.max() / max(amounts.sum(), 1.0))
    length_penalty = 0.08 * max(len(nodes) - 3, 0)
    inversion_penalty = 0.35 * time_inversions
    return float(
        0.38 * node_risks.mean()
        + 0.20 * node_risks.max()
        + 0.12 * amount_score
        + 0.10 * compact_score
        + 0.10 * fast_turnover_score
        + 0.08 * amount_concentration
        - length_penalty
        - inversion_penalty
    )


def bfs_paths_from_seed(
    seed: int,
    adjacency: Dict[int, List[PathEdge]],
    reverse: Dict[int, List[PathEdge]],
    max_len: int = 4,
    max_paths: int = 80,
) -> List[Tuple[int, ...]]:
    paths: List[Tuple[int, ...]] = []

    def expand(start_path: Tuple[int, ...]) -> None:
        q = deque([start_path])
        while q and len(paths) < max_paths:
            path = q.popleft()
            if len(path) >= 2:
                paths.append(path)
            if len(path) >= max_len:
                continue
            for edge in adjacency.get(path[-1], [])[:20]:
                if edge.dst not in path:
                    q.append(path + (edge.dst,))

    expand((seed,))
    for in_edge in reverse.get(seed, [])[:15]:
        expand((in_edge.src, seed))
        if len(paths) >= max_paths:
            break
    return list(dict.fromkeys(paths))


def random_walk_path(seed: int, adjacency: Dict[int, List[PathEdge]], reverse: Dict[int, List[PathEdge]], rng: random.Random, max_len: int = 4) -> Optional[Tuple[int, ...]]:
    if rng.random() < 0.35 and reverse.get(seed):
        first = rng.choice(reverse[seed][:30]).src
        nodes = [first, seed]
    else:
        nodes = [seed]
    while len(nodes) < max_len:
        options = [e for e in adjacency.get(nodes[-1], [])[:40] if e.dst not in nodes]
        if not options:
            break
        weights = np.array([max(1.0, math.log1p(max(0.0, e.amount))) for e in options], dtype=float)
        weights = weights / weights.sum()
        idx = int(np.searchsorted(np.cumsum(weights), rng.random(), side="right"))
        idx = min(idx, len(options) - 1)
        nodes.append(options[idx].dst)
        if len(nodes) >= 2 and rng.random() < 0.30:
            break
    if len(nodes) < 2:
        return None
    return tuple(nodes)


def crossover(a: Tuple[int, ...], b: Tuple[int, ...], lookup: Dict[Tuple[int, int], PathEdge], rng: random.Random) -> Tuple[int, ...]:
    common = list(set(a[1:-1]).intersection(set(b[1:-1])))
    if not common:
        return a if rng.random() < 0.5 else b
    pivot = rng.choice(common)
    ia = a.index(pivot)
    ib = b.index(pivot)
    child = a[:ia] + b[ib:]
    if is_valid_path(child, lookup):
        return child
    child = b[:ib] + a[ia:]
    if is_valid_path(child, lookup):
        return child
    return a if rng.random() < 0.5 else b


def mutate(
    nodes: Tuple[int, ...],
    adjacency: Dict[int, List[PathEdge]],
    reverse: Dict[int, List[PathEdge]],
    lookup: Dict[Tuple[int, int], PathEdge],
    rng: random.Random,
    max_len: int = 4,
) -> Tuple[int, ...]:
    nodes_list = list(nodes)
    action = rng.choice(["extend", "shrink", "replace_tail", "prepend"])
    if action == "extend" and len(nodes_list) < max_len:
        options = [e.dst for e in adjacency.get(nodes_list[-1], [])[:30] if e.dst not in nodes_list]
        if options:
            nodes_list.append(rng.choice(options))
    elif action == "shrink" and len(nodes_list) > 2:
        nodes_list.pop(rng.randrange(1, len(nodes_list) - 1))
    elif action == "replace_tail" and len(nodes_list) >= 2:
        parent = nodes_list[-2]
        options = [e.dst for e in adjacency.get(parent, [])[:30] if e.dst not in nodes_list[:-1]]
        if options:
            nodes_list[-1] = rng.choice(options)
    elif action == "prepend" and len(nodes_list) < max_len:
        options = [e.src for e in reverse.get(nodes_list[0], [])[:30] if e.src not in nodes_list]
        if options:
            nodes_list.insert(0, rng.choice(options))
    candidate = tuple(nodes_list)
    return candidate if is_valid_path(candidate, lookup) else nodes


def run_ga_for_seed(
    seed: int,
    adjacency: Dict[int, List[PathEdge]],
    reverse: Dict[int, List[PathEdge]],
    lookup: Dict[Tuple[int, int], PathEdge],
    risk_score: Dict[int, float],
    amount_p95: float,
    population_size: int = 80,
    generations: int = 60,
    top_k: int = 5,
    max_len: int = 4,
) -> List[CandidatePath]:
    rng = random.Random(RANDOM_SEED + int(seed))
    initial = bfs_paths_from_seed(seed, adjacency, reverse, max_len=max_len, max_paths=population_size)
    while len(initial) < population_size:
        path = random_walk_path(seed, adjacency, reverse, rng, max_len=max_len)
        if path:
            initial.append(path)
        else:
            break
    unique = list(dict.fromkeys(p for p in initial if is_valid_path(p, lookup)))
    if not unique:
        return []

    population = [CandidatePath(p, fitness(p, lookup, risk_score, amount_p95)) for p in unique]
    best_seen = max(population, key=lambda p: p.fitness).fitness
    stale = 0
    for _ in range(generations):
        population = sorted(population, key=lambda p: p.fitness, reverse=True)
        elite = population[: max(4, population_size // 10)]
        next_paths = {p.nodes for p in elite}

        scores = np.array([max(0.0, p.fitness + 1.0) for p in population], dtype=float)
        if scores.sum() <= 0:
            scores = np.ones(len(population), dtype=float)
        probs = scores / scores.sum()

        def pick() -> CandidatePath:
            idx = int(np.searchsorted(np.cumsum(probs), rng.random(), side="right"))
            return population[min(idx, len(population) - 1)]

        attempts = 0
        max_attempts = population_size * 25
        while len(next_paths) < population_size and attempts < max_attempts:
            attempts += 1
            p1, p2 = pick(), pick()
            child_nodes = crossover(p1.nodes, p2.nodes, lookup, rng)
            if rng.random() < 0.45:
                child_nodes = mutate(child_nodes, adjacency, reverse, lookup, rng, max_len=max_len)
            if is_valid_path(child_nodes, lookup):
                next_paths.add(child_nodes)

        population = [CandidatePath(p, fitness(p, lookup, risk_score, amount_p95)) for p in next_paths]
        current_best = max(population, key=lambda p: p.fitness).fitness
        if current_best <= best_seen + 1e-6:
            stale += 1
        else:
            best_seen = current_best
            stale = 0
        if stale >= 12:
            break

    return sorted(population, key=lambda p: p.fitness, reverse=True)[:top_k]


def explain_account(row: pd.Series, features: pd.DataFrame, importance: pd.DataFrame, top_n: int = 5) -> str:
    feature_row = features.set_index("account_id").loc[int(row["account_id"])]
    snippets = []
    for feature in importance["feature"].head(20):
        value = feature_row.get(feature, 0)
        if pd.notna(value) and abs(float(value)) > 1e-9:
            snippets.append(f"{feature}={float(value):.4g}")
        if len(snippets) >= top_n:
            break
    return "; ".join(snippets)


def run_genetic_path_mining(
    edges: pd.DataFrame,
    scored: pd.DataFrame,
    features: pd.DataFrame,
    importance: pd.DataFrame,
    cols: ColumnMap,
    top_n_accounts: int = 30,
    top_k_paths: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log("运行遗传算法可疑链路挖掘")
    adjacency, reverse, risk_score, label_map = build_adjacency(edges, scored, cols)
    lookup = edge_lookup(adjacency)
    amount_p95 = float(edges[cols.amount].clip(lower=0).quantile(0.95))
    active_accounts = set(adjacency.keys()).union(set(reverse.keys()))
    seeds = (
        scored[scored["account_id"].astype(int).isin(active_accounts)]
        .head(top_n_accounts)["account_id"]
        .astype(int)
        .tolist()
    )

    path_rows = []
    edge_rows = []
    for seed_rank, seed in enumerate(seeds, start=1):
        candidates = run_ga_for_seed(
            seed,
            adjacency,
            reverse,
            lookup,
            risk_score,
            amount_p95,
            top_k=top_k_paths,
        )
        for path_rank, candidate in enumerate(candidates, start=1):
            nodes = list(candidate.nodes)
            edges_for_path = path_edges(nodes, lookup)
            labels = [label_map.get(n, 0) for n in nodes]
            risks = [risk_score.get(n, 0.0) for n in nodes]
            times = [e.time for e in edges_for_path]
            amounts = [e.amount for e in edges_for_path]
            flags = []
            if float(np.mean(risks)) >= 0.65:
                flags.append("平均节点风险较高")
            if float(np.max(risks)) >= 0.85:
                flags.append("存在高风险中转节点")
            if len(times) > 1 and max(times) - min(times) <= pd.Timedelta(hours=24):
                flags.append("24小时内紧凑流转")
            if any(a >= amount_p95 for a in amounts):
                flags.append("含大额交易")
            if max(amounts) / max(sum(amounts), 1.0) >= 0.75:
                flags.append("金额集中度高")
            if len(nodes) >= 3:
                flags.append("多跳传播")
            path_id = f"{seed}_{path_rank}"
            path_rows.append(
                {
                    "path_id": path_id,
                    "seed_account": seed,
                    "seed_rank": seed_rank,
                    "path_rank": path_rank,
                    "fitness_score": candidate.fitness,
                    "node_path": " -> ".join(map(str, nodes)),
                    "path_length_edges": len(nodes) - 1,
                    "mean_node_risk": float(np.mean(risks)),
                    "max_node_risk": float(np.max(risks)),
                    "offline_labels_on_path": " -> ".join(map(str, labels)),
                    "total_amount": float(np.sum(amounts)),
                    "max_amount": float(np.max(amounts)),
                    "start_time": str(min(times)),
                    "end_time": str(max(times)),
                    "time_span_hours": float((max(times) - min(times)).total_seconds() / 3600.0) if len(times) > 1 else 0.0,
                    "behavior_evidence": "；".join(flags),
                }
            )
            for step, e in enumerate(edges_for_path, start=1):
                edge_rows.append(
                    {
                        "path_id": path_id,
                        "step": step,
                        "src": e.src,
                        "dst": e.dst,
                        "transaction_time": str(e.time),
                        "amount": e.amount,
                        "src_risk_score": risk_score.get(e.src, 0.0),
                        "dst_risk_score": risk_score.get(e.dst, 0.0),
                        "src_label": label_map.get(e.src, 0),
                        "dst_label": label_map.get(e.dst, 0),
                    }
                )

    path_df = pd.DataFrame(path_rows)
    edge_df = pd.DataFrame(edge_rows)
    communities = build_communities(edge_df, risk_score, label_map)
    return path_df, edge_df, communities


def build_communities(path_edges_df: pd.DataFrame, risk_score: Dict[int, float], label_map: Dict[int, int]) -> pd.DataFrame:
    if path_edges_df.empty:
        return pd.DataFrame(columns=["community_id", "account_count", "edge_count", "suspect_count", "victim_count", "mean_risk", "accounts"])
    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for row in path_edges_df[["src", "dst"]].itertuples(index=False):
        union(int(row.src), int(row.dst))
    groups: Dict[int, List[int]] = defaultdict(list)
    for account in list(parent):
        groups[find(account)].append(account)
    rows = []
    edge_pairs = {(int(r.src), int(r.dst)) for r in path_edges_df[["src", "dst"]].itertuples(index=False)}
    for i, accounts in enumerate(sorted(groups.values(), key=len, reverse=True), start=1):
        account_set = set(accounts)
        edge_count = sum(1 for a, b in edge_pairs if a in account_set and b in account_set)
        rows.append(
            {
                "community_id": i,
                "account_count": len(accounts),
                "edge_count": edge_count,
                "suspect_count": sum(1 for a in accounts if label_map.get(a, 0) == 1),
                "victim_count": sum(1 for a in accounts if label_map.get(a, 0) == 2),
                "mean_risk": float(np.mean([risk_score.get(a, 0.0) for a in accounts])),
                "accounts": ",".join(map(str, sorted(accounts))),
            }
        )
    return pd.DataFrame(rows)


def add_account_explanations(scored: pd.DataFrame, features: pd.DataFrame, importance: pd.DataFrame) -> pd.DataFrame:
    log("生成单账户解释")
    explanation_map = {}
    indexed_features = features.set_index("account_id")
    top_features = importance["feature"].head(30).tolist()
    for account_id, row in indexed_features.iterrows():
        snippets = []
        for feature in top_features:
            value = row.get(feature, 0)
            if pd.notna(value) and abs(float(value)) > 1e-9:
                snippets.append(f"{feature}={float(value):.4g}")
            if len(snippets) >= 5:
                break
        explanation_map[int(account_id)] = "; ".join(snippets)
    out = scored.copy()
    out["top_feature_evidence"] = out["account_id"].map(explanation_map)
    return out


def write_outputs(
    output_dir: Path,
    features: pd.DataFrame,
    scored: pd.DataFrame,
    importance: pd.DataFrame,
    metrics: Dict[str, object],
    validation: Dict[str, object],
    paths: pd.DataFrame,
    path_edges_df: pd.DataFrame,
    communities: pd.DataFrame,
) -> None:
    log(f"写出结果到 {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_dir / "account_features.csv", index=False, encoding="utf-8-sig")
    scored.to_csv(output_dir / "account_risk_scores.csv", index=False, encoding="utf-8-sig")
    importance.to_csv(output_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    paths.to_csv(output_dir / "suspicious_paths.csv", index=False, encoding="utf-8-sig")
    path_edges_df.to_csv(output_dir / "suspicious_path_edges.csv", index=False, encoding="utf-8-sig")
    communities.to_csv(output_dir / "communities.csv", index=False, encoding="utf-8-sig")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "data_validation_report.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(metrics.get("baseline_comparison", [])).to_csv(
        output_dir / "baseline_comparison.csv", index=False, encoding="utf-8-sig"
    )
    (output_dir / "label_leakage_audit.json").write_text(
        json.dumps(metrics.get("label_leakage_audit", {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with pd.ExcelWriter(output_dir / "fraud_graph_results.xlsx", engine="openpyxl") as writer:
        scored.head(500).to_excel(writer, sheet_name="账户风险Top500", index=False)
        paths.to_excel(writer, sheet_name="可疑链路", index=False)
        path_edges_df.to_excel(writer, sheet_name="链路逐跳明细", index=False)
        communities.to_excel(writer, sheet_name="团伙连通簇", index=False)
        importance.head(80).to_excel(writer, sheet_name="特征贡献", index=False)
        pd.DataFrame([metrics]).to_excel(writer, sheet_name="模型指标", index=False)
        pd.DataFrame([validation]).to_excel(writer, sheet_name="数据校验", index=False)
        pd.DataFrame(metrics.get("baseline_comparison", [])).to_excel(writer, sheet_name="基线对比", index=False)

    summary = build_summary(scored, paths, communities, metrics, validation)
    (output_dir / "run_summary.md").write_text(summary, encoding="utf-8")


def build_summary(
    scored: pd.DataFrame,
    paths: pd.DataFrame,
    communities: pd.DataFrame,
    metrics: Dict[str, object],
    validation: Dict[str, object],
) -> str:
    top_accounts = scored.head(10)[["account_id", "risk_score", "label_raw", "top_feature_evidence"]]
    lines = [
        "# 资金图谱反诈运行总结",
        "",
        "## 数据概况",
        f"- 账户数：{validation.get('account_rows')}",
        f"- 交易边数：{validation.get('edge_rows')}",
        f"- 嫌疑人账户数：{metrics.get('num_suspects')}",
        f"- 交易时间范围：{validation.get('time_min')} 至 {validation.get('time_max')}",
        "",
        "## 模型指标",
        f"- precision_score PR-AUC：{metrics.get('pr_auc_approx'):.4f}",
        f"- precision_score Top100命中嫌疑人数：{metrics.get('hits_at_100')}",
        f"- precision_score Top100召回率：{metrics.get('recall_at_100'):.4f}",
        f"- recall_score PR-AUC：{metrics.get('recall_score_pr_auc', metrics.get('recall_score_pr_auc_approx', 0)):.4f}",
        f"- recall_score Top100命中嫌疑人数：{metrics.get('recall_score_hits_at_100')}",
        f"- recall_score Top100召回率：{metrics.get('recall_score_recall_at_100'):.4f}",
        f"- recall_score Top200召回率：{metrics.get('recall_score_recall_at_200'):.4f}",
        f"- recall_score Top500召回率：{metrics.get('recall_score_recall_at_500'):.4f}",
        "",
        "## 遗传算法链路挖掘",
        f"- 输出可疑链路数：{len(paths)}",
        f"- 输出团伙连通簇数：{len(communities)}",
        "",
        "## Top 10 高召回账户",
        dataframe_to_markdown(scored.head(10)[["account_id", "recall_score", "precision_score", "label_raw", "top_feature_evidence"]]),
        "",
    ]
    if not paths.empty:
        lines.extend(
            [
                "## Top 10 可疑链路",
                dataframe_to_markdown(
                    paths.sort_values("fitness_score", ascending=False).head(10)[
                        ["path_id", "seed_account", "fitness_score", "node_path", "behavior_evidence"]
                    ]
                ),
                "",
            ]
        )
    return "\n".join(lines)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_无数据_"
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: f"{x:.6g}")
        else:
            display[col] = display[col].astype(str)
    headers = list(display.columns)
    rows = display.values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        safe_row = [str(v).replace("\n", " ").replace("|", "/") for v in row]
        lines.append("| " + " | ".join(safe_row) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="资金图谱反诈账户识别与遗传算法链路挖掘")
    parser.add_argument("--accounts", type=Path, default=DEFAULT_ACCOUNTS, help="账户表.xlsx 路径")
    parser.add_argument("--edges", type=Path, default=DEFAULT_EDGES, help="交易边表.xlsx 路径")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="风险标签表.xlsx 路径")
    parser.add_argument("--output-dir", type=Path, default=None, help="输出目录，默认 outputs/run_时间戳")
    parser.add_argument("--top-n-accounts", type=int, default=30, help="进入遗传算法链路挖掘的高风险账户数")
    parser.add_argument("--top-k-paths", type=int, default=5, help="每个高风险账户输出链路数")
    return parser.parse_args()


def main() -> None:
    ensure_utf8_stdout()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    args = parse_args()
    output_dir = args.output_dir or Path("outputs") / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    accounts, edges, labels, cols = read_inputs(args.accounts, args.edges, args.labels)
    validation = validate_data(accounts, edges, labels, cols)
    features = build_features(accounts, edges, cols)
    scored, importance, metrics = train_stacking_model(features, edges, cols)
    scored = add_account_explanations(scored, features, importance)
    paths, path_edges_df, communities = run_genetic_path_mining(
        edges,
        scored,
        features,
        importance,
        cols,
        top_n_accounts=args.top_n_accounts,
        top_k_paths=args.top_k_paths,
    )
    write_outputs(output_dir, features, scored, importance, metrics, validation, paths, path_edges_df, communities)
    log("完成")
    print(f"输出目录: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
