#!/usr/bin/env python3
"""个体账户风险查询与可视化服务器
启动:.venv\Scripts\python.exe scripts\risk_query_server.py
启动后访问 http://localhost:8080 即可查询任意账户的风险信息。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import webbrowser
from collections import defaultdict
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "outputs" / "final_graphsage_result"
FEATURE_DICT_PATH = ROOT / "docs" / "特征贡献表字段说明.csv"

# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

# 全局数据容器
_accounts: Optional[pd.DataFrame] = None
_features: Optional[pd.DataFrame] = None       # 静态信息字段
_full_features: Optional[pd.DataFrame] = None  # 全部特征（用于贡献计算）
_feature_dict: Optional[pd.DataFrame] = None
_related: Optional[pd.DataFrame] = None
_flow_patterns: Optional[pd.DataFrame] = None
_distribution: Dict[str, Any] = {}
_account_id_set: set = set()


def _setup_console() -> None:
    """确保 Windows 控制台支持 UTF-8 输出。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def load_all_data(data_dir: Path) -> None:
    """一次性加载所有 CSV 数据到内存。"""
    global _accounts, _features, _full_features, _feature_dict, _related, _flow_patterns
    global _distribution, _account_id_set
    global _distribution, _account_id_set

    print(f"[{datetime.now().strftime('%H:%M:%S')}] 加载数据...")

    # 1. 账户风险评分
    _accounts = pd.read_csv(data_dir / "account_risk_scores.csv")
    _accounts["account_id"] = _accounts["account_id"].astype(int)

    # 2. 账户原始特征
    raw_features = pd.read_csv(data_dir / "account_features.csv")
    raw_features["account_id"] = raw_features["account_id"].astype(int)
    static_cols = [
        "account_id", "account_age_months", "region_code", "customer_type",
        "is_corporate", "total_degree", "is_no_trade_account",
        "is_low_trade_account", "has_transactions",
    ]
    _features = raw_features[static_cols].copy()
    # 保留全部特征用于贡献计算
    _full_features = raw_features.copy()

    # 3. 特征字典（中文名、类别、含义）
    if FEATURE_DICT_PATH.exists():
        _feature_dict = pd.read_csv(FEATURE_DICT_PATH)
    else:
        _feature_dict = pd.DataFrame(
            columns=["feature", "中文名", "类别", "含义", "贡献方向"]
        )

    # 4. 关联账户
    related_path = data_dir / "top20_related_accounts.csv"
    if related_path.exists():
        _related = pd.read_csv(related_path)
    else:
        _related = pd.DataFrame()

    # 5. 资金流模式
    flow_path = data_dir / "fund_flow_patterns.csv"
    if flow_path.exists():
        _flow_patterns = pd.read_csv(flow_path)
    else:
        _flow_patterns = pd.DataFrame()

    # 6. 计算全局分布
    _compute_distribution()

    # 7. 构建账户 ID 集合（用于模糊搜索）
    _account_id_set = set(_accounts["account_id"].astype(int).tolist())

    total = len(_accounts)
    suspects = int((_accounts["label_raw"] == 1).sum())
    victims = int((_accounts["label_raw"] == 2).sum())
    print(f"  账户总数: {total}  (嫌疑人: {suspects}, 受害人: {victims})")
    print(f"  特征字典: {len(_feature_dict)} 个特征说明")
    print(f"  关联账户: {len(_related)} 条记录")
    print(f"  资金流模式: {len(_flow_patterns)} 条记录")
    print("  数据加载完成 [OK]")


def _compute_distribution() -> None:
    """预计算全局分布数据。"""
    global _distribution
    scores = _accounts["recall_score"].dropna().to_numpy(dtype=np.float64)
    precision = _accounts["precision_score"].dropna().to_numpy(dtype=np.float64)

    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    _distribution = {
        "total_accounts": int(len(_accounts)),
        "recall_score": {
            "min": float(scores.min()),
            "max": float(scores.max()),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "percentiles": {f"p{p}": float(np.percentile(scores, p)) for p in percentiles},
        },
        "precision_score": {
            "min": float(precision.min()),
            "max": float(precision.max()),
            "mean": float(precision.mean()),
            "std": float(precision.std()),
            "percentiles": {f"p{p}": float(np.percentile(precision, p)) for p in percentiles},
        },
        # 供前端迷你密度图使用的直方图数据
        "histogram": _build_histogram(scores, bins=50),
    }


def _build_histogram(scores: np.ndarray, bins: int = 50) -> List[Dict]:
    counts, edges = np.histogram(scores, bins=bins)
    return [
        {"x0": float(edges[i]), "x1": float(edges[i + 1]), "count": int(c)}
        for i, c in enumerate(counts)
    ]


# ---------------------------------------------------------------------------
# API 响应构建
# ---------------------------------------------------------------------------


def get_autocomplete(query: str, limit: int = 20) -> List[Dict]:
    """模糊搜索账户 ID。"""
    if not query:
        top = _accounts.nsmallest(limit, "risk_rank")
        return [
            {
                "account_id": int(r["account_id"]),
                "risk_score": float(r["recall_score"]),
                "rank": int(r["risk_rank"]),
                "label": _label_text(int(r["label_raw"])),
            }
            for _, r in top.iterrows()
        ]

    results = []
    for aid in _account_id_set:
        if query in str(aid):
            results.append(aid)
            if len(results) >= limit:
                break

    if not results:
        return []

    subset = _accounts[_accounts["account_id"].astype(int).isin(results)]
    return [
        {
            "account_id": int(r["account_id"]),
            "risk_score": float(r["recall_score"]),
            "rank": int(r["risk_rank"]),
            "label": _label_text(int(r["label_raw"])),
        }
        for _, r in subset.sort_values("risk_rank").iterrows()
    ]


def _label_text(label_raw: int) -> str:
    mapping = {0: "正常", 1: "嫌疑人", 2: "受害人"}
    return mapping.get(label_raw, "未知")


def _risk_level(recall_score: float) -> str:
    if recall_score >= 0.99:
        return "极高风险"
    if recall_score >= 0.7:
        return "高风险"
    if recall_score >= 0.3:
        return "中风险"
    return "低风险"


def _risk_color(level: str) -> str:
    return {"极高风险": "#DC2626", "高风险": "#EA580C", "中风险": "#CA8A04", "低风险": "#16A34A"}.get(level, "#6B7280")


def _compute_percentile(value: float, scores: np.ndarray) -> float:
    """计算值在分布中的百分位。"""
    return float((scores < value).mean() * 100)


def query_account(account_id: int) -> Optional[Dict[str, Any]]:
    """构建单个账户的完整风险画像。"""
    row = _accounts[_accounts["account_id"] == account_id]
    if row.empty:
        return None
    row = row.iloc[0]

    feat_row = _features[_features["account_id"] == account_id]
    full_feat_row = _full_features[_full_features["account_id"] == account_id] if _full_features is not None else None
    flow_row = None
    if not _flow_patterns.empty:
        fm = _flow_patterns[_flow_patterns["account_id"] == account_id]
        if not fm.empty:
            flow_row = fm.iloc[0]

    # --- 基本信息 ---
    basic = {
        "account_id": int(row["account_id"]),
        "label_raw": int(row["label_raw"]),
        "label_text": _label_text(int(row["label_raw"])),
        "account_age_months": float(feat_row["account_age_months"].iloc[0]) if not feat_row.empty else 0,
        "region_code": str(feat_row["region_code"].iloc[0]) if not feat_row.empty else "未知",
        "customer_type": str(feat_row["customer_type"].iloc[0]) if not feat_row.empty else "未知",
        "is_corporate": bool(feat_row["is_corporate"].iloc[0]) if not feat_row.empty else False,
        "total_degree": int(feat_row["total_degree"].iloc[0]) if not feat_row.empty else 0,
        "is_no_trade": bool(feat_row["is_no_trade_account"].iloc[0]) if not feat_row.empty else False,
    }

    recall = float(row["recall_score"])
    precision = float(row["precision_score"])
    level = _risk_level(recall)

    # --- 风险评估 ---
    risk = {
        "recall_score": recall,
        "precision_score": precision,
        "risk_score": float(row["risk_score"]),
        "risk_level": level,
        "risk_color": _risk_color(level),
        "precision_rank": int(row["precision_rank"]),
        "recall_rank": int(row["recall_rank"]),
        "risk_rank": int(row["risk_rank"]),
        "total_accounts": _distribution["total_accounts"],
        "rank_pct": round(100 * int(row["risk_rank"]) / _distribution["total_accounts"], 1),
    }

    # --- 模型分解 ---
    breakdown = {
        "precision_score": float(row["precision_score"]),
        "recall_score": recall,
        "p_logistic": float(row.get("p_logistic", 0)) if pd.notna(row.get("p_logistic")) else None,
        "p_random_forest": float(row.get("p_random_forest", 0)) if pd.notna(row.get("p_random_forest")) else None,
        "p_hist_gradient_boosting": float(row.get("p_hist_gradient_boosting", 0)) if pd.notna(row.get("p_hist_gradient_boosting")) else None,
        "p_xgboost": float(row.get("p_xgboost", 0)) if pd.notna(row.get("p_xgboost")) else None,
        "p_graphsage": float(row.get("p_graphsage", 0)) if pd.notna(row.get("p_graphsage")) else None,
        "static_recall_score": float(row.get("static_recall_score", 0)) if pd.notna(row.get("static_recall_score")) else None,
        "graph_recall_score": float(row.get("graph_recall_score", 0)) if pd.notna(row.get("graph_recall_score")) else None,
        "victim_probability": float(row.get("victim_probability", 0)) if pd.notna(row.get("victim_probability")) else None,
        "multiclass_suspect_probability": float(row.get("multiclass_suspect_probability", 0)) if pd.notna(row.get("multiclass_suspect_probability")) else None,
    }

    # --- 特征贡献 ---
    contributions = _build_feature_contributions(row, full_feat_row)

    # --- 资金流模式 ---
    if flow_row is not None:
        patterns = {
            "is_fund_aggregation": int(flow_row.get("is_fund_aggregation", 0)),
            "is_fund_dispersion": int(flow_row.get("is_fund_dispersion", 0)),
            "is_fast_turnover": int(flow_row.get("is_fast_turnover", 0)),
            "is_multi_hop_candidate": int(flow_row.get("is_multi_hop_candidate", 0)),
            "evidence": str(flow_row.get("flow_pattern_evidence", "")),
        }
    else:
        patterns = {
            "is_fund_aggregation": 0, "is_fund_dispersion": 0,
            "is_fast_turnover": 0, "is_multi_hop_candidate": 0,
            "evidence": "无数据",
        }

    # --- 百分位 ---
    all_recall = _accounts["recall_score"].dropna().to_numpy(dtype=np.float64)
    all_precision = _accounts["precision_score"].dropna().to_numpy(dtype=np.float64)

    return {
        "basic_info": basic,
        "risk_assessment": risk,
        "model_breakdown": breakdown,
        "feature_contributions": contributions,
        "fund_flow_patterns": patterns,
        "distribution_percentiles": {
            "recall_percentile": round(_compute_percentile(recall, all_recall), 2),
            "precision_percentile": round(_compute_percentile(precision, all_precision), 2),
        },
    }


def _build_feature_contributions(risk_row: pd.Series, feat_row: pd.DataFrame) -> List[Dict]:
    """构建特征贡献列表。

    优先从 top_feature_evidence 字段解析；
    对无交易的账户，补充全局重要性排名靠前的静态特征。
    """
    # 1. 解析 top_feature_evidence
    evidence_str = str(risk_row.get("top_feature_evidence", ""))
    parsed_features: Dict[str, float] = {}
    if evidence_str and evidence_str != "nan":
        for part in evidence_str.split(";"):
            part = part.strip()
            if "=" in part:
                key, val = part.split("=", 1)
                try:
                    parsed_features[key.strip()] = float(val.strip())
                except ValueError:
                    pass

    # 2. 构建特征查找字典
    feat_lookup: Dict[str, Dict] = {}
    if _feature_dict is not None and not _feature_dict.empty:
        for _, frow in _feature_dict.iterrows():
            feat_lookup[str(frow["feature"])] = {
                "name": str(frow.get("中文名", frow["feature"])),
                "category": str(frow.get("类别", "其他")),
                "meaning": str(frow.get("含义", "")),
                "direction": str(frow.get("贡献方向", "")),
                "importance": float(frow.get("importance", 0)),
                "signed_weight": float(frow.get("signed_weight", 0)),
            }

    # 3. 组装特征贡献
    contributions = []
    for feature, value in parsed_features.items():
        meta = feat_lookup.get(feature, {})
        imp = meta.get("importance", 0)
        sw = meta.get("signed_weight", 0)
        contributions.append({
            "feature": feature,
            "name": meta.get("name", feature),
            "category": meta.get("category", "其他"),
            "meaning": meta.get("meaning", ""),
            "value": round(value, 6),
            "importance": round(imp, 4),
            "signed_weight": round(sw, 4),
            "direction": meta.get("direction", "未知"),
            "is_positive": sw > 0,  # 正向 = 提高风险
        })

    # 4. 补充全局 Top 特征（如果不足 5 个且有原始特征数据）
    if len(contributions) < 8 and feat_row is not None and not feat_row.empty:
        existing = {c["feature"] for c in contributions}
        for feature, meta in sorted(feat_lookup.items(), key=lambda x: -abs(x[1].get("signed_weight", 0))):
            if feature in existing:
                continue
            if feature not in feat_row.columns:
                continue
            val = feat_row[feature].iloc[0]
            if pd.isna(val) or abs(float(val)) < 1e-9:
                continue
            contributions.append({
                "feature": feature,
                "name": meta.get("name", feature),
                "category": meta.get("category", "其他"),
                "meaning": meta.get("meaning", ""),
                "value": round(float(val), 6),
                "importance": round(meta.get("importance", 0), 4),
                "signed_weight": round(meta.get("signed_weight", 0), 4),
                "direction": meta.get("direction", "未知"),
                "is_positive": meta.get("signed_weight", 0) > 0,
            })
            existing.add(feature)
            if len(contributions) >= 20:
                break

    # 按 signed_weight 绝对值降序排列
    contributions.sort(key=lambda x: -abs(x["signed_weight"]))
    return contributions


def query_related(account_id: int) -> List[Dict]:
    """查询关联账户。"""
    if _related.empty:
        return []
    subset = _related[_related["seed_account"] == account_id]
    return [
        {
            "related_account": int(r["related_account"]),
            "association_score": float(r["association_score"]),
            "hop_distance": int(r["hop_distance"]) if pd.notna(r.get("hop_distance")) else None,
            "direction": str(r.get("direction", "")),
            "tx_count": int(r["tx_count"]) if pd.notna(r.get("tx_count")) else 0,
            "total_amount": float(r["total_amount"]) if pd.notna(r.get("total_amount")) else 0,
            "related_recall_score": float(r["related_recall_score"]) if pd.notna(r.get("related_recall_score")) else 0,
            "related_precision_score": float(r["related_precision_score"]) if pd.notna(r.get("related_precision_score")) else 0,
        }
        for _, r in subset.sort_values("association_score", ascending=False).head(20).iterrows()
    ]


# ---------------------------------------------------------------------------
# HTTP 服务器
# ---------------------------------------------------------------------------


class RiskQueryHandler(BaseHTTPRequestHandler):
    """请求处理器：路由分发 + 静态页面 + JSON API。"""

    def log_message(self, format, *args):
        """简洁日志格式。"""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {args[0]}")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        params = parse_qs(parsed.query)

        try:
            if path == "/" or path == "/index.html":
                self._serve_html()
            elif path == "/api/account":
                self._api_account(params)
            elif path == "/api/accounts":
                self._api_autocomplete(params)
            elif path == "/api/distribution":
                self._api_distribution()
            elif path == "/api/top_related":
                self._api_related(params)
            elif path == "/api/summary":
                self._api_summary()
            else:
                self._send_json({"error": "Not Found"}, 404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)

    def _serve_html(self):
        html = HTML_TEMPLATE
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html.encode("utf-8"))))
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def _api_account(self, params):
        ids = params.get("id", [])
        if not ids:
            self._send_json({"error": "缺少 id 参数"}, 400)
            return
        try:
            account_id = int(ids[0])
        except ValueError:
            self._send_json({"error": "id 必须为整数"}, 400)
            return

        result = query_account(account_id)
        if result is None:
            self._send_json({"error": f"账户 {account_id} 不存在"}, 404)
        else:
            self._send_json(result)

    def _api_autocomplete(self, params):
        q = params.get("q", [""])[0]
        results = get_autocomplete(q, limit=20)
        self._send_json({"accounts": results})

    def _api_distribution(self):
        self._send_json(_distribution)

    def _api_related(self, params):
        ids = params.get("id", [])
        if not ids:
            self._send_json({"error": "缺少 id 参数"}, 400)
            return
        account_id = int(ids[0])
        related = query_related(account_id)
        self._send_json({"account_id": account_id, "related_accounts": related})

    def _api_summary(self):
        suspects = int((_accounts["label_raw"] == 1).sum())
        victims = int((_accounts["label_raw"] == 2).sum())
        self._send_json({
            "total_accounts": len(_accounts),
            "suspects": suspects,
            "victims": victims,
            "normal": len(_accounts) - suspects - victims,
            "high_risk_count": int((_accounts["recall_score"] >= 0.99).sum()),
            "risk_levels": _distribution,
        })

    def _send_json(self, data: Any, status: int = 200):
        body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


# ---------------------------------------------------------------------------
# HTML 模板
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>资金图谱反诈 — 账户风险查询</title>
<style>
  :root {
    --bg: #f0f2f5;
    --card-bg: #ffffff;
    --text: #1a1a2e;
    --text-secondary: #64748b;
    --border: #e2e8f0;
    --accent: #2563eb;
    --danger: #dc2626;
    --warning: #ea580c;
    --caution: #ca8a04;
    --safe: #16a34a;
    --positive: #ef4444;
    --negative: #3b82f6;
    --neutral: #6b7280;
    --shadow: 0 1px 3px rgba(0,0,0,.08), 0 1px 2px rgba(0,0,0,.06);
    --shadow-lg: 0 4px 12px rgba(0,0,0,.1);
    --radius: 12px;
    --radius-sm: 8px;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
      "Microsoft YaHei", "Hiragino Sans GB", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    min-height: 100vh;
  }

  /* 顶部导航 */
  .header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #fff;
    padding: 20px 32px;
    box-shadow: 0 2px 8px rgba(0,0,0,.15);
    position: sticky;
    top: 0;
    z-index: 100;
  }
  .header-inner {
    max-width: 1200px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
  }
  .header h1 { font-size: 1.4rem; font-weight: 700; letter-spacing: .02em; }
  .header .subtitle { font-size: .85rem; opacity: .7; margin-left: 8px; }

  /* 搜索栏 */
  .search-wrapper { position: relative; min-width: 320px; }
  .search-box {
    display: flex;
    background: rgba(255,255,255,.15);
    border-radius: 24px;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,.25);
    transition: all .2s;
  }
  .search-box:focus-within {
    background: rgba(255,255,255,.25);
    border-color: rgba(255,255,255,.5);
    box-shadow: 0 0 0 3px rgba(255,255,255,.1);
  }
  .search-box input {
    flex: 1;
    border: none;
    background: transparent;
    color: #fff;
    padding: 10px 18px;
    font-size: .95rem;
    outline: none;
    min-width: 180px;
  }
  .search-box input::placeholder { color: rgba(255,255,255,.5); }
  .search-box button {
    border: none;
    background: rgba(255,255,255,.2);
    color: #fff;
    padding: 10px 20px;
    cursor: pointer;
    font-size: .9rem;
    font-weight: 600;
    transition: background .2s;
  }
  .search-box button:hover { background: rgba(255,255,255,.35); }
  .search-dropdown {
    position: absolute;
    top: 100%;
    left: 0;
    right: 0;
    margin-top: 6px;
    background: var(--card-bg);
    border-radius: var(--radius-sm);
    box-shadow: var(--shadow-lg);
    max-height: 320px;
    overflow-y: auto;
    display: none;
    z-index: 200;
  }
  .search-dropdown.active { display: block; }
  .search-dropdown .item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    cursor: pointer;
    border-bottom: 1px solid var(--border);
    transition: background .15s;
    font-size: .9rem;
  }
  .search-dropdown .item:hover { background: #f1f5f9; }
  .search-dropdown .item .id { font-weight: 700; color: var(--accent); }
  .search-dropdown .item .meta { font-size: .8rem; color: var(--text-secondary); }
  .label-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: .75rem;
    font-weight: 600;
  }
  .label-badge.suspect { background: #fef2f2; color: var(--danger); }
  .label-badge.victim { background: #fffbeb; color: var(--caution); }
  .label-badge.normal { background: #f0fdf4; color: var(--safe); }

  /* 主布局 */
  .main { max-width: 1200px; margin: 0 auto; padding: 24px 20px 40px; }

  /* 状态卡片 */
  .state-card {
    background: var(--card-bg);
    border-radius: var(--radius);
    padding: 40px;
    text-align: center;
    box-shadow: var(--shadow);
    color: var(--text-secondary);
  }
  .state-card .icon { font-size: 3rem; margin-bottom: 16px; }
  .state-card p { font-size: 1.05rem; }

  /* 结果区域 */
  #results { display: none; }

  /* 卡片通用 */
  .card {
    background: var(--card-bg);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    margin-bottom: 20px;
    overflow: hidden;
  }
  .card-header {
    padding: 16px 24px;
    border-bottom: 1px solid var(--border);
    font-weight: 700;
    font-size: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .card-body { padding: 20px 24px; }

  /* 基本信息网格 */
  .info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 16px;
  }
  .info-item label {
    font-size: .78rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: .04em;
    margin-bottom: 4px;
    display: block;
  }
  .info-item .value { font-size: 1.1rem; font-weight: 600; }

  /* 风险评级卡片 */
  .risk-hero {
    display: flex;
    align-items: center;
    gap: 32px;
    flex-wrap: wrap;
  }
  .risk-badge {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: 140px;
    height: 140px;
    border-radius: 50%;
    color: #fff;
    font-weight: 800;
    box-shadow: 0 4px 16px rgba(0,0,0,.2);
    flex-shrink: 0;
  }
  .risk-badge .level { font-size: 1.4rem; }
  .risk-badge .score { font-size: 2rem; line-height: 1; margin: 4px 0; }
  .risk-scores { flex: 1; min-width: 250px; }
  .score-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
    font-size: .9rem;
  }
  .score-row:last-child { border-bottom: none; }
  .score-row .label { color: var(--text-secondary); }
  .score-row .value { font-weight: 700; font-variant-numeric: tabular-nums; }

  .rank-info {
    display: flex;
    gap: 24px;
    margin-top: 16px;
    flex-wrap: wrap;
  }
  .rank-chip {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 12px 18px;
    text-align: center;
    min-width: 100px;
  }
  .rank-chip .num { font-size: 1.5rem; font-weight: 800; color: var(--accent); }
  .rank-chip .desc { font-size: .78rem; color: var(--text-secondary); margin-top: 2px; }

  /* 模型分解柱状图 */
  .breakdown-bars { margin-top: 16px; }
  .bar-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 8px;
  }
  .bar-row .bar-label {
    width: 130px;
    font-size: .82rem;
    text-align: right;
    flex-shrink: 0;
    color: var(--text-secondary);
  }
  .bar-row .bar-track {
    flex: 1;
    height: 22px;
    background: #f1f5f9;
    border-radius: 11px;
    overflow: hidden;
  }
  .bar-row .bar-fill {
    height: 100%;
    border-radius: 11px;
    transition: width .4s ease;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 8px;
    font-size: .75rem;
    font-weight: 600;
    color: #fff;
  }
  .bar-fill.blue { background: linear-gradient(90deg, #3b82f6, #2563eb); }
  .bar-fill.green { background: linear-gradient(90deg, #10b981, #059669); }
  .bar-fill.purple { background: linear-gradient(90deg, #8b5cf6, #7c3aed); }
  .bar-fill.orange { background: linear-gradient(90deg, #f97316, #ea580c); }
  .bar-fill.red { background: linear-gradient(90deg, #ef4444, #dc2626); }
  .bar-fill.teal { background: linear-gradient(90deg, #14b8a6, #0d9488); }
  .bar-fill.slate { background: linear-gradient(90deg, #64748b, #475569); }

  /* 特征贡献 */
  .category-filters {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 20px;
  }
  .cat-btn {
    border: 1px solid var(--border);
    background: var(--card-bg);
    padding: 5px 14px;
    border-radius: 16px;
    font-size: .8rem;
    cursor: pointer;
    transition: all .2s;
    white-space: nowrap;
  }
  .cat-btn:hover { border-color: var(--accent); color: var(--accent); }
  .cat-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .contrib-group { margin-bottom: 20px; }
  .contrib-group-title {
    font-size: .9rem;
    font-weight: 700;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .contrib-item {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 7px 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: .85rem;
  }
  .contrib-item .c-name {
    width: 140px;
    flex-shrink: 0;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .contrib-item .c-cat {
    font-size: .7rem;
    padding: 2px 8px;
    border-radius: 10px;
    background: #f1f5f9;
    color: var(--text-secondary);
    flex-shrink: 0;
  }
  .contrib-item .bar-track {
    flex: 1;
    height: 16px;
    background: #f1f5f9;
    border-radius: 8px;
    overflow: hidden;
    min-width: 60px;
  }
  .contrib-item .bar-fill {
    height: 100%;
    border-radius: 8px;
    transition: width .3s ease;
  }
  .bar-fill.pos { background: linear-gradient(90deg, #fca5a5, #ef4444); }
  .bar-fill.neg { background: linear-gradient(90deg, #93c5fd, #3b82f6); }
  .contrib-item .c-val {
    width: 90px;
    text-align: right;
    font-size: .8rem;
    font-family: "Consolas", "JetBrains Mono", monospace;
    flex-shrink: 0;
  }
  .contrib-item .c-dir {
    width: 110px;
    text-align: right;
    font-size: .78rem;
    flex-shrink: 0;
  }
  .contrib-item .c-dir.pos-dir { color: var(--positive); }
  .contrib-item .c-dir.neg-dir { color: var(--negative); }

  /* 分布图 */
  .distribution-container {
    display: flex;
    flex-wrap: wrap;
    gap: 24px;
  }
  .dist-panel { flex: 1; min-width: 280px; }
  .dist-panel h4 { font-size: .9rem; margin-bottom: 12px; color: var(--text-secondary); }

  /* 资金流模式标签 */
  .pattern-tags { display: flex; flex-wrap: wrap; gap: 10px; }
  .pattern-tag {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 8px 18px;
    border-radius: 20px;
    font-size: .85rem;
    font-weight: 600;
    border: 1px solid var(--border);
  }
  .pattern-tag.hit { background: #fef2f2; color: var(--danger); border-color: #fecaca; }
  .pattern-tag.miss { background: #f8fafc; color: var(--text-secondary); border-color: var(--border); }

  /* 关联账户表格 */
  .rel-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
  .rel-table th {
    text-align: left;
    padding: 10px 12px;
    border-bottom: 2px solid var(--border);
    font-size: .78rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: .03em;
    white-space: nowrap;
  }
  .rel-table td {
    padding: 9px 12px;
    border-bottom: 1px solid #f1f5f9;
    white-space: nowrap;
  }
  .rel-table tr:hover td { background: #f8fafc; }
  .rel-table .clickable { color: var(--accent); cursor: pointer; font-weight: 600; }
  .rel-table .clickable:hover { text-decoration: underline; }

  /* 响应式 */
  @media (max-width: 768px) {
    .header-inner { flex-direction: column; align-items: stretch; }
    .search-wrapper { min-width: 0; }
    .risk-hero { flex-direction: column; align-items: center; text-align: center; }
    .info-grid { grid-template-columns: repeat(2, 1fr); }
    .rank-info { justify-content: center; }
  }
</style>
</head>
<body>

<div class="header">
  <div class="header-inner">
    <div>
      <h1>🔍 资金图谱反诈 <span class="subtitle">账户风险查询系统</span></h1>
    </div>
    <div class="search-wrapper">
      <div class="search-box">
        <input type="text" id="searchInput" placeholder="输入账户 ID 查询..." autocomplete="off" autofocus>
        <button onclick="doSearch()">查询</button>
      </div>
      <div class="search-dropdown" id="searchDropdown"></div>
    </div>
  </div>
</div>

<div class="main">
  <!-- 初始状态 -->
  <div class="state-card" id="stateEmpty">
    <div class="icon">📊</div>
    <p>在上方输入账户 ID 开始查询<br><span style="font-size:.85rem;color:#94a3b8">支持模糊搜索，如输入 "72" 查找包含 72 的账户</span></p>
  </div>

  <!-- 加载状态 -->
  <div class="state-card" id="stateLoading" style="display:none">
    <div class="icon">⏳</div>
    <p>查询中...</p>
  </div>

  <!-- 错误状态 -->
  <div class="state-card" id="stateError" style="display:none">
    <div class="icon">⚠️</div>
    <p id="errorMsg"></p>
  </div>

  <!-- 结果 -->
  <div id="results"></div>
</div>

<script>
// ===== 状态 =====
let currentData = null;
let currentAccountId = null;

// ===== 搜索 =====
const searchInput = document.getElementById('searchInput');
const searchDropdown = document.getElementById('searchDropdown');
let searchTimer = null;

searchInput.addEventListener('input', function() {
  clearTimeout(searchTimer);
  const q = this.value.trim();
  if (!q && document.activeElement === searchInput) {
    // 空输入时显示 Top 账户
    fetchAutocomplete('');
    return;
  }
  searchTimer = setTimeout(() => fetchAutocomplete(q), 250);
});

searchInput.addEventListener('focus', function() {
  if (searchDropdown.children.length > 0) {
    searchDropdown.classList.add('active');
  } else {
    fetchAutocomplete(this.value.trim());
  }
});

searchInput.addEventListener('keydown', function(e) {
  if (e.key === 'Enter') {
    const q = this.value.trim();
    if (q) queryAccount(parseInt(q, 10));
    searchDropdown.classList.remove('active');
  }
  if (e.key === 'Escape') {
    searchDropdown.classList.remove('active');
  }
});

document.addEventListener('click', function(e) {
  if (!e.target.closest('.search-wrapper')) {
    searchDropdown.classList.remove('active');
  }
});

function fetchAutocomplete(q) {
  fetch('/api/accounts?q=' + encodeURIComponent(q))
    .then(r => r.json())
    .then(data => {
      searchDropdown.innerHTML = '';
      if (data.accounts && data.accounts.length > 0) {
        data.accounts.forEach(acc => {
          const div = document.createElement('div');
          div.className = 'item';
          div.innerHTML = `
            <span><span class="id">${acc.account_id}</span>
              <span class="label-badge ${acc.label === '嫌疑人' ? 'suspect' : acc.label === '受害人' ? 'victim' : 'normal'}">${acc.label}</span>
            </span>
            <span class="meta">#${acc.rank} · 风险 ${acc.risk_score.toFixed(4)}</span>`;
          div.addEventListener('click', () => {
            queryAccount(acc.account_id);
            searchDropdown.classList.remove('active');
          });
          searchDropdown.appendChild(div);
        });
        searchDropdown.classList.add('active');
      } else {
        searchDropdown.classList.remove('active');
      }
    });
}

function doSearch() {
  const q = searchInput.value.trim();
  if (q) {
    queryAccount(parseInt(q, 10));
    searchDropdown.classList.remove('active');
  }
}

// ===== 主查询 =====
function queryAccount(id) {
  if (isNaN(id)) return;
  currentAccountId = id;
  searchInput.value = id;
  showState('loading');

  fetch('/api/account?id=' + id)
    .then(r => {
      if (!r.ok) throw new Error(r.status === 404 ? `账户 ${id} 不存在` : '查询失败');
      return r.json();
    })
    .then(data => {
      currentData = data;
      renderResults(data);
      hideAllStates();
      document.getElementById('results').style.display = 'block';
      // 同时加载关联账户
      fetchRelated(id);
    })
    .catch(err => {
      showError(err.message);
    });
}

function fetchRelated(id) {
  fetch('/api/top_related?id=' + id)
    .then(r => r.json())
    .then(data => {
      if (data.related_accounts && data.related_accounts.length > 0) {
        renderRelatedTable(data.related_accounts);
      }
    });
}

function showState(name) {
  hideAllStates();
  const el = { empty: 'stateEmpty', loading: 'stateLoading', error: 'stateError' }[name];
  if (el) document.getElementById(el).style.display = '';
  if (name !== 'loading') document.getElementById('results').style.display = 'none';
}

function hideAllStates() {
  ['stateEmpty', 'stateLoading', 'stateError'].forEach(id => {
    document.getElementById(id).style.display = 'none';
  });
}

function showError(msg) {
  hideAllStates();
  document.getElementById('errorMsg').textContent = msg;
  document.getElementById('stateError').style.display = '';
  document.getElementById('results').style.display = 'none';
}

// ===== 渲染 =====
function renderResults(d) {
  const html = renderBasicInfo(d.basic_info) +
    renderRiskCard(d) +
    renderDistributionCard(d) +
    renderFeatureContributions(d.feature_contributions) +
    renderFundFlow(d.fund_flow_patterns) +
    '<div class="card" id="relatedCard">' +
    '<div class="card-header">🔗 关联账户</div>' +
    '<div class="card-body"><p style="color:var(--text-secondary);font-size:.85rem">加载中...</p></div>' +
    '</div>';
  document.getElementById('results').innerHTML = html;
}

function renderBasicInfo(b) {
  return `
  <div class="card">
    <div class="card-header">📋 基本信息</div>
    <div class="card-body">
      <div class="info-grid">
        <div class="info-item">
          <label>账户 ID</label>
          <div class="value">${b.account_id}</div>
        </div>
        <div class="info-item">
          <label>风险标签</label>
          <div class="value">
            <span class="label-badge ${b.label_text === '嫌疑人' ? 'suspect' : b.label_text === '受害人' ? 'victim' : 'normal'}">${b.label_text}</span>
          </div>
        </div>
        <div class="info-item">
          <label>开户时长</label>
          <div class="value">${b.account_age_months.toFixed(1)} 个月</div>
        </div>
        <div class="info-item">
          <label>地区代码</label>
          <div class="value">${b.region_code}</div>
        </div>
        <div class="info-item">
          <label>客户类型</label>
          <div class="value">${b.customer_type} ${b.is_corporate ? '（对公）' : '（对私）'}</div>
        </div>
        <div class="info-item">
          <label>交易度数</label>
          <div class="value">${b.total_degree} ${b.is_no_trade ? '（无交易）' : ''}</div>
        </div>
      </div>
    </div>
  </div>`;
}

function renderRiskCard(d) {
  const r = d.risk_assessment;
  const bd = d.model_breakdown;
  const dp = d.distribution_percentiles;

  const barColors = ['blue', 'green', 'purple', 'orange', 'red', 'teal', 'slate'];
  const models = [
    { label: 'Stacking 融合', value: bd.precision_score, color: 'blue' },
    { label: 'Logistic', value: bd.p_logistic, color: 'green' },
    { label: 'RandomForest', value: bd.p_random_forest, color: 'purple' },
    { label: 'HistGradientBoost', value: bd.p_hist_gradient_boosting, color: 'orange' },
    { label: 'XGBoost', value: bd.p_xgboost, color: 'red' },
    { label: 'GraphSAGE', value: bd.p_graphsage, color: 'teal' },
    { label: 'Static Recall', value: bd.static_recall_score, color: 'slate' },
    { label: 'Graph Recall', value: bd.graph_recall_score, color: 'blue' },
  ].filter(m => m.value != null && !isNaN(m.value));

  return `
  <div class="card">
    <div class="card-header">🎯 风险评估</div>
    <div class="card-body">
      <div class="risk-hero">
        <div class="risk-badge" style="background:${r.risk_color}">
          <div class="level">${r.risk_level}</div>
          <div class="score">${r.recall_score.toFixed(4)}</div>
        </div>
        <div class="risk-scores">
          <div class="score-row">
            <span class="label">Recall 融合分</span>
            <span class="value">${r.recall_score.toFixed(6)}</span>
          </div>
          <div class="score-row">
            <span class="label">Precision 融合分</span>
            <span class="value">${r.precision_score.toFixed(6)}</span>
          </div>
          <div class="score-row">
            <span class="label">GraphSAGE 分</span>
            <span class="value">${(bd.p_graphsage || 0).toFixed(6)}</span>
          </div>
          <div class="score-row">
            <span class="label">受害人概率</span>
            <span class="value">${(bd.victim_probability || 0).toFixed(6)}</span>
          </div>
          <div class="score-row">
            <span class="label">嫌疑人 vs 受害人差异分</span>
            <span class="value">${((bd.multiclass_suspect_probability || 0) - 0.35 * (bd.victim_probability || 0)).toFixed(6)}</span>
          </div>
        </div>
      </div>

      <div class="rank-info" style="margin-top:20px">
        <div class="rank-chip">
          <div class="num">Top ${r.risk_rank}</div>
          <div class="desc">风险排名 / ${r.total_accounts} 账户</div>
        </div>
        <div class="rank-chip">
          <div class="num">${r.rank_pct}%</div>
          <div class="desc">排名百分比</div>
        </div>
        <div class="rank-chip">
          <div class="num">${dp.recall_percentile}%</div>
          <div class="desc">Recall 分位数</div>
        </div>
        <div class="rank-chip">
          <div class="num">${dp.precision_percentile}%</div>
          <div class="desc">Precision 分位数</div>
        </div>
      </div>

      <div class="breakdown-bars" style="margin-top:20px">
        <h4 style="font-size:.9rem;margin-bottom:12px;color:var(--text-secondary)">各子模型得分</h4>
        ${models.map(m => `
        <div class="bar-row">
          <div class="bar-label">${m.label}</div>
          <div class="bar-track">
            <div class="bar-fill ${m.color}" style="width:${(m.value*100).toFixed(1)}%">${(m.value*100).toFixed(1)}%</div>
          </div>
        </div>`).join('')}
      </div>
    </div>
  </div>`;
}

function renderDistributionCard(d) {
  return `
  <div class="card">
    <div class="card-header">📈 全局风险分布</div>
    <div class="card-body">
      <div class="distribution-container">
        <div class="dist-panel">
          <h4>Recall Score 分布</h4>
          <div id="distChart"></div>
          <div style="display:flex;justify-content:space-between;font-size:.78rem;color:var(--text-secondary);margin-top:4px">
            <span>${d.distribution_percentiles.recall_percentile}% 分位</span>
            <span>当前: ${d.risk_assessment.recall_score.toFixed(4)}</span>
          </div>
        </div>
        <div class="dist-panel">
          <h4>风险等级说明</h4>
          <div style="font-size:.85rem;line-height:2">
            <div>🔴 极高风险: recall ≥ 0.99 — 约 55 个账户 (含 51 嫌疑人)</div>
            <div>🟠 高风险: recall ≥ 0.70 — 约 101 个账户</div>
            <div>🟡 中风险: recall ≥ 0.30 — 约 619 个账户</div>
            <div>🟢 低风险: recall &lt; 0.30 — 约 10,312 个账户 (93%)</div>
          </div>
        </div>
      </div>
    </div>
  </div>`;
}

function renderFeatureContributions(contribs) {
  if (!contribs || contribs.length === 0) {
    return '<div class="card"><div class="card-header">📊 风险来源分析</div><div class="card-body"><p style="color:var(--text-secondary)">暂无特征贡献数据</p></div></div>';
  }

  // 按类别分组
  const groups = {};
  const categories = new Set();
  contribs.forEach(c => {
    const cat = c.category || '其他';
    categories.add(cat);
    if (!groups[cat]) groups[cat] = [];
    groups[cat].push(c);
  });

  const catList = ['全部', ...Array.from(categories).sort()];

  // 分开正向和负向
  const positive = contribs.filter(c => c.is_positive);
  const negative = contribs.filter(c => !c.is_positive);

  // 最大绝对值（用于归一化条宽度）
  const maxAbs = Math.max(
    ...contribs.map(c => Math.abs(c.signed_weight)),
    0.001
  );

  return `
  <div class="card" id="featureCard">
    <div class="card-header">📊 风险来源分析 — 特征贡献</div>
    <div class="card-body">
      <div class="category-filters">
        ${catList.map(cat => `<button class="cat-btn${cat === '全部' ? ' active' : ''}" onclick="filterCategory('${cat}')">${cat}</button>`).join('')}
      </div>

      <div class="contrib-group" id="positiveGroup">
        <div class="contrib-group-title"><span style="color:var(--positive)">▲</span> 正向贡献特征（提高风险分）</div>
        ${positive.length === 0 ? '<p style="color:var(--text-secondary);font-size:.85rem;margin-bottom:12px">无正向贡献特征</p>' : ''}
        ${positive.map(c => renderContribItem(c, maxAbs)).join('')}
      </div>

      <div class="contrib-group" id="negativeGroup">
        <div class="contrib-group-title"><span style="color:var(--negative)">▼</span> 负向贡献特征（降低风险分）</div>
        ${negative.length === 0 ? '<p style="color:var(--text-secondary);font-size:.85rem;margin-bottom:12px">无负向贡献特征</p>' : ''}
        ${negative.map(c => renderContribItem(c, maxAbs)).join('')}
      </div>
    </div>
  </div>
  <script>
    // 保存特征数据供筛选使用
    window._featureData = ${JSON.stringify(contribs)};
    window._maxAbs = ${maxAbs};
  <\/script>`;
}

function renderContribItem(c, maxAbs) {
  const barWidth = Math.max(4, (Math.abs(c.signed_weight) / maxAbs * 100));
  return `
  <div class="contrib-item" data-category="${c.category || '其他'}">
    <div class="c-name" title="${c.meaning || c.feature}">${c.name}</div>
    <div class="c-cat">${c.category || '其他'}</div>
    <div class="bar-track">
      <div class="bar-fill ${c.is_positive ? 'pos' : 'neg'}" style="width:${barWidth.toFixed(0)}%"></div>
    </div>
    <div class="c-val">${c.value.toFixed(4)}</div>
    <div class="c-dir ${c.is_positive ? 'pos-dir' : 'neg-dir'}">${c.direction}</div>
  </div>`;
}

function filterCategory(cat) {
  // 更新按钮状态
  document.querySelectorAll('.cat-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.cat-btn').forEach(b => {
    if (b.textContent === cat) b.classList.add('active');
  });

  // 筛选
  const items = document.querySelectorAll('.contrib-item');
  items.forEach(item => {
    if (cat === '全部' || item.dataset.category === cat) {
      item.style.display = '';
    } else {
      item.style.display = 'none';
    }
  });

  // 更新组标题可见性
  updateGroupVisibility();
}

function updateGroupVisibility() {
  const posGroup = document.getElementById('positiveGroup');
  const negGroup = document.getElementById('negativeGroup');
  if (!posGroup || !negGroup) return;

  const posVisible = posGroup.querySelectorAll('.contrib-item[style*="display: none"], .contrib-item[style=""]').length;
  const negVisible = negGroup.querySelectorAll('.contrib-item[style*="display: none"], .contrib-item[style=""]').length;

  // 简化：检查每个组是否有可见项
  let posHas = false, negHas = false;
  posGroup.querySelectorAll('.contrib-item').forEach(i => {
    if (i.style.display !== 'none') posHas = true;
  });
  negGroup.querySelectorAll('.contrib-item').forEach(i => {
    if (i.style.display !== 'none') negHas = true;
  });

  posGroup.style.display = posHas ? '' : 'none';
  negGroup.style.display = negHas ? '' : 'none';
}

function renderFundFlow(p) {
  const tags = [
    { key: 'is_fund_aggregation', label: '资金汇聚', icon: '📥' },
    { key: 'is_fund_dispersion', label: '资金分散', icon: '📤' },
    { key: 'is_fast_turnover', label: '快进快出', icon: '⚡' },
    { key: 'is_multi_hop_candidate', label: '多跳候选', icon: '🔀' },
  ];
  return `
  <div class="card">
    <div class="card-header">💰 资金流模式</div>
    <div class="card-body">
      <div class="pattern-tags">
        ${tags.map(t => {
          const hit = p[t.key] === 1;
          return `<div class="pattern-tag ${hit ? 'hit' : 'miss'}">
            ${t.icon} ${t.label}: ${hit ? '命中' : '未命中'}
          </div>`;
        }).join('')}
      </div>
      <div style="margin-top:12px;font-size:.85rem;color:var(--text-secondary)">
        模式证据: ${p.evidence || '无'}
      </div>
    </div>
  </div>`;
}

function renderRelatedTable(related) {
  const card = document.getElementById('relatedCard');
  if (!card) return;

  card.innerHTML = `
    <div class="card-header">🔗 关联账户 (Top ${related.length})</div>
    <div class="card-body" style="overflow-x:auto">
      <table class="rel-table">
        <thead><tr>
          <th>关联账户</th><th>关联分数</th><th>跳数</th><th>方向</th>
          <th>交易次数</th><th>交易金额</th><th>Recall 分</th><th>Precision 分</th>
        </tr></thead>
        <tbody>
          ${related.map(r => `
          <tr>
            <td><span class="clickable" onclick="queryAccount(${r.related_account})">${r.related_account}</span></td>
            <td>${r.association_score.toFixed(4)}</td>
            <td>${r.hop_distance ?? '-'}</td>
            <td>${r.direction}</td>
            <td>${r.tx_count}</td>
            <td>${r.total_amount.toFixed(2)}</td>
            <td>${r.related_recall_score.toFixed(4)}</td>
            <td>${r.related_precision_score.toFixed(4)}</td>
          </tr>`).join('')}
        </tbody>
      </table>
    </div>`;
}

// ===== 初始加载 =====
// 页面加载时显示 Top 账户
fetch('/api/summary')
  .then(r => r.json())
  .then(s => {
    if (s.total_accounts) {
      document.getElementById('stateEmpty').innerHTML = `
        <div class="icon">📊</div>
        <p>已加载 <strong>${s.total_accounts.toLocaleString()}</strong> 个账户
        （<span style="color:var(--danger)">${s.suspects} 嫌疑人</span>，
        <span style="color:var(--caution)">${s.victims} 受害人</span>）</p>
        <p style="font-size:.85rem;color:#94a3b8;margin-top:8px">
          在上方输入账户 ID 开始查询 · 支持模糊搜索</p>`;
    }
  });
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="个体账户风险查询服务器")
    parser.add_argument("--port", type=int, default=8080, help="HTTP 服务端口（默认 8080）")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="数据目录路径")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    return parser.parse_args()


def main() -> None:
    _setup_console()
    args = parse_args()
    data_dir: Path = args.data_dir
    if not data_dir.exists():
        print(f"错误：数据目录不存在: {data_dir}")
        sys.exit(1)

    load_all_data(data_dir)

    server = HTTPServer(("127.0.0.1", args.port), RiskQueryHandler)
    url = f"http://localhost:{args.port}"
    print(f"\n{'='*50}")
    print(f"  账户风险查询服务器已启动")
    print(f"  地址: {url}")
    print(f"  按 Ctrl+C 停止服务")
    print(f"{'='*50}\n")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")
        server.shutdown()


if __name__ == "__main__":
    main()
