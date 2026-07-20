from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "outputs" / "final_label_clean_20260709"
OUT_DIR = ROOT / "outputs" / "feature_dictionary_document"
OUT_DOCX = OUT_DIR / "特征贡献表字段说明.docx"


FEATURE_META = {
    "region_frequency": ("地区出现频率", "静态属性", "账户所属地区在全体账户中的出现比例，用于反映地区分布是否常见。"),
    "is_corporate": ("是否对公客户", "静态属性", "客户类型是否为对公账户，用于区分企业账户和个人账户风险形态。"),
    "account_age_months": ("开户时长（月）", "静态属性", "账户开户至样本观察期的月数，反映账户生命周期长短。"),
    "region_code_num": ("地区编码数值", "静态属性", "地区代码的数值化表示，供模型捕捉地区差异。"),
    "has_transactions": ("是否有交易", "交易活跃度", "账户在交易边表中是否出现过交易记录。"),
    "is_no_trade_account": ("是否无交易账户", "交易活跃度", "账户是否完全没有交易记录，用于识别静态画像可疑但图谱孤立的账户。"),
    "is_low_trade_account": ("是否少交易账户", "交易活跃度", "账户是否交易很少，当前口径为总交易度数大于0且不超过6。"),
    "total_degree": ("总交易度数", "图结构", "账户入度与出度之和，反映账户在资金图中的连接活跃程度。"),
    "unique_counterparties": ("唯一交易对手数", "交易对手", "账户收付款涉及的去重交易对手数量。"),
    "net_in_amount": ("净流入金额", "交易金额", "入账总金额减去出账总金额，用于判断资金净流向。"),
    "in_out_amount_ratio": ("入出金额比", "交易金额", "入账金额与出账金额的比例，反映收支结构。"),
    "out_in_count_ratio": ("出入笔数比", "交易频次", "出账笔数与入账笔数的比例，反映交易方向偏好。"),
    "burst_count": ("最大单日交易笔数", "时间行为", "入账或出账方向上的最大单日交易笔数，反映短期爆发。"),
    "burst_amount": ("最大单日交易金额", "时间行为", "入账或出账方向上的最大单日金额，反映短期资金爆发。"),
    "neighbor_suspect_ratio": ("邻居嫌疑人比例", "图邻居风险", "直接交易邻居中已知嫌疑人比例的综合值，表示邻域风险暴露。"),
    "neighbor_victim_ratio": ("邻居受害人比例", "图邻居风险", "直接交易邻居中已知受害人比例的综合值，表示与受害人相关的交易暴露。"),
    "active_months": ("活跃月份数", "时间行为", "账户入账或出账方向上的最大活跃月份数。"),
    "recent_tx_count": ("近期交易笔数", "时间行为", "观察期后25%时间窗口内的入账和出账交易笔数之和。"),
    "recent_amount": ("近期交易金额", "时间行为", "观察期后25%时间窗口内的入账和出账金额之和。"),
    "activity_span_days": ("交易活跃跨度天数", "时间行为", "账户最早交易到最晚交易之间的最大天数跨度。"),
    "min_recency_days": ("最近交易距期末天数", "时间行为", "账户最近一次入账或出账距离观察期结束的天数，数值越小表示越近期活跃。"),
    "max_count_growth": ("最大交易笔数增长率", "时间行为", "入账或出账方向上末月交易笔数相对首月交易笔数的最大增长倍数。"),
    "max_amount_growth": ("最大交易金额增长率", "时间行为", "入账或出账方向上末月交易金额相对首月交易金额的最大增长倍数。"),
    "pagerank": ("PageRank 中心性", "图结构", "账户在有向资金图中的结构重要性，反映被资金流指向的中心程度。"),
    "weighted_pagerank": ("加权 PageRank 中心性", "图结构", "考虑交易金额权重后的 PageRank，反映高金额资金流中的结构重要性。"),
    "component_size": ("连通分量规模", "图结构", "账户所在弱连通分量的账户数量。"),
    "component_other_size": ("连通分量其他节点数", "图结构", "账户所在连通分量中除自身外的其他账户数量。"),
    "component_suspect_ratio": ("连通分量嫌疑人比例", "图邻居风险", "账户所在连通分量中其他账户的已知嫌疑人比例。"),
    "component_victim_ratio": ("连通分量受害人比例", "图邻居风险", "账户所在连通分量中其他账户的已知受害人比例。"),
    "fast_transfer_count": ("快进快出次数", "异常行为", "入账后24小时内匹配到出账的次数。"),
    "fast_transfer_ratio": ("快进快出比例", "异常行为", "快进快出次数占入账交易次数的比例。"),
    "fast_transfer_amount_ratio": ("快进快出金额比例", "异常行为", "疑似快进快出金额占总入账金额的比例。"),
}


def direction_name(prefix: str) -> str:
    return {"in": "入账", "out": "出账"}.get(prefix, prefix)


def describe_feature(feature: str) -> tuple[str, str, str]:
    if feature in FEATURE_META:
        return FEATURE_META[feature]

    for prefix in ["in", "out"]:
        if feature.startswith(prefix + "_"):
            cn_dir = direction_name(prefix)
            rest = feature[len(prefix) + 1 :]
            patterns = {
                "tx_count": ("交易笔数", "交易频次", f"{cn_dir}方向的交易笔数。"),
                "amount_sum": ("总金额", "交易金额", f"{cn_dir}方向的交易金额合计。"),
                "amount_mean": ("平均金额", "交易金额", f"{cn_dir}方向的单笔平均交易金额。"),
                "amount_median": ("金额中位数", "交易金额", f"{cn_dir}方向的单笔交易金额中位数。"),
                "amount_max": ("最大金额", "交易金额", f"{cn_dir}方向的最大单笔交易金额。"),
                "amount_std": ("金额标准差", "交易金额", f"{cn_dir}方向的交易金额波动程度。"),
                "unique_counterparties": ("唯一交易对手数", "交易对手", f"{cn_dir}方向涉及的去重交易对手数量。"),
                "max_daily_count": ("最大单日笔数", "时间行为", f"{cn_dir}方向单日最高交易笔数。"),
                "mean_daily_count": ("平均日交易笔数", "时间行为", f"{cn_dir}方向按活跃日统计的平均交易笔数。"),
                "max_daily_amount": ("最大单日金额", "时间行为", f"{cn_dir}方向单日最高交易金额。"),
                "small_split_count": ("小额拆分次数", "异常行为", f"{cn_dir}方向小额交易笔数。"),
                "small_split_ratio": ("小额拆分比例", "异常行为", f"{cn_dir}方向小额交易笔数占比。"),
                "small_count": ("小额交易次数", "异常行为", f"{cn_dir}方向小额交易笔数。"),
                "small_ratio": ("小额交易比例", "异常行为", f"{cn_dir}方向小额交易笔数占比。"),
                "large_count": ("大额交易次数", "异常行为", f"{cn_dir}方向大额交易笔数。"),
                "large_ratio": ("大额交易比例", "异常行为", f"{cn_dir}方向大额交易笔数占比。"),
                "large_concentrated_count": ("大额集中次数", "异常行为", f"{cn_dir}方向大额集中交易笔数。"),
                "large_concentrated_ratio": ("大额集中比例", "异常行为", f"{cn_dir}方向大额集中交易笔数占比。"),
                "active_months": ("活跃月份数", "时间行为", f"{cn_dir}方向发生交易的月份数量。"),
                "active_half_months": ("活跃半月窗口数", "时间行为", f"{cn_dir}方向发生交易的半月时间窗口数量。"),
                "recent_count": ("近期交易笔数", "时间行为", f"{cn_dir}方向在观察期后25%时间窗口内的交易笔数。"),
                "recent_amount": ("近期交易金额", "时间行为", f"{cn_dir}方向在观察期后25%时间窗口内的交易金额。"),
                "activity_span_days": ("活跃跨度天数", "时间行为", f"{cn_dir}方向最早交易到最晚交易之间的天数跨度。"),
                "recency_days": ("距期末最近天数", "时间行为", f"{cn_dir}方向最近一次交易距离观察期结束的天数。"),
                "count_growth": ("交易笔数增长率", "时间行为", f"{cn_dir}方向末月交易笔数相对首月交易笔数的增长倍数。"),
                "amount_growth": ("交易金额增长率", "时间行为", f"{cn_dir}方向末月交易金额相对首月交易金额的增长倍数。"),
                "first_month_count": ("首月交易笔数", "时间行为", f"{cn_dir}方向观察期首个活跃月份的交易笔数。"),
                "last_month_count": ("末月交易笔数", "时间行为", f"{cn_dir}方向观察期最后活跃月份的交易笔数。"),
                "first_month_amount": ("首月交易金额", "时间行为", f"{cn_dir}方向观察期首个活跃月份的交易金额。"),
                "last_month_amount": ("末月交易金额", "时间行为", f"{cn_dir}方向观察期最后活跃月份的交易金额。"),
                "neighbor_suspect_ratio": ("邻居嫌疑人比例", "图邻居风险", f"{cn_dir}方向交易对手中的已知嫌疑人比例。"),
                "neighbor_victim_ratio": ("邻居受害人比例", "图邻居风险", f"{cn_dir}方向交易对手中的已知受害人比例。"),
            }
            if rest in patterns:
                cn, category, meaning = patterns[rest]
                return f"{cn_dir}{cn}", category, meaning

    if feature.startswith("hop"):
        hop = feature[3]
        if feature.endswith("_neighbor_count"):
            return f"{hop}跳邻居数量", "图结构", f"距离当前账户 {hop} 跳范围内新增邻居账户数量。"
        if feature.endswith("_suspect_ratio"):
            return f"{hop}跳嫌疑人比例", "图邻居风险", f"距离当前账户 {hop} 跳范围内已知嫌疑人账户比例。"
        if feature.endswith("_victim_ratio"):
            return f"{hop}跳受害人比例", "图邻居风险", f"距离当前账户 {hop} 跳范围内已知受害人账户比例。"

    return feature, "其他特征", "由账户、交易或图结构派生的模型输入特征。"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=100, bottom=80, end=100) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for key, value in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tc_mar.find(qn(f"w:{key}"))
        if node is None:
            node = OxmlElement(f"w:{key}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_table(doc: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, header in enumerate(headers):
        hdr[i].text = str(header)
        set_cell_shading(hdr[i], "F2F4F7")
        set_cell_margins(hdr[i])
        for p in hdr[i].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cells[i])
    doc.add_paragraph()


def configure_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    section.orientation = 1
    section.page_width = Inches(11)
    section.page_height = Inches(8.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    normal.font.size = Pt(9)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.05

    for name, size, color in [("Heading 1", 15, "2E74B5"), ("Heading 2", 12, "1F4D78")]:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(6)


def build_document() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULT_DIR / "feature_importance.csv")
    meta = df["feature"].map(describe_feature)
    df["中文名"] = [item[0] for item in meta]
    df["类别"] = [item[1] for item in meta]
    df["含义"] = [item[2] for item in meta]
    df["贡献方向"] = df["signed_weight"].map(lambda x: "正向提高风险分" if x > 0 else "负向降低风险分" if x < 0 else "方向近似中性")
    df["importance"] = df["importance"].map(lambda x: f"{x:.6f}")
    df["signed_weight"] = df["signed_weight"].map(lambda x: f"{x:.6f}")

    doc = Document()
    configure_doc(doc)
    header = doc.sections[0].header.paragraphs[0]
    header.text = "特征贡献表字段说明"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("特征贡献表字段说明")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(11, 37, 69)
    doc.add_paragraph("本文档基于当前 GraphSAGE 版模型输出的 feature_importance.csv 生成，说明特征贡献表中每个字段的英文名称、对应中文名、业务含义、重要性和贡献方向。")

    category_counts = df["类别"].value_counts().reset_index()
    category_counts.columns = ["特征类别", "数量"]
    add_table(doc, ["特征类别", "数量"], category_counts.values.tolist())

    doc.add_heading("一、字段说明总表", level=1)
    rows = df[["feature", "中文名", "类别", "含义", "importance", "signed_weight", "贡献方向"]].values.tolist()
    add_table(doc, ["特征字段名", "中文名", "类别", "含义", "重要性", "方向权重", "贡献方向"], rows)

    doc.add_heading("二、如何理解重要性和方向权重", level=1)
    doc.add_paragraph("importance 表示该特征在模型中的综合贡献强度，数值越大，说明模型越依赖该特征进行排序判断。")
    doc.add_paragraph("signed_weight 表示方向性参考：大于0 通常表示该特征取值升高会提高风险分，小于0 通常表示该特征取值升高会降低风险分。由于最终模型包含树模型和 Stacking 融合，该方向不是单一线性因果关系，只适合作为解释参考。")

    doc.save(OUT_DOCX)
    df.to_csv(OUT_DIR / "特征贡献表字段说明.csv", index=False, encoding="utf-8-sig")
    print(OUT_DOCX)


if __name__ == "__main__":
    build_document()
