from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "outputs" / "final_label_clean_20260709"
OUT_DIR = ROOT / "outputs" / "model_explanation_document"
OUT_DOCX = OUT_DIR / "资金图谱反诈模型说明文档.docx"
FRAMEWORK_PNG = OUT_DIR / "资金图谱反诈模型总框架图.png"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def rounded_rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str, outline: str = "#8AA4BD") -> None:
    draw.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=2)


def multiline_center(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    lines: Iterable[str],
    font: ImageFont.FreeTypeFont,
    fill: str = "#0B2545",
    spacing: int = 8,
) -> None:
    lines = list(lines)
    heights = [draw.textbbox((0, 0), line, font=font)[3] - draw.textbbox((0, 0), line, font=font)[1] for line in lines]
    total_h = sum(heights) + spacing * (len(lines) - 1)
    y = box[1] + ((box[3] - box[1]) - total_h) // 2
    for line, h in zip(lines, heights):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        x = box[0] + ((box[2] - box[0]) - w) // 2
        draw.text((x, y), line, font=font, fill=fill)
        y += h + spacing


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = "#4E6E8E") -> None:
    draw.line([start, end], fill=color, width=4)
    x1, y1 = start
    x2, y2 = end
    if x2 >= x1:
        pts = [(x2, y2), (x2 - 14, y2 - 8), (x2 - 14, y2 + 8)]
    else:
        pts = [(x2, y2), (x2 + 14, y2 - 8), (x2 + 14, y2 + 8)]
    draw.polygon(pts, fill=color)


def create_framework_diagram() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1800, 1100), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    title_font = load_font(48, bold=True)
    box_font = load_font(27, bold=True)
    small_font = load_font(22)

    draw.text((80, 48), "资金图谱反诈模型总框架图", font=title_font, fill="#0B2545")
    draw.text((82, 112), "从数据接入、图谱构建、特征工程、风险识别到遗传算法链路解释的完整闭环", font=small_font, fill="#5B6773")

    boxes = {
        "data": (80, 210, 360, 390),
        "graph": (440, 210, 720, 390),
        "features": (800, 210, 1080, 390),
        "models": (1160, 210, 1520, 390),
        "scores": (80, 520, 360, 700),
        "ga": (440, 520, 720, 700),
        "explain": (800, 520, 1080, 700),
        "outputs": (1160, 520, 1520, 700),
    }
    fills = {
        "data": "#EAF2F8",
        "graph": "#EAF7F0",
        "features": "#F7F3E8",
        "models": "#EEF0FA",
        "scores": "#F2F6F9",
        "ga": "#F9F0EA",
        "explain": "#F3F7EE",
        "outputs": "#EEF6F8",
    }
    labels = {
        "data": ["1 数据接入", "账户表 / 交易边表", "风险标签表"],
        "graph": ["2 资金图谱", "账户为节点", "交易为有向边"],
        "features": ["3 特征工程", "静态属性 / 交易行为", "图结构 / 时间窗"],
        "models": ["4 基础学习器", "LR / RF / HGB / XGB", "GraphSAGE"],
        "scores": ["5 双分数输出", "precision_score", "recall_score"],
        "ga": ["6 遗传算法", "高风险账户局部子图", "搜索可疑资金链路"],
        "explain": ["7 可解释证据", "账户证据 / 行为证据", "逐跳交易明细"],
        "outputs": ["8 业务输出", "Top20关联 / 可疑链路", "5个案例 / 研判报告"],
    }
    for key, box in boxes.items():
        rounded_rect(draw, box, fills[key])
        multiline_center(draw, box, labels[key], box_font if key in {"data", "graph", "features", "models"} else small_font)

    arrow(draw, (360, 300), (440, 300))
    arrow(draw, (720, 300), (800, 300))
    arrow(draw, (1080, 300), (1160, 300))
    arrow(draw, (1340, 390), (220, 520))
    arrow(draw, (360, 610), (440, 610))
    arrow(draw, (720, 610), (800, 610))
    arrow(draw, (1080, 610), (1160, 610))

    note_box = (80, 815, 1520, 1010)
    rounded_rect(draw, note_box, "#F8FAFC", "#B9C7D5")
    notes = [
        "核心逻辑：账户风险识别不只依赖单一模型，而是把表格模型、图特征模型和 GraphSAGE 图神经网络融合。",
        "解释逻辑：遗传算法只用于可疑链路搜索，不直接替代账户分类；链路证据来自金额、时间、快进快出、多跳传播等行为特征。",
        "防泄露原则：所有基础学习器均排除嫌疑人/受害人标签派生特征，链路解释也不使用标签答案。",
    ]
    y = 852
    for line in notes:
        draw.text((130, y), line, font=small_font, fill="#23384D")
        y += 45

    img.save(FRAMEWORK_PNG)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=130, bottom=90, end=130) -> None:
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


def add_heading(doc: Document, text: str, level: int) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.add_run(text)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)


def add_table(doc: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = str(header)
        set_cell_shading(cell, "F2F4F7")
        set_cell_margins(cell)
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            set_cell_margins(cells[i])
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    doc.add_paragraph()


def add_callout(doc: Document, title: str, body: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F4F6F9")
    set_cell_margins(cell, top=130, bottom=130, start=170, end=170)
    p = cell.paragraphs[0]
    r = p.add_run(title)
    r.bold = True
    r.font.color.rgb = RGBColor(31, 77, 120)
    cell.add_paragraph(body)
    doc.add_paragraph()


def configure_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    for name in ["List Bullet", "List Number"]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(11)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.167


def load_results() -> tuple[dict, dict, pd.DataFrame]:
    metrics = json.loads((RESULT_DIR / "metrics.json").read_text(encoding="utf-8"))
    validation = json.loads((RESULT_DIR / "data_validation_report.json").read_text(encoding="utf-8"))
    importance = pd.read_csv(RESULT_DIR / "feature_importance.csv").head(10)
    return metrics, validation, importance


def build_document() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    create_framework_diagram()
    metrics, validation, importance = load_results()

    doc = Document()
    configure_doc(doc)

    header = doc.sections[0].header.paragraphs[0]
    header.text = "资金图谱反诈模型说明"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("资金图谱反诈模型说明文档")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(11, 37, 69)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("基于 GraphSAGE + Stacking + 遗传算法链路解释的涉诈账户发现方案")

    add_callout(
        doc,
        "一句话概括",
        "模型先把账户和交易构造成资金图谱，再从账户属性、交易行为、图结构和时间窗口中提取特征，使用多基础学习器与 GraphSAGE 进行融合识别，最后用遗传算法搜索可疑资金链路并输出行为证据。",
    )

    add_heading(doc, "一、总框架图", 1)
    doc.add_picture(str(FRAMEWORK_PNG), width=Inches(6.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(doc, "二、模型目标", 1)
    add_para(
        doc,
        "本模型的主目标是识别“嫌疑人账户”。在标签定义上，标签=1 作为正样本，标签=0 作为普通账户，标签=2 表示受害人账户。受害人账户不并入嫌疑人正样本，主要用于辅助链路理解、团伙结构分析和赛后审计。",
    )
    add_para(
        doc,
        "模型最终输出两类分数：precision_score 用于高置信排序，适合人工资源有限时优先处理最可疑账户；recall_score 用于召回优先排序，适合比赛评估和反诈排查场景下尽量减少漏报。",
    )

    add_heading(doc, "三、输入数据与校验", 1)
    add_table(
        doc,
        ["数据表", "主要字段", "在模型中的作用"],
        [
            ["账户表", "账户脱敏id、标签、开户时长、地区、客户类型", "提供节点、监督标签和账户静态属性。"],
            ["交易边表", "付款账户脱敏id、收款账户脱敏id、交易时间、金额", "提供有向边、交易金额和时序行为。"],
            ["风险标签表", "账户脱敏id、风险类型", "用于核对风险账户类型，并辅助解释输出。"],
        ],
    )
    add_bullets(
        doc,
        [
            f"账户数量：{validation.get('account_rows')}，交易边数量：{validation.get('edge_rows')}。",
            f"交易时间范围：{validation.get('time_min')} 至 {validation.get('time_max')}。",
            f"负金额交易数：{validation.get('negative_amount_rows')}，自转账交易数：{validation.get('self_loop_rows')}。",
            "校验重点包括交易两端账户是否存在、交易时间是否可解析、金额是否异常、标签分布是否极度不平衡。",
        ],
    )

    add_heading(doc, "四、资金图谱构建", 1)
    add_numbered(
        doc,
        [
            "节点定义：每个账户脱敏 id 是一个图节点，节点上挂载开户时长、地区、客户类型、交易统计和图结构特征。",
            "边定义：每笔交易构成一条有向边，方向为“付款账户 -> 收款账户”，边上保留交易时间和交易金额。",
            "邻接关系：为遗传算法链路搜索构造出边邻接表和入边邻接表，用于从高风险账户向外扩展或从上游资金来源回溯。",
            "图神经网络输入：GraphSAGE 使用账户节点特征和交易图结构进行消息传递，学习账户在资金网络中的邻域风险表征。",
        ],
    )

    add_heading(doc, "五、特征工程", 1)
    add_table(
        doc,
        ["特征类别", "代表特征", "业务含义"],
        [
            ["静态属性", "开户时长、地区、客户类型、地区频率", "刻画账户基础画像，尤其补强无交易账户识别。"],
            ["交易规模", "入账笔数、出账笔数、入账金额、出账金额、收支比", "刻画资金流入流出强度。"],
            ["异常行为", "快进快出、小额拆分、大额集中流入、金额集中度", "识别资金过账、拆分转移和异常集中交易。"],
            ["时间窗口", "按月/双周交易次数、金额、增长率、最近交易活跃度", "识别短期爆发和时间上的异常变化。"],
            ["图结构", "入出度、PageRank、加权 PageRank、连通分量规模、2-hop/3-hop 邻居", "识别账户在资金网络中的结构位置和传播关系。"],
        ],
    )
    add_para(
        doc,
        "GraphSAGE 的输入特征采用更严格的非标签字段集合，排除 label、target、suspect、victim 等直接标签或标签派生字段，避免图神经网络在训练时看到当前账户的答案。",
    )

    add_heading(doc, "六、账户风险识别模型", 1)
    add_heading(doc, "1. 基础学习器", 2)
    add_table(
        doc,
        ["基础学习器", "做了什么", "为什么需要"],
        [
            ["Logistic Regression", "学习线性可解释基线，输出嫌疑人概率。", "提供稳定、可解释的参考模型。"],
            ["Random Forest", "通过多棵树学习非线性规则组合。", "适合捕捉特征之间的复杂分裂条件。"],
            ["HistGradientBoosting", "对连续特征进行分段建模。", "适合处理账户金额、频次、比例等连续变量。"],
            ["XGBoost", "作为主力提升树模型学习高阶交互。", "在不平衡样本和复杂表格特征中表现稳定。"],
            ["GraphSAGE", "在资金图中聚合邻居节点信息，学习图结构传播表征。", "弥补纯表格模型忽略资金网络邻域结构的问题。"],
        ],
    )
    add_heading(doc, "2. Stacking 融合", 2)
    add_para(
        doc,
        "每个基础学习器都通过 5 折 Out-of-Fold 方式生成训练集上的预测概率，避免二层模型直接使用已经过拟合的训练内分数。GraphSAGE 也按照同样方式生成 p_graphsage 的 OOF 预测，再与其他基础学习器概率一起输入二层 Logistic Regression 元学习器。",
    )
    add_para(
        doc,
        "二层融合后的 precision_score 代表模型认为账户属于嫌疑人的高置信概率。随后系统再结合静态兜底模型、KNN 相似账户召回、图召回模型和多分类辅助分，形成更偏召回的 recall_score。",
    )

    add_heading(doc, "七、召回优先策略", 1)
    add_bullets(
        doc,
        [
            "静态兜底模型：针对无交易或少交易账户，仅使用开户时长、地区、客户类型等静态特征补充召回。",
            "相似账户召回：用 KNN 思路寻找与已知嫌疑人静态画像相似的账户，补充模型可能漏掉的孤立节点。",
            "图结构召回：使用 PageRank、连通分量、多跳邻居等图特征训练补强模型。",
            "多分类辅助：区分普通账户、嫌疑人账户和受害人账户，并使用“嫌疑人概率 - 受害人概率”减少受害人挤占嫌疑人排序。",
            "最终候选排序：recall_score 取多个召回来源的融合结果，目标是尽量把嫌疑人放进 TopK 候选池。",
        ],
    )

    add_heading(doc, "八、遗传算法链路解释", 1)
    add_para(
        doc,
        "遗传算法不参与账户分类训练，而是放在可疑链路挖掘层。它从 recall_score 排名前列且存在交易关系的账户出发，在局部交易子图中搜索最可疑的资金传播路径。",
    )
    add_numbered(
        doc,
        [
            "个体编码：一条候选路径表示为账户序列，例如 [账户A, 账户B, 账户C, 账户D]。",
            "初始种群：通过 BFS、入边扩展、随机游走和高金额优先边生成候选路径。",
            "适应度函数：综合节点风险均值、最高节点风险、金额异常程度、时间紧凑性、快进快出、金额集中度和路径长度惩罚。",
            "选择：保留高适应度精英路径，并使用概率选择扩展下一代。",
            "交叉：对存在共同节点的两条路径交换片段，并确保新路径仍然方向连通。",
            "变异：随机扩展一跳、缩短路径、替换尾节点或从入边前置节点，增加搜索多样性。",
            "终止：达到最大迭代次数，或连续多代最优适应度不再提升。",
        ],
    )
    add_callout(
        doc,
        "重要修正",
        "链路解释不再把“包含嫌疑人”或“触达受害人”作为命中规则，因为这相当于用未来标签解释当前风险。现在的 behavior_evidence 只来自行为特征，例如高风险中转节点、24小时内紧凑流转、含大额交易、金额集中度高和多跳传播。",
    )

    add_heading(doc, "九、模型输出", 1)
    add_table(
        doc,
        ["输出文件", "内容", "用途"],
        [
            ["account_risk_scores.csv", "账户风险分、召回分、p_graphsage、OOF 分数、Top 特征证据", "账户级风险排序与解释。"],
            ["suspicious_paths.csv", "遗传算法输出的可疑链路、评分、行为证据", "链路级解释和展示。"],
            ["suspicious_path_edges.csv", "每条链路的逐跳交易时间、金额、方向和两端风险分", "人工核验资金流。"],
            ["communities.csv", "可疑链路涉及账户形成的连通簇", "发现潜在团伙结构。"],
            ["feature_importance.csv", "模型特征重要性", "说明模型主要依据哪些特征判断。"],
            ["fraud_graph_results.xlsx", "汇总版 Excel", "提交、答辩和人工查看。"],
        ],
    )

    add_heading(doc, "十、当前效果", 1)
    add_table(
        doc,
        ["指标", "precision_score", "recall_score"],
        [
            ["PR-AUC", f"{metrics.get('pr_auc_sklearn', metrics.get('pr_auc_approx')):.4f}", f"{metrics.get('recall_score_pr_auc'):.4f}"],
            ["ROC-AUC", f"{metrics.get('roc_auc_sklearn', metrics.get('roc_auc_approx')):.4f}", f"{metrics.get('recall_score_roc_auc'):.4f}"],
            ["Top50 召回", f"{metrics.get('hits_at_50')}/59 ({metrics.get('recall_at_50'):.2%})", f"{metrics.get('recall_score_hits_at_50')}/59 ({metrics.get('recall_score_recall_at_50'):.2%})"],
            ["Top100 召回", f"{metrics.get('hits_at_100')}/59 ({metrics.get('recall_at_100'):.2%})", f"{metrics.get('recall_score_hits_at_100')}/59 ({metrics.get('recall_score_recall_at_100'):.2%})"],
            ["Top200 召回", f"{metrics.get('hits_at_200')}/59 ({metrics.get('recall_at_200'):.2%})", f"{metrics.get('recall_score_hits_at_200')}/59 ({metrics.get('recall_score_recall_at_200'):.2%})"],
            ["Top500 召回", f"{metrics.get('hits_at_500')}/59 ({metrics.get('recall_at_500'):.2%})", f"{metrics.get('recall_score_hits_at_500')}/59 ({metrics.get('recall_score_recall_at_500'):.2%})"],
        ],
    )

    add_heading(doc, "十一、主要特征贡献", 1)
    add_table(
        doc,
        ["特征", "重要性", "方向权重"],
        [[row["feature"], f"{row['importance']:.4f}", f"{row['signed_weight']:.4f}"] for _, row in importance.iterrows()],
    )

    add_heading(doc, "十二、答辩介绍口径", 1)
    add_numbered(
        doc,
        [
            "先说明问题：目标不是只找单个异常账户，而是发现嫌疑人账户并解释资金可能如何流动。",
            "再说明方法：账户和交易被构造成资金图谱，模型同时利用静态属性、交易行为、时序变化和图结构。",
            "强调模型融合：基础学习器包含 Logistic、随机森林、HistGradientBoosting、XGBoost 和 GraphSAGE，GraphSAGE 专门补充图邻域传播能力。",
            "强调召回优先：反诈场景漏报成本高，因此输出 precision_score 和 recall_score 两套分数，recall_score 用于尽量捞全嫌疑人。",
            "解释遗传算法：遗传算法不替代分类器，而是在高风险账户周边搜索可疑资金链路，输出每跳交易和行为证据。",
            "强调合规解释：链路解释不使用“包含嫌疑人/触达受害人”这种标签规则，而是使用金额、时间、路径和风险分等行为信号。",
        ],
    )

    doc.add_section(WD_SECTION.NEW_PAGE)
    add_heading(doc, "附录：模型流程一句话版", 1)
    add_para(
        doc,
        "数据接入 -> 资金图谱构建 -> 账户与交易特征工程 -> 多基础学习器训练 -> GraphSAGE 图神经网络学习 -> Stacking 融合 -> 召回优先排序 -> 遗传算法链路搜索 -> 账户、链路、团伙三层解释输出。",
    )

    doc.save(OUT_DOCX)
    print(OUT_DOCX)


if __name__ == "__main__":
    build_document()
