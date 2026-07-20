from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "outputs" / "final_label_clean_20260709"
OUT_DIR = ROOT / "outputs" / "technical_document"
OUT_DOCX = OUT_DIR / "资金图谱反诈模型技术文档_GraphSAGE版.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_run_east_asia(run, font_name: str = "微软雅黑") -> None:
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), font_name)


def set_cell_width(cell, width_in: float) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_in * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[float]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            set_cell_width(cell, widths[i])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_begin, instr, fld_sep, text, fld_end])


def add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_para(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        set_cell_shading(hdr[i], "F2F4F7")
        for p in hdr[i].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
    set_table_geometry(table, widths)


def add_callout(doc: Document, title: str, body: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F4F6F9")
    set_cell_margins(cell, top=120, bottom=120, start=160, end=160)
    p = cell.paragraphs[0]
    r = p.add_run(title)
    r.bold = True
    r.font.color.rgb = RGBColor(31, 77, 120)
    cell.add_paragraph(body)
    set_table_geometry(table, [6.5])


def load_inputs():
    metrics = json.loads((RESULT_DIR / "metrics.json").read_text(encoding="utf-8"))
    importance = pd.read_csv(RESULT_DIR / "feature_importance.csv").head(15)
    paths = pd.read_csv(RESULT_DIR / "suspicious_paths.csv").head(10)
    baseline = pd.read_csv(RESULT_DIR / "baseline_comparison.csv")
    temporal = json.loads((RESULT_DIR / "temporal_split_metrics.json").read_text(encoding="utf-8"))
    leakage = json.loads((RESULT_DIR / "label_leakage_audit.json").read_text(encoding="utf-8"))
    cases = pd.read_csv(RESULT_DIR / "case_index.csv")
    return metrics, importance, paths, baseline, temporal, leakage, cases


def configure_styles(doc: Document) -> None:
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


def build_document() -> None:
    metrics, importance, paths, baseline, temporal, leakage, cases = load_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    doc = Document()
    configure_styles(doc)

    header = doc.sections[0].header.paragraphs[0]
    header.text = "资金图谱反诈模型技术文档"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer = doc.sections[0].footer.paragraphs[0]
    add_page_number(footer)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("基于资金图谱的涉诈账户发现与可疑链路解释模型技术文档")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(11, 37, 69)
    set_run_east_asia(run)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("智能风控与量化建模赛道 | 资金图谱反诈模型").italic = True
    doc.add_paragraph()

    add_callout(
        doc,
        "文档定位",
        "本文档用于说明模型建设背景、数据基础、资金图谱构建方法、特征工程体系、融合建模流程、遗传算法链路挖掘机制、评估结果与答辩介绍口径。整体写法参考竞赛技术文档常见结构，突出“可预测、可解释、可落地”的技术闭环。",
    )

    add_heading(doc, "目录", 1)
    toc_items = [
        "一、摘要",
        "二、背景与目标",
        "三、数据基础与资金图谱构建",
        "四、特征工程体系",
        "五、风险识别模型设计",
        "六、遗传算法可疑链路挖掘",
        "七、模型效果与可解释输出",
        "八、创新点与应用价值",
        "九、局限性与后续优化",
        "十、模型介绍话术与关键步骤说明",
        "附录：核心特征因子与输出文件说明",
    ]
    add_bullets(doc, toc_items)

    add_heading(doc, "一、摘要", 1)
    add_para(
        doc,
        "本项目面向银行涉诈账户发现与资金链路解释场景，基于脱敏账户与交易流水数据构建轻量级资金图谱，将账户抽象为图节点、交易行为抽象为有向边，形成可用于账户风险识别、可疑资金路径搜索和团伙结构发现的图分析底座。",
    )
    add_para(
        doc,
        "模型体系采用“统计特征 + 图结构特征 + 召回优先融合模型 + 遗传算法路径搜索”的分层架构。在账户级风险识别阶段，系统以嫌疑人账户为核心正样本，受害人账户作为链路解释与辅助分析对象，构建 precision_score 与 recall_score 两套风险分数；在链路级解释阶段，从高风险账户出发提取局部子图，通过遗传算法优化可疑资金传播路径，输出可供人工研判的账户、交易、路径与团伙证据。",
    )
    add_para(
        doc,
        f"在当前数据集上，模型共处理 11087 个账户节点和 904395 条交易边。无标签泄露的 OOF 评估中，Stacking ROC-AUC 为 {metrics['roc_auc_sklearn']:.4f}、PR-AUC 为 {metrics['pr_auc_sklearn']:.4f}；Top100候选命中 {metrics['hits_at_100']} 个嫌疑人，Top5%候选池覆盖率达到 {metrics['top5_percent_recall']:.2%}。系统同时交付Top20关联账户、可疑路径、5个典型案例、链路图和辅助研判报告。",
    )

    add_heading(doc, "二、背景与目标", 1)
    add_heading(doc, "1. 背景与痛点", 2)
    add_para(
        doc,
        "电信网络诈骗与黑灰产资金转移具有短周期、高频次、多层级、弱身份暴露等特点。单一账户的静态属性往往不足以判断风险，真正有价值的线索隐藏在账户之间的资金流向、交易节奏、局部网络结构和异常路径中。传统规则模型容易依赖人工经验，面对新型链路拆分、资金中转、受害人回流等场景时存在召回不足和解释链条不完整的问题。",
    )
    add_heading(doc, "2. 建设目标", 2)
    add_bullets(
        doc,
        [
            "实现涉诈嫌疑人账户的高召回识别，形成可排序的账户风险清单。",
            "在账户风险评分之外，输出可解释的关键特征、关键邻居和可疑资金链路。",
            "利用遗传算法在局部资金子图中搜索高风险传播路径，辅助发现资金中转与团伙结构。",
            "形成可落地的技术文档、结果文件和答辩介绍口径，支撑竞赛提交与模型说明。",
        ],
    )
    add_heading(doc, "3. 技术路径总览", 2)
    add_numbered(
        doc,
        [
            "数据接入：读取账户表、交易边表和风险标签表，统一字段、时间和金额格式。",
            "图谱构建：以账户为节点、付款到账户为有向边，生成资金流动网络。",
            "特征工程：从账户属性、交易行为、时序变化、图结构、召回兜底五类维度构建特征。",
            "风险建模：采用 Logistic Regression、Random Forest、HistGradientBoosting、XGBoost 与二层 Stacking 融合。",
            "召回优化：增加静态兜底模型、KNN 相似账户召回、图召回分与多分类辅助分，形成 recall_score。",
            "链路挖掘：以高风险账户为种子，在局部子图中通过遗传算法搜索高适应度资金路径。",
            "解释输出：生成账户风险评分、关键特征证据、可疑路径明细、团伙连通簇和汇总 Excel。",
        ],
    )

    add_heading(doc, "三、数据基础与资金图谱构建", 1)
    add_heading(doc, "1. 数据输入结构", 2)
    add_table(
        doc,
        ["数据表", "核心字段", "建模作用"],
        [
            ["账户表", "账户脱敏id、是否风险账户标签、开户时长、地区编码、客户类型", "作为图节点及账户基础属性来源。"],
            ["交易边表", "付款账户脱敏id、收款账户脱敏id、交易时间、金额", "作为资金图谱有向边，刻画资金流向、时间与金额。"],
            ["风险标签表", "账户脱敏id、标签类型", "用于标签校验和业务解释，标签包括其它、嫌疑人、受害人。"],
        ],
        [1.3, 2.7, 2.5],
    )
    add_heading(doc, "2. 图谱抽象方式", 2)
    add_para(
        doc,
        "资金图谱中，每一个账户脱敏 id 被定义为一个节点；每一笔交易被定义为一条从付款账户指向收款账户的有向边，边属性包括交易时间与交易金额。该图既能表达单账户的交易行为，也能表达账户之间的资金传导路径。",
    )
    add_para(
        doc,
        "与一般表格模型相比，资金图谱能够揭示账户之间的关系结构。例如，某个账户本身交易笔数不多，但在多跳网络中具有较高中心性、连接多个活跃对手或处于资金汇聚与分散位置，仍可能呈现中转和协同风险。上述判断只使用交易行为和图结构，不使用邻居真实标签。",
    )
    add_heading(doc, "3. 标签口径", 2)
    add_bullets(
        doc,
        [
            "主识别目标：嫌疑人账户，即标签值为 1 的账户。",
            "普通对照样本：其它账户，即标签值为 0 的账户。",
            "离线审计对象：受害人账户，即标签值为 2 的账户，不作为嫌疑人正样本，也不进入行为特征或链路评分。",
            "评估主口径：使用 OOF 交叉验证分数衡量泛化召回，不使用全量训练后分数夸大模型效果。",
        ],
    )
    add_heading(doc, "4. 观察窗口、预测窗口与时间切分", 2)
    add_para(
        doc,
        f"交易总体时间范围为 {temporal['time_range_min']} 至 {temporal['time_range_max']}。诊断性时间切分采用70%分位点 {temporal['cutoff_time']}：切分点及以前为历史观察窗口，切分点以后为未来行为窗口，历史特征只由切分点以前交易计算。",
    )
    add_para(
        doc,
        f"严格时间测试仅包含 {temporal['test_accounts']} 个活跃账户和 {temporal['test_suspects']} 个嫌疑人，训练期也只有 {temporal['train_suspects']} 个有交易嫌疑人。该测试嫌疑人虽然排名第1，但单一正样本没有统计代表性，因此时间切分只用于验证处理顺序和排查未来交易泄露，不作为充分泛化证明。",
    )
    add_callout(
        doc,
        "标签泄露审计",
        f"模型隔离了 {len(leakage['blocked_label_derived_features'])} 个标签或标签派生字段，最终使用 {leakage['selected_model_feature_count']} 个非标签特征；自动审计结果为 {'通过' if leakage['passed'] else '未通过'}。由于标签表没有标签生效时间，嫌疑人/受害人邻居比例不能假设为历史已知。",
    )

    add_heading(doc, "四、特征工程体系", 1)
    add_para(
        doc,
        "特征工程不仅提取常规交易统计量，还围绕快进快出、短期爆发、资金净流入、低交易账户兜底和图结构位置构建多层特征。原始交易表没有渠道字段，因此模型不虚构渠道特征。",
    )
    add_table(
        doc,
        ["特征类别", "代表特征", "业务含义"],
        [
            ["账户基础特征", "开户时长、地区编码、地区频率、客户类型", "用于刻画账户静态画像，特别支持无交易账户识别。"],
            ["交易统计特征", "入出度、入出金额、交易均值、交易中位数、净流入、收支比", "识别资金流强度、资金收支不平衡和异常活跃账户。"],
            ["时序行为特征", "活跃月份、近期交易笔数、交易增长率、交易爆发强度、交易新近度", "识别短期突然活跃、周期性资金迁移和时间集中行为。"],
            ["金额模式特征", "小额拆分比例、大额集中流入、金额标准差、最大单笔金额", "识别拆分转账、大额归集和异常金额波动。"],
            ["图结构特征", "PageRank、加权 PageRank、弱连通分量规模、多跳邻居数", "识别账户在资金网络中的结构位置和潜在中转作用。"],
            ["召回兜底特征", "无交易标记、低交易标记、静态相似度、图召回分", "解决嫌疑人样本少、无交易账户难召回的问题。"],
        ],
        [1.35, 2.6, 2.55],
    )
    add_heading(doc, "核心特征重要性", 2)
    rows = []
    for _, row in importance.head(12).iterrows():
        rows.append([row["feature"], f"{row['importance']:.4f}", f"{row['signed_weight']:.4f}"])
    add_table(doc, ["特征", "重要性", "方向权重"], rows, [3.0, 1.5, 2.0])

    add_heading(doc, "五、风险识别模型设计", 1)
    add_heading(doc, "1. 基础学习器", 2)
    add_para(
        doc,
        "模型采用多基础学习器融合结构。Logistic Regression 提供线性可解释基线，Random Forest 提供非线性规则组合能力，HistGradientBoosting 捕捉连续特征的分段变化，XGBoost 作为主力提升树模型学习高阶交互，GraphSAGE 则在资金图上学习邻域传播和结构表征。多类模型从不同角度输出嫌疑人概率，降低单一模型偏差。",
    )
    add_heading(doc, "2. Stacking 融合", 2)
    add_para(
        doc,
        "为避免过拟合，基础模型通过 5 折交叉验证生成 Out-of-Fold 预测结果，其中 GraphSAGE 也只在验证折上输出 OOF 概率。随后系统将各基础模型概率，包括 p_graphsage，作为二层元学习器输入。元学习器采用 Logistic Regression 学习不同模型的权重，形成 precision_score，用于高置信账户排序。",
    )
    add_heading(doc, "3. 召回优先增强", 2)
    add_para(
        doc,
        "由于嫌疑人样本仅 59 个，且大部分漏召账户属于无交易或极少交易账户，系统额外设计 recall_score。该分数不是简单替代 precision_score，而是把主模型分、GraphSAGE 图神经网络分、静态兜底分、KNN 相似账户召回分、图召回分和多分类辅助分进行融合，形成更偏向“尽量捞全嫌疑人”的候选排序。",
    )
    add_table(
        doc,
        ["分数", "用途", "解释"],
        [
            ["precision_score", "高置信排序", "适用于人工资源有限、希望优先处理最确定账户的场景。"],
            ["recall_score", "召回优先排序", "适用于竞赛评估、风险排查和希望尽量减少漏报的场景。"],
            ["static_recall_score", "静态兜底", "针对无交易账户，使用开户时长、地区、客户类型等静态特征补充召回。"],
            ["graph_recall_score", "图结构补强", "使用 PageRank、分量规模、多跳邻居等图特征补充资金网络信号。"],
            ["p_graphsage", "图神经网络基础学习器", "在资金图上聚合邻域节点属性，学习资金网络中的传播风险表征。"],
        ],
        [1.4, 1.5, 3.6],
    )
    add_heading(doc, "4. 样本不平衡与类别加权", 2)
    add_para(
        doc,
        f"二分类监督样本共 {metrics['num_accounts']} 个，其中嫌疑人仅 {metrics['num_suspects']} 个，占比 {metrics['base_rate']:.2%}，普通账户与嫌疑人约为167:1。类别加权相当于让漏判1个嫌疑人的训练代价约等于误判167个普通账户，使模型更重视少数类。",
    )
    add_bullets(
        doc,
        [
            "Logistic Regression 与 HistGradientBoosting 使用 class_weight=balanced。",
            "Random Forest 使用 class_weight=balanced_subsample，在每棵树抽样中平衡类别。",
            "XGBoost 使用 scale_pos_weight=负样本数/正样本数。",
            "GraphSAGE 的二元交叉熵使用 pos_weight=负样本数/正样本数。",
            "五折 StratifiedKFold 保持各折类别比例；不使用SMOTE生成虚拟图节点。",
        ],
    )

    add_heading(doc, "六、遗传算法可疑链路挖掘", 1)
    add_para(
        doc,
        "遗传算法模块不直接用于训练账户分类器，而是用于解释和优化资金传播路径。系统以 recall_score 排名前列且具有交易关系的账户作为种子，在 1 至 3 跳局部子图内生成候选路径，并通过遗传算法寻找适应度最高的可疑链路。",
    )
    add_heading(doc, "1. 个体编码与初始种群", 2)
    add_para(
        doc,
        "一条资金路径被编码为节点序列，例如 [账户A, 账户B, 账户C]。初始种群由 BFS、入边扩展、随机游走和高金额优先边共同生成，使候选路径既覆盖直接交易关系，也覆盖潜在的中转路径。",
    )
    add_heading(doc, "2. 适应度函数", 2)
    add_para(
        doc,
        "适应度函数综合考虑节点风险均值、最高节点风险、金额异常程度、时间紧凑性、快进快出迹象、金额集中度和路径长度惩罚，不把路径中是否包含已知嫌疑人或受害人作为评分依据。这样既能保留资金传播路径的业务合理性，又避免用标签答案解释当前风险。",
    )
    add_heading(doc, "3. 选择、交叉与变异", 2)
    add_bullets(
        doc,
        [
            "选择：保留高适应度精英路径，并使用概率选择机制扩展下一代。",
            "交叉：对存在共同节点的路径交换片段，保证新路径仍保持连通。",
            "变异：随机扩展一跳、缩短路径、替换尾节点或从入边前置节点，增加搜索多样性。",
            "终止：达到最大迭代次数或连续多代最优适应度不提升时停止。",
        ],
    )
    add_heading(doc, "4. 链路输出示例", 2)
    path_rows = []
    for _, row in paths.head(8).iterrows():
        path_rows.append([row["path_id"], row["seed_account"], f"{row['fitness_score']:.4f}", row["node_path"], row["behavior_evidence"]])
    add_table(doc, ["路径ID", "种子账户", "评分", "节点路径", "行为证据"], path_rows, [0.9, 0.9, 0.8, 2.5, 1.4])

    add_heading(doc, "七、模型效果与可解释输出", 1)
    add_heading(doc, "1. 核心指标", 2)
    add_table(
        doc,
        ["指标", "precision_score", "recall_score", "说明"],
        [
            ["PR-AUC", f"{metrics['pr_auc_sklearn']:.4f}", f"{metrics['recall_score_pr_auc']:.4f}", "不平衡样本下优先关注。"],
            ["ROC-AUC", f"{metrics['roc_auc_sklearn']:.4f}", f"{metrics['recall_score_roc_auc']:.4f}", "衡量整体排序区分能力。"],
            ["Top100命中", str(metrics["hits_at_100"]), str(metrics["recall_score_hits_at_100"]), "前100个候选中命中的嫌疑人数量。"],
            ["Top100召回率", f"{metrics['recall_at_100']:.2%}", f"{metrics['recall_score_recall_at_100']:.2%}", "竞赛候选池场景下的关键指标。"],
            ["Top200召回率", f"{metrics['recall_at_200']:.2%}", f"{metrics['recall_score_recall_at_200']:.2%}", "扩大研判池后的覆盖能力。"],
            ["Top500召回率", f"{metrics['recall_at_500']:.2%}", f"{metrics['recall_score_recall_at_500']:.2%}", "大规模排查下的最大覆盖能力。"],
            ["Top5%覆盖率", f"{metrics['top5_percent_recall']:.2%}", f"{metrics['recall_score_top5_percent_recall']:.2%}", "赛题规定的候选池覆盖指标。"],
        ],
        [1.4, 1.3, 1.3, 2.5],
    )
    add_heading(doc, "2. 基线对比", 2)
    baseline_rows = []
    name_map = {
        "behavior_rule": "纯行为规则",
        "logistic_regression": "Logistic基线",
        "graphsage": "GraphSAGE",
        "stacking_precision": "完整Stacking",
        "recall_fusion": "召回融合",
    }
    for _, row in baseline.iterrows():
        baseline_rows.append(
            [
                name_map.get(row["model"], row["model"]),
                f"{row['roc_auc_approx']:.4f}",
                f"{row['pr_auc_approx']:.4f}",
                f"{row['recall_at_100']:.2%}",
                f"{row['top5_percent_recall']:.2%}",
            ]
        )
    add_table(doc, ["模型", "ROC-AUC", "PR-AUC", "Top100召回", "Top5%覆盖"], baseline_rows, [1.5, 1.1, 1.1, 1.35, 1.45])
    add_para(
        doc,
        "完整Stacking的ROC-AUC高于赛题0.85门槛，Top5%覆盖率高于50%门槛；相较纯行为规则，PR-AUC提升远超20%。Logistic基线本身较强，完整模型相对Logistic的PR-AUC提升约9.4%，报告不夸大该项。",
    )
    add_heading(doc, "3. 可解释输出与典型案例", 2)
    add_bullets(
        doc,
        [
            "账户级解释：输出风险分、召回分、模型子分数和 Top 特征证据。",
            "链路级解释：输出路径节点序列、每跳交易时间、金额、边方向和行为证据。",
            "关联级解释：为高风险账户输出Top20关联账户、关联分、方向、金额、频次和多跳距离。",
            "团伙级解释：对可疑路径涉及账户进行连通簇聚合，输出团伙规模和平均风险；标签只保留在离线审计字段。",
            f"案例交付：生成 {len(cases)} 个典型案例，每个包含账户摘要、Top20关联账户、逐跳证据、链路PNG和处置建议。",
        ],
    )
    add_callout(
        doc,
        "效果解读",
        f"当前版本从所有基础学习器中移除了标签派生特征。可信OOF结果为ROC-AUC {metrics['roc_auc_sklearn']:.4f}、PR-AUC {metrics['pr_auc_sklearn']:.4f}、Top100召回 {metrics['recall_at_100']:.2%}。指标与旧版不可直接混用；新版优先保证评估可信和可复现。",
    )

    add_heading(doc, "八、创新点与应用价值", 1)
    add_heading(doc, "1. 图时序融合的风险识别框架", 2)
    add_para(
        doc,
        "模型突破了仅依赖账户静态属性或单笔交易规则的传统方式，将账户、交易、时间和金额统一到资金图谱中，通过图结构和时序行为共同刻画风险。",
    )
    add_heading(doc, "2. 召回优先的双分数体系", 2)
    add_para(
        doc,
        "在反诈场景中，漏报成本往往高于误报成本。模型因此同时输出 precision_score 和 recall_score，既能支持高置信研判，也能支持扩大排查池的召回优先策略。",
    )
    add_heading(doc, "3. 遗传算法驱动的链路解释", 2)
    add_para(
        doc,
        "相比只给出账户风险标签，遗传算法能够在局部子图中优化资金传播路径，给出“资金从哪里来、流向哪里、为什么这条链路可疑”的解释线索，提升模型在业务场景中的可用性。",
    )
    add_heading(doc, "4. 面向人工研判的证据链闭环", 2)
    add_para(
        doc,
        "系统最终输出从账户评分、特征证据、路径证据到团伙聚合的完整材料，使反诈分析从单点预测转向链路化、结构化、可追溯的研判流程。",
    )

    add_heading(doc, "九、局限性与后续优化", 1)
    add_bullets(
        doc,
        [
            "当前数据中大量嫌疑人账户无交易或低交易，资金图谱信号不足，后续可接入设备、登录、渠道、IP、柜面/线上行为等外部画像。",
            "数据没有标签生效时间，受害人和嫌疑人标签只能用于监督或离线审计，不能构造实时邻居标签特征。",
            "时间测试集仅1个嫌疑人，不能据此证明生产泛化能力；需要更长时间跨度和标签落地日期。",
            "遗传算法路径搜索目前以局部子图为主，后续可引入更多业务约束，例如金额守恒、时间严格递增、账户角色约束和路径去重策略。",
            "如用于真实生产，应严格区分训练期历史标签与预测期未知账户，避免任何形式的未来标签泄露。",
        ],
    )

    add_heading(doc, "十、模型介绍话术与关键步骤说明", 1)
    add_heading(doc, "1. 一分钟介绍", 2)
    add_para(
        doc,
        "我们的模型是一个基于资金图谱的涉诈账户发现和可疑链路解释系统。它先把账户看成节点、交易看成有向边，构建资金流动网络；然后从账户属性、交易统计、时间变化、图结构和邻居关系中提取特征；再用多模型融合识别高风险嫌疑人账户；最后用遗传算法从高风险账户周边搜索可疑资金传播路径，输出账户风险分、关键证据和资金链路，帮助人工研判从“看单个账户”升级为“看账户背后的资金网络”。",
    )
    add_heading(doc, "2. 三分钟介绍", 2)
    add_numbered(
        doc,
        [
            "第一步是建图。我们把账户表中的账户作为节点，把交易边表中的付款到账户关系作为有向边，边上保留交易时间和金额，形成资金图谱。",
            "第二步是做特征。除了入度、出度、入金、出金这些统计特征，还构建了快进快出、小额拆分、大额集中流入、时间窗爆发、PageRank、加权 PageRank、多跳邻居等图时序特征。",
            "第三步是识别账户风险。模型使用 Logistic、随机森林、HistGradientBoosting、XGBoost 和 GraphSAGE 作为基础模型，再用 Stacking 融合。为了提高召回率，我们又加入静态兜底模型、相似账户召回和图召回分，最终输出 precision_score 和 recall_score 两个分数。",
            "第四步是解释资金链路。对高风险账户，系统提取其局部交易子图，并用遗传算法搜索适应度最高的路径。适应度会同时考虑账户风险、金额异常、时间紧凑性、快进快出、金额集中度和路径长度，不使用嫌疑人/受害人标签作为评分依据。",
            "第五步是输出结果。系统会生成账户风险清单、可疑路径明细、逐跳交易证据、团伙连通簇和模型指标，为后续人工审核或比赛答辩提供材料。",
        ],
    )
    add_heading(doc, "3. 答辩时重点强调", 2)
    add_bullets(
        doc,
        [
            "不是只做分类，而是做“识别 + 链路解释 + 团伙聚合”的闭环。",
            "使用 OOF 评估作为主指标，避免用全量训练分数夸大效果。",
            "针对嫌疑人样本少的问题，专门设计 recall_score，提高反诈场景下的召回能力。",
            "遗传算法不是噱头，它承担的是路径优化与链路解释任务，不替代账户分类模型。",
            "结果可以落到文件：风险账户、路径、逐跳交易、团伙簇、特征重要性都能导出。",
        ],
    )

    add_heading(doc, "附录：输出文件说明", 1)
    add_table(
        doc,
        ["文件", "内容", "使用场景"],
        [
            ["account_risk_scores.csv", "账户风险分、召回分、模型子分数、特征证据", "账户级排查与排序。"],
            ["suspicious_paths.csv", "遗传算法输出的可疑资金链路", "链路级解释与展示。"],
            ["suspicious_path_edges.csv", "每条路径的逐跳交易明细", "证据链核验。"],
            ["communities.csv", "可疑路径涉及账户形成的连通簇", "团伙结构发现。"],
            ["feature_importance.csv", "模型特征重要性", "解释模型判断依据。"],
            ["fraud_graph_results.xlsx", "汇总版 Excel", "提交、汇报和人工查看。"],
            ["baseline_comparison.csv", "规则、Logistic、GraphSAGE与融合模型OOF对比", "赛题基线验收。"],
            ["label_leakage_audit.json", "模型特征白名单与泄露审计", "未来标签泄露检查。"],
            ["temporal_split_metrics.json", "时间切分指标与样本分布", "泛化能力边界说明。"],
            ["top20_related_accounts.csv", "高风险账户Top20关联账户", "关联账户核查。"],
            ["fund_flow_patterns.csv", "汇聚、分散、快进快出和多跳结构", "资金模式解释。"],
            ["case_studies/", "5个案例报告及链路可视化", "案例抽检。"],
            ["judgment_reports/", "5份辅助研判报告", "风险摘要与处置建议。"],
        ],
        [1.8, 2.8, 1.9],
    )

    add_heading(doc, "附录二：赛题四项任务验收矩阵", 1)
    add_table(
        doc,
        ["赛题任务", "本项目实现", "主要交付", "限制说明"],
        [
            ["任务1 图谱样本", "有向资金图、时间窗、70%时间切分、泄露审计", "图构建代码、字段字典、时间指标、审计JSON", "标签无生效时间，时间验证为诊断性。"],
            ["任务2 风险识别", "类别加权、五折OOF、GraphSAGE与Stacking、基线对比", "风险评分、基线CSV、指标JSON", "59个正样本，重点看PR-AUC和Top-K。"],
            ["任务3 关联与链路", "Top20关联、遗传算法路径、汇聚分散、5个案例", "关联CSV、路径CSV、案例PNG/Markdown", "解释通过率需由评审人工抽检。"],
            ["任务4 研判报告", "四类证据引用、分级建议、一致性自动审计", "报告模板、5份样例、审计JSON", "仅辅助研判，不自动定性。"],
        ],
        [1.25, 2.15, 1.65, 1.45],
    )

    doc.save(OUT_DOCX)
    print(OUT_DOCX)


if __name__ == "__main__":
    build_document()
