from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "资金图谱反诈模型_部署文档.docx"
BLUE = RGBColor(46, 116, 181)
DARK = RGBColor(31, 77, 120)
GRAY = RGBColor(90, 98, 108)


def set_font(run, name="Microsoft YaHei", size=11, bold=None, color=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=100, start=120, bottom=100, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for edge, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_font(r, size=16 if level == 1 else 13, bold=True, color=BLUE if level == 1 else DARK)
    return p


def add_body(doc, text, bold_lead=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.1
    if bold_lead and text.startswith(bold_lead):
        lead = p.add_run(bold_lead)
        set_font(lead, bold=True)
        rest = p.add_run(text[len(bold_lead):])
        set_font(rest)
    else:
        r = p.add_run(text)
        set_font(r)
    return p


def add_steps(doc, steps):
    for idx, text in enumerate(steps, 1):
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(text)
        set_font(r)


def add_bullets(doc, items):
    for text in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        set_font(r)


def add_table(doc, rows, widths):
    table = doc.add_table(rows=1, cols=len(widths))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    for i, (text, width) in enumerate(zip(rows[0], widths)):
        cell = table.rows[0].cells[i]
        cell.width = Inches(width)
        shade(cell, "E8EEF5")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        set_font(r, size=10, bold=True, color=DARK)
    for row in rows[1:]:
        cells = table.add_row().cells
        for i, (text, width) in enumerate(zip(row, widths)):
            cells[i].width = Inches(width)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cells[i])
            p = cells[i].paragraphs[0]
            r = p.add_run(text)
            set_font(r, size=9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def build():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.35)

    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(11)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = header.add_run("资金图谱反诈模型 | 部署操作手册")
    set_font(hr, size=9, color=GRAY)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = footer.add_run("中国研究生金融科技创新大赛参赛成果")
    set_font(fr, size=8.5, color=GRAY)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(35)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("资金图谱反诈模型")
    set_font(r, size=26, bold=True, color=DARK)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(18)
    r = p.add_run("GraphSAGE + Stacking + 遗传算法链路挖掘部署文档")
    set_font(r, size=15, color=BLUE)

    add_table(
        doc,
        [
            ["项目属性", "说明"],
            ["交付形态", "Windows 离线训练与分析程序"],
            ["主程序", "src/fraud_graph_pipeline.py"],
            ["运行方式", "一键安装环境.bat → 一键运行模型.bat"],
            ["模型权重", "运行时重新训练，无需单独预训练权重"],
            ["网络服务", "不提供 Web 前端或 API，平台访问地址可留空"],
        ],
        [1.55, 4.95],
    )

    add_heading(doc, "1. 部署范围", 1)
    add_body(
        doc,
        "本项目在本地或评审服务器上完成数据读取、特征工程、GraphSAGE 与表格模型训练、"
        "Stacking 融合、账户风险排序、遗传算法链路搜索及结果文件生成。程序不依赖数据库服务，"
        "输入和输出均为本地 Excel、CSV、JSON 和 Markdown 文件。"
    )

    add_heading(doc, "2. 环境配置要求", 1)
    add_table(
        doc,
        [
            ["配置项", "最低要求", "推荐配置"],
            ["操作系统", "Windows 10 64 位", "Windows 10/11 64 位"],
            ["Python", "3.12 64 位", "3.12.13"],
            ["内存", "8 GB", "16 GB 或以上"],
            ["磁盘", "5 GB 可用空间", "10 GB 可用空间"],
            ["计算设备", "CPU", "多核 CPU；无需独立显卡"],
            ["网络", "首次安装依赖时需要", "可访问 Python 软件源"],
        ],
        [1.35, 2.35, 2.8],
    )
    add_body(
        doc,
        "主要依赖已固定在 requirements.txt，包括 pandas、numpy、scikit-learn、XGBoost、"
        "PyTorch、PyTorch Geometric、NetworkX、SHAP 和 openpyxl。"
    )

    doc.add_section(WD_SECTION.NEW_PAGE)
    add_heading(doc, "3. 项目包目录", 1)
    add_table(
        doc,
        [
            ["目录或文件", "用途"],
            ["src/", "完整模型主程序"],
            ["scripts/", "时间切分验证和文档生成等辅助源码"],
            ["data/", "accounts.xlsx、transactions.xlsx、labels.xlsx"],
            ["outputs/final_graphsage_result/", "已完成运行的最终模型结果"],
            ["outputs/time_split_validation/", "时间切分泛化验证结果"],
            ["docs/", "技术文档、模型说明、框架图和特征字典"],
            ["requirements.txt", "依赖及版本清单"],
            ["install_env.ps1", "创建虚拟环境并安装依赖"],
            ["run_model.ps1", "调用主程序并写入新结果"],
            ["一键安装环境.bat", "Windows 图形化安装入口"],
            ["一键运行模型.bat", "Windows 图形化运行入口"],
        ],
        [2.25, 4.25],
    )

    add_heading(doc, "4. 首次安装步骤", 1)
    add_steps(
        doc,
        [
            "将项目 ZIP 完整解压到不含特殊权限限制的本地目录。",
            "安装 Python 3.12 64 位，安装时勾选 Add Python to PATH。",
            "双击“一键安装环境.bat”，脚本将在项目目录创建 .venv。",
            "等待 requirements.txt 中的依赖全部安装完成。",
            "看到 Environment installed 提示后关闭窗口。",
        ],
    )
    add_body(
        doc,
        "命令行等价操作：powershell -ExecutionPolicy Bypass -File .\\install_env.ps1",
        bold_lead="命令行等价操作：",
    )

    add_heading(doc, "5. 模型运行步骤", 1)
    add_steps(
        doc,
        [
            "确认 data 目录中的三个 Excel 文件存在且文件名未改变。",
            "双击“一键运行模型.bat”。",
            "程序依次执行数据校验、特征构建、五折 OOF 训练、全量训练、风险融合和链路挖掘。",
            "等待 Model completed 提示。",
            "在 outputs/run_时间戳 目录查看本次运行结果。",
        ],
    )
    add_body(
        doc,
        "命令行等价操作：powershell -ExecutionPolicy Bypass -File .\\run_model.ps1",
        bold_lead="命令行等价操作：",
    )

    doc.add_section(WD_SECTION.NEW_PAGE)
    add_heading(doc, "6. 输入数据", 1)
    add_table(
        doc,
        [
            ["文件", "作用", "关键内容"],
            ["accounts.xlsx", "账户节点信息", "账户脱敏 ID、开户时长、地区、客户类型等"],
            ["transactions.xlsx", "有向交易边", "付款账户、收款账户、交易时间、金额"],
            ["labels.xlsx", "监督标签说明", "0 普通账户、1 嫌疑人、2 受害人"],
        ],
        [1.45, 1.55, 3.5],
    )
    add_body(
        doc,
        "标签 1 作为嫌疑人正样本；标签 0 作为普通账户负样本；标签 2 不参与二分类监督损失，"
        "只用于辅助审计。链路行为证据不使用嫌疑人或受害人标签。"
    )

    add_heading(doc, "7. 输出结果与验收", 1)
    add_table(
        doc,
        [
            ["结果文件", "验收内容"],
            ["account_risk_scores.csv", "账户 precision_score、recall_score、p_graphsage 和解释"],
            ["metrics.json", "OOF ROC-AUC、PR-AUC、Recall@50/100/200/500"],
            ["suspicious_paths.csv", "遗传算法输出的可疑资金链路及行为证据"],
            ["suspicious_path_edges.csv", "每条链路的逐跳方向、时间和金额"],
            ["feature_importance.csv", "特征贡献排序"],
            ["communities.csv", "可疑链路节点的团伙连通分量"],
            ["baseline_comparison.csv", "规则、传统模型、GraphSAGE和融合模型OOF对比"],
            ["label_leakage_audit.json", "模型特征白名单与标签泄露审计"],
            ["top20_related_accounts.csv", "高风险种子账户的Top20关联账户"],
            ["fund_flow_patterns.csv", "资金汇聚、分散、快进快出和多跳模式"],
            ["case_studies/", "5个典型案例和资金链路PNG"],
            ["judgment_reports/", "5份辅助研判报告"],
            ["temporal_split_metrics.json", "诊断性时间切分结果"],
            ["fraud_graph_results.xlsx", "便于人工查看的汇总工作簿"],
            ["run_summary.md", "本次运行摘要"],
        ],
        [2.25, 4.25],
    )
    add_bullets(
        doc,
        [
            "数据读取应显示 11,087 个账户和 904,395 条交易。",
            "风险评分表应包含 p_graphsage 字段。",
            "label_leakage_audit.json 的 passed 应为 true。",
            "案例目录应包含不少于5份报告和5张链路图。",
            "链路解释不得使用“包含嫌疑人”或“触达受害人”作为命中规则。",
            "程序正常结束后应生成完整的 CSV、JSON、Markdown 和 Excel 结果。",
        ],
    )

    add_heading(doc, "8. 平台表单填写", 1)
    add_table(
        doc,
        [
            ["平台字段", "填写建议"],
            ["作品名称", "基于资金图谱的涉诈账户发现与可疑链路解释"],
            ["访问地址", "留空（当前成果无 Web 前端）"],
            ["端口号", "留空"],
            ["访问路径", "留空"],
            ["部署文档", "上传“资金图谱反诈模型_部署文档.docx”"],
            ["项目包", "上传“比赛提交_可运行项目成果.zip”"],
        ],
        [1.55, 4.95],
    )

    add_heading(doc, "9. 常见问题", 1)
    add_body(doc, "依赖安装失败：确认 Python 为 3.12 64 位，并检查网络或 Python 软件源是否可访问。")
    add_body(doc, "提示找不到环境：先运行一键安装环境，再运行模型。")
    add_body(doc, "提示找不到数据：确认三个英文文件名未修改，并位于项目包 data 目录。")
    add_body(doc, "运行时间较长：GraphSAGE 和五折 OOF 会在 CPU 上重复训练，属于正常现象。")
    add_body(doc, "中文显示异常：不影响模型计算；建议使用 Windows Terminal 或 UTF-8 终端查看日志。")

    doc.core_properties.title = "资金图谱反诈模型部署文档"
    doc.core_properties.subject = "比赛可运行项目成果部署说明"
    doc.core_properties.author = "参赛团队"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
