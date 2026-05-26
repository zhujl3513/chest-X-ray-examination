from __future__ import annotations

from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SRC_DOCX = ROOT / "毕业设计论文_图表优化版_20260527.docx"
FALLBACK_DOCX = ROOT / "毕业设计论文.docx"
OUT_DOCX = ROOT / "毕业设计论文_图表算法完整优化版_20260527.docx"

FONT_CN = "Microsoft YaHei"
FONT_SERIF = "SimSun"
COLOR_INK = "203047"
COLOR_BLUE = "2F80ED"
COLOR_PANEL = "F6F9FC"
COLOR_HEADER = "EAF2FF"
COLOR_LINE = "B7C7DA"


def set_run_font(run, size: float | None = None, bold: bool | None = None, color: str | None = None) -> None:
    run.font.name = FONT_CN
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    run._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def set_para_text(paragraph, text: str, *, size: float = 10.5, bold: bool = False) -> None:
    clear_paragraph(paragraph)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, color=COLOR_INK)
    paragraph.paragraph_format.first_line_indent = None
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.25


def clear_paragraph(paragraph) -> None:
    p = paragraph._p
    for child in list(p):
        if child.tag == qn("w:pPr"):
            continue
        p.remove(child)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, color: str = COLOR_LINE, size: str = "6") -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_cell_text(cell, text: str, *, bold: bool = False, size: float = 9.5, color: str = COLOR_INK) -> None:
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    cell.text = ""
    for para_index, raw_line in enumerate(text.splitlines() or [""]):
        para = cell.paragraphs[0] if para_index == 0 else cell.add_paragraph()
        para.paragraph_format.space_after = Pt(1)
        para.paragraph_format.line_spacing = 1.12
        run = para.add_run(raw_line)
        set_run_font(run, size=size, bold=bold, color=color)


def set_table_widths(table, widths: list[int]) -> None:
    for row in table.rows:
        for idx, width in enumerate(widths):
            if idx < len(row.cells):
                row.cells[idx].width = Pt(width)


def find_paragraph_index(doc: Document, needle: str, start: int = 0) -> int:
    for idx, paragraph in enumerate(doc.paragraphs[start:], start):
        if needle in paragraph.text:
            return idx
    raise ValueError(f"未找到段落: {needle}")


def remove_paragraphs(doc: Document, start: int, end: int) -> object:
    paragraphs = doc.paragraphs
    if start <= 0:
        raise ValueError("本脚本需要保留插入锚点，start 不能为 0")
    anchor = paragraphs[start - 1]._p
    for paragraph in paragraphs[start:end]:
        paragraph._element.getparent().remove(paragraph._element)
    return anchor


def add_paragraph_after(doc: Document, anchor, text: str = "", *, bold: bool = False, size: float = 10.5):
    paragraph = doc.add_paragraph()
    if text:
        run = paragraph.add_run(text)
        set_run_font(run, size=size, bold=bold, color=COLOR_INK)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.25
    anchor.addnext(paragraph._p)
    return paragraph._p


def add_algorithm_table_after(
    doc: Document,
    anchor,
    title: str,
    summary: str,
    rows: Iterable[tuple[str, str, str]],
):
    anchor = add_paragraph_after(doc, anchor, title, bold=True, size=11.0)
    table = doc.add_table(rows=2, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    title_cell = table.rows[0].cells[0].merge(table.rows[0].cells[2])
    set_cell_text(title_cell, summary, bold=True, size=9.5, color=COLOR_INK)
    shade_cell(title_cell, COLOR_HEADER)
    header_cells = table.rows[1].cells
    for cell, text in zip(header_cells, ("步骤/模块", "Word格式算法描述", "项目代码依据")):
        set_cell_text(cell, text, bold=True, size=9.0, color=COLOR_INK)
        shade_cell(cell, COLOR_PANEL)
    for step, desc, code_ref in rows:
        cells = table.add_row().cells
        set_cell_text(cells[0], step, bold=True, size=8.8, color=COLOR_BLUE)
        set_cell_text(cells[1], desc, size=8.8)
        set_cell_text(cells[2], code_ref, size=8.4)
        shade_cell(cells[0], "FFFFFF")
        shade_cell(cells[1], "FFFFFF")
        shade_cell(cells[2], "FFFFFF")
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_table_widths(table, [72, 270, 180])
    anchor.addnext(table._tbl)
    anchor = table._tbl
    anchor = add_paragraph_after(
        doc,
        anchor,
        "说明：该算法表依据项目实际训练和推理代码整理，便于在 Word 中直接阅读、答辩展示和后续修改。",
        size=9.0,
    )
    return anchor


def replace_text_in_paragraphs(doc: Document) -> None:
    replacements = {
        "3.3.3 动态Batch构建与增量门控算法": "3.3.3 小目标聚焦增强与增量门控算法",
        "为在不增加磁盘IO的前提下提升弱类梯度曝光率，并防止激进增强导致的主流类性能断崖，本文设计了数据级与调度级协同干预算法。": (
            "为适应跨数据集胸部X线图像中病灶尺度差异大、弱类样本稀疏和边界模糊的问题，"
            "项目在训练入口动态注入肺野ROI裁剪、小目标聚焦裁剪、CLAHE、Gamma、轻噪声等医学增强，"
            "并根据YOLO标签自动构建长尾类别权重。该方式不额外复制图片，能够提升小病灶与弱类样本的有效梯度曝光。"
        ),
        "算法2在DataLoader阶段通过真实阳性回放与小目标聚焦，确保每个Mini-batch的梯度多样性；算法3作为顶层“安全阀”，通过验证集指标的门控校验，确保底层优化始终被约束在全局泛化能力不退化的安全边界内。": (
            "算法2描述训练数据进入模型前的增强与长尾权重构建流程；算法3描述阶段化训练、渐进解冻和智能早停门控。"
            "两者共同构成训练侧的稳定提升机制，使模型在追求mAP50-95、Recall等指标提升时仍能控制过拟合和指标回落。"
        ),
        "系统整合了8723篇医学影像PDF文献，其中包含：": (
            "系统知识库以 E:\\biyesheji\\论文pdf 为原始来源，目录下共8723个文件，其中8664个为标准.pdf文件；"
            "另有约30个非.pdf扩展名但文件头为PDF的文档，其余为下载过程产生的辅助文件或异常文件。"
            "知识库构建阶段以可解析PDF为有效输入，避免将辅助文件误计为论文篇数。"
        ),
        "8725篇arXiv平台上与肺炎/胸部影像相关的论文（经“pneumonia”“chest x-ray”“consolidation”等多关键词筛选）；": (
            "文献来源覆盖胸部X线、肺炎、实变、肺不张、结节、胸腔积液等影像学主题，"
            "并结合项目中的14类检测标签组织疾病术语和鉴别诊断知识。"
        ),
        "8594篇中文临床指南与专家共识；": (
            "处理流程包括PDF解析、文本清洗、语义切分、Embedding向量化、FAISS索引构建和来源元数据保留。"
        ),
        "全部由以上两部分组成通用医学影像分析论文及结构化疾病知识库（覆盖14类病变的影像学术语、鉴别诊断要点、临床关联分析等）。": (
            "该知识库定位为医学影像辅助分析的外部证据库，用于约束报告生成内容，而不是替代医生基于完整病历作出的临床诊断。"
        ),
        "上述文献经关键词筛查、去重、清洗后，按语义段落切分为700字符窗口（相邻窗口保留120字符重叠），由中文医学Embedding模型（Qwen3-Embedding-8B）编码为1024维稠密向量，并采用FAISS[35]建立索引。知识库构建参考了RAG在临床报告生成中的应用[40]。": (
            "上述文献经关键词筛查、去重、清洗后，按语义段落切分为约700字符窗口，并保留相邻窗口重叠；"
            "由Qwen3-Embedding-8B生成稠密向量，采用FAISS建立相似度索引。知识库构建参考了RAG在临床报告生成中的应用[40]。"
        ),
        "推理时，系统提取检测模型输出的Top-K病灶类别与置信度，结合患者主诉生成查询向量，在向量库中召回Top-10候选病理机制与影像表现片段，并经去重筛选后注入大模型上下文。检索到的文献来源信息（论文标题、arXiv编号）同时作为附录注入输出报告中，使推理过程具备完整的可溯源链条。": (
            "推理时，系统提取检测模型输出的高置信病灶类别与患者主诉共同构造查询向量。"
            "当前主系统采用Top-10候选召回策略，并在相似度、关键词命中和Reranker精排后去重压缩为最多6条上下文片段注入大模型。"
            "检索到的来源信息同步进入报告上下文，使推理过程具备可追溯证据链。"
        ),
        "Top-K（K=5）医学知识片段": "Top-10候选医学知识片段，并去重压缩为最多6条上下文",
        "FAISS向量库，Top-K=5检索": "FAISS向量库，Top-10候选召回并精排去重",
        "召回Top-5最相关的病理机制与影像表现片段": "召回Top-10候选病理机制与影像表现片段，经精排去重后保留最多6条上下文",
        "可召回Top-5相关医学片段注入LLM上下文": "可召回Top-10候选医学片段，并经精排去重后注入LLM上下文",
    }
    for paragraph in doc.paragraphs:
        original = paragraph.text
        if original in replacements:
            set_para_text(paragraph, replacements[original])
            continue
        updated = original
        for old, new in replacements.items():
            updated = updated.replace(old, new)
        if updated != original:
            set_para_text(paragraph, updated)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    original = paragraph.text
                    updated = original
                    for old, new in replacements.items():
                        updated = updated.replace(old, new)
                    if updated != original:
                        set_para_text(paragraph, updated, size=9.0)


def replace_algorithm_blocks(doc: Document) -> None:
    alg3_start = find_paragraph_index(doc, "算法3：增量门控推进调度算法")
    alg3_end = find_paragraph_index(doc, "3.3.4 骨干特征增强模块", alg3_start)
    anchor = remove_paragraphs(doc, alg3_start, alg3_end)
    add_algorithm_table_after(
        doc,
        anchor,
        "算法3 阶段化训练与智能早停门控算法",
        "目标：在多阶段训练中统一管理冻结层、渐进解冻、验证指标监控和早停决策，优先保留最佳权重而不是盲目延长训练。",
        [
            ("输入", "阶段训练配置、初始权重、数据集YAML、freeze、progressive_unfreeze_epoch、patience和SmartEarlyStopping阈值。", "train_yolo_detection_v1.py: 配置解析与训练入口"),
            ("输出", "best.pt、last.pt、results.csv、experiment_summary.json和阶段训练日志。", "训练结束汇总与_manifest写入"),
            ("1", "读取YAML与命令行覆盖参数，优先加载项目内置Ultralytics实现，并设置CUDA、显存分配和数据加载运行参数。", "BOOTSTRAP_EMBEDDED_ULTRALYTICS / _configure_torch_runtime"),
            ("2", "构建YOLO检测模型，按freeze参数冻结指定骨干层，检测头和颈部网络优先参与微调。", "model.train(..., freeze=...)"),
            ("3", "达到progressive_unfreeze_epoch后进入渐进解冻窗口，释放更多特征层参与训练，同时保留必要的稳定层。", "BIYESHEJI_PROGRESSIVE_UNFREEZE_EPOCH"),
            ("4", "每个epoch后执行验证，采集mAP50-95、mAP50、Precision、Recall、训练损失和验证损失。", "BaseTrainer.validate回调补丁"),
            ("5", "SmartEarlyStopping综合判断主指标提升、mAP50回落、过拟合、loss恶化、指标下限和零指标异常；无有效提升或明显退化时停止当前阶段。", "SmartEarlyStopping.__call__"),
            ("6", "训练完成后读取results.csv中的最佳行，保留best.pt作为下一阶段或系统推理的可靠输入。", "_read_results_best_row / experiment_summary"),
        ],
    )

    alg2_start = find_paragraph_index(doc, "算法2：面向长尾与小目标的动态Batch构建")
    alg2_end = find_paragraph_index(doc, "算法3 阶段化训练与智能早停门控算法", alg2_start)
    anchor = remove_paragraphs(doc, alg2_start, alg2_end)
    add_algorithm_table_after(
        doc,
        anchor,
        "算法2 小目标聚焦增强与长尾类别权重构建算法",
        "目标：在不复制原始图片的前提下提高弱类、小目标和弱边界病灶的有效曝光，降低跨数据集训练中的类别偏置。",
        [
            ("输入", "训练集图像与YOLO标签、数据增强开关、ROI/patch裁剪参数、cls_per_class_weights_mode、batch/workers/cache配置。", "configs/train_lines/*.yaml"),
            ("输出", "医学增强流水线、长尾类别权重、稳定DataLoader和进入训练循环的增强batch。", "Albumentations补丁与DataLoader补丁"),
            ("1", "读取训练配置，将医学增强、ROI裁剪、小目标裁剪、类别权重和DataLoader参数写入BIYESHEJI_*运行环境。", "配置准备与_set_runtime_env_var"),
            ("2", "若启用LungROIAutoCrop，则基于胸片前景区域自适应裁剪肺野，并同步修正YOLO格式边界框。", "LungROIAutoCrop.apply_to_bboxes"),
            ("3", "若启用LungPatchCrop，则优先围绕面积较小的真实框进行局部裁剪和缩放，提升结节、胸膜增厚等小病灶可见性。", "LungPatchCrop._resolve_crop"),
            ("4", "叠加CLAHE、亮度对比度、Gamma、轻噪声、灰度化和压缩扰动等医学增强，增强跨设备、跨来源图像鲁棒性。", "_patch_ultralytics_albumentations"),
            ("5", "扫描训练标签，按inverse_log等模式自动生成每类BCE权重，使长尾弱类获得更高分类梯度贡献。", "_build_per_class_weights"),
            ("6", "构建InfiniteDataLoader，启用pin_memory、prefetch_factor和persistent_workers，验证集可单独限制batch/workers以减少显存波动。", "_patch_ultralytics_dataloader"),
        ],
    )

    alg1_start = find_paragraph_index(doc, "算法1：MedicalDetect非对称解耦前向传播")
    alg1_end = find_paragraph_index(doc, "3.3.3 小目标聚焦增强与增量门控算法", alg1_start)
    anchor = remove_paragraphs(doc, alg1_start, alg1_end)
    add_algorithm_table_after(
        doc,
        anchor,
        "算法1 MedicalDetect非对称解耦检测头前向传播算法",
        "目标：将YOLO检测头中的边界框回归与类别判断进一步解耦，使定位分支保留局部边缘梯度，分类分支获得更强纹理和上下文表征。",
        [
            ("输入", "PAN-FPN输出的多尺度特征图F3、F4、F5；YOLO原始box head与cls head；类别数nc；reg_max。", "MedicalDetect.forward_head"),
            ("输出", "边界框分布boxes、类别分数scores、精细化分类特征feats。", "return dict(boxes, scores, feats)"),
            ("1", "按P3、P4、P5三个尺度接收特征图，并为每个尺度分别建立回归细化分支和分类细化分支。", "MedicalDetect._refine_features"),
            ("2", "回归分支采用1x1卷积进行通道压缩与恢复，中间接入MedicalSimAM，突出病灶边界和局部灰度变化。", "self.box_refine"),
            ("3", "分类分支采用3x3深度可分离卷积扩大有效感受野，再接入MedicalSimAM增强纹理响应，最后通过1x1卷积调整通道。", "self.cls_refine"),
            ("4", "将细化后的回归特征送入原始box head，reshape为batch维度下的4*reg_max边界框分布。", "box_head[i](box_feats[i]).view(...)"),
            ("5", "将细化后的分类特征送入原始cls head，reshape为batch维度下的nc类别分数。", "cls_head[i](cls_feats[i]).view(...)"),
            ("6", "沿网格维拼接三个尺度的boxes和scores，并返回分类特征，供推理或多任务辅助分支继续使用。", "torch.cat(..., dim=-1)"),
        ],
    )


def normalize_document_style(doc: Document) -> None:
    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            if run.text:
                set_run_font(run, size=run.font.size.pt if run.font.size else None, bold=run.bold)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        if run.text:
                            set_run_font(run, size=run.font.size.pt if run.font.size else None, bold=run.bold)


def main() -> None:
    src = SRC_DOCX if SRC_DOCX.exists() else FALLBACK_DOCX
    if not src.exists():
        raise FileNotFoundError(f"未找到论文源文件: {src}")
    doc = Document(src)
    replace_text_in_paragraphs(doc)
    replace_algorithm_blocks(doc)
    normalize_document_style(doc)
    doc.save(OUT_DOCX)
    print(OUT_DOCX)


if __name__ == "__main__":
    main()
