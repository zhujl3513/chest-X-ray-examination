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


def set_code_run_font(run, size: float = 8.6, bold: bool = False) -> None:
    run.font.name = "Consolas"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    run._element.rPr.rFonts.set(qn("w:ascii"), "Consolas")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(COLOR_INK)


def add_algorithm_pseudocode_after(doc: Document, anchor, title: str, code: str):
    anchor = add_paragraph_after(doc, anchor, title, bold=True, size=11.0)
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    shade_cell(cell, "F7FAFD")
    set_cell_border(cell, color="B8C6D8", size="5")
    cell.text = ""
    for idx, raw_line in enumerate(code.strip("\n").splitlines()):
        paragraph = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.05
        run = paragraph.add_run(raw_line.rstrip())
        set_code_run_font(run)
    anchor.addnext(table._tbl)
    return table._tbl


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
    add_algorithm_pseudocode_after(
        doc,
        anchor,
        "算法3：阶段化训练与智能早停门控算法",
        r"""
Input:
    cfg_yaml, data_yaml, init_weights
    freeze, progressive_unfreeze_epoch, patience
    metric_delta, map50_drop, recall_delta, loss_delta
Output:
    best.pt, last.pt, results.csv, experiment_summary.json

1:  cfg <- load_yaml(cfg_yaml)
2:  prefer_repo_ultralytics(ROOT / "ultralytics")
3:  set CUDA_VISIBLE_DEVICES, PYTORCH_CUDA_ALLOC_CONF
4:  set_env_from_cfg(cfg, prefix="BIYESHEJI_")
5:  model <- YOLO(init_weights)
6:  model.detect_head <- MedicalDetect or MedicalMultiTaskDetect
7:  apply_freeze(model, freeze)
8:  best_metric <- -inf
9:  best_map50  <- -inf
10: no_improve <- 0
11: degrade_epochs <- 0
12: loss_worse_epochs <- 0

13: for epoch in 1..cfg.epochs do
14:     if epoch == progressive_unfreeze_epoch then
15:         release_backbone_layers(model, cfg.progressive_unfreeze_freeze)
16:         metric_at_unfreeze <- best_metric
17:     end if

18:     train_one_epoch(model, data_yaml, cfg)
19:     metrics <- validate(model)
20:     metric <- metrics["mAP50-95(B)"]
21:     map50  <- metrics["mAP50(B)"]
22:     recall <- metrics["metrics/recall(B)"]
23:     val_loss <- metrics["val/box_loss"] + metrics["val/cls_loss"] + metrics["val/dfl_loss"]

24:     metric_improved <- metric > best_metric + metric_delta
25:     map50_improved  <- map50  > best_map50  + cfg.smart_early_stop_map50_delta
26:     recall_improved <- recall > best_recall + recall_delta
27:     loss_improved   <- val_loss < best_val_loss - loss_delta

28:     if metric_improved or (loss_improved and metric >= best_metric) or
29:        (map50_improved or recall_improved) then
30:         save_checkpoint(model, "best.pt")
31:         update_best_metrics()
32:         no_improve <- 0
33:         degrade_epochs <- 0
34:         loss_worse_epochs <- 0
35:         continue
36:     end if

37:     no_improve <- no_improve + 1
38:     if metric < best_metric - cfg.smart_early_stop_metric_drop then
39:         degrade_epochs <- degrade_epochs + 1
40:     end if
41:     if map50 < best_map50 - map50_drop then
42:         map50_degrade_epochs <- map50_degrade_epochs + 1
43:     end if
44:     if validation_loss_regresses(metrics) and metric <= best_metric then
45:         loss_worse_epochs <- loss_worse_epochs + 1
46:     end if

47:     stop_by_plateau <- no_improve >= patience
48:     stop_by_degrade <- degrade_epochs >= cfg.smart_early_stop_degrade_patience
49:     stop_by_loss    <- loss_worse_epochs >= cfg.smart_early_stop_loss_patience
50:     stop_by_floor   <- below_metric_floor(metrics)
51:     stop_by_zero    <- zero_metric_detected(metrics)

52:     if epoch >= cfg.smart_early_stop_min_epochs and
53:        (stop_by_plateau or stop_by_degrade or stop_by_loss or stop_by_floor or stop_by_zero) then
54:         break
55:     end if
56: end for

57: export_summary(best.pt, results.csv, experiment_summary.json)
58: return best.pt
""",
    )

    alg2_start = find_paragraph_index(doc, "算法2：面向长尾与小目标的动态Batch构建")
    alg2_end = find_paragraph_index(doc, "算法3：阶段化训练与智能早停门控算法", alg2_start)
    anchor = remove_paragraphs(doc, alg2_start, alg2_end)
    add_algorithm_pseudocode_after(
        doc,
        anchor,
        "算法2：小目标聚焦增强与长尾类别权重构建算法",
        r"""
Input:
    D_train = {(image_i, label_i)}
    cfg: roi_crop, patch_crop, medical_enhance
    cls_per_class_weights_mode, batch, workers, cache
Output:
    train_loader, transform_pipeline, class_weights

1:  transform_pipeline <- []
2:  if cfg.roi_crop.enabled then
3:      transform_pipeline.append(
4:          LungROIAutoCrop(
5:              margin=cfg.roi_crop.margin,
6:              min_area_ratio=cfg.roi_crop.min_area_ratio,
7:              p=cfg.roi_crop.p))
8:  end if

9:  if cfg.patch_crop.enabled then
10:     transform_pipeline.append(
11:         LungPatchCrop(
12:             min_scale=cfg.patch_crop.min_scale,
13:             max_scale=cfg.patch_crop.max_scale,
14:             jitter=cfg.patch_crop.jitter,
15:             focus_small=True,
16:             p=cfg.patch_crop.p))
17: end if

18: if cfg.medical_enhance.enabled then
19:     transform_pipeline.append(CLAHE(p=cfg.clahe_p))
20:     transform_pipeline.append(RandomBrightnessContrast(p=cfg.brightness_contrast_p))
21:     transform_pipeline.append(RandomGamma(p=cfg.gamma_p))
22:     transform_pipeline.append(GaussNoise(p=cfg.gauss_noise_p))
23:     transform_pipeline.append(ToGray(p=cfg.to_gray_p))
24: end if

25: class_count[0..nc-1] <- 0
26: for label_file in D_train.labels do
27:     for each object in read_yolo_label(label_file) do
28:         c <- object.class_id
29:         class_count[c] <- class_count[c] + 1
30:     end for
31: end for

32: if cls_per_class_weights_mode == "inverse_log" then
33:     for c in 0..nc-1 do
34:         class_weights[c] <- mean(log(1 + class_count)) / log(1 + class_count[c])
35:     end for
36:     class_weights <- clip_and_normalize(class_weights)
37: else
38:     class_weights <- manual_or_default_weights(cfg)
39: end if

40: set_env("BIYESHEJI_CLS_PER_CLASS_WEIGHTS", class_weights)
41: set_env("BIYESHEJI_ROI_CROP", cfg.roi_crop.enabled)
42: set_env("BIYESHEJI_PATCH_CROP", cfg.patch_crop.enabled)
43: set_env("BIYESHEJI_MEDICAL_ENHANCE", cfg.medical_enhance.enabled)

44: train_loader <- InfiniteDataLoader(
45:     dataset=D_train,
46:     batch_size=min(batch, len(D_train)),
47:     shuffle=True,
48:     num_workers=resolve_workers(workers),
49:     pin_memory=True,
50:     prefetch_factor=cfg.prefetch_factor,
51:     persistent_workers=True,
52:     collate_fn=dataset.collate_fn)

53: return train_loader, transform_pipeline, class_weights
""",
    )

    alg1_start = find_paragraph_index(doc, "算法1：MedicalDetect非对称解耦前向传播")
    alg1_end = find_paragraph_index(doc, "3.3.3 小目标聚焦增强与增量门控算法", alg1_start)
    anchor = remove_paragraphs(doc, alg1_start, alg1_end)
    add_algorithm_pseudocode_after(
        doc,
        anchor,
        "算法1：MedicalDetect非对称解耦检测头前向传播算法",
        r"""
Input:
    X = [F3, F4, F5]              # PAN-FPN多尺度特征
    box_head, cls_head            # YOLO原始回归头与分类头
    nc, reg_max
Output:
    boxes, scores, feats

1:  box_feats <- []
2:  cls_feats <- []
3:  for i in {0, 1, 2} do
4:      # 回归分支：保留局部边界和灰度梯度
5:      B <- Conv1x1(X[i])
6:      B <- MedicalSimAM(B)
7:      B <- Conv1x1(B)
8:      box_feats.append(B)

9:      # 分类分支：扩大纹理感受野并增强病灶语义
10:     C <- DWConv3x3(X[i])
11:     C <- MedicalSimAM(C)
12:     C <- Conv1x1(C)
13:     cls_feats.append(C)
14: end for

15: batch <- X[0].shape[0]
16: boxes_list <- []
17: scores_list <- []
18: for i in {0, 1, 2} do
19:     box_i <- box_head[i](box_feats[i])
20:     box_i <- reshape(box_i, batch, 4 * reg_max, -1)
21:     boxes_list.append(box_i)

22:     score_i <- cls_head[i](cls_feats[i])
23:     score_i <- reshape(score_i, batch, nc, -1)
24:     scores_list.append(score_i)
25: end for

26: boxes  <- concat(boxes_list, dim=-1)
27: scores <- concat(scores_list, dim=-1)
28: feats  <- cls_feats
29: return boxes, scores, feats
""",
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
