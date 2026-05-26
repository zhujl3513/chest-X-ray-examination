from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
SRC_DOCX = ROOT / "毕业设计论文20260527.docx"
OUT_DOCX = ROOT / "毕业设计论文20260527_引用附录致谢优化版.docx"

FONT_CN = "SimSun"
FONT_CODE = "Consolas"
CITE_RE = re.compile(
    r"(?<!第)(?:[\[［](?:[1-9]\d*)(?:\s*(?:[,，、;；-])\s*(?:[1-9]\d*))*[\]］])+"
)


def set_run_font(run, size: float | None = None, *, superscript: bool = False) -> None:
    run.font.name = FONT_CN
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    run._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
    if size is not None:
        run.font.size = Pt(size)
    run.font.superscript = superscript


def clear_paragraph(paragraph) -> None:
    p = paragraph._p
    for child in list(p):
        if child.tag == qn("w:pPr"):
            continue
        p.remove(child)


def set_paragraph_text(paragraph, text: str, *, size: float = 10.5) -> None:
    clear_paragraph(paragraph)
    run = paragraph.add_run(text)
    set_run_font(run, size=size)
    paragraph.paragraph_format.line_spacing = 1.25
    paragraph.paragraph_format.space_after = Pt(4)


def replace_exact(doc: Document, old: str, new: str) -> bool:
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() == old.strip():
            set_paragraph_text(paragraph, new)
            return True
    return False


def replace_startswith(doc: Document, prefix: str, new: str) -> bool:
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith(prefix):
            set_paragraph_text(paragraph, new)
            return True
    return False


def replace_contains(doc: Document, needle: str, new: str) -> bool:
    for paragraph in doc.paragraphs:
        if needle in paragraph.text:
            set_paragraph_text(paragraph, new)
            return True
    return False


def last_heading_index(doc: Document, heading: str) -> int:
    matches = [i for i, paragraph in enumerate(doc.paragraphs) if paragraph.text.strip() == heading]
    if not matches:
        raise ValueError(f"未找到标题: {heading}")
    return matches[-1]


def next_heading_index(doc: Document, heading_prefix: str, start: int) -> int:
    for i in range(start + 1, len(doc.paragraphs)):
        if doc.paragraphs[i].text.strip().startswith(heading_prefix):
            return i
    raise ValueError(f"未找到标题: {heading_prefix}")


def superscript_body_citations(doc: Document, ref_start: int) -> int:
    changed = 0
    for paragraph in doc.paragraphs[:ref_start]:
        text = paragraph.text
        matches = list(CITE_RE.finditer(text))
        if not matches:
            continue
        clear_paragraph(paragraph)
        pos = 0
        for match in matches:
            if match.start() > pos:
                run = paragraph.add_run(text[pos : match.start()])
                set_run_font(run)
            cite_run = paragraph.add_run(match.group(0))
            set_run_font(cite_run, size=8.5, superscript=True)
            pos = match.end()
            changed += 1
        if pos < len(text):
            run = paragraph.add_run(text[pos:])
            set_run_font(run)
        paragraph.paragraph_format.line_spacing = 1.25
    return changed


def format_references(doc: Document, ref_start: int, appendix_start: int) -> None:
    for paragraph in doc.paragraphs[ref_start + 1 : appendix_start]:
        text = paragraph.text.strip()
        if not text:
            continue
        if re.match(r"[\[［]\d+[\]］]", text):
            paragraph.paragraph_format.left_indent = Pt(21)
            paragraph.paragraph_format.first_line_indent = Pt(-21)
            paragraph.paragraph_format.space_after = Pt(2)
            for run in paragraph.runs:
                set_run_font(run, size=10.0)


def audit_citations(doc: Document, ref_start: int, appendix_start: int) -> tuple[list[int], list[int], list[int]]:
    body = "\n".join(paragraph.text for paragraph in doc.paragraphs[:ref_start])
    refs = "\n".join(paragraph.text for paragraph in doc.paragraphs[ref_start:appendix_start])
    body_nums: list[int] = []
    for match in CITE_RE.finditer(body):
        body_nums.extend(int(n) for n in re.findall(r"\d+", match.group(0)))
    ref_nums: list[int] = []
    for line in refs.splitlines():
        m = re.match(r"\s*[\[［](\d+)[\]］]", line)
        if m:
            ref_nums.append(int(m.group(1)))
    missing = sorted(set(body_nums) - set(ref_nums))
    unreferenced = sorted(set(ref_nums) - set(body_nums))
    gaps = [n for n in range(1, max(ref_nums) + 1 if ref_nums else 1) if n not in ref_nums]
    return missing, unreferenced, gaps


def optimize_body_text(doc: Document) -> None:
    replace_startswith(
        doc,
        "早期CXR智能分析多聚焦于图像级分类",
        "早期CXR智能分析多聚焦于图像级分类与弱监督定位（如CheXNet[9]、ChestX-ray8[10]、CheXpert[14]），但无法提供精确病灶边界。随着检测技术的发展，Faster R-CNN、YOLO系列等单/双阶段检测器被广泛应用于肺结节与多病种检测。Liu[27]等人验证了改进YOLOv5在肺结节检测中的有效性；Wu等人的综述指出[26]，医学影像检测的核心难点在于小目标占比高与弱边界模糊。尽管YOLO等模型在推理速度上具备优势，但在处理CXR中需要全局上下文协同判断的病灶（如心影增大、胸腔积液）时，CNN逐层传递的感受野机制仍存在局限。",
    )
    replace_startswith(
        doc,
        "RT-DETR与RF-DETR等实时Transformer检测器",
        "RT-DETR[32]与RF-DETR[33][41]等实时Transformer检测器进一步优化了多尺度特征融合与查询初始化机制，相关综述也表明Transformer在医学影像检测中具备全局建模优势[38]。但在本课题的实际训练与部署过程中，Transformer检测器在训练成本、显存占用和增量扩展灵活性方面仍存在一定限制。因此，本文最终将RF-DETR作为前期探索和对比参考，而选择部署更成熟、推理效率更高且便于工程集成的YOLOv11l作为检测主线。",
    )
    replace_startswith(
        doc,
        "在医学影像场景中，大语言模型不能脱离影像证据直接生成诊断结论。",
        "在医学影像场景中，大语言模型不能脱离影像证据直接生成诊断结论。视觉语言模型（如Qwen-VL[36]）为多模态理解提供了可行方向，但本文将LLM定位为结构化报告生成和医学解释模块，其输入受到YOLO检测结果、患者结构化信息和RAG检索片段的共同约束。通过将检测框、类别、置信度和医学文献片段注入提示词，系统尽量使报告内容围绕可见影像证据和可追溯知识展开，从而降低幻觉和过度诊断风险。",
    )
    replace_startswith(
        doc,
        "卷积神经网络（CNN）通过局部感知与权值共享机制",
        "卷积神经网络（CNN）通过局部感知与权值共享机制，奠定了现代计算机视觉的特征提取基础；ResNet[11]与ImageNet预训练范式[16]进一步推动了深层特征学习在医学影像中的迁移应用。在医学影像分析中，CNN能够有效捕获肺结节、浸润灶等局部纹理特征。然而，标准卷积的固定感受野难以自适应聚焦于对比度极低的微弱病灶。为此，注意力机制被广泛引入以重塑特征空间的权重分布。",
    )
    replace_startswith(
        doc,
        "（1）通道与空间混合注意力（CBAM）",
        "（1）通道与空间混合注意力（CBAM）：CBAM[12]依次从通道和空间两个维度推断注意力图，其思想与SE通道重标定机制[22]一脉相承。通道注意力通过全局最大/平均池化聚合空间信息，利用多层感知机（MLP）学习通道间依赖；空间注意力则沿通道轴池化，通过大核卷积定位关键区域。在胸部X线中，CBAM有助于模型在复杂解剖背景中抑制肋骨/锁骨干扰，聚焦病灶区域。",
    )
    replace_startswith(
        doc,
        "（2）无参注意力机制（SimAM）",
        "（2）无参注意力机制（SimAM）：与CBAM依赖额外网络层不同，SimAM[17]基于神经科学中的空间抑制现象，通过定义能量函数直接评估三维空间中的神经元重要性。其核心优势在于零参数引入，仅利用特征图的局部均值与方差进行解析计算。对于参数量敏感且易过拟合的医学小样本任务，SimAM能在不增加模型负担的前提下，有效提升对微小结节和弱边界病灶的特征响应。",
    )
    replace_startswith(
        doc,
        "目标检测旨在同时实现目标的分类与定位。",
        "目标检测旨在同时实现目标的分类与定位。早期两阶段算法（如Faster R-CNN[6]）依赖候选区域生成，定位精度高但链路冗长；单阶段算法（如YOLO系列[1][2][3][4][5]与SSD[7]）通过密集网格回归实现端到端检测，在推理效率上占据优势，成为医学影像工程部署的主流选择。YOLO系列从早期版本持续演进至YOLOv8[28]和YOLOv11[5]，在特征融合与损失设计上形成了成熟的工程范式。",
    )
    replace_startswith(
        doc,
        "以YOLOv11为例，其骨干网络采用C3k2等模块化设计",
        "以YOLOv11为例，其骨干网络采用C3k2等模块化设计，颈部通过PAN-FPN实现多尺度特征聚合，检测头采用解耦结构分别输出分类与回归分支。在损失函数设计上，YOLO体系主要包含三部分：分类损失（二元交叉熵BCE，支持多标签分类，可结合Focal Loss[8]抑制简单样本梯度）、回归损失（CIoU[25]/DIoU[24]，引入中心点距离与长宽比惩罚）及分布焦点损失（DFL，将边界框坐标建模为概率分布，提升对模糊边界的定位鲁棒性）。本文正是基于上述基础架构，针对医学影像长尾分布与弱边界特性，进行了增量学习策略与检测头细化改进。",
    )
    replace_startswith(
        doc,
        "大语言模型（LLM）在医学报告生成中潜力巨大",
        "大语言模型（LLM）在医学报告生成中潜力巨大，但固有的“幻觉”问题使其直接生成诊断结论存在极高的临床风险。检索增强生成（RAG）[34]通过引入外部知识库有效约束了生成边界。其核心机制为：首先将权威医学指南与文献通过嵌入模型（Embedding）向量化并构建索引（如FAISS[35]，中文嵌入资源可参考C-Pack[37]）；在推理阶段，根据患者症状与检测事实检索Top-K相关医学片段；最终，大语言模型（LLM）在严格的Prompt约束下，融合检测证据与检索知识，生成具备逻辑性与可溯源性的结构化报告。该机制实现了“感知-检索-推理”的解耦，是保障医疗AI输出安全性的关键路径。",
    )
    replace_startswith(
        doc,
        "胸部X线影像具有灰度分布集中、组织重叠严重、病灶边界模糊等物理特性。",
        "胸部X线影像具有灰度分布集中、组织重叠严重、病灶边界模糊等物理特性。直接将自然图像领域的深度学习范式迁移至CXR任务，常面临域偏移与过拟合风险。医学影像分割与检测领域中，U-Net[20]、Attention U-Net[21]、多尺度特征融合网络[23]和nnU-Net[29]等工作均强调结构先验与尺度建模的重要性。因此，医学影像的数据增强必须遵循解剖合理性与物理一致性原则。",
    )
    replace_startswith(
        doc,
        "为探索更高效的长程依赖与不规则病灶",
        "为探索更高效的长程依赖与不规则病灶（如新月形胸腔积液）建模，本文在代码层面实现了MedicalMambaBlock（状态空间模型）与MedicalC3k2DCN（可变形卷积接口[13]）。",
    )
    replace_startswith(
        doc,
        "需要严谨界定的是：受限于当前Windows环境",
        "需要严谨界定的是：受限于当前Windows环境与特定CUDA版本的算子兼容性，DCN算子在开启AMP时易触发显存异常，默认回退至标准卷积；Mamba模块[31]则因显存开销过大，仅作为架构储备参与部分受控实验。二者在当前阶段属于“面向未来医学影像大模型演进的代码级探索”，不作为本文核心指标提升的归因来源。",
    )
    replace_startswith(
        doc,
        "胸部X线影像具有灰度分布集中、组织重叠严重、病灶边界模糊等物理特性。直接将自然图像领域的增强方法迁移至CXR任务",
        "胸部X线影像具有灰度分布集中、组织重叠严重、病灶边界模糊等物理特性。直接将自然图像领域的增强方法迁移至CXR任务，可能破坏解剖结构或引入伪影。结合图像增强综述[42]及通用数据增强经验[43]，本文遵循解剖合理性与物理一致性原则，设计了三级增强策略：像素级灰度域增强、区域级空间增强、数据级分布增强。",
    )
    replace_startswith(
        doc,
        "不同X线设备、管电压及曝光参数导致图像整体亮度差异。",
        "不同X线设备、管电压及曝光参数导致图像整体亮度差异。Gamma校正通过 I_out = I_in^γ 的非线性变换模拟不同灰度映射曲线：当γ<1时提亮暗部肺野，当γ>1时压暗过曝区域。本文在γ∈[0.8, 1.2]范围内随机采样，触发概率0.05，使模型对成像参数变化具有鲁棒性。",
    )
    replace_startswith(
        doc,
        "根据表4-3中各类别标注框数量，计算每个类别的重复因子",
        "根据表4-3中各类别标注框数量，计算每个类别的重复因子，并参考Class-Balanced Loss中“有效样本数”的思想[46]控制长尾类别权重。训练时，每个batch按照重复因子对各类别图像进行采样，使Pneumothorax（451框）的采样概率约为Lung Opacity（13,800框）的3~5倍。",
    )
    replace_contains(
        doc,
        "为此，本文在中采用",
        "这一极限尝试带来了严峻的显存墙问题。为此，本文在RF-DETR训练中采用“梯度累积+AMP混合精度+Gradient Checkpointing”的组合显存优化策略，配合极低学习率（1e-4量级）与余弦退火调度，在保护预训练权重不发散的前提下维持训练稳定性。上述策略成功在20GB显存下跑通了Transformer的高分辨率训练，其经验直接指导了后续YOLO管线S3阶段（14类Backbone迁移）的冻结与学习率配置。",
    )
    replace_contains(
        doc,
        "本文在中尝试了增量门控推进思路",
        "针对长尾分布下弱类增强易导致主流类“灾难性遗忘”的问题，本文在RF-DETR训练中尝试了增量门控推进思路。核心设计包含两阶段隔离：先在Stable阶段建立无偏基准，再在Incremental阶段向弱类倾斜；同时以验证集全局mAP Guard作为安全阀，控制弱类推进节奏，防止单一类别优化破坏全局特征空间。",
    )
    replace_contains(
        doc,
        "在中验证的推进逻辑",
        "尽管受限于算力，RF-DETR未能完成全量14类的独立测试集评估，但其在RF-DETR实验中验证的推进逻辑，被吸收并改良至YOLO的动态Batch构建与增量门控算法中，成为本文对抗类别不均衡的重要方法论参考。此外，在弱类推进实践中积累了以下关键经验：一是“refine-from-good”需严格遵循冻结-解冻节奏与保守学习率，否则易出现灾难性遗忘；二是弱类增强需保证标注一致性，避免类别语义冲突导致的性能退化。",
    )


def optimize_rag_appendix_ack_refs(doc: Document) -> None:
    replace_startswith(
        doc,
        "具体检索流程如下：知识库中的所有文本经统一预处理",
        "具体检索流程如下：知识库中的所有文本经统一预处理（PDF解析、文本清洗、按语义段落切分）后，由中文医学Embedding模型编码为稠密向量。所有向量经L2归一化后，采用FAISS[35] IndexFlatIP建立内积相似度索引，支持高效的相似度检索。在推理阶段，系统从YOLO检测器输出中提取异常类别组合，与患者临床文本描述拼接构建语义查询向量，先召回Top-10候选文献片段，再经关键词命中、去重和Reranker精排压缩为最多6条上下文。检索结果被整理为结构化上下文（每篇标注来源与置信度），注入LLM的System Prompt，约束模型优先参考可追溯证据生成诊断推理与解释性语句。知识库的具体构成详见5.3.7节。",
    )
    replace_startswith(
        doc,
        "系统整合了8686篇医学影像PDF文献",
        "系统知识库以 E:\\biyesheji\\论文pdf 为原始来源，目录下共8723个文件，其中8664个为标准.pdf文件；另有部分非.pdf扩展名但文件头为PDF的文档，其余为下载过程产生的辅助文件或异常文件。知识库构建阶段以可解析PDF为有效输入，避免将辅助文件误计为论文篇数。",
    )
    replace_startswith(
        doc,
        "8725篇arXiv平台上与肺炎/胸部影像相关的论文",
        "文献来源覆盖胸部X线、肺炎、实变、肺不张、结节、胸腔积液等影像学主题，并结合项目中的14类检测标签组织疾病术语和鉴别诊断知识。",
    )
    replace_startswith(
        doc,
        "8594篇中文临床指南与专家共识",
        "处理流程包括PDF解析、文本清洗、语义切分、Embedding向量化、FAISS索引构建和来源元数据保留。",
    )
    replace_startswith(
        doc,
        "全部由以上两部分组成通用医学影像分析论文及结构化疾病知识库",
        "该知识库定位为医学影像辅助分析的外部证据库，用于约束报告生成内容，而不是替代医生基于完整病历作出的临床诊断。",
    )
    replace_startswith(
        doc,
        "上述文献经关键词筛查、去重、清洗后",
        "上述文献经关键词筛查、去重、清洗后，按语义段落切分为约700字符窗口，并保留相邻窗口重叠；由Qwen3-Embedding-8B生成稠密向量，采用FAISS[35]建立索引。知识库构建参考了RAG在临床报告生成中的应用[40]。",
    )
    replace_startswith(
        doc,
        "推理时，系统提取检测模型输出的Top-K病灶类别与置信度",
        "推理时，系统提取检测模型输出的高置信病灶类别与患者主诉共同构造查询向量。当前主系统采用Top-10候选召回策略，并在相似度、关键词命中和Reranker精排后去重压缩为最多6条上下文片段注入大模型。检索到的来源信息同步进入报告上下文，使推理过程具备可追溯证据链。",
    )
    replace_startswith(
        doc,
        "推理层通过LLM生成结构化中文报告",
        "推理层通过LLM生成结构化中文报告（影像所见+诊断印象），并借助RAG知识增强（FAISS向量库，Top-10候选召回并精排去重）减少生成幻觉；",
    )
    replace_startswith(
        doc,
        "（5）RAG知识检索：已完成基于FAISS的知识库构建与检索模块",
        "（5）RAG知识检索：已完成基于FAISS的知识库构建与检索模块，知识库以8723个原始文件中的可解析PDF为输入，可召回Top-10候选医学片段，并经去重筛选后注入LLM上下文。后续需进一步扩展知识库覆盖范围并持续优化检索质量。",
    )
    replace_startswith(
        doc,
        "（2）构建了级联推理与RAG知识增强架构。",
        "（2）构建了级联推理与RAG知识增强架构。构建了二分类门控与RAG知识增强链路，并建设了以8723个原始文件中的可解析PDF为基础的专属知识库，通过FAISS检索为大模型提供事实锚点。系统不是单纯输出检测框，而是形成“分类门控—检测定位—知识检索—报告生成”的完整辅助分析流程。",
    )
    replace_startswith(
        doc,
        "下列参考文献按正文引用顺序编排",
        "下列参考文献按论文研究内容与正文引用编号统一编排，格式参考“作者. 题名[文献类型]. 来源, 年份: 页码或卷(期)”进行整理。",
    )
    replace_startswith(
        doc,
        "[10] Wang X, Peng Y, Lu L",
        "[10] Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers R M. ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2017: 2097-2106.",
    )
    replace_startswith(
        doc,
        "注：论文前端界面中误将“Pulmonary fibrosis”显示为“肺炎”",
        "注：系统前端病种映射已统一为“Pulmonary fibrosis—肺纤维化”，与14类标签体系、正文说明和附录术语保持一致。",
    )
    replace_startswith(
        doc,
        "值此论文完成之际，我首先要衷心感谢我的指导老师。",
        "值此论文完成之际，我首先要向指导老师致以诚挚的感谢。从课题选题、研究路线确定，到实验方案调整、论文结构完善，老师始终给予我耐心而具体的指导。老师严谨的治学态度、务实的问题意识和对工程细节的重视，使我在完成毕业设计的过程中受益良多。",
    )
    replace_startswith(
        doc,
        "感谢在项目实现和论文撰写过程中给予我帮助的同学与朋友。",
        "感谢在项目实现、实验调试和论文修改过程中给予我帮助的同学与朋友。无论是数据整理、训练结果讨论，还是系统测试和文档排版，大家的建议都帮助我及时发现问题、修正不足，也让我更加深刻地认识到软件工程实践中协作与复核的重要性。",
    )
    replace_startswith(
        doc,
        "感谢家人一直以来的理解、支持与鼓励",
        "感谢家人一直以来的理解、支持与鼓励。在毕业设计推进过程中，训练实验反复失败、系统联调耗时较长，但家人的包容与支持让我能够保持耐心，持续完成数据处理、模型训练、系统实现和论文撰写等工作。",
    )
    replace_startswith(
        doc,
        "同时，也感谢项目中使用到的开源框架",
        "同时，感谢本文所使用的开源框架、公开数据资源以及相关研究工作。Ultralytics、PyTorch、Streamlit、FAISS等工具为系统实现提供了重要基础，公开医学影像数据集和相关论文也为本文的实验设计与结果分析提供了参考。",
    )
    replace_startswith(
        doc,
        "论文虽已完成，但医学影像人工智能仍有很多值得继续探索的问题。",
        "最后，感谢本次毕业设计经历带给我的训练和成长。论文虽已完成，但医学影像人工智能在小病灶识别、跨数据集泛化、临床级评估和安全可信报告生成等方面仍有许多值得深入探索的问题。今后我也将继续保持严谨、踏实的态度，在后续学习和实践中不断完善相关工作。",
    )


def main() -> None:
    if not SRC_DOCX.exists():
        raise FileNotFoundError(SRC_DOCX)
    doc = Document(SRC_DOCX)
    optimize_body_text(doc)
    optimize_rag_appendix_ack_refs(doc)
    ref_start = last_heading_index(doc, "参考文献")
    appendix_start = next_heading_index(doc, "附录", ref_start)
    changed_cites = superscript_body_citations(doc, ref_start)
    format_references(doc, ref_start, appendix_start)
    missing, unreferenced, gaps = audit_citations(doc, ref_start, appendix_start)
    doc.save(OUT_DOCX)
    print(f"saved={OUT_DOCX}")
    print(f"superscript_citations={changed_cites}")
    print(f"missing_refs={missing}")
    print(f"unreferenced_refs={unreferenced}")
    print(f"ref_number_gaps={gaps}")


if __name__ == "__main__":
    main()
