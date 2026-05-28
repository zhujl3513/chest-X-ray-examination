"""统一医学知识库模块 - v1.0

提供标准化的14类胸部X线疾病知识数据结构和访问接口。
所有需要疾病知识的模块统一从此模块获取，确保数据一致性和单点维护。

使用方式:
    from scripts.utils.medical_knowledge_base import (
        get_disease_knowledge,
        get_disease_knowledge_by_name,
        get_all_disease_names,
        get_simplified_knowledge,
        DISEASE_KNOWLEDGE,
    )

    # 按类别ID获取完整知识
    kb = get_disease_knowledge(12)

    # 获取简化版（用于API服务等场景）
    simplified = get_simplified_knowledge(class_ids=[0,1,2,3,4,5,6])
"""

from __future__ import annotations

from typing import Any

DISEASE_KNOWLEDGE: dict[int, dict[str, Any]] = {
    0: {
        "name_en": "Aortic enlargement",
        "name_cn": "主动脉增宽",
        "category": "血管性病变",
        "description": "主动脉影增宽，X线表现为纵隔影增宽，主动脉结突出。常见于高血压、动脉粥样硬化、主动脉瘤等。",
        "imaging_terms": "纵隔影增宽；主动脉结突出、迂曲；主动脉弓钙化；降主动脉迂曲延长",
        "clinical_significance": "中度",
        "common_causes": ["高血压", "动脉粥样硬化", "主动脉瓣病变", "年龄相关性改变"],
        "differential_diagnoses": [
            {"condition": "主动脉瘤", "differentiator": "CTA可见局限性/弥漫性扩张，直径>正常50%", "probability": "中"},
            {"condition": "主动脉夹层", "differentiator": "突发撕裂样胸背痛，CTA可见内膜片和真假腔", "probability": "低"},
            {"condition": "纵隔肿瘤", "differentiator": "肿块形态不规则，CT可区分血管与非血管结构", "probability": "低"},
        ],
        "clinical_correlation": "若患者有长期高血压病史且年龄>60岁，主动脉增宽多为退行性改变；年轻患者或伴胸痛需排除主动脉夹层。",
        "recommendations": [
            "建议测量血压，评估高血压控制情况",
            "必要时行胸部CT血管成像(CTA)进一步评估主动脉直径",
            "心血管内科随访"
        ],
        "treatment_guidelines": [
            "控制血压（目标<140/90 mmHg）",
            "降脂治疗（LDL-C目标<2.6 mmol/L）",
            "每年超声/CTA随访主动脉直径变化",
        ],
        "red_flags": ["主动脉直径>5cm需紧急评估", "伴胸痛需排除主动脉夹层"],
    },
    1: {
        "name_en": "Atelectasis",
        "name_cn": "肺不张",
        "category": "肺实质病变",
        "description": "肺组织含气量减少，肺容积缩小。X线表现为局部密度增高影，可伴叶间裂移位、膈肌抬高。",
        "imaging_terms": "片状/楔形密度增高影；叶间裂向病变侧移位；同侧膈肌抬高；纵隔向患侧移位（大范围时）；肺纹理聚拢",
        "clinical_significance": "中-重度",
        "common_causes": ["气道阻塞(痰栓/异物/肿瘤)", "胸腔积液压迫", "气胸", "术后", "长期卧床"],
        "differential_diagnoses": [
            {"condition": "阻塞性肺炎", "differentiator": "伴发热、咳嗽咳痰，支气管镜可发现阻塞原因", "probability": "高"},
            {"condition": "肺实变", "differentiator": "密度更高更均匀，可有空气支气管征，肺容积不减", "probability": "中"},
            {"condition": "胸腔积液", "differentiator": "肋膈角变钝/消失，卧位片液体可流动", "probability": "中"},
        ],
        "clinical_correlation": "术后或长期卧床患者出现呼吸音减弱+胸片密度增高+叶间裂移位，高度提示肺不张；伴发热需排查阻塞性肺炎。",
        "recommendations": [
            "鼓励深呼吸、咳嗽排痰、体位引流",
            "必要时行支气管镜检查排除气道阻塞",
            "若持续不缓解，建议胸部CT平扫明确原因",
            "呼吸内科随访"
        ],
        "treatment_guidelines": [
            "早期活动、体位引流、激励性肺量计",
            "祛痰药物（氨溴索/乙酰半胱氨酸）",
            "纤维支气管镜吸痰（痰栓阻塞时）",
            "若为肿瘤性阻塞，需进一步评估肿瘤治疗方案",
        ],
        "red_flags": ["大面积肺不张致低氧血症需紧急处理", "伴发热需排查阻塞性肺炎"],
    },
    2: {
        "name_en": "Calcification",
        "name_cn": "钙化",
        "category": "良性改变",
        "description": "肺内或淋巴结钙化灶，多为陈旧性病变的愈合表现。X线表现为高密度点状或结节状影。",
        "imaging_terms": "点状/结节状/斑片状高密度影；CT值>100HU；边界清晰锐利；可伴纤维条索灶",
        "clinical_significance": "低度",
        "common_causes": ["陈旧性结核感染", "陈旧性真菌感染", "职业性粉尘暴露", "年龄相关性"],
        "differential_diagnoses": [
            {"condition": "错构瘤", "differentiator": "爆米花样钙化为特征性表现，CT可见脂肪密度", "probability": "低"},
            {"condition": "恶性肿瘤钙化", "differentiator": "泥沙样/偏心性钙化伴软组织肿块，需CT进一步评估", "probability": "低"},
            {"condition": "矽肺结节", "differentiator": "以中上肺野对称性分布为主，有职业暴露史", "probability": "低"},
        ],
        "clinical_correlation": "无临床症状的单纯钙化灶多为陈旧性良性病变；若钙化形态不规则或新出现伴软组织成分，需警惕恶性。",
        "recommendations": [
            "单纯钙化灶无需特殊处理",
            "若钙化形态不规则或伴软组织成分，建议CT进一步评估",
            "定期随访观察"
        ],
        "treatment_guidelines": [
            "单纯钙化灶无需治疗",
            "每年体检随访观察变化",
            "若伴软组织结节，按Fleischner指南管理",
        ],
        "red_flags": ["爆米花样钙化需排除错构瘤", "泥沙样钙化伴结节需排除恶性"],
    },
    3: {
        "name_en": "Cardiomegaly",
        "name_cn": "心脏增大",
        "category": "心脏病变",
        "description": "心影增大，心胸比率>0.5。X线表现为心影向左右扩大。常见于心衰、心肌病、心包积液等。",
        "imaging_terms": "心胸比率>0.5；心影横径增大；心腰饱满/消失；肺门血管影增粗；Kerley-B线（间质性肺水肿）；蝶形阴影（肺泡性肺水肿）",
        "clinical_significance": "重度",
        "common_causes": ["心力衰竭", "扩张型心肌病", "心包积液", "瓣膜性心脏病", "高血压性心脏病"],
        "differential_diagnoses": [
            {"condition": "心包积液", "differentiator": "心影呈烧瓶状，超声可见液性暗区，心音遥远", "probability": "中"},
            {"condition": "扩张型心肌病", "differentiator": "全心扩大+收缩功能下降，UCG见室壁运动弥漫减低", "probability": "中"},
            {"condition": "心衰肺水肿", "differentiator": "心影增大+肺门蝶形阴影+Kerley-B线+胸腔积液", "probability": "高"},
        ],
        "clinical_correlation": "伴呼吸困难、双下肢水肿、颈静脉怒张者高度提示心衰；需急查BNP/NT-proBNP和心脏超声。",
        "recommendations": [
            "建议行心脏超声(UCG)评估心腔大小及心功能",
            "检测BNP/NT-proBNP协助判断心衰",
            "心电图排除心律失常",
            "心内科随访"
        ],
        "treatment_guidelines": [
            "容量管理：限钠（<2g/d）、限液（1.5-2L/d）、利尿剂",
            "神经激素拮抗：ACEI/ARB/ARNI + β受体阻滞剂 + 醛固酮拮抗剂",
            "病因治疗：冠心病血运重建、瓣膜病手术等",
            "终末期考虑心脏移植评估",
        ],
        "red_flags": ["急性心衰表现(呼吸困难、端坐呼吸)需紧急处理", "伴胸痛需排除急性冠脉综合征"],
    },
    4: {
        "name_en": "Consolidation",
        "name_cn": "实变",
        "category": "肺实质病变",
        "description": "肺泡腔内被病理性液体、细胞或组织填充，肺组织密度增高。X线表现为均匀致密影，可伴空气支气管征。",
        "imaging_terms": "大叶/肺段分布的均匀致密影；空气支气管征（含气支气管在实变背景中清晰可见）；边界锐利（叶间裂为界）；肺容积不减或轻度增大",
        "clinical_significance": "重度",
        "common_causes": ["细菌性肺炎(肺炎链球菌最常见)", "病毒性肺炎", "吸入性肺炎", "肺水肿", "肺泡出血"],
        "differential_diagnoses": [
            {"condition": "大叶性肺炎", "differentiator": "发热、咳嗽、铁锈色痰，血象增高，CRP/PCT升高", "probability": "高"},
            {"condition": "肺不张", "differentiator": "肺容积缩小，叶间裂向病变侧移位，无空气支气管征", "probability": "中"},
            {"condition": "肺泡细胞癌", "differentiator": "无发热、抗菌治疗无效、慢性病程进行性加重", "probability": "低"},
        ],
        "clinical_correlation": "急性发热+咳嗽咳痰+胸片大叶实变+血象/CRP增高=典型社区获得性肺炎；免疫低下患者需覆盖机会性感染。",
        "recommendations": [
            "急查血常规+CRP+PCT评估感染程度",
            "留取痰培养及血培养指导抗生素选择",
            "经验性抗生素治疗(覆盖社区获得性肺炎常见病原体)",
            "监测血氧饱和度，必要时氧疗"
        ],
        "treatment_guidelines": [
            "社区获得性肺炎（CAP）：青霉素类/头孢类+大环内酯类；重症加氟喹诺酮",
            "根据CURB-65评分决定住院/门诊",
            "72小时疗效评估：体温+症状+影像+炎症指标",
            "PCT指导抗生素降阶梯及停药",
        ],
        "red_flags": ["大面积实变伴低氧血症需住院", "伴脓毒症休克需ICU", "免疫低下宿主需覆盖特殊病原体"],
    },
    5: {
        "name_en": "ILD",
        "name_cn": "间质性肺病",
        "category": "间质性病变",
        "description": "一组以肺间质弥漫性炎症和纤维化为特征的疾病群。X线表现为网格状、蜂窝状或磨玻璃样改变。",
        "imaging_terms": "网格状/网状阴影；蜂窝状改变（终末期）；磨玻璃样密度增高影；牵拉性支气管扩张；肺容积缩小；以双下肺、胸膜下分布为主",
        "clinical_significance": "中-重度",
        "common_causes": ["特发性肺纤维化(IPF)", "结缔组织病相关ILD", "过敏性肺炎", "药物性肺损伤", "职业性粉尘暴露"],
        "differential_diagnoses": [
            {"condition": "特发性肺纤维化(IPF)", "differentiator": "HRCT见UIP型（蜂窝+牵拉性支气管扩张为主，胸膜下分布）", "probability": "中"},
            {"condition": "结缔组织病相关ILD", "differentiator": "伴关节痛/皮疹/雷诺现象，自身抗体阳性，常为NSIP型", "probability": "中"},
            {"condition": "过敏性肺炎", "differentiator": "有环境暴露史，HRCT见小叶中心磨玻璃结节+空气潴留", "probability": "中"},
        ],
        "clinical_correlation": "进行性呼吸困难+干咳+杵状指/趾+Velcro啰音+HRCT网格/蜂窝改变，需MDT多学科会诊明确ILD类型。",
        "recommendations": [
            "建议行高分辨率CT(HRCT)明确ILD类型和分布",
            "肺功能检查(含弥散功能DLCO)",
            "风湿免疫科会诊排除结缔组织病",
            "呼吸内科随访"
        ],
        "treatment_guidelines": [
            "IPF：抗纤维化药物（尼达尼布/吡非尼酮），不适合激素",
            "CTD-ILD：免疫抑制治疗（激素+免疫抑制剂）",
            "长期氧疗（静息SpO2<88%时），肺康复训练",
            "终末期考虑肺移植评估",
        ],
        "red_flags": ["急性加重期需紧急处理", "伴明显低氧需长期氧疗评估"],
    },
    6: {
        "name_en": "Infiltration",
        "name_cn": "浸润",
        "category": "肺实质病变",
        "description": "肺组织内异常物质(炎性细胞、液体)的弥漫性或局限性聚集。X线表现为片状模糊影，边界不清。",
        "imaging_terms": "片状/斑片状模糊密度增高影；边界不清；可融合成大片；多分布于中下肺野；可单侧或双侧",
        "clinical_significance": "中度",
        "common_causes": ["感染性肺炎(细菌/病毒/真菌)", "肺水肿", "过敏性肺炎", "嗜酸性粒细胞肺炎"],
        "differential_diagnoses": [
            {"condition": "细菌性支气管肺炎", "differentiator": "沿支气管分布的斑片影+发热咳嗽+血象增高", "probability": "高"},
            {"condition": "病毒性肺炎", "differentiator": "双肺多发外周分布的磨玻璃影+淋巴细胞减少", "probability": "中"},
            {"condition": "心源性肺水肿", "differentiator": "心影增大+蝶形分布+Kerley-B线+BNP升高", "probability": "中"},
        ],
        "clinical_correlation": "急性发热+咳嗽咳痰+浸润影+炎症指标升高=感染性肺炎可能性大；无发热+心脏体征需排除心源性肺水肿。",
        "recommendations": [
            "结合临床表现(发热、咳嗽、咳痰)判断感染性可能",
            "必要时查血常规+CRP辅助判断",
            "若考虑感染，按社区获得性肺炎指南处理",
            "随访胸片观察吸收情况"
        ],
        "treatment_guidelines": [
            "经验性抗感染治疗（按CAP指南，覆盖肺炎链球菌及非典型病原体）",
            "评估CURB-65或PSI评分决定治疗场所",
            "48-72h重新评估临床反应，无效者排查并发症/耐药/非感染病因",
        ],
        "red_flags": ["快速进展的浸润影需排除ARDS", "免疫抑制患者需覆盖机会性感染"],
    },
    7: {
        "name_en": "Lung Opacity",
        "name_cn": "肺透明度降低",
        "category": "肺实质病变",
        "description": "肺野透亮度弥漫性或局限性降低，反映肺组织密度增高。可由肺炎、肺水肿、肺不张等多种原因引起。",
        "imaging_terms": "肺野透亮度弥漫/局限降低；肺纹理模糊或被掩盖；与对侧比较透亮度不对称",
        "clinical_significance": "中度",
        "common_causes": ["肺炎", "肺水肿", "肺不张", "胸腔积液", "肺出血"],
        "differential_diagnoses": [
            {"condition": "肺炎", "differentiator": "伴发热咳嗽咳痰+炎症指标升高", "probability": "高"},
            {"condition": "肺水肿", "differentiator": "心影增大+蝶形阴影+湿啰音+BNP升高", "probability": "中"},
            {"condition": "胸腔积液（大量）", "differentiator": "肋膈角消失+外高内低弧形致密影+超声证实", "probability": "中"},
        ],
        "clinical_correlation": "肺透明度降低为非特异性表现，必须结合临床症状、生命体征及实验室检查综合判断病因。",
        "recommendations": [
            "需结合透明度降低的具体形态和分布判断病因",
            "必要时行胸部CT进一步明确",
            "结合临床症状综合评估"
        ],
        "treatment_guidelines": [
            "按最可能病因进行处理（感染→抗感染/心衰→利尿等）",
            "短期（1-2周）随访胸片观察变化",
            "若持续不退，行胸部CT平扫进一步明确",
        ],
        "red_flags": ["急性弥漫性肺透明度降低需排除ARDS或心源性肺水肿"],
    },
    8: {
        "name_en": "Nodule/Mass",
        "name_cn": "结节/肿块",
        "category": "占位性病变",
        "description": "肺内局灶性密度增高影。结节≤3cm，肿块>3cm。X线表现为类圆形或不规则形高密度影。",
        "imaging_terms": "类圆形/分叶状/不规则形高密度影；边缘光滑或毛糙（毛刺征）；胸膜凹陷征；血管集束征；厚壁空洞（壁厚>15mm可疑恶性）",
        "clinical_significance": "中-重度",
        "common_causes": ["肺原发恶性肿瘤", "转移瘤", "良性肿瘤(错构瘤)", "炎性假瘤", "结核球"],
        "differential_diagnoses": [
            {"condition": "原发性肺癌", "differentiator": "分叶+毛刺+胸膜凹陷，PET-CT高代谢，活检确诊", "probability": "中"},
            {"condition": "肺转移瘤", "differentiator": "多发性、大小不等、双肺随机分布，有原发肿瘤病史", "probability": "中"},
            {"condition": "错构瘤", "differentiator": "爆米花样钙化+脂肪密度，长期稳定无变化", "probability": "低"},
            {"condition": "结核球", "differentiator": "伴卫星灶+环形/弧形钙化，PPD/T-SPOT阳性", "probability": "中"},
        ],
        "clinical_correlation": "吸烟史+年龄>50岁+分叶毛刺结节+短期增大=恶性风险高，需积极检查。年轻+边缘光滑+长期稳定=良性可能大。",
        "recommendations": [
            "建议行胸部CT(薄层+增强)评估结节特征",
            "根据结节风险分层(Fleischner指南)制定随访计划",
            "若恶性风险高，建议PET-CT和/或穿刺活检",
            "胸外科/呼吸内科/肿瘤科多学科会诊"
        ],
        "treatment_guidelines": [
            "实性结节<6mm低风险者：无需常规随访",
            "6-8mm：6-12月CT复查，18-24月再复查",
            ">8mm高风险者：考虑PET-CT或活检或3个月短期复查",
            "确诊恶性：手术切除（Ⅰ-Ⅱ期）+辅助化疗（ⅡB-ⅢA期）",
        ],
        "red_flags": ["分叶、毛刺、胸膜凹陷征需高度警惕恶性", "短期增大需积极处理"],
    },
    9: {
        "name_en": "Other lesion",
        "name_cn": "其他病变",
        "category": "其他病变",
        "description": "AI模型检测到无法归入上述类别的异常区域。可能为罕见病变、非典型表现或置信度较低的潜在异常。",
        "imaging_terms": "密度/形态/分布不符合常见典型模式；需结合CT和临床资料进一步定性",
        "clinical_significance": "待评估",
        "common_causes": ["非典型感染", "罕见肿瘤", "先天性异常", "医源性改变", "假阳性(需排除)"],
        "differential_diagnoses": [
            {"condition": "非典型感染", "differentiator": "临床表现+实验室检查+CT进一步明确", "probability": "中"},
            {"condition": "良性/生理变异", "differentiator": "无临床症状+长期稳定+既往影像无对应变化", "probability": "中"},
            {"condition": "AI假阳性", "differentiator": "资深影像医生复核后确认无异常", "probability": "中"},
        ],
        "clinical_correlation": "若临床症状明确指向某种疾病，可针对性进一步检查；若患者无明显症状，建议CT确认并定期随访。",
        "recommendations": [
            "建议由影像科资深医生复核确认",
            "必要时行CT进一步明确性质",
            "结合临床症状和实验室检查综合判断",
            "动态随访观察变化"
        ],
        "treatment_guidelines": [
            "CT平扫+增强进一步明确病变性质",
            "若无对应临床症状且CT确认良性，定期随访即可",
            "若CT明确病理改变，按对应疾病指南处理",
        ],
        "red_flags": ["若有临床症状且影像持续存在，需积极排查"],
    },
    10: {
        "name_en": "Pleural effusion",
        "name_cn": "胸腔积液",
        "category": "胸膜病变",
        "description": "胸膜腔内异常液体积聚。X线表现为肋膈角变钝或消失，大量积液时呈大片均匀致密影。",
        "imaging_terms": "肋膈角变钝/消失（少量）；外高内低弧形致密影（中量）；大片均匀致密影+纵隔向对侧移位（大量）；卧位片可见液体流动；可伴胸膜增厚",
        "clinical_significance": "中度",
        "common_causes": ["心力衰竭", "肺炎旁积液", "结核性胸膜炎", "恶性肿瘤胸膜转移", "低蛋白血症"],
        "differential_diagnoses": [
            {"condition": "心衰性胸腔积液", "differentiator": "双侧多见+心影增大+BNP升高+利尿后减少", "probability": "高"},
            {"condition": "肺炎旁积液/脓胸", "differentiator": "单侧+发热+胸痛+CRP/PCT升高", "probability": "中"},
            {"condition": "结核性胸膜炎", "differentiator": "单侧+低热盗汗+ADA>40U/L+淋巴细胞为主", "probability": "中"},
            {"condition": "恶性胸腔积液", "differentiator": "大量血性积液+细胞学阳性+肿瘤病史", "probability": "中"},
        ],
        "clinical_correlation": "心力衰竭患者+双侧胸腔积液+利钠肽升高→心衰性积液可能性大；单侧积液+发热→感染性；无痛性大量积液→警惕恶性。",
        "recommendations": [
            "行胸腔超声定位并评估积液量",
            "必要时行诊断性胸腔穿刺(送检常规、生化、ADA、细胞学、培养)",
            "Light标准区分漏出液和渗出液",
            "病因治疗(心衰者利尿、感染者抗感染、肿瘤者抗癌治疗)"
        ],
        "treatment_guidelines": [
            "漏出液：治疗原发病（心衰→利尿+强心+扩血管）",
            "渗出液：病因治疗（抗感染/抗结核/抗肿瘤）",
            "大量积液有呼吸困难者：胸腔穿刺引流（首次<1500ml）",
            "复发性恶性积液：胸膜固定术或留置胸腔导管",
        ],
        "red_flags": ["大量积液伴呼吸困难需紧急引流", "血性积液需警惕恶性肿瘤或结核"],
    },
    11: {
        "name_en": "Pleural thickening",
        "name_cn": "胸膜增厚",
        "category": "胸膜病变",
        "description": "胸膜组织增厚，可为局限性或弥漫性。X线表现为沿胸壁的带状或片状密度增高影。",
        "imaging_terms": "沿胸壁的带状/片状密度增高影；肋膈角变钝/闭锁；可伴钙化（石棉相关）；弥漫性增厚伴胸廓缩小",
        "clinical_significance": "低-中度",
        "common_causes": ["陈旧性胸膜炎", "脓胸后改变", "石棉暴露相关", "结核性胸膜炎后遗症", "胸部放疗后"],
        "differential_diagnoses": [
            {"condition": "良性胸膜增厚（陈旧性）", "differentiator": "长期稳定无变化+无临床症状+有明确既往病史", "probability": "高"},
            {"condition": "弥漫性恶性胸膜间皮瘤", "differentiator": "石棉暴露+胸痛+进行性增厚+胸腔积液，需活检确诊", "probability": "低"},
            {"condition": "胸膜转移瘤", "differentiator": "结节状/不规则增厚+原发性肿瘤病史", "probability": "低"},
        ],
        "clinical_correlation": "无症状+轻微局限性增厚+既往胸膜炎病史=良性可能性极大；进行性增厚+胸痛+石棉暴露=警惕间皮瘤。",
        "recommendations": [
            "轻度局限性胸膜增厚多为良性，定期随访即可",
            "广泛或进行性增厚建议胸部CT评估",
            "若有石棉暴露史，需警惕间皮瘤可能",
            "呼吸内科定期随访"
        ],
        "treatment_guidelines": [
            "良性局限性增厚：无需特殊处理，定期随访",
            "广泛增厚伴呼吸困难：肺功能+6分钟步行试验评估",
            "确诊恶性：MDT多学科制定综合治疗方案",
        ],
        "red_flags": ["弥漫性胸膜增厚伴胸痛需排除间皮瘤", "进行性加重需积极排查病因"],
    },
    12: {
        "name_en": "Pneumothorax",
        "name_cn": "气胸",
        "category": "胸膜病变",
        "description": "胸膜腔内异常气体聚集，导致肺组织被压缩。X线表现为肺野外带无肺纹理透亮带，可见脏层胸膜线。",
        "imaging_terms": "肺野外带无肺纹理透亮区；脏层胸膜线（细线状高密度）；肺组织向肺门压缩；纵隔向对侧移位（张力性）；患侧膈肌降低",
        "clinical_significance": "重度",
        "common_causes": ["自发性(肺大泡破裂)", "外伤性", "继发性(COPD/肺结核/肺纤维化)", "医源性(穿刺/机械通气)"],
        "differential_diagnoses": [
            {"condition": "自发性气胸", "differentiator": "瘦高体型青年男性+突发胸痛呼吸困难+无外伤史", "probability": "高"},
            {"condition": "张力性气胸", "differentiator": "进行性呼吸困难+气管移位+休克+叩诊鼓音", "probability": "紧急"},
            {"condition": "巨大肺大泡", "differentiator": "边缘为弧形非直线，CT可明确区分", "probability": "低"},
        ],
        "clinical_correlation": "突发单侧胸痛+呼吸困难+叩诊过清音+胸片肺压缩=气胸确诊；需立即评估压缩程度和是否有张力性。",
        "recommendations": [
            "评估气胸压缩程度(轻/中/重度)",
            "少量气胸(<20%)无基础肺病者可观察、吸氧",
            "中大量气胸或有症状者行胸腔闭式引流",
            "复发性气胸考虑胸膜固定术或胸腔镜手术"
        ],
        "treatment_guidelines": [
            "少量（<20%-30%）+无症状：高浓度吸氧观察，24h复查",
            "中量+有症状：胸腔穿刺抽气或胸腔闭式引流",
            "持续漏气>3天：胸外科评估VATS手术",
            "复发性：胸膜固定术（滑石粉/自体血/胸腔镜）",
        ],
        "red_flags": ["张力性气胸是急症(纵隔移位、休克)需立即穿刺减压", "双侧气胸需紧急处理"],
    },
    13: {
        "name_en": "Pulmonary fibrosis",
        "name_cn": "肺纤维化",
        "category": "间质性病变",
        "description": "肺组织过度纤维化增生，正常肺泡结构被瘢痕组织替代。X线表现为网格状、蜂窝状改变，肺容积缩小。",
        "imaging_terms": "网格状/网状阴影；蜂窝状透亮区（直径3-10mm）；牵拉性支气管扩张；肺容积缩小（膈肌抬高）；胸膜下、双下肺优势分布",
        "clinical_significance": "重度",
        "common_causes": ["特发性肺纤维化(IPF)", "结缔组织病相关", "药物性(博来霉素/胺碘酮)", "职业性(矽肺/石棉肺)", "放射性肺炎后"],
        "differential_diagnoses": [
            {"condition": "特发性肺纤维化(IPF)", "differentiator": "HRCT见UIP型+排除其他ILD原因+年龄>60岁", "probability": "中"},
            {"condition": "慢性过敏性肺炎", "differentiator": "上肺为主+小叶中心磨玻璃结节+空气潴留", "probability": "中"},
            {"condition": "石棉肺", "differentiator": "胸膜斑+肺纤维化+明确石棉暴露史", "probability": "低"},
        ],
        "clinical_correlation": "进行性呼吸困难+杵状指+Velcro啰音+HRCT蜂窝改变=FVC年下降>5%提示疾病活动，需启动抗纤维化治疗。",
        "recommendations": [
            "建议行高分辨率CT(HRCT)明确纤维化类型(UIP/NSIP等)",
            "肺功能检查(含弥散功能DLCO)",
            "风湿免疫科会诊排除继发性因素",
            "评估抗纤维化药物适应症"
        ],
        "treatment_guidelines": [
            "IPF确诊：尼达尼布150mg bid或吡非尼酮（按体重调整剂量）",
            "长期家庭氧疗（PaO2<55mmHg或SpO2<88%）",
            "肺康复训练（运动训练+营养支持+心理支持）",
            "终末期（FVC<80%预测+DLCO<40%预测）：评估肺移植",
        ],
        "red_flags": ["急性加重(呼吸困难急速恶化)需紧急处理", "重度低氧需长期家庭氧疗"],
    },
}


def get_disease_knowledge(class_id: int) -> dict[str, Any]:
    """根据类别ID获取完整疾病知识，未找到返回默认未知病变信息"""
    return DISEASE_KNOWLEDGE.get(class_id, {
        "name_en": "Unknown",
        "name_cn": "未分类病变",
        "category": "待分类",
        "description": "检测到异常区域，但AI模型无法将其归入已知类别。建议人工复核确认。",
        "imaging_terms": "密度/形态/分布需进一步定性",
        "clinical_significance": "待评估",
        "common_causes": ["待进一步检查确认"],
        "differential_diagnoses": [],
        "clinical_correlation": "需结合患者临床表现和进一步检查结果综合判断。",
        "recommendations": ["建议由影像科医生复核确认", "必要时行CT进一步明确"],
        "treatment_guidelines": ["CT平扫+增强进一步明确病变性质"],
        "red_flags": [],
    })


def get_disease_knowledge_by_name(name_cn: str) -> dict[str, Any] | None:
    """根据中文名称获取疾病知识"""
    for disease in DISEASE_KNOWLEDGE.values():
        if disease.get("name_cn") == name_cn:
            return disease
    return None


def get_disease_knowledge_by_en_name(name_en: str) -> dict[str, Any] | None:
    """根据英文名称获取疾病知识"""
    for disease in DISEASE_KNOWLEDGE.values():
        if disease.get("name_en") == name_en:
            return disease
    return None


def get_all_disease_names() -> dict[int, tuple[str, str]]:
    """获取所有疾病的中英文名称映射，返回 {class_id: (name_cn, name_en)}"""
    return {
        cid: (knowledge.get("name_cn", f"Unknown_{cid}"), knowledge.get("name_en", "Unknown"))
        for cid, knowledge in DISEASE_KNOWLEDGE.items()
    }


def get_simplified_knowledge(class_ids: list[int] | None = None) -> dict[int, dict[str, Any]]:
    """获取简化版知识库，用于API服务等场景

    简化版使用 'rationale' 替代 'differentiator' 字段名以兼容旧代码。
    """
    if class_ids is None:
        class_ids = list(DISEASE_KNOWLEDGE.keys())
    elif not isinstance(class_ids, list):
        class_ids = list(class_ids)

    simplified: dict[int, dict[str, Any]] = {}
    for cid in class_ids:
        if cid not in DISEASE_KNOWLEDGE:
            continue
        full = DISEASE_KNOWLEDGE[cid]
        simplified[cid] = {
            "category": full.get("category", ""),
            "description": full.get("description", ""),
            "imaging_terms": full.get("imaging_terms", ""),
            "clinical_significance": full.get("clinical_significance", ""),
            "common_causes": full.get("common_causes", []),
            "red_flags": full.get("red_flags", []),
            "differential_diagnoses": [
                {
                    "condition": dd.get("condition", ""),
                    "probability": dd.get("probability", ""),
                    "rationale": dd.get("differentiator", ""),
                }
                for dd in full.get("differential_diagnoses", [])
            ],
            "recommendations": full.get("recommendations", []),
            "treatment_guidelines": full.get("treatment_guidelines", []),
        }
    return simplified