"""肺炎专家系统模块"""
from __future__ import annotations

import re
from typing import Any


class PneumoniaExpertSystem:
    """肺炎专家咨询系统"""

    def __init__(self, local_model_path: str = ""):
        self.local_model_path = local_model_path
        self.knowledge_base = self._build_knowledge_base()

    def _build_knowledge_base(self) -> dict[str, dict[str, Any]]:
        """构建知识库"""
        return {
            "症状": {
                "典型症状": [
                    "发热",
                    "咳嗽",
                    "咳痰",
                    "胸痛",
                    "呼吸困难",
                    "乏力",
                    "食欲减退",
                ],
                "细菌性肺炎": [
                    "高热",
                    "咳铁锈色痰",
                    "胸痛",
                    "寒战",
                ],
                "病毒性肺炎": [
                    "发热",
                    "干咳",
                    "乏力",
                    "肌肉酸痛",
                ],
                "支原体肺炎": [
                    "持久的阵发性咳嗽",
                    "低热",
                    "头痛",
                    "咽痛",
                ],
            },
            "诊断": {
                "检查方法": [
                    "血常规",
                    "C反应蛋白(CRP)",
                    "降钙素原(PCT)",
                    "胸部X线片",
                    "胸部CT",
                    "痰培养",
                    "血培养",
                ],
                "诊断标准": {
                    "细菌性肺炎": "血常规白细胞升高，中性粒细胞比例增高，CRP和PCT升高",
                    "病毒性肺炎": "白细胞正常或降低，淋巴细胞比例增高，CRP正常或轻度升高",
                    "支原体肺炎": "冷凝集试验阳性，支原体抗体阳性",
                },
            },
            "治疗": {
                "细菌性肺炎": {
                    "抗生素": "阿莫西林克拉维酸钾、阿奇霉素、左氧氟沙星",
                    "疗程": "通常7-14天",
                    "注意事项": "按时服药，完成整个疗程",
                },
                "病毒性肺炎": {
                    "抗病毒药物": "奥司他韦、阿比多尔",
                    "对症治疗": "退热、止咳、祛痰",
                    "注意事项": "多休息，多饮水，注意营养",
                },
                "支原体肺炎": {
                    "抗生素": "大环内酯类（阿奇霉素、红霉素）",
                    "疗程": "通常2-3周",
                    "注意事项": "注意肝功能监测",
                },
            },
            "预防": [
                "接种肺炎疫苗",
                "勤洗手",
                "保持室内空气流通",
                "加强锻炼，提高免疫力",
                "避免受凉和过度劳累",
                "戒烟限酒",
            ],
        }

    def process_query(self, query: str) -> str:
        """处理用户查询"""
        query_lower = query.lower()

        if any(keyword in query_lower for keyword in ["症状", "表现", "有什么症状"]):
            return self._answer_symptoms()
        elif any(keyword in query_lower for keyword in ["诊断", "检查", "如何诊断"]):
            return self._answer_diagnosis()
        elif any(keyword in query_lower for keyword in ["治疗", "药物", "吃什么药", "怎么治"]):
            return self._answer_treatment(query_lower)
        elif any(keyword in query_lower for keyword in ["预防", "如何预防", "注意"]):
            return self._answer_prevention()
        elif any(keyword in query_lower for keyword in ["区别", "类型", "哪些", "分类"]):
            return self._answer_types()
        elif any(keyword in query_lower for keyword in ["原因", "病因", "为什么会"]):
            return self._answer_causes()
        elif any(keyword in query_lower for keyword in ["危险因素", "高危", "风险"]):
            return self._answer_risk_factors()
        else:
            return self._default_answer()

    def _answer_symptoms(self) -> str:
        """回答症状相关问题"""
        kb = self.knowledge_base
        symptoms = kb["症状"]

        response = """
## 肺炎的常见症状

### 一般症状
肺炎患者通常表现为以下症状：

"""

        for symptom in symptoms["典型症状"]:
            response += f"- {symptom}\n"

        response += """
### 不同类型肺炎的特殊表现

**细菌性肺炎：**
- 高热（可达39-40℃）
- 咳铁锈色痰或脓性痰
- 胸痛，深呼吸或咳嗽时加重
- 寒战

**病毒性肺炎：**
- 发热（多为中低热）
- 干咳无痰
- 乏力、肌肉酸痛
- 头痛

**支原体肺炎：**
- 持久的阵发性咳嗽
- 低热或中度发热
- 头痛、咽痛
- 食欲减退

### 何时就医

如果出现以下情况，请及时就医：
- 持续高热（超过3天）
- 呼吸困难
- 胸痛
- 咳血
- 精神状态改变
"""
        return response

    def _answer_diagnosis(self) -> str:
        """回答诊断相关问题"""
        kb = self.knowledge_base

        response = """
## 肺炎的诊断方法

### 常用检查

**实验室检查：**
"""

        for check in kb["诊断"]["检查方法"]:
            response += f"- {check}\n"

        response += """
### 诊断标准

**细菌性肺炎：**
- 血常规：白细胞升高，中性粒细胞比例增高（>80%）
- CRP：显著升高（>50mg/L）
- PCT：明显升高（>0.5ng/mL）
- 胸部X线/CT：肺叶或肺段实变

**病毒性肺炎：**
- 血常规：白细胞正常或降低，淋巴细胞比例增高
- CRP：正常或轻度升高
- PCT：多正常
- 胸部X线/CT：双肺多发磨玻璃影

**支原体肺炎：**
- 冷凝集试验：阳性（≥1:64）
- 支原体抗体：阳性
- 胸部X线/CT：间质性改变

### 就诊建议

建议到正规医院呼吸内科就诊，由专业医生进行诊断和治疗。
"""
        return response

    def _answer_treatment(self, query: str) -> str:
        """回答治疗相关问题"""
        kb = self.knowledge_base

        response = """
## 肺炎的治疗方法

"""

        if "细菌" in query or "支原体" in query:
            if "细菌" in query:
                treatment = kb["治疗"]["细菌性肺炎"]
                response += "### 细菌性肺炎治疗\n\n"
            else:
                treatment = kb["治疗"]["支原体肺炎"]
                response += "### 支原体肺炎治疗\n\n"
        elif "病毒" in query:
            treatment = kb["治疗"]["病毒性肺炎"]
            response += "### 病毒性肺炎治疗\n\n"
        else:
            response += "### 肺炎治疗原则\n\n"
            response += "**抗生素治疗（针对细菌性肺炎）：**\n"
            for med in kb["治疗"]["细菌性肺炎"]["抗生素"]:
                response += f"- {med}\n"
            response += f"\n**疗程：**通常7-14天\n\n"
            response += "**注意事项：**按时服药，完成整个疗程，不要自行停药。\n"
            return response

        if "抗生素" in treatment:
            response += "**常用抗生素：**\n"
            for med in treatment["抗生素"]:
                response += f"- {med}\n"

        if "抗病毒药物" in treatment:
            response += "**抗病毒药物：**\n"
            for med in treatment["抗病毒药物"]:
                response += f"- {med}\n"

        if "疗程" in treatment:
            response += f"\n**疗程：**{treatment['疗程']}\n"

        if "注意事项" in treatment:
            response += f"\n**注意事项：**{treatment['注意事项']}\n"

        response += """
### 一般治疗
- 充分休息
- 补充水分
- 营养支持
- 对症治疗（退热、止咳、祛痰）

### 何时住院
- 严重呼吸困难
- 氧饱和度下降
- 多肺叶受累
- 老年人或基础疾病患者
"""
        return response

    def _answer_prevention(self) -> str:
        """回答预防相关问题"""
        kb = self.knowledge_base

        response = """
## 肺炎的预防方法

### 疫苗接种
- 肺炎球菌疫苗
- 流感疫苗（预防流感相关性肺炎）

### 生活习惯
"""

        for tip in kb["预防"]:
            response += f"- {tip}\n"

        response += """
### 高危人群
以下人群应特别注意预防：
- 老年人（>65岁）
- 儿童（<5岁）
- 慢性心肺疾病患者
- 免疫功能低下者
- 住院患者

### 早期识别
如果出现发热、咳嗽等症状，应及时就医，早期诊断早期治疗。
"""
        return response

    def _answer_types(self) -> str:
        """回答类型区别问题"""
        response = """
## 肺炎的类型及区别

### 按病原体分类

**1. 细菌性肺炎**
- 最常见的类型
- 常见病原菌：肺炎链球菌、金黄色葡萄球菌、肺炎克雷伯菌等
- 特点：起病急，高热，咳脓痰

**2. 病毒性肺炎**
- 常见病原体：流感病毒、腺病毒、呼吸道合胞病毒等
- 特点：起病较缓，干咳，全身症状明显

**3. 支原体肺炎**
- 病原体：肺炎支原体
- 特点：起病缓慢，顽固性咳嗽

**4. 真菌性肺炎**
- 常见于免疫功能低下者
- 常见病原体：念珠菌、曲霉菌等

### 按解剖部位分类

**大叶性肺炎（肺泡性肺炎）**
- 炎症累及整个肺叶
- 常见于肺炎链球菌感染

**小叶性肺炎（支气管肺炎）**
- 炎症累及细支气管和肺泡
- 常见于儿童和老年人

**间质性肺炎**
- 炎症累及肺间质
- 常见于病毒性肺炎和支原体肺炎

### 临床特点对比

| 类型 | 起病 | 发热 | 咳嗽 | 痰液 | 白细胞 |
|------|------|------|------|------|--------|
| 细菌性 | 急 | 高热 | 咳痰 | 脓性/铁锈色 | 升高 |
| 病毒性 | 缓 | 中低热 | 干咳 | 少痰/无痰 | 正常/降低 |
| 支原体 | 缓慢 | 低中热 | 顽固性 | 粘痰 | 正常 |
"""
        return response

    def _answer_causes(self) -> str:
        """回答病因相关问题"""
        response = """
## 肺炎的病因

### 主要病因

**感染性因素：**
- 细菌（肺炎链球菌、流感嗜血杆菌、金黄色葡萄球菌等）
- 病毒（流感病毒、腺病毒、呼吸道合胞病毒等）
- 支原体、衣原体
- 真菌（免疫功能低下时）

**非感染性因素：**
- 吸入性因素（误吸、吸入有毒气体）
- 放射性肺炎
- 过敏性肺炎

### 诱发因素

- 受凉、淋雨
- 过度劳累
- 饮酒后
- 昏迷（全麻、脑血管意外）
- 上呼吸道感染
- 慢性基础疾病（慢阻肺、糖尿病、心力衰竭等）
- 免疫功能低下

### 易感人群

- 老年人（>65岁）
- 婴幼儿（<5岁）
- 慢性疾病患者
- 免疫功能低下者
- 住院患者
- 吸烟者
"""
        return response

    def _answer_risk_factors(self) -> str:
        """回答危险因素相关问题"""
        response = """
## 肺炎的危险因素

### 不可改变的危险因素

- 年龄（<5岁或>65岁）
- 性别（男性风险略高）
- 遗传因素

### 可改变的危险因素

- 吸烟（最重要可改变危险因素）
- 饮酒
- 营养不良
- 肥胖

### 基础疾病相关因素

- 慢性阻塞性肺疾病（COPD）
- 支气管扩张
- 心脏病（特别是心力衰竭）
- 糖尿病
- 慢性肝病
- 慢性肾病
- 免疫功能低下（HIV感染、使用免疫抑制剂等）

### 环境因素

- 空气污染
- 居住拥挤
- 通风不良
- 职业暴露（粉尘、化学气体）

### 医源性因素

- 住院（特别是ICU患者）
- 机械通气
- 免疫抑制剂使用
- 糖皮质激素使用

### 预防建议

1. 戒烟限酒
2. 接种疫苗（肺炎球菌疫苗、流感疫苗）
3. 积极治疗基础疾病
4. 加强营养，适当锻炼
5. 注意个人卫生，勤洗手
6. 避免过度劳累
"""
        return response

    def _default_answer(self) -> str:
        """默认回答"""
        response = """
您好！我是肺炎专家咨询助手。

我可以回答以下问题：
- 肺炎的症状有哪些？
- 如何诊断肺炎？
- 肺炎的治疗方法？
- 如何预防肺炎？
- 肺炎有哪些类型？它们的区别是什么？
- 肺炎的原因和危险因素？

请告诉我您想了解的具体问题。
"""
        return response
