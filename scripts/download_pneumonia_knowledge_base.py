# -*- coding: utf-8 -*-
"""
肺炎临床知识库批量下载脚本
目标：自动下载指南、模板、术语标准等文本资源
"""
import os
import requests
import json
from pathlib import Path

# 目标下载目录
DOWNLOAD_DIR = "E:/biyesheji/knowledge/pneumonia_kb"

# 创建目录结构
def create_directory_structure():
    """创建知识库目录结构"""
    dirs = [
        "guidelines/fleischner",
        "guidelines/acr", 
        "guidelines/chinese",
        "guidelines/international",
        "templates/rsna",
        "templates/structured",
        "templates/chinese",
        "cases/nejm",
        "cases/radiology",
        "cases/chinese",
        "anatomy",
        "terminology/icd10",
        "terminology/radlex",
        "drugs",
        "ai_validation"
    ]
    
    for d in dirs:
        path = os.path.join(DOWNLOAD_DIR, d)
        os.makedirs(path, exist_ok=True)
        print(f"创建目录: {path}")

# 可下载的资源列表
RESOURCES = {
    "guidelines": [
        {
            "name": "Fleischner_Society_2025_Pulmonary_Nodules",
            "url": "https://pubs.rsna.org/doi/pdf/10.1148/radiol.240392",
            "desc": "Fleischner Society 2025 肺结节管理指南",
            "dir": "guidelines/fleischner"
        },
        {
            "name": "ACR_Appropriateness_Criteria_Chest",
            "url": "https://www.acr.org/-/media/ACR/Files/Appropriateness-Criteria/ChestImaging.pdf",
            "desc": "ACR 胸部影像适宜性标准",
            "dir": "guidelines/acr"
        }
    ],
    "terminology": [
        {
            "name": "RadLex_Lexicon",
            "url": "https://www.rsna.org/practice-management/quality-programs/radlex",
            "desc": "RSNA RadLex 放射学术语库",
            "dir": "terminology/radlex",
            "note": "需手动下载 OWL/XML 文件"
        },
        {
            "name": "ICD10_Pneumonia_Codes",
            "url": "https://icd.who.int/browse10/2019/en#/J12-J18",
            "desc": "WHO ICD-10 肺炎编码分类",
            "dir": "terminology/icd10",
            "note": "需手动复制或截图保存"
        }
    ],
    "templates": [
        {
            "name": "RSNA_Radiology_Reporting_Initiative",
            "url": "https://www.rsna.org/practice-management/quality-programs/radiology-reporting-initiative",
            "desc": "RSNA 放射学报告倡议",
            "dir": "templates/rsna",
            "note": "需手动访问网站获取模板"
        },
        {
            "name": "RadReport_Templates",
            "url": "https://radreport.org/",
            "desc": "RSNA 结构化报告模板库",
            "dir": "templates/structured",
            "note": "需手动下载各专科模板"
        }
    ]
}

def download_file(url, target_path, desc=""):
    """下载文件"""
    try:
        print(f"正在下载: {desc}")
        print(f"URL: {url}")
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=30, allow_redirects=True)
        
        if response.status_code == 200:
            with open(target_path, 'wb') as f:
                f.write(response.content)
            print(f"✓ 下载成功: {target_path}")
            return True
        else:
            print(f"✗ 下载失败，状态码: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"✗ 下载异常: {e}")
        return False

def create_resource_index():
    """创建资源索引文件"""
    index = {
        "project": "肺炎临床知识库",
        "created": "2026-05-22",
        "total_resources": 0,
        "categories": {}
    }
    
    # 统计各目录文件数
    for category, items in RESOURCES.items():
        index["categories"][category] = {
            "count": len(items),
            "items": items
        }
        index["total_resources"] += len(items)
    
    # 保存索引
    index_path = os.path.join(DOWNLOAD_DIR, "resource_index.json")
    with open(index_path, 'w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    
    print(f"\n资源索引已保存: {index_path}")
    print(f"总计资源数: {index['total_resources']}")

def main():
    """主函数"""
    print("="*60)
    print("肺炎临床知识库批量下载工具")
    print("="*60)
    
    # 创建目录结构
    print("\n[1/3] 创建目录结构...")
    create_directory_structure()
    
    # 尝试下载可自动获取的资源
    print("\n[2/3] 尝试下载公开资源...")
    success_count = 0
    fail_count = 0
    
    for category, items in RESOURCES.items():
        print(f"\n--- {category} ---")
        for item in items:
            target_dir = os.path.join(DOWNLOAD_DIR, item["dir"])
            os.makedirs(target_dir, exist_ok=True)
            
            # 确定文件扩展名
            if item["url"].endswith('.pdf'):
                ext = '.pdf'
            else:
                ext = '.html'
            
            target_path = os.path.join(target_dir, item["name"] + ext)
            
            if download_file(item["url"], target_path, item["desc"]):
                success_count += 1
            else:
                fail_count += 1
                # 创建占位文件记录信息
                placeholder = os.path.join(target_dir, item["name"] + "_下载说明.txt")
                with open(placeholder, 'w', encoding='utf-8') as f:
                    f.write(f"资源名称: {item['desc']}\n")
                    f.write(f"下载链接: {item['url']}\n")
                    if "note" in item:
                        f.write(f"备注: {item['note']}\n")
                    f.write(f"状态: 需手动下载\n")
    
    # 创建资源索引
    print("\n[3/3] 创建资源索引...")
    create_resource_index()
    
    # 打印总结
    print("\n" + "="*60)
    print(f"下载完成: 成功 {success_count} 个, 失败 {fail_count} 个")
    print("="*60)
    
    print("\n⚠️  以下资源需要手动下载:")
    print("-" * 60)
    manual_items = [
        "Fleischner Society 指南: 访问 Radiology 期刊官网",
        "ACR 标准: 访问 ACR 官网下载 PDF",
        "RSNA 模板: 访问 radreport.org 手动下载",
        "RadLex: 访问 rsna.org/radlex 下载术语文件",
        "ICD-10: 访问 icd.who.int 查询编码",
        "中文指南: 访问知网/万方下载 PDF",
        "NEJM 病例: 访问 nejm.org 查看教学病例",
        "药品说明书: 访问用药助手或 NMPA 官网"
    ]
    for item in manual_items:
        print(f"  • {item}")
    
    print(f"\n所有资源将保存到: {DOWNLOAD_DIR}")

if __name__ == "__main__":
    main()
