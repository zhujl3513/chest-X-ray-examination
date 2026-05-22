# -*- coding: utf-8 -*-
"""
肺炎相关数据集批量下载脚本
目标目录: C:/Users/46523/Desktop/数据集
"""
import os
import subprocess
import sys

# 目标下载目录
DOWNLOAD_DIR = "C:/Users/46523/Desktop/数据集"

def check_and_install_kagglehub():
    """检查并安装 kagglehub"""
    try:
        import kagglehub
        print("✓ kagglehub 已安装")
        return True
    except ImportError:
        print("正在安装 kagglehub...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kagglehub", "-q"])
        print("✓ kagglehub 安装完成")
        return True

def download_kaggle_dataset(dataset_id, target_dir):
    """下载 Kaggle 数据集"""
    try:
        import kagglehub
        path = kagglehub.dataset_download(dataset_id, path=target_dir)
        print(f"✓ {dataset_id} 下载完成: {path}")
        return True
    except Exception as e:
        print(f"✗ {dataset_id} 下载失败: {e}")
        return False

def download_pneumonia_datasets():
    """批量下载肺炎相关数据集"""
    
    # 确保目标目录存在
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    # 高优先级数据集列表
    datasets = [
        {
            "id": "paultimothymooney/chest-xray-pneumonia",
            "name": "Chest X-Ray Pneumonia (5,856张)",
            "priority": "高"
        },
        {
            "id": "tawsifurrahman/covid19-radiography-database",
            "name": "COVID-19 Radiography Database (20,000+张)",
            "priority": "高"
        },
        {
            "id": "rahulbhalerao1999/covid19-xray-dataset",
            "name": "COVID-19 X-Ray Dataset",
            "priority": "高"
        },
        {
            "id": "andrewmvd/COVID-19-radiography",
            "name": "COVID-19 Radiography (X-Ray & CT)",
            "priority": "高"
        },
        {
            "id": "tahirimsal/COVID-19-Radiography-Dataset",
            "name": "COVID-19 Radiography Dataset",
            "priority": "高"
        }
    ]
    
    print("="*60)
    print("肺炎数据集批量下载工具")
    print(f"目标目录: {DOWNLOAD_DIR}")
    print("="*60)
    
    # 检查依赖
    if not check_and_install_kagglehub():
        return
    
    # 逐个下载
    success_count = 0
    fail_count = 0
    
    for ds in datasets:
        print(f"\n[{ds['priority']}优先级] 开始下载: {ds['name']}")
        print("-"*60)
        
        target = os.path.join(DOWNLOAD_DIR, ds['name'].replace(" ", "_"))
        if download_kaggle_dataset(ds['id'], target):
            success_count += 1
        else:
            fail_count += 1
    
    # 打印总结
    print("\n" + "="*60)
    print(f"下载完成: 成功 {success_count} 个, 失败 {fail_count} 个")
    print("="*60)
    
    # 打印需要手动下载的数据集
    print("\n⚠️ 以下数据集需要手动下载:")
    print("-" * 60)
    manual_datasets = [
        "RSNA Pneumonia Detection: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data",
        "NIH Chest X-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC",
        "MIMIC-CXR (需认证): https://physionet.org/content/mimic-cxr/",
        "CheXpert (需申请): https://aimi.stanford.edu/chexpert-chest-x-rays",
        "LIDC-IDRI: https://wiki.cancerimagingarchive.net/display/Public/LIDC-IDRI"
    ]
    for item in manual_datasets:
        print(f"  • {item}")

if __name__ == "__main__":
    download_pneumonia_datasets()
