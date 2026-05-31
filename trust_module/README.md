#  Interpretability & Confidence Enhancement

# Interpretability 模块

本项目提供了一套针对 ECG 模型的可解释性分析工具，包括 Grad-CAM、SHAP、预测不确定性、概率校准等方法，帮助研究者和工程师更好地理解模型的决策依据与可靠性。

---

## 📂 项目结构


---

## 📑 文件说明

- **README.md**  
  项目说明文档，介绍背景、运行方法和注意事项。

- **trust_module.yml**  
  conda环境依赖，便于快速安装运行环境。

- **utils.py**  
  公共工具函数，包括数据加载、概率转换等基础功能。

- **grad_cam_ecg.py**  
  使用 Grad-CAM 技术定位模型在 ECG 信号上的关注区域，提升可解释性。

- **shap_ecg.py**  
  基于 SHAP 方法，量化各导联和时间点的特征贡献。

- **uncertainty.py**  
  通过预测熵进行不确定性量化，并对样本进行置信度分级。

- **calibration.py**  
  实现温度缩放方法，对预测概率进行校准，并生成 ECE 评估与可靠性图。

- **run_all.py**  
  主脚本，可一键运行全部分析流程，整合各模块结果。

---


## Quick Start

```bash
# 1. Install dependencies
conda env create -n new_env -f trust_module.yml

# 2. Place the following files in the same directory:
#    - final_model.hdf5   (trained model)
#    - test_data.h5        (test ECG tracings)
#    - test_labels.csv     (test labels)

# 3. Run full analysis
python run_all.py \
    --model_path  ./final_model.hdf5 \
    --test_data   ./test_data.h5 \
    --test_labels ./test_labels.csv \
    --output_dir  ./results \
    --class_names "Cluster0,Cluster1,Cluster2,Cluster3,Cluster4,Cluster5"


##Output Structure

results/
├── summary.json                     # 汇总指标
├── y_pred_raw.npy                   # 原始预测
├── gradcam/                         # Grad-CAM热力图
│   ├── s0_c0_leadII.png
│   ├── s0_c0_multi.png
│   └── ...
├── shap/                            # SHAP分析
│   ├── lead_importance_c0.png
│   ├── temporal_c0_s0.png
│   └── ...
├── uncertainty/                     # 不确定性量化
│   ├── entropy_distribution.png
│   ├── confidence_pie.png
│   ├── rejection_curve.png
│   ├── entropy.npy
│   └── confidence_labels.npy
└── calibration/                     # 校准
    ├── reliability_before_c0.png
    ├── reliability_after_c0.png
    ├── ece_comparison.png
    └── y_pred_calibrated.npy



