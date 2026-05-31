"""
shap_ecg.py
-----------
使用 SHAP (GradientExplainer) 对模型进行特征归因分析，
量化各导联、各时间点对预测结果的贡献。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import LEAD_NAMES

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARNING] shap not installed. Run: pip install shap")


def compute_shap_values(model, test_samples, background, class_idx=0):
    """
    使用 GradientExplainer 计算 SHAP 值。

    Parameters
    ----------
    model : tf.keras.Model
    test_samples : np.ndarray, shape (n, 4096, 12)
    background : np.ndarray, shape (m, 4096, 12)   参考集
    class_idx : int

    Returns
    -------
    shap_values : np.ndarray, shape (n, 4096, 12)
    """
    if not SHAP_AVAILABLE:
        raise ImportError("shap is required.")
    explainer = shap.GradientExplainer(model, background)
    sv = explainer.shap_values(test_samples)
    # sv 可能是 list（每类一个数组）或单个数组
    if isinstance(sv, list):
        return sv[class_idx]
    return sv


def plot_lead_importance(shap_values, class_name=None, save_path=None):
    """
    柱状图：各导联的平均 |SHAP| 重要性。
    shap_values : (n, 4096, 12) 或 (4096, 12)
    """
    if shap_values.ndim == 3:
        imp = np.mean(np.abs(shap_values), axis=(0, 1))
    else:
        imp = np.mean(np.abs(shap_values), axis=0)

    title = 'Lead Importance (SHAP)'
    if class_name:
        title += f' — {class_name}'

    plt.figure(figsize=(10, 5))
    colors = ['#d62728' if ln in ['II', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
              else '#1f77b4' for ln in LEAD_NAMES]
    plt.bar(LEAD_NAMES, imp, color=colors)
    plt.xlabel('ECG Lead')
    plt.ylabel('Mean |SHAP value|')
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_shap_temporal(shap_vals_single, signal, lead_idx=1,
                       class_name=None, fs=400, save_path=None):
    """
    上下对照图：原始信号 & SHAP 时间分布（单条导联、单个样本）。
    shap_vals_single : (4096, 12)
    signal : (4096, 12)
    """
    time = np.arange(signal.shape[0]) / fs
    sv = shap_vals_single[:, lead_idx]
    label = class_name or ''

    fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
    axes[0].plot(time, signal[:, lead_idx], 'k-', linewidth=0.5)
    axes[0].set_ylabel(LEAD_NAMES[lead_idx])
    axes[0].set_title(f'SHAP Temporal — Lead {LEAD_NAMES[lead_idx]}  {label}')

    pos = np.where(sv >= 0, sv, 0)
    neg = np.where(sv < 0, sv, 0)
    axes[1].fill_between(time, 0, pos, color='red', alpha=0.5, label='Positive SHAP')
    axes[1].fill_between(time, 0, neg, color='blue', alpha=0.5, label='Negative SHAP')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('SHAP value')
    axes[1].legend(loc='upper right')
    axes[1].axhline(0, color='grey', linewidth=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()






"测试"
if __name__ == '__main__':
    from utils import load_test_data
    from tensorflow.keras.models import load_model
    from tensorflow.keras.optimizers import Adam
    import warnings, os, sys
    warnings.filterwarnings("ignore")

    # ---------- 可按需修改 ----------
    model_path  = './final_model.hdf5'
    h5_path     = './test_data.h5'
    csv_path    = './test_labels.csv'
    out_dir     = './test_output'
    n_bg        = 50        # 背景样本数（越小越快）

    # ★ 两个独立参数
    target_class = 4        # 对哪一类计算 SHAP（输出层的第几个类别）
    sample_idx   = 823        # 选第几个样本（全局索引，从0开始）
    lead_idx     = 1        # 时间归因图画哪个导联
    # --------------------------------

    os.makedirs(out_dir, exist_ok=True)

    print("=" * 50)
    print("[shap_ecg.py] 单样本 SHAP 分析")
    print("=" * 50)

    if not SHAP_AVAILABLE:
        print("\n❌ shap 未安装，跳过测试")
        print("  安装: pip install shap")
        sys.exit(0)

    # 0) 加载数据与模型
    print("\n[0] 加载数据与模型 ...")
    x, y = load_test_data(h5_path, csv_path)
    model = load_model(model_path, compile=False)
    model.compile(loss='binary_crossentropy', optimizer=Adam())
    print(f"  数据: x={x.shape}, y={y.shape}")

    # 1) 选取样本
    if sample_idx >= len(x):
        print(f"  ❌ 数据集只有 {len(x)} 个样本，索引 {sample_idx} 越界!")
        sys.exit(1)

    single_sample = x[sample_idx:sample_idx + 1]
    print(f"\n[1] 选中样本: 全局索引 {sample_idx}")
    print(f"  目标类别: {target_class}")

    # 背景集
    np.random.seed(42)
    bg_indices = np.random.choice(len(x), size=min(n_bg, len(x)), replace=False)
    background = x[bg_indices]
    print(f"  背景样本: {background.shape}")

    # 2) 计算 SHAP
    print(f"\n[2] 计算 SHAP values (class={target_class}) ...")
    print("  ⏳ 请耐心等待 ...")
    try:
        sv = compute_shap_values(model, single_sample, background,
                                 class_idx=target_class)
        print(f"  SHAP values shape: {sv.shape}")
        print("  ✅ OK")
    except Exception as e:
        print(f"  ❌ SHAP 计算失败: {e}")
        sys.exit(1)

    # 3) 导联重要性图
    tag = f'class{target_class}_idx{sample_idx}'
    print(f"\n[3] 导联重要性图 ...")
    fname_lead = f'shap_lead_importance_{tag}.png'
    plot_lead_importance(sv[0],
                         class_name=f'Class {target_class} / Sample {sample_idx}',
                         save_path=os.path.join(out_dir, fname_lead))
    print(f"  saved {fname_lead}")

    # 4) 时间归因图
    print(f"\n[4] 时间归因图 (Lead {LEAD_NAMES[lead_idx]}) ...")
    fname_temp = f'shap_temporal_{tag}_lead{LEAD_NAMES[lead_idx]}.png'
    plot_shap_temporal(sv[0], single_sample[0], lead_idx=lead_idx,
                       class_name=f'Class {target_class} / Sample {sample_idx}',
                       save_path=os.path.join(out_dir, fname_temp))
    print(f"  saved {fname_temp}")

    print(f"\n  所有图保存到 {out_dir}/")
    print("\n✅ 完成!")