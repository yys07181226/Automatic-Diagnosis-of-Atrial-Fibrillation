"""
calibration.py
--------------
Temperature Scaling 置信度校准。

思路：学习一个标量 T，将 logit 除以 T 后再过 sigmoid，
     使输出概率更好地反映真实的阳性比例。
     仅需一个参数，训练极快，是最常用的后验校准方法。

评价指标：Expected Calibration Error (ECE) + 可靠性图 (Reliability Diagram)。
"""

import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import prob_to_logit, logit_to_prob


# ------------------------------------------------------------------ #
#  Temperature Scaling
# ------------------------------------------------------------------ #

def _nll(T, logits, labels):
    """带温度的负对数似然。"""
    scaled = logits / T
    p = logit_to_prob(scaled)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))


def find_temperature(y_pred, y_true):
    """
    在验证集上搜索最优温度 T*。

    Returns
    -------
    T : float
    """
    logits = prob_to_logit(y_pred)
    res = minimize_scalar(_nll, bounds=(0.1, 10.0), args=(logits, y_true),
                          method='bounded')
    return res.x


def apply_temperature(y_pred, T):
    """对预测概率施加温度缩放。"""
    return logit_to_prob(prob_to_logit(y_pred) / T)


# ------------------------------------------------------------------ #
#  ECE
# ------------------------------------------------------------------ #

def compute_ece(y_pred, y_true, n_bins=15):
    """
    计算 Expected Calibration Error（多标签：逐类平均）。

    Returns
    -------
    ece_mean : float
    ece_per_class : list[float]
    """
    n_classes = y_pred.shape[1]
    ece_list = []
    for c in range(n_classes):
        p = y_pred[:, c]
        lab = y_true[:, c]
        edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (p >= edges[i]) & (p < edges[i + 1])
            if mask.sum() == 0:
                continue
            avg_conf = p[mask].mean()
            avg_acc = lab[mask].mean()
            ece += mask.sum() / len(p) * abs(avg_conf - avg_acc)
        ece_list.append(ece)
    return float(np.mean(ece_list)), ece_list


# ------------------------------------------------------------------ #
#  可靠性图
# ------------------------------------------------------------------ #

def plot_reliability(y_pred, y_true, class_idx=0, class_name=None,
                     n_bins=10, save_path=None):
    """
    绘制单个类别的可靠性图 + 预测分布直方图。
    """
    p = y_pred[:, class_idx]
    lab = y_true[:, class_idx]
    edges = np.linspace(0, 1, n_bins + 1)
    bin_conf, bin_acc, bin_cnt = [], [], []
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1])
        if mask.sum() > 0:
            bin_conf.append(p[mask].mean())
            bin_acc.append(lab[mask].mean())
            bin_cnt.append(mask.sum())
        else:
            bin_conf.append((edges[i] + edges[i + 1]) / 2)
            bin_acc.append(0)
            bin_cnt.append(0)

    label = class_name if class_name else f'Class {class_idx}'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # 可靠性图
    ax1.bar(bin_conf, bin_acc, width=0.08, alpha=0.6, color='steelblue', label='Observed')
    ax1.plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect')
    ax1.set_xlabel('Mean Predicted Probability')
    ax1.set_ylabel('Fraction of Positives')
    ax1.set_title(f'Reliability Diagram — {label}')
    ax1.legend()
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)

    # 直方图
    ax2.hist(p, bins=n_bins, color='steelblue', edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Predicted Probability')
    ax2.set_ylabel('Count')
    ax2.set_title(f'Prediction Distribution — {label}')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_ece_comparison(ece_before, ece_after, class_names, save_path=None):
    """对比校准前后各类 ECE 的柱状图。"""
    x = np.arange(len(class_names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w / 2, ece_before, w, label='Before', color='#d62728', alpha=0.7)
    ax.bar(x + w / 2, ece_after, w, label='After', color='#2ca02c', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha='right')
    ax.set_ylabel('ECE')
    ax.set_title('Expected Calibration Error: Before vs After Temperature Scaling')
    ax.legend()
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
    import warnings, os
    warnings.filterwarnings("ignore")

    # ---------- 可按需修改 ----------
    model_path = './final_model.hdf5'
    h5_path    = './test_data.h5'
    csv_path   = './test_labels.csv'
    out_dir    = './test_output'
    # --------------------------------

    os.makedirs(out_dir, exist_ok=True)

    print("=" * 50)
    print("[calibration.py] 单元测试")
    print("=" * 50)

    # 0) 加载
    print("\n[0] 加载数据与模型 ...")
    x, y_true = load_test_data(h5_path, csv_path)
    model = load_model(model_path, compile=False)
    model.compile(loss='binary_crossentropy', optimizer=Adam())
    y_pred = model.predict(x, batch_size=32, verbose=0)
    print(f"  y_pred shape: {y_pred.shape}")

    # 拆分校准集 / 测试集
    n_cal = len(y_pred) // 2
    y_pred_cal, y_true_cal = y_pred[:n_cal], y_true[:n_cal]
    y_pred_test, y_true_test = y_pred[n_cal:], y_true[n_cal:]
    print(f"  校准集: {n_cal}  测试集: {len(y_pred) - n_cal}")

    # 1) ECE (校准前)
    print("\n[1] ECE (校准前) ...")
    ece_before, ece_cls_before = compute_ece(y_pred_test, y_true_test)
    print(f"  Mean ECE = {ece_before:.4f}")
    print(f"  Per-class: {[f'{e:.4f}' for e in ece_cls_before]}")
    print("  ✅ OK")

    # 2) 寻找最优温度
    print("\n[2] 寻找最优温度 ...")
    T = find_temperature(y_pred_cal, y_true_cal)
    print(f"  T = {T:.4f}")
    print("  ✅ OK")

    # 3) 应用温度缩放
    print("\n[3] 应用温度缩放 ...")
    y_calib = apply_temperature(y_pred_test, T)
    print(f"  校准后范围: [{y_calib.min():.4f}, {y_calib.max():.4f}]")
    print("  ✅ OK")

    # 4) ECE (校准后)
    print("\n[4] ECE (校准后) ...")
    ece_after, ece_cls_after = compute_ece(y_calib, y_true_test)
    print(f"  Mean ECE = {ece_after:.4f}")
    print(f"  Before={ece_before:.4f} → After={ece_after:.4f}")
    print("  ✅ OK")

    # 5) 画图
    print("\n[5] 画图 ...")
    n_classes = y_pred.shape[1]
    names = [f'Class_{i}' for i in range(n_classes)]

    plot_reliability(y_pred_test, y_true_test, class_idx=0,
                     class_name=f'{names[0]} (Before)',
                     save_path=os.path.join(out_dir, 'reliability_before_c0.png'))

    plot_reliability(y_calib, y_true_test, class_idx=0,
                     class_name=f'{names[0]} (After)',
                     save_path=os.path.join(out_dir, 'reliability_after_c0.png'))

    plot_ece_comparison(ece_cls_before, ece_cls_after, names,
                        save_path=os.path.join(out_dir, 'ece_comparison.png'))
    print(f"  图已保存到 {out_dir}/")
    print("  ✅ OK")

    print("\n✅ calibration.py 全部通过!")