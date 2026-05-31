"""
uncertainty.py
--------------
基于预测熵 (Prediction Entropy) 的不确定性量化。
对于sigmoid多标签输出，每类的二元熵为:
    H_c = -[ p·log(p) + (1-p)·log(1-p) ]
样本总不确定性为所有类别熵的均值。

不需要修改模型或重新训练，完全后验(post-hoc)。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def prediction_entropy(y_pred, eps=1e-7):
    """
    计算每个样本的预测熵。

    Parameters
    ----------
    y_pred : np.ndarray, shape (N, C)  sigmoid概率

    Returns
    -------
    entropy : (N,)            各样本平均熵
    entropy_per_class : (N, C) 逐类熵
    """
    p = np.clip(y_pred, eps, 1 - eps)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))   # 用 log2 使最大值=1
    return h.mean(axis=1), h


def confidence_level(entropy, thresholds=(0.3, 0.6)):
    """
    根据熵值将样本划分为 High / Medium / Low 置信度。
    entropy 越低 → 置信度越高。

    Parameters
    ----------
    thresholds : (low, high)
        entropy < low  →  High confidence
        entropy > high →  Low confidence
    """
    low, high = thresholds
    labels = np.empty(len(entropy), dtype=object)
    labels[entropy < low] = 'High'
    labels[(entropy >= low) & (entropy < high)] = 'Medium'
    labels[entropy >= high] = 'Low'
    return labels


def rejection_curve(y_pred, y_true, n_points=20):
    """
    拒绝曲线：逐步移除高不确定性样本后的准确率变化。
    模拟"模型对不确定样本说'我不确定'，交给医生复核"的场景。

    Returns
    -------
    fractions : list   保留比例
    accuracies : list  对应准确率 (exact match)
    """
    ent, _ = prediction_entropy(y_pred)
    order = np.argsort(ent)   # 从最确定到最不确定

    y_bin = (y_pred >= 0.5).astype(int)
    correct = (y_bin == y_true).all(axis=1)

    fracs, accs = [], []
    for k in np.linspace(0.1, 1.0, n_points):
        n_keep = int(len(order) * k)
        idx = order[:n_keep]
        accs.append(correct[idx].mean())
        fracs.append(k)
    return fracs, accs


# ------------------------------------------------------------------ #
#  可视化
# ------------------------------------------------------------------ #

def plot_entropy_hist(entropy, save_path=None):
    """预测熵分布直方图。"""
    plt.figure(figsize=(9, 5))
    plt.hist(entropy, bins=50, color='steelblue', edgecolor='black', alpha=0.75)
    plt.axvline(np.mean(entropy), color='red', ls='--',
                label=f'Mean = {np.mean(entropy):.4f}')
    plt.xlabel('Prediction Entropy (bits)')
    plt.ylabel('Count')
    plt.title('Distribution of Prediction Entropy')
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_rejection_curve(fracs, accs, save_path=None):
    """拒绝曲线图。"""
    plt.figure(figsize=(8, 5))
    plt.plot(fracs, accs, 'o-', color='steelblue', linewidth=2)
    plt.xlabel('Fraction of Samples Retained (sorted by confidence)')
    plt.ylabel('Accuracy (exact match)')
    plt.title('Rejection Curve — Accuracy vs. Coverage')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_confidence_pie(labels, save_path=None):
    """置信度分级饼图。"""
    from collections import Counter
    cnt = Counter(labels)
    names = ['High', 'Medium', 'Low']
    sizes = [cnt.get(n, 0) for n in names]
    colors = ['#2ca02c', '#ff7f0e', '#d62728']
    plt.figure(figsize=(6, 6))
    plt.pie(sizes, labels=names, colors=colors, autopct='%1.1f%%', startangle=140)
    plt.title('Prediction Confidence Distribution')
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()




"测试用"
if __name__ == '__main__':
    from utils import load_test_data
    from tensorflow.keras.models import load_model
    from tensorflow.keras.optimizers import Adam
    from collections import Counter
    import warnings, sys
    warnings.filterwarnings("ignore")

    # ---------- 可按需修改 ----------
    model_path = 'final_model.hdf5'
    h5_path    = 'test_data.h5'
    csv_path   = 'test_labels.csv'
    out_dir    = 'test_output'
    # --------------------------------

    import os
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 50)
    print("[uncertainty.py] 单元测试")
    print("=" * 50)

    # 0) 加载数据和模型
    print("\n[0] 加载数据与模型 ...")
    x, y_true = load_test_data(h5_path, csv_path)
    model = load_model(model_path, compile=False)
    model.compile(loss='binary_crossentropy', optimizer=Adam())
    y_pred = model.predict(x, batch_size=32, verbose=0)
    print(f"  y_pred shape: {y_pred.shape}")

    # 1) 预测熵
    print("\n[1] 预测熵 ...")
    ent, ent_cls = prediction_entropy(y_pred)
    print(f"  entropy shape: {ent.shape}")
    print(f"  mean={ent.mean():.4f}  std={ent.std():.4f}  "
          f"min={ent.min():.4f}  max={ent.max():.4f}")
    print("  ✅ OK")

    # 2) 置信度分级
    print("\n[2] 置信度分级 ...")
    labels = confidence_level(ent)
    cnt = Counter(labels)
    for k in ['High', 'Medium', 'Low']:
        print(f"  {k:8s}: {cnt.get(k, 0)}")
    print("  ✅ OK")

    # 3) 拒绝曲线
    print("\n[3] 拒绝曲线 ...")
    fracs, accs = rejection_curve(y_pred, y_true)
    print(f"  保留比例 (前5): {fracs[:5]}")
    print(f"  对应精度 (前5): {[f'{a:.4f}' for a in accs[:5]]}")
    print("  ✅ OK")

    # 4) 画图
    print("\n[4] 画图保存 ...")
    plot_entropy_hist(ent,
                      save_path=os.path.join(out_dir, 'entropy_hist.png'))
    plot_confidence_pie(labels,
                        save_path=os.path.join(out_dir, 'confidence_pie.png'))
    plot_rejection_curve(fracs, accs,
                         save_path=os.path.join(out_dir, 'rejection_curve.png'))
    print(f"  图已保存到 {out_dir}/")
    print("  ✅ OK")

    print("\n✅ uncertainty.py 全部通过!")