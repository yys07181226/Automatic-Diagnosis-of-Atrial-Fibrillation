"""
utils.py
--------
公共工具函数：数据加载、概率/logit转换等。
"""

import numpy as np
import h5py
import pandas as pd


def load_test_data(path_to_hdf5, path_to_csv=None, dataset_name='tracings'):
    """
    加载测试集ECG数据和标签。

    Parameters
    ----------
    path_to_hdf5 : str
        HDF5数据文件路径
    path_to_csv : str or None
        CSV标签文件路径
    dataset_name : str
        HDF5内数据集名称

    Returns
    -------
    x : np.ndarray, shape (N, 4096, 12)
    y : np.ndarray or None, shape (N, n_classes)
    """
    f = h5py.File(path_to_hdf5, 'r')
    x = np.array(f[dataset_name])
    f.close()

    y = None
    if path_to_csv is not None:
        y = pd.read_csv(path_to_csv).values
    return x, y


def prob_to_logit(p, eps=1e-7):
    """概率 → logit (sigmoid逆函数)。"""
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def logit_to_prob(z):
    """logit → 概率 (sigmoid)。"""
    return 1.0 / (1.0 + np.exp(-z))


# 12导联标准名称
LEAD_NAMES = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF',
              'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


"测试"
if __name__ == '__main__':
    import sys

    # ---------- 可按需修改路径 ----------
    h5_path  = './test_data.h5'
    csv_path = './test_labels.csv'
    # ------------------------------------

    print("=" * 50)
    print("[utils.py] 单元测试")
    print("=" * 50)

    # 1) 测试 logit <-> prob
    print("\n[1] logit <-> prob 转换 ...")
    p = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    z = prob_to_logit(p)
    p_back = logit_to_prob(z)
    print(f"  原始 prob : {p}")
    print(f"  logit     : {np.round(z, 4)}")
    print(f"  还原 prob : {np.round(p_back, 6)}")
    assert np.allclose(p, p_back, atol=1e-6), "转换不一致!"
    print("  ✅ 转换正确")

    # 2) 测试数据加载
    print(f"\n[2] 加载数据: {h5_path}, {csv_path} ...")
    try:
        x, y = load_test_data(h5_path, csv_path)
        print(f"  x shape : {x.shape}  dtype: {x.dtype}")
        print(f"  y shape : {y.shape}  dtype: {y.dtype}")
        print(f"  x range : [{x.min():.4f}, {x.max():.4f}]")
        print(f"  y unique: {np.unique(y)}")
        print("  ✅ 数据加载成功")
    except FileNotFoundError as e:
        print(f"  ⚠️ 文件未找到: {e}")
        print("  请修改脚本中的 h5_path / csv_path")
        sys.exit(1)

    print("\n✅ utils.py 全部通过!")