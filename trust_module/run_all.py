"""
run_all.py
----------
一键执行可解释性与置信度增强的全部分析流程：
  1. Grad-CAM 可视化
  2. SHAP 特征归因
  3. 预测熵不确定性量化
  4. 温度缩放置信度校准

用法示例:
  # 批量分析（默认前 5 个样本，所有类别）
  python run_all.py \
      --model_path ./final_model.hdf5 \
      --test_data  ./test_data.h5 \
      --test_labels ./test_labels.csv \
      --output_dir ./results

  # 指定单个样本 + 指定类别（用类别名）
  python run_all.py \
      --model_path ./final_model.hdf5 \
      --test_data  ./test_data.h5 \
      --test_labels ./test_labels.csv \
      --output_dir ./results \
      --sample_idx 42 \
      --target_class SB,AFIB

  # 指定单个样本 + 指定类别（用类别索引）
  python run_all.py \
      --model_path ./final_model.hdf5 \
      --test_data  ./test_data.h5 \
      --test_labels ./test_labels.csv \
      --output_dir ./results \
      --sample_idx 6 \
      --target_class 5
"""

import os, argparse, warnings, json
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from utils import load_test_data, LEAD_NAMES
from grad_cam_ecg import (compute_gradcam, interpolate_cam,
                           plot_gradcam, plot_gradcam_multi_lead)
from shap_ecg import (compute_shap_values, plot_lead_importance,
                       plot_shap_temporal, SHAP_AVAILABLE)
from uncertainty import (prediction_entropy, confidence_level,
                         rejection_curve,
                         plot_entropy_hist, plot_rejection_curve,
                         plot_confidence_pie)
from calibration import (find_temperature, apply_temperature,
                         compute_ece, plot_reliability, plot_ece_comparison)


def save_npy_and_csv(filepath_npy, data, columns=None):
    """同时保存 .npy 和 .csv 两份文件。"""
    np.save(filepath_npy, data)
    filepath_csv = filepath_npy.replace('.npy', '.csv')
    arr = np.array(data)
    if arr.ndim == 1:
        df = pd.DataFrame(arr, columns=[columns] if isinstance(columns, str) else columns)
    elif arr.ndim == 2:
        if columns is not None and len(columns) == arr.shape[1]:
            df = pd.DataFrame(arr, columns=columns)
        else:
            df = pd.DataFrame(arr)
    else:
        df = pd.DataFrame(arr.reshape(arr.shape[0], -1))
    df.to_csv(filepath_csv, index=False)
    print(f"    Saved: {filepath_npy}")
    print(f"    Saved: {filepath_csv}")


def parse_target_classes(target_str, class_names):
    """
    将用户输入的 --target_class 字符串解析为类别索引列表。
    支持：
      - 类别名：  "SB,AFIB"  → [5, 7]
      - 类别索引： "5,7"      → [5, 7]
      - 混合：    "SB,7"     → [5, 7]
    返回排序后的去重索引列表。
    """
    if target_str is None:
        return None

    indices = set()
    for token in target_str.split(','):
        token = token.strip()
        if not token:
            continue
        # 先尝试按名字匹配
        if token in class_names:
            indices.add(class_names.index(token))
        else:
            # 再尝试按数字索引
            try:
                idx = int(token)
                if 0 <= idx < len(class_names):
                    indices.add(idx)
                else:
                    raise ValueError(
                        f"类别索引 {idx} 超出范围 [0, {len(class_names)-1}]")
            except ValueError:
                raise ValueError(
                    f"无法识别的类别 '{token}'。"
                    f"可用类别名: {class_names}，或用索引 0~{len(class_names)-1}")
    return sorted(indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path',  type=str, default='./final_model.hdf5')
    parser.add_argument('--test_data',   type=str, default='./test_data.h5')
    parser.add_argument('--test_labels', type=str, default='./test_labels.csv')
    parser.add_argument('--dataset_name', type=str, default='tracings')
    parser.add_argument('--output_dir',  type=str, default='./results')
    parser.add_argument('--n_explain',   type=int, default=5,
                        help='批量模式下 Grad-CAM / SHAP 解释的样本数量')
    parser.add_argument('--n_background', type=int, default=50,
                        help='SHAP 参考集大小')
    parser.add_argument('--sample_idx',  type=int, default=5,      #修改default指定单个样本
                        help='指定单个样本索引，同时用于 Grad-CAM 和 SHAP')
    parser.add_argument('--target_class', type=str, default= '1',   #修改default指定类别
                        help='指定要解释的类别，逗号分隔。'
                             '支持类别名(如 Cluster0,Cluster1) 或索引(如 0,1)。'
                             '不指定时: Grad-CAM 解释预测>0.5的类别，'
                             'SHAP 解释所有类别')
    parser.add_argument('--class_names', type=str,
                        default='Cluster0,Cluster1,Cluster2,Cluster3,Cluster4,Cluster5',
                        help='逗号分隔的类别名称（需与标签列一一对应）')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    class_names = args.class_names.split(',')

    # ============================================================ #
    #  0. 加载数据 & 模型
    # ============================================================ #
    print("=" * 65)
    print("[0] Loading data and model ...")
    x_test, y_test = load_test_data(args.test_data, args.test_labels,
                                    args.dataset_name)
    model = load_model(args.model_path, compile=False)
    model.compile(loss='binary_crossentropy', optimizer=Adam())

    n_classes = y_test.shape[1]
    if len(class_names) != n_classes:
        class_names = [f'Class_{i}' for i in range(n_classes)]

    print(f"  x_test shape : {x_test.shape}")
    print(f"  y_test shape : {y_test.shape}")
    print(f"  n_classes    : {n_classes}")
    print(f"  class_names  : {class_names}")

    # ---------- 解析 target_class ---------- #
    target_classes = parse_target_classes(args.target_class, class_names)
    if target_classes is not None:
        target_names = [class_names[i] for i in target_classes]
        print(f"  ★ 指定目标类别: {target_names} (索引 {target_classes})")
    else:
        print(f"  目标类别: 未指定（Grad-CAM→pred>0.5, SHAP→全部类别）")

    # ---------- 确定要解释的样本索引列表 ---------- #
    if args.sample_idx is not None:
        if args.sample_idx < 0 or args.sample_idx >= len(x_test):
            raise ValueError(
                f"--sample_idx {args.sample_idx} 超出范围 "
                f"[0, {len(x_test) - 1}]")
        explain_indices = [args.sample_idx]
        print(f"  ★ 指定单样本模式: sample_idx = {args.sample_idx}")
        print(f"    真实标签 : {y_test[args.sample_idx]}")
        for ci, cn in enumerate(class_names):
            if y_test[args.sample_idx, ci] == 1:
                print(f"      → {cn} = 1")
    else:
        explain_indices = list(range(min(args.n_explain, len(x_test))))
        print(f"  批量解释模式: 前 {len(explain_indices)} 个样本")

    # ---------- 预测 ---------- #
    print("  Generating predictions ...")
    y_pred = model.predict(x_test, batch_size=32, verbose=1)
    save_npy_and_csv(os.path.join(args.output_dir, 'y_pred_raw.npy'),
                     y_pred, columns=class_names)

    # 打印指定样本的预测概率
    if args.sample_idx is not None:
        si = args.sample_idx
        print(f"\n  Sample {si} 预测概率:")
        for ci, cn in enumerate(class_names):
            marker = ""
            if target_classes is not None and ci in target_classes:
                marker = " ◀ target"
            elif y_pred[si, ci] >= 0.5:
                marker = " ← pred positive"
            print(f"    {cn:6s}: {y_pred[si, ci]:.4f}{marker}")

    # ============================================================ #
    #  1. Grad-CAM
    # ============================================================ #
    print("\n" + "=" * 65)
    print("[1] Grad-CAM Analysis ...")
    gc_dir = os.path.join(args.output_dir, 'gradcam')
    os.makedirs(gc_dir, exist_ok=True)

    for si in explain_indices:
        signal = x_test[si]

        # 决定该样本要做哪些类别的 Grad-CAM
        if target_classes is not None:
            classes_to_explain = target_classes
        else:
            classes_to_explain = [ci for ci in range(n_classes)
                                  if y_pred[si, ci] >= 0.5]

        if not classes_to_explain:
            print(f"    sample {si}: 无类别需要解释 "
                  f"(所有预测 < 0.5 且未指定 --target_class)")
            continue

        for ci in classes_to_explain:
            cam = compute_gradcam(model, signal, ci)
            cam_full = interpolate_cam(cam, target_len=signal.shape[0])

            prob = float(y_pred[si, ci])  # ★ 取出预测概率

            # 单导联 (Lead II)
            path = os.path.join(gc_dir, f's{si}_c{ci}_{class_names[ci]}_leadII.png')
            plot_gradcam(signal, cam_full, ci, class_names[ci],
                         lead_idx=1, save_path=path,
                         pred_prob=prob)

            # 多导联
            path = os.path.join(gc_dir, f's{si}_c{ci}_{class_names[ci]}_multi.png')
            plot_gradcam_multi_lead(signal, cam_full, ci, class_names[ci],
                                    leads=[1, 6, 7, 8], save_path=path,
                                    pred_prob=prob)

            print(f"    sample {si}, class {class_names[ci]} (idx={ci})  ✓")

    # ============================================================ #
    #  2. SHAP
    # ============================================================ #
    print("\n" + "=" * 65)
    print("[2] SHAP Analysis ...")
    shap_dir = os.path.join(args.output_dir, 'shap')
    os.makedirs(shap_dir, exist_ok=True)

    if SHAP_AVAILABLE:
        np.random.seed(42)
        bg_idx = np.random.choice(len(x_test),
                                  min(args.n_background, len(x_test)),
                                  replace=False)
        background = x_test[bg_idx]

        samples = x_test[explain_indices]

        # 决定 SHAP 要分析哪些类别
        if target_classes is not None:
            shap_classes = target_classes
        else:
            shap_classes = list(range(n_classes))

        print(f"    SHAP 分析类别: "
              f"{[class_names[ci] for ci in shap_classes]}")

        for ci in shap_classes:
            try:
                sv = compute_shap_values(model, samples, background, ci)

                # 导联重要性图
                path = os.path.join(shap_dir,
                                    f'lead_importance_c{ci}_{class_names[ci]}.png')
                plot_lead_importance(sv, class_names[ci], save_path=path)

                # 每个样本的时序 SHAP 图
                for local_i, global_i in enumerate(explain_indices):
                    path = os.path.join(
                        shap_dir,
                        f'temporal_c{ci}_{class_names[ci]}_s{global_i}.png')
                    plot_shap_temporal(sv[local_i], samples[local_i],
                                       lead_idx=1,
                                       class_name=class_names[ci],
                                       save_path=path)
                print(f"    class {class_names[ci]} (idx={ci})  ✓")
            except Exception as e:
                print(f"    class {class_names[ci]} (idx={ci})  FAILED: {e}")
    else:
        print("    [SKIPPED] shap not installed.")

    # ============================================================ #
    #  3. Uncertainty (Prediction Entropy)
    # ============================================================ #
    print("\n" + "=" * 65)
    print("[3] Uncertainty Quantification ...")
    unc_dir = os.path.join(args.output_dir, 'uncertainty')
    os.makedirs(unc_dir, exist_ok=True)

    ent, ent_cls = prediction_entropy(y_pred)
    labels = confidence_level(ent)

    print(f"    Entropy  — mean={ent.mean():.4f}  std={ent.std():.4f}  "
          f"min={ent.min():.4f}  max={ent.max():.4f}")
    from collections import Counter
    cnt = Counter(labels)
    for k in ['High', 'Medium', 'Low']:
        print(f"    {k:8s} confidence: {cnt.get(k, 0):5d}  "
              f"({100 * cnt.get(k, 0) / len(labels):.1f}%)")

    if args.sample_idx is not None:
        si = args.sample_idx
        print(f"\n    ★ Sample {si} entropy = {ent[si]:.4f}, "
              f"confidence = {labels[si]}")
        if target_classes is not None:
            print(f"      指定类别各自的熵:")
            for ci in target_classes:
                print(f"        {class_names[ci]}: {ent_cls[si, ci]:.4f}")

    plot_entropy_hist(ent, os.path.join(unc_dir, 'entropy_distribution.png'))
    plot_confidence_pie(labels, os.path.join(unc_dir, 'confidence_pie.png'))

    fracs, accs = rejection_curve(y_pred, y_test)
    plot_rejection_curve(fracs, accs,
                         os.path.join(unc_dir, 'rejection_curve.png'))

    # 合并保存 entropy 和 confidence_level
    df_unc = pd.DataFrame({
        'entropy': ent,
        'confidence_level': labels
    })
    df_unc.index.name = 'sample_idx'
    df_unc.to_csv(os.path.join(unc_dir, 'entropy_confidence.csv'))
    np.savez(os.path.join(unc_dir, 'entropy_confidence.npz'),
             entropy=ent, confidence_level=np.array(labels))

    # ============================================================ #
    #  4. Temperature Scaling Calibration
    # ============================================================ #
    print("\n" + "=" * 65)
    print("[4] Temperature Scaling Calibration ...")
    cal_dir = os.path.join(args.output_dir, 'calibration')
    os.makedirs(cal_dir, exist_ok=True)

    n_cal = len(y_pred) // 2
    y_p_cal, y_t_cal = y_pred[:n_cal], y_test[:n_cal]
    y_p_ev, y_t_ev = y_pred[n_cal:], y_test[n_cal:]

    T_opt = find_temperature(y_p_cal, y_t_cal)
    y_p_ev_calib = apply_temperature(y_p_ev, T_opt)

    ece_before, ece_cls_b = compute_ece(y_p_ev, y_t_ev)
    ece_after, ece_cls_a = compute_ece(y_p_ev_calib, y_t_ev)

    print(f"    Optimal T = {T_opt:.4f}")
    print(f"    ECE before: {ece_before:.4f}")
    print(f"    ECE after : {ece_after:.4f}")
    print(f"    Improvement: {(ece_before-ece_after)/ece_before*100:.1f}%")

    for ci in range(n_classes):
        plot_reliability(y_p_ev, y_t_ev, ci,
                         f'{class_names[ci]} (Before)',
                         save_path=os.path.join(cal_dir,
                                                f'reliability_before_c{ci}.png'))
        plot_reliability(y_p_ev_calib, y_t_ev, ci,
                         f'{class_names[ci]} (After)',
                         save_path=os.path.join(cal_dir,
                                                f'reliability_after_c{ci}.png'))

    plot_ece_comparison(ece_cls_b, ece_cls_a, class_names,
                        os.path.join(cal_dir, 'ece_comparison.png'))

    y_pred_all_calib = apply_temperature(y_pred, T_opt)
    save_npy_and_csv(os.path.join(cal_dir, 'y_pred_calibrated.npy'),
                     y_pred_all_calib, columns=class_names)

    summary = {
        'optimal_temperature': float(T_opt),
        'ECE_before': float(ece_before),
        'ECE_after': float(ece_after),
        'ECE_per_class_before': [float(v) for v in ece_cls_b],
        'ECE_per_class_after': [float(v) for v in ece_cls_a],
        'entropy_mean': float(ent.mean()),
        'entropy_std': float(ent.std()),
        'confidence_counts': dict(cnt),
        'sample_idx': args.sample_idx,
        'target_classes': target_classes,
        'target_class_names': [class_names[i] for i in target_classes] if target_classes else None,
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print(f"All results saved to: {args.output_dir}/")
    print("Done!")


if __name__ == '__main__':
    main()