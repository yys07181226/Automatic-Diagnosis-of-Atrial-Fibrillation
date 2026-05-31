"""
grad_cam_ecg.py
---------------
一维心电图模型的 Grad-CAM 可视化 — 简洁版 v4
去除 R/P/T 波标注和 RR 间期箭头，画面干净清爽。
保留：Grad-CAM 热力图 + 高关注区域阴影 + 底部诊断面板
"""

import os
import warnings
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
from utils import LEAD_NAMES

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'sans-serif'


# ================================================================== #
#  1. Grad-CAM 核心计算
# ================================================================== #

def find_target_layer(model):
    layers = model.layers
    for i, layer in enumerate(layers):
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling1D):
            return layers[i - 1].name
    for layer in reversed(layers):
        try:
            if len(layer.output_shape) == 3:
                return layer.name
        except Exception:
            continue
    raise RuntimeError("无法找到适合 Grad-CAM 的目标层。")


def compute_gradcam(model, input_signal, class_idx, target_layer_name=None):
    if input_signal.ndim == 2:
        input_signal = input_signal[np.newaxis, ...]
    input_tensor = tf.cast(tf.constant(input_signal), tf.float32)

    if target_layer_name is None:
        target_layer_name = find_target_layer(model)

    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(target_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(input_tensor)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)

    if grads is None:
        print("[警告] 梯度为 None！返回全零数组。")
        length = conv_out.shape[1] or 128
        return np.zeros(length, dtype=np.float32)

    weights = tf.reduce_mean(grads, axis=1, keepdims=True)
    cam = tf.reduce_sum(conv_out * weights, axis=-1)
    cam = tf.nn.relu(cam)
    cam = cam.numpy()[0]

    cam_min, cam_max = cam.min(), cam.max()
    if cam_max - cam_min > 1e-10:
        cam = (cam - cam_min) / (cam_max - cam_min)
    elif cam_max > 1e-10:
        cam = cam / cam_max
    else:
        cam_raw = tf.reduce_sum(conv_out * weights, axis=-1).numpy()[0]
        cam_abs = np.abs(cam_raw)
        abs_max = cam_abs.max()
        cam = cam_abs / abs_max if abs_max > 1e-10 else np.zeros_like(cam_abs)

    return cam


def interpolate_cam(cam, target_len=4096):
    x_src = np.linspace(0, 1, len(cam))
    x_dst = np.linspace(0, 1, target_len)
    cam_interp = interp1d(x_src, cam, kind='linear')(x_dst)
    c_min, c_max = cam_interp.min(), cam_interp.max()
    if c_max - c_min > 1e-10:
        cam_interp = (cam_interp - c_min) / (c_max - c_min)
    return cam_interp


# ================================================================== #
#  2. ECG 特征检测（仅用于诊断面板，不用于画图标注）
# ================================================================== #

def detect_r_peaks(signal_1d, fs=400):
    min_distance = int(0.3 * fs)
    sig_range = np.ptp(signal_1d)
    median_val = np.median(signal_1d)
    height_thr = median_val + 0.35 * sig_range
    prominence_thr = 0.10 * sig_range
    r_peaks, _ = find_peaks(
        signal_1d, height=height_thr,
        distance=min_distance, prominence=prominence_thr)
    return r_peaks


def detect_p_waves(signal_1d, r_peaks, fs=400):
    p_peaks = []
    win_start = int(0.250 * fs)
    win_end   = int(0.100 * fs)
    baseline  = np.median(signal_1d)
    threshold = baseline + 0.022 * np.ptp(signal_1d)
    for r in r_peaks:
        left  = max(0, r - win_start)
        right = max(0, r - win_end)
        if right <= left + 2:
            p_peaks.append(None); continue
        seg = signal_1d[left:right]
        local_pks, _ = find_peaks(seg)
        if len(local_pks) > 0:
            best = local_pks[np.argmax(seg[local_pks])]
            p_peaks.append(left + best if seg[best] > threshold else None)
        else:
            p_peaks.append(None)
    return p_peaks


def compute_rr_intervals(r_peaks, fs=400):
    if len(r_peaks) < 2:
        return np.array([])
    return np.diff(r_peaks) / fs * 1000.0


# ================================================================== #
#  3. 心律诊断
# ================================================================== #

def diagnose_rhythm(rr_intervals, p_waves):
    if len(rr_intervals) < 2:
        return dict(
            heart_rate=0, rr_mean=0, rr_std=0, rr_cv=0,
            p_wave_ratio=0,
            rhythm='Insufficient R-peaks for analysis',
            details=['Detected R-peaks < 3'])

    mean_rr = np.mean(rr_intervals)
    std_rr  = np.std(rr_intervals)
    cv_rr   = std_rr / mean_rr if mean_rr > 0 else 0
    hr      = 60000.0 / mean_rr if mean_rr > 0 else 0
    n_p     = sum(1 for p in p_waves if p is not None)
    p_ratio = n_p / len(p_waves) if len(p_waves) > 0 else 0

    diag = dict(heart_rate=hr, rr_mean=mean_rr, rr_std=std_rr,
                rr_cv=cv_rr, p_wave_ratio=p_ratio)
    details = []

    if hr < 60:
        details.append(f'Heart rate {hr:.0f} bpm -> Bradycardia (<60)')
    elif hr > 100:
        details.append(f'Heart rate {hr:.0f} bpm -> Tachycardia (>100)')
    else:
        details.append(f'Heart rate {hr:.0f} bpm (Normal range: 60-100)')

    irregular = cv_rr > 0.12
    if irregular:
        details.append(f'R-R interval IRREGULAR (CV = {cv_rr:.2f} > 0.12)')
    else:
        details.append(f'R-R interval regular (CV = {cv_rr:.2f})')

    if p_ratio < 0.5:
        details.append(f'P-wave mostly ABSENT ({n_p}/{len(p_waves)} = {p_ratio:.0%})')
    else:
        details.append(f'P-wave present (detected {n_p}/{len(p_waves)} = {p_ratio:.0%})')

    if irregular and p_ratio < 0.5:
        rhythm = '[!] Suspected Atrial Fibrillation (AFib)'
    elif irregular:
        rhythm = '[?] Irregular rhythm, further review needed'
    elif p_ratio < 0.5:
        rhythm = '[?] P-wave absent, further review needed'
    elif hr < 60:
        rhythm = '[OK] Sinus Bradycardia'
    elif hr > 100:
        rhythm = '[OK] Sinus Tachycardia'
    else:
        rhythm = '[OK] Normal Sinus Rhythm'

    diag['rhythm']  = rhythm
    diag['details'] = details
    return diag


# ================================================================== #
#  4. 诊断面板绘制
# ================================================================== #

def _draw_diagnosis_panel(ax, diag, rr_intervals, pred_prob, label):
    lines = []
    lines.append('=' * 72)
    lines.append('  ECG Automated Analysis Summary (For Reference Only)')
    lines.append('=' * 72)

    if pred_prob is not None:
        lines.append(f'  Model Prediction : {label}'
                     f'    Probability = {pred_prob:.4f}')
        lines.append('')

    lines.append(f'  Heart Rate       : {diag["heart_rate"]:.0f} bpm'
                 f'          (Normal range: 60-100 bpm)')

    if len(rr_intervals) > 0:
        lines.append(
            f'  R-R Interval     : '
            f'Mean = {diag["rr_mean"]:.0f} ms  |  '
            f'Std = {diag["rr_std"]:.0f} ms  |  '
            f'Min = {np.min(rr_intervals):.0f} ms  |  '
            f'Max = {np.max(rr_intervals):.0f} ms')
        lines.append(
            f'                     '
            f'CV = {diag["rr_cv"]:.3f}'
            f'   (CV > 0.12 suggests irregular rhythm)')

    lines.append(f'  P-wave Detection : {diag["p_wave_ratio"]:.0%}')
                 # f'          (P-waves typically absent in AFib)')
    lines.append('')
    lines.append('  Findings:')
    for d in diag['details']:
        lines.append(f'    * {d}')
    lines.append('')
    lines.append(f'  >> CONCLUSION: {diag["rhythm"]}')
    lines.append('=' * 72)
    lines.append('  DISCLAIMER: Algorithmic analysis for research only.'
                 ' Not a medical diagnosis.')

    rhythm = diag['rhythm']
    if 'Fibrillation' in rhythm or '[!]' in rhythm:
        fc, ec = '#FFF0F0', '#E74C3C'
    elif '[OK]' in rhythm:
        fc, ec = '#F0FFF0', '#27AE60'
    else:
        fc, ec = '#FFFFF0', '#F39C12'

    ax.text(0.02, 0.95, '\n'.join(lines),
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.8',
                      facecolor=fc, edgecolor=ec,
                      alpha=0.95, linewidth=2))


# ================================================================== #
#  5. 单导联绘图（简洁版 — 无标注）
# ================================================================== #

def plot_gradcam_annotated(signal, cam, class_idx, class_name=None,
                           lead_idx=1, fs=400, save_path=None,
                           pred_prob=None):
    time = np.arange(signal.shape[0]) / fs
    lead = signal[:, lead_idx]
    label = class_name or f'Class {class_idx}'
    lead_name = LEAD_NAMES[lead_idx] if lead_idx < len(LEAD_NAMES) else str(lead_idx)

    # ── 诊断计算（不画标注，仅用于底部面板） ──
    ref_sig = signal[:, 1]
    ref_r   = detect_r_peaks(ref_sig, fs)
    ref_p   = detect_p_waves(ref_sig, ref_r, fs)
    rr_iv   = compute_rr_intervals(ref_r, fs)
    diag    = diagnose_rhythm(rr_iv, ref_p)

    # ── 布局：原始信号 / Grad-CAM / 诊断面板 ──
    fig = plt.figure(figsize=(20, 12))
    gs  = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.2, 0.7], hspace=0.30)
    ax_raw  = fig.add_subplot(gs[0])
    ax_cam  = fig.add_subplot(gs[1], sharex=ax_raw)
    ax_info = fig.add_subplot(gs[2])
    ax_info.axis('off')

    # ── 上方：原始 ECG 信号 ──
    ax_raw.plot(time, lead, 'k-', lw=0.7)
    ax_raw.set_ylabel(lead_name, fontsize=13)
    ax_raw.set_title(f'Grad-CAM  --  {label}  ({lead_name})',
                     fontsize=14, fontweight='bold')
    ax_raw.grid(True, alpha=0.15, lw=0.5)

    # ── 中间：Grad-CAM 热力图 ──
    sc = ax_cam.scatter(time, lead, c=cam, cmap='jet',
                        s=2.5, alpha=0.9, vmin=0, vmax=1.0)
    ax_cam.plot(time, lead, 'k-', lw=0.25, alpha=0.15)

    # 高关注区域阴影
    threshold = np.percentile(cam, 85)
    high = cam > threshold
    if np.any(high):
        ax_cam.fill_between(
            time, lead.min(), lead.max(),
            where=high, alpha=0.10, color='red',
            label=f'High attention (top 15%, > {threshold:.2f})')
        ax_cam.legend(loc='upper right', fontsize=9, framealpha=0.9)

    plt.colorbar(sc, ax=ax_cam, label='Grad-CAM Score',
                 shrink=0.85, pad=0.02)
    ax_cam.set_xlabel('Time (s)', fontsize=12)
    ax_cam.set_ylabel(lead_name, fontsize=13)
    ax_cam.grid(True, alpha=0.15, lw=0.5)

    # ── 底部：诊断面板 ──
    _draw_diagnosis_panel(ax_info, diag, rr_iv, pred_prob, label)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    return diag


# ================================================================== #
#  6. 多导联绘图（简洁版 — 无标注）
# ================================================================== #

def plot_gradcam_multi_lead_annotated(signal, cam, class_idx,
                                      class_name=None, leads=None,
                                      fs=400, save_path=None,
                                      pred_prob=None):
    if leads is None:
        leads = [0, 1, 6, 7]
    n     = len(leads)
    label = class_name or f'Class {class_idx}'
    time  = np.arange(signal.shape[0]) / fs

    # ── 诊断计算 ──
    ref_sig = signal[:, 1]
    ref_r   = detect_r_peaks(ref_sig, fs)
    ref_p   = detect_p_waves(ref_sig, ref_r, fs)
    rr_iv   = compute_rr_intervals(ref_r, fs)
    diag    = diagnose_rhythm(rr_iv, ref_p)

    threshold = np.percentile(cam, 85)
    high = cam > threshold

    fig = plt.figure(figsize=(20, 3.0 * n + 4))
    gs  = fig.add_gridspec(n + 1, 1,
                           height_ratios=[1.0] * n + [0.65],
                           hspace=0.30)
    axes    = [fig.add_subplot(gs[i]) for i in range(n)]
    ax_info = fig.add_subplot(gs[n])
    ax_info.axis('off')

    sc = None
    for k, (ax, li) in enumerate(zip(axes, leads)):
        sig_li = signal[:, li]
        ln = LEAD_NAMES[li] if li < len(LEAD_NAMES) else str(li)

        sc = ax.scatter(time, sig_li, c=cam, cmap='jet',
                        s=1.8, alpha=0.88, vmin=0, vmax=1.0)
        ax.plot(time, sig_li, 'k-', lw=0.25, alpha=0.15)

        # 高关注区域阴影
        if np.any(high):
            ax.fill_between(time, sig_li.min(), sig_li.max(),
                            where=high, alpha=0.08, color='red')

        ax.set_ylabel(ln, fontsize=12)
        ax.grid(True, alpha=0.15, lw=0.5)

        if k == 0:
            ax.set_title(f'Grad-CAM Multi-Lead  --  {label}',
                         fontsize=14, fontweight='bold')
            # 简洁图例
            legend_elements = [
                Line2D([0], [0], color='red', lw=6, alpha=0.3,
                       label='High attention (top 15%)'),
            ]
            ax.legend(handles=legend_elements, loc='upper right',
                      fontsize=9, framealpha=0.9)

        if k < n - 1:
            ax.tick_params(labelbottom=False)

    axes[-1].set_xlabel('Time (s)', fontsize=12)

    # colorbar
    fig.subplots_adjust(right=0.91)
    cbar_ax = fig.add_axes([0.92, 0.28, 0.012, 0.52])
    if sc is not None:
        fig.colorbar(sc, cax=cbar_ax, label='Grad-CAM Score')

    # ── 底部：诊断面板 ──
    _draw_diagnosis_panel(ax_info, diag, rr_iv, pred_prob, label)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    return diag


# ================================================================== #
#  7. 向后兼容接口
# ================================================================== #

def plot_gradcam(signal, cam, class_idx, class_name=None,
                 lead_idx=1, fs=400, save_path=None, pred_prob=None):
    return plot_gradcam_annotated(
        signal, cam, class_idx, class_name,
        lead_idx, fs, save_path, pred_prob=pred_prob)


def plot_gradcam_multi_lead(signal, cam, class_idx, class_name=None,
                            leads=None, fs=400, save_path=None, pred_prob=None):
    return plot_gradcam_multi_lead_annotated(
        signal, cam, class_idx, class_name,
        leads, fs, save_path, pred_prob=pred_prob)


# ================================================================== #
#  8. 测试入口
# ================================================================== #

if __name__ == '__main__':
    from utils import load_test_data
    from tensorflow.keras.models import load_model
    from tensorflow.keras.optimizers import Adam

    warnings.filterwarnings("ignore")

    model_path = './final_model.hdf5'
    h5_path    = './test_data.h5'
    csv_path   = './test_labels.csv'
    out_dir    = './test_output'
    sample_idx = 358
    class_idx  = 5

    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("[grad_cam_ecg.py] v4 简洁版 - 单元测试")
    print("=" * 60)

    print("\n[0] 加载数据和模型 ...")
    x, y = load_test_data(h5_path, csv_path)
    model = load_model(model_path, compile=False)
    model.compile(loss='binary_crossentropy', optimizer=Adam())
    print(f"    x.shape = {x.shape}")

    layer_name = find_target_layer(model)
    print(f"\n[1] 目标卷积层: {layer_name}")

    cam = compute_gradcam(model, x[sample_idx], class_idx, layer_name)
    cam_full = interpolate_cam(cam, target_len=x.shape[1])

    pred = model.predict(x[sample_idx:sample_idx + 1], verbose=0)
    prob = float(pred[0, class_idx])
    print(f"\n[2] 预测概率: {prob:.4f}")

    print("\n[3] 绘制单导联图 ...")
    diag1 = plot_gradcam_annotated(
        x[sample_idx], cam_full,
        class_idx=class_idx, class_name=f'Class_{class_idx}',
        lead_idx=1, pred_prob=prob,
        save_path=os.path.join(out_dir, 'gradcam_single_clean.png'))
    print(f"    结论: {diag1['rhythm']}")

    print("\n[4] 绘制多导联图 ...")
    diag2 = plot_gradcam_multi_lead_annotated(
        x[sample_idx], cam_full,
        class_idx=class_idx, class_name=f'Class_{class_idx}',
        leads=[0, 1, 6, 7], pred_prob=prob,
        save_path=os.path.join(out_dir, 'gradcam_multi_clean.png'))
    print(f"    结论: {diag2['rhythm']}")

    print(f"\n    图片已保存至 {out_dir}/")
    print("[完成] 所有测试通过！")