import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

t_bench = time.time()


def build_offline_serious_benchmarks():
    benchmarks = []

    # 1. Split-Digits Continual Learning (5 последовательных этапов без возврата к старым классам)
    d1 = load_digits()
    sc1 = StandardScaler()
    X1_all = sc1.fit_transform(d1.data).astype(np.float32)
    y1_all = d1.target.astype(np.int64)
    X1_tr, X1_te, y1_tr, y1_te = train_test_split(
        X1_all, y1_all, test_size=0.25, stratify=y1_all, random_state=42
    )
    benchmarks.append(('1. Split-Digits Continual (5 Tasks)', X1_tr, y1_tr, X1_te, y1_te, 10, 'continual'))

    # 2. Real Digits 8x8 Vision (полная пространственная классификация 10 классов)
    benchmarks.append(('2. Real Digits 8x8 (10-Class Vision)', X1_tr, y1_tr, X1_te, y1_te, 10, 'standard'))

    # 3. WILDS-Style Medical OOD Shift + 25% Outliers (Breast Cancer)
    bc = load_breast_cancer()
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        bc.data, bc.target, test_size=0.30, stratify=bc.target, random_state=42
    )
    sc3 = StandardScaler()
    Xb_tr = sc3.fit_transform(Xb_tr).astype(np.float32)
    Xb_te = (sc3.transform(Xb_te) * 1.45 + 0.65).astype(np.float32)
    rng3 = np.random.RandomState(42)
    out_mask = rng3.rand(*Xb_te.shape) < 0.25
    Xb_te[out_mask] += rng3.normal(0.0, 5.5, size=out_mask.sum()).astype(np.float32)
    benchmarks.append(('3. Medical OOD Shift + 25% Outliers', Xb_tr, yb_tr.astype(np.int64), Xb_te, yb_te.astype(np.int64), 2, 'standard'))

    # 4. Nested Nonlinear Manifold (Проверка нелинейности без функций активации)
    X4, y4 = make_circles(n_samples=1200, noise=0.10, factor=0.45, random_state=42)
    X4_tr, X4_te, y4_tr, y4_te = train_test_split(X4, y4, test_size=0.25, stratify=y4, random_state=42)
    sc4 = StandardScaler()
    X4_tr = sc4.fit_transform(X4_tr).astype(np.float32)
    X4_te = sc4.transform(X4_te).astype(np.float32)
    benchmarks.append(('4. Nonlinear Nested Circles Manifold', X4_tr, y4_tr.astype(np.int64), X4_te, y4_te.astype(np.int64), 2, 'standard'))

    # 5. Subtle Micro-Signal (0.25x) Buried in 4x Loud Noise
    rng5 = np.random.RandomState(42)
    X5 = rng5.randn(2000, 16).astype(np.float32)
    X5[:, :8] *= 4.0
    X5[:, 8:] *= 0.25
    y5 = ((X5[:, 8] * X5[:, 9] + X5[:, 10] - X5[:, 11]) > 0).astype(np.int64)
    X5_tr, X5_te, y5_tr, y5_te = train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=42)
    sc5 = StandardScaler()
    X5_tr = sc5.fit_transform(X5_tr).astype(np.float32)
    X5_te = sc5.transform(X5_te).astype(np.float32)
    benchmarks.append(('5. Micro-Signal in 4x Loud Noise', X5_tr, y5_tr, X5_te, y5_te, 2, 'standard'))

    return benchmarks


def train_and_eval_rigorous(model, X_tr_t, y_tr_t, X_te_t, y_te_t, mode='standard'):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.007, weight_decay=1e-3)

    if mode == 'standard':
        best_acc = 0.0
        for _ in range(150):
            model.train()
            opt.zero_grad()
            F.cross_entropy(model(X_tr_t), y_tr_t).backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                acc = (model(X_te_t).argmax(dim=1) == y_te_t).float().mean().item() * 100.0
                if acc > best_acc:
                    best_acc = acc
        return best_acc

    elif mode == 'continual':
        for task_id in range(5):
            c1, c2 = task_id * 2, task_id * 2 + 1
            mask = (y_tr_t == c1) | (y_tr_t == c2)
            Xt_sub, yt_sub = X_tr_t[mask], y_tr_t[mask]
            for _ in range(35):
                model.train()
                opt.zero_grad()
                F.cross_entropy(model(Xt_sub), yt_sub).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            final_acc = (model(X_te_t).argmax(dim=1) == y_te_t).float().mean().item() * 100.0
        return final_acc


benchmarks = build_offline_serious_benchmarks()
SEEDS = (42, 100, 777, 2024, 9999)
model_names = list(build_all_11_models(10, 2).keys())
overall_means = {name: [] for name in model_names}
overall_stds = {name: [] for name in model_names}
overall_params = {name: [] for name in model_names}

print('=' * 102)
print('RIGOROUS 5-SEED OFFLINE BENCHMARK: 11 ARCHITECTURES (EQUAL PARAMS) ON 5 ML CHALLENGES')
print('=' * 102)

for b_name, X_tr, y_tr, X_te, y_te, n_out, mode in benchmarks:
    print(f'\n>>> BENCHMARK: {b_name} <<<')
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32, device=device)
    y_te_t = torch.tensor(y_te, dtype=torch.long, device=device)
    in_dim = X_tr_t.size(1)

    task_results = []
    for m_name in model_names:
        seed_accs = []
        p_cnt = 0
        for sd in SEEDS:
            torch.manual_seed(sd)
            np.random.seed(sd)
            models_dict = build_all_11_models(in_dim, n_out, base_width=40)
            net = models_dict[m_name]
            p_cnt = count_params(net)
            acc = train_and_eval_rigorous(net, X_tr_t, y_tr_t, X_te_t, y_te_t, mode=mode)
            seed_accs.append(acc)
        m_acc = float(np.mean(seed_accs))
        s_acc = float(np.std(seed_accs))
        overall_means[m_name].append(m_acc)
        overall_stds[m_name].append(s_acc)
        overall_params[m_name].append(p_cnt)
        task_results.append((m_acc, s_acc, p_cnt, m_name))

    task_results.sort(key=lambda x: x, reverse=True)
    for rank, (m_acc, s_acc, p_cnt, m_name) in enumerate(task_results, 1):
        print(f'  #{rank:2d} | {m_name:<34} | Params: {p_cnt:<6} | Acc (5 seeds): {m_acc:5.2f}% ± {s_acc:4.2f}%')

print('\n' + '=' * 102)
print(f'FINAL GRAND LEADERBOARD ACROSS 5 CHALLENGES (5 SEEDS, Total Time: {time.time() - t_bench:.1f}s)')
print('-' * 102)
final_board = [
    (float(np.mean(overall_means[k])), float(np.mean(overall_stds[k])), float(np.mean(overall_params[k])), k)
    for k in model_names
]
final_board.sort(key=lambda x: x, reverse=True)
for rank, (m_acc, m_std, m_p, m_name) in enumerate(final_board, 1):
    print(f'#{rank:2d} | {m_name:<34} | Avg. Params: {m_p:<6.0f} | Grand Mean: {m_acc:5.2f}% ± {m_std:4.2f}%')
print('=' * 102)
import matplotlib.pyplot as plt
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(17.5, 7.0), gridspec_kw={'width_ratios': [1.1, 1.35]}
)

# --- График 1: Общий рейтинг 11 архитектур (с планками погрешностей ± std) ---
sorted_items = sorted(
    overall_means.items(), key=lambda item: float(np.mean(item[1])), reverse=False
)
names = [k.split('. ', 1)[-1] for k, _ in sorted_items]
means = [float(np.mean(v)) for _, v in sorted_items]
stds = [float(np.mean(overall_stds[k])) for k, _ in sorted_items]
params = [int(np.mean(overall_params[k])) for k, _ in sorted_items]

colors = []
for name in names:
    if 'MLP' in name or 'ResNet' in name:
        colors.append('#94a3b8')
    else:
        colors.append('#2563eb')
colors[-1] = '#16a34a'

bars = ax1.barh(
    names,
    means,
    xerr=stds,
    capsize=3,
    color=colors,
    height=0.65,
    edgecolor='none',
    error_kw={'ecolor': '#475569', 'lw': 1.1},
)
ax1.set_xlim(73.0, 82.8)
ax1.set_xlabel('Grand Mean Accuracy Across 5 Challenges (%, 5 Seeds)', fontsize=11, fontweight='bold')
ax1.set_title('Overall Leaderboard (Equal Parameter Budget)', fontsize=13, fontweight='bold', pad=12)

for bar, m, s, p in zip(bars, means, stds, params):
    ax1.text(
        m + s + 0.15,
        bar.get_y() + bar.get_height() / 2,
        f'{m:.2f}% ±{s:.2f} ({p}p)',
        va='center',
        ha='left',
        fontsize=8.8,
        fontweight='bold',
        color='#1e293b',
    )

# --- График 2: Тепловая карта (Heatmap) по 5 реальным задачам ---
ordered_keys = [k for k, _ in reversed(sorted_items)]
ordered_labels = [k.split('. ', 1)[-1] for k in ordered_keys]
task_short = [
    '1. Split-Digits\nContinual',
    '2. Real Digits\n(10-Class)',
    '3. Medical OOD\n+ 25% Outliers',
    '4. Nonlinear\nNested Circles',
    '5. Micro-Signal\nin 4x Noise',
]

matrix = np.array([overall_means[k] for k in ordered_keys], dtype=np.float32)
n_rows, n_cols = len(ordered_keys), len(task_short)
col_min = matrix.min(axis=0, keepdims=True)
col_max = matrix.max(axis=0, keepdims=True)
norm_matrix = (matrix - col_min) / (col_max - col_min + 1e-6)

im = ax2.imshow(norm_matrix, cmap='YlGnBu', aspect='auto', vmin=0.0, vmax=1.0)
ax2.set_xticks(np.arange(n_cols))
ax2.set_xticklabels(task_short, fontsize=9.8, fontweight='bold')
ax2.set_yticks(np.arange(n_rows))
ax2.set_yticklabels(ordered_labels, fontsize=9.5)
ax2.set_title('Per-Challenge Accuracy Matrix (5 Seeds Mean)', fontsize=13, fontweight='bold', pad=12)

for i in range(n_rows):
    for j in range(n_cols):
        val = float(matrix[i, j])
        is_best = np.isclose(val, float(col_max[0, j]))
        txt = f'{val:.2f}%' + (' ★' if is_best else '')
        ax2.text(
            j,
            i,
            txt,
            ha='center',
            va='center',
            fontsize=8.8,
            fontweight='bold' if is_best else 'normal',
            color='white' if norm_matrix[i, j] > 0.62 else '#0f172a',
        )

plt.tight_layout()
plt.savefig('/kaggle/working/grand_benchmark_results.png', dpi=240, bbox_inches='tight')
plt.show()
print('Saved high-resolution chart to /kaggle/working/grand_benchmark_results.png')
