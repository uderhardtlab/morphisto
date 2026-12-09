"""
Test the intensity analysis cells from D2 notebook with mock data.
Validates: gating, correlation, cluster-specific, cross-modal prediction.
"""
import os
import sys
import warnings

# Suppress all warnings for clean output
warnings.filterwarnings('ignore')

# Use non-interactive backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Setup path
src_path = os.path.join(os.path.dirname(__file__), '..', 'src')
sys.path.insert(0, src_path)

import numpy as np
import pandas as pd
from types import SimpleNamespace

np.random.seed(42)

# =====================================================================
# Mock data
# =====================================================================
N_CELLS = 200
N_AE = 16  # smaller for speed
N_CLUSTERS = 5

# Mock pipeline
pipeline = SimpleNamespace()
pipeline.autoencoder_embeddings = np.random.randn(N_CELLS, N_AE).astype(np.float32)
pipeline.labels = None

# Mock results_df
results_df = pd.DataFrame({
    'label_id': np.arange(1, N_CELLS + 1),
    'cluster': np.random.choice(range(-1, N_CLUSTERS), size=N_CELLS, p=[0.2] + [0.8/N_CLUSTERS]*N_CLUSTERS),
    'volume': np.random.exponential(500, N_CELLS),
    'surface_area': np.random.exponential(200, N_CELLS),
    'sphericity': np.random.uniform(0.3, 1.0, N_CELLS),
    'elongation': np.random.uniform(1.0, 5.0, N_CELLS),
    'lambda1': np.random.randn(N_CELLS),
    'lambda2': np.random.randn(N_CELLS),
    'lambda3': np.random.randn(N_CELLS),
    'UMAP1': np.random.randn(N_CELLS),
    'UMAP2': np.random.randn(N_CELLS),
})

# Add PC columns
for i in range(5):
    results_df[f'PC{i+1}'] = np.random.randn(N_CELLS)

# Add AE columns
ae = pipeline.autoencoder_embeddings
for i in range(N_AE):
    results_df[f'AE_{i+1}'] = ae[:, i]

# Add intensity columns (3 channels, correlated with cluster)
for ch_name in ['FRbeta', 'LYVE1', 'MHCII']:
    base = np.random.exponential(10, N_CELLS)
    # Add cluster-dependent signal
    for c in range(N_CLUSTERS):
        mask = results_df['cluster'] == c
        base[mask] += np.random.uniform(-3, 8)

    results_df[f'{ch_name}_mean'] = base
    results_df[f'{ch_name}_sum'] = base * results_df['volume']
    results_df[f'{ch_name}_max'] = base * np.random.uniform(1.5, 3.0, N_CELLS)
    results_df[f'{ch_name}_median'] = base * np.random.uniform(0.8, 1.0, N_CELLS)
    results_df[f'{ch_name}_std'] = np.abs(np.random.randn(N_CELLS) * 3)
    results_df[f'{ch_name}_vol_frac'] = np.random.uniform(0, 1, N_CELLS)

# Mock log_transform_checkbox
log_transform_checkbox = SimpleNamespace(value=False)

print(f'Mock data: {N_CELLS} cells, {N_CLUSTERS} clusters, '
      f'{N_AE} AE dims, 3 intensity channels')
print(f'results_df columns: {len(results_df.columns)}')
print()

# =====================================================================
# Test 1: Apply gating
# =====================================================================
print('=' * 60)
print('TEST 1: Apply Intensity Gating')
print('=' * 60)

# Mock gate_widgets
gate_widgets = {}
_gate_channels = sorted(set(
    col.rsplit('_', 1)[0] for col in results_df.columns
    if col.endswith('_mean')
    and col.rsplit('_', 1)[0] + '_sum' in results_df.columns
))

for ch in _gate_channels:
    vals = results_df[f'{ch}_mean'].dropna().values
    p25, p75 = np.percentile(vals, [25, 75])
    gate_widgets[ch] = {
        'neg': SimpleNamespace(value=float(p25)),
        'high': SimpleNamespace(value=float(p75)),
    }

# --- Apply gating logic (from cell) ---
gating_thresholds = {}
for ch in sorted(gate_widgets.keys()):
    t_neg = gate_widgets[ch]['neg'].value
    t_high = gate_widgets[ch]['high'].value
    gating_thresholds[ch] = (t_neg, t_high)

    vals = results_df[f'{ch}_mean'].values.astype(float)
    classes = np.where(vals < t_neg, 'negative',
              np.where(vals < t_high, 'low', 'high'))
    results_df[f'{ch}_class'] = classes

    n_neg = int((classes == 'negative').sum())
    n_low = int((classes == 'low').sum())
    n_high = int((classes == 'high').sum())
    n_total = len(classes)

    print(f'{ch}:  neg < {t_neg:.1f} < low < {t_high:.1f} < high')
    print(f'  negative: {n_neg:>5} ({100*n_neg/n_total:.1f}%)')
    print(f'  low:      {n_low:>5} ({100*n_low/n_total:.1f}%)')
    print(f'  high:     {n_high:>5} ({100*n_high/n_total:.1f}%)')

# Verify class columns exist
for ch in _gate_channels:
    assert f'{ch}_class' in results_df.columns, f'Missing {ch}_class'
    vals = results_df[f'{ch}_class'].unique()
    assert set(vals).issubset({'negative', 'low', 'high'}), f'Bad values: {vals}'

print('\nTest 1 PASSED')
print()

# =====================================================================
# Test 2: Correlation cell
# =====================================================================
print('=' * 60)
print('TEST 2: Intensity-Morphology Correlation')
print('=' * 60)

from scipy.stats import spearmanr
from plot_style import get_subplots, finalize_plot, CATEGORICAL_COLORS

use_log = log_transform_checkbox.value

intensity_suffixes = ('_mean', '_sum', '_max', '_median', '_std', '_vol_frac')
intensity_cols = [c for c in results_df.columns
                  if any(c.endswith(s) for s in intensity_suffixes)]

intensity_vals = {}
for col in intensity_cols:
    v = results_df[col].values.astype(float)
    if use_log and not col.endswith('_vol_frac'):
        v = np.log1p(np.clip(v, 0, None))
    intensity_vals[col] = v

embed_cols = ['UMAP1', 'UMAP2']
ae_cols = [f'AE_{i+1}' for i in range(N_AE)]
embed_cols += ae_cols
pc_cols = sorted([c for c in results_df.columns if c.startswith('PC')])
embed_cols += pc_cols
morph_candidates = ['volume', 'surface_area', 'sphericity', 'elongation']
embed_cols += [c for c in morph_candidates if c in results_df.columns]

n_tests = len(intensity_cols) * len(embed_cols)
rho_mat = np.zeros((len(intensity_cols), len(embed_cols)))
pval_mat = np.ones((len(intensity_cols), len(embed_cols)))

for i, icol in enumerate(intensity_cols):
    x = intensity_vals[icol]
    xvalid = np.isfinite(x)
    for j, ecol in enumerate(embed_cols):
        y = results_df[ecol].values.astype(float)
        mask = xvalid & np.isfinite(y)
        if mask.sum() > 10:
            rho, pval = spearmanr(x[mask], y[mask])
            rho_mat[i, j] = rho
            pval_mat[i, j] = pval

sig_mask = pval_mat < (0.05 / max(n_tests, 1))

# Test heatmap plot
fig_w = max(10, len(embed_cols) * 0.55 + 3)
fig_h = max(5, len(intensity_cols) * 0.45 + 2)
fig, ax = get_subplots(1, 1, figsize=(fig_w, fig_h))
display_rho = np.where(sig_mask, rho_mat, 0.0)
im = ax.imshow(display_rho, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
plt.colorbar(im, ax=ax)
plt.close(fig)

# Test scatter plots
flat_order = np.argsort(np.abs(rho_mat).ravel())[::-1]
top_pairs = []
for idx in flat_order:
    i, j = divmod(int(idx), len(embed_cols))
    top_pairs.append((i, j, rho_mat[i, j], pval_mat[i, j]))
    if len(top_pairs) >= 6:
        break

if top_pairs:
    fig, axes = get_subplots(2, 3, figsize=(15, 8))
    for k, (i, j, rho, pval) in enumerate(top_pairs):
        ax = axes.flat[k]
        icol, ecol = intensity_cols[i], embed_cols[j]
        x = intensity_vals[icol]
        y = results_df[ecol].values.astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[m], y[m], s=8, alpha=0.35)
        if m.sum() > 2:
            coeffs = np.polyfit(x[m], y[m], 1)
            x_line = np.linspace(x[m].min(), x[m].max(), 100)
            ax.plot(x_line, np.polyval(coeffs, x_line), color='red', lw=2)
    plt.close(fig)

print(f'Correlation matrix: {rho_mat.shape}')
print(f'Significant pairs: {sig_mask.sum()}')
print('Test 2 PASSED')
print()

# =====================================================================
# Test 3: Cluster-specific analysis
# =====================================================================
print('=' * 60)
print('TEST 3: Cluster-Specific Intensity Analysis')
print('=' * 60)

from scipy.stats import kruskal

cluster_col = results_df['cluster'].values
unique_clusters = np.sort(np.unique(cluster_col[np.isfinite(cluster_col)]))
n_clusters = len(unique_clusters)

kw_results = []
for col in intensity_cols:
    vals = results_df[col].values.astype(float)
    groups = [vals[cluster_col == c] for c in unique_clusters]
    groups = [g[np.isfinite(g)] for g in groups]
    if all(len(g) >= 3 for g in groups):
        stat, pval = kruskal(*groups)
        kw_results.append({
            'feature': col, 'H': stat, 'p': pval,
            'significant': pval < 0.05 / len(intensity_cols)
        })

kw_results.sort(key=lambda r: r['p'])
print(f'KW tests: {len(kw_results)}, significant: '
      f'{sum(r["significant"] for r in kw_results)}')

# Test violin plots
sig_features = [r['feature'] for r in kw_results[:6]]
n_plot = len(sig_features)
ncols = min(n_plot, 3)
nrows = (n_plot + ncols - 1) // ncols
fig, axes = get_subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
if not isinstance(axes, np.ndarray):
    axes = np.array([axes])

cluster_colors = {c: CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)]
                  for i, c in enumerate(unique_clusters)}

for k, col in enumerate(sig_features):
    ax = axes.flat[k]
    vals = results_df[col].values.astype(float)
    group_data = []
    for i, c in enumerate(unique_clusters):
        g = vals[cluster_col == c]
        g = g[np.isfinite(g)]
        group_data.append(g)

    parts = ax.violinplot(group_data, positions=range(len(group_data)),
                          showmedians=True, showextrema=False)
    for i, body in enumerate(parts['bodies']):
        body.set_facecolor(cluster_colors[unique_clusters[i]])

plt.close(fig)

# Test gated composition stacked bar
class_cols = sorted([c for c in results_df.columns if c.endswith('_class')])
assert len(class_cols) == 3, f'Expected 3 _class columns, got {len(class_cols)}'

class_order = ['negative', 'low', 'high']
fig, axes = get_subplots(1, len(class_cols), figsize=(8 * len(class_cols), 5))
if not isinstance(axes, np.ndarray):
    axes = np.array([axes])

for ax, col in zip(axes.flat, class_cols):
    comp = pd.crosstab(
        results_df['cluster'], results_df[col],
        normalize='index') * 100
    for cls in class_order:
        if cls not in comp.columns:
            comp[cls] = 0.0
    comp = comp[class_order]
    bottom = np.zeros(len(comp))
    for cls in class_order:
        ax.bar(range(len(comp)), comp[cls].values, bottom=bottom, width=0.7)
        bottom += comp[cls].values

plt.close(fig)

# Test % high table
for c in unique_clusters:
    mask = cluster_col == c
    for col in class_cols:
        pct_high = (results_df.loc[mask, col] == 'high').mean() * 100
        assert 0 <= pct_high <= 100

print('Test 3 PASSED')
print()

# =====================================================================
# Test 4: Cross-modal prediction
# =====================================================================
print('=' * 60)
print('TEST 4: Cross-Modal Prediction')
print('=' * 60)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

morph_cols = []
for i in range(N_AE):
    morph_cols.append(f'AE_{i+1}')
morph_cols += sorted([c for c in results_df.columns if c.startswith('PC')])
for c in ['volume', 'surface_area', 'sphericity', 'elongation',
          'lambda1', 'lambda2', 'lambda3']:
    if c in results_df.columns:
        morph_cols.append(c)
morph_cols += ['UMAP1', 'UMAP2']

channel_names = sorted(set(
    col.rsplit('_', 1)[0] for col in results_df.columns
    if col.endswith('_mean')
    and col.rsplit('_', 1)[0] + '_sum' in results_df.columns
))

all_cols = list(set(morph_cols + intensity_cols))
valid_mask = results_df[all_cols].notna().all(axis=1).values
X_morph = results_df.loc[valid_mask, morph_cols].values.astype(np.float32)
X_intens = results_df.loc[valid_mask, intensity_cols].values.astype(np.float32)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf_kwargs = dict(n_estimators=50, max_depth=8, min_samples_leaf=5,
                 class_weight='balanced', n_jobs=-1, random_state=42)

# FORWARD: Morphology -> intensity class (manual gates)
forward_results = {}
for ch_name in channel_names:
    class_col = f'{ch_name}_class'
    mean_col = f'{ch_name}_mean'

    if class_col in results_df.columns:
        _class_map = {'negative': 0, 'low': 1, 'high': 2}
        y_class = (results_df.loc[valid_mask, class_col]
                   .map(_class_map).values.astype(int))
        class_labels = ['negative', 'low', 'high']
        gate_src = 'manual gates'
    else:
        y_raw = results_df.loc[valid_mask, mean_col].values.astype(float)
        t1, t2 = np.percentile(y_raw, [33.3, 66.7])
        y_class = np.where(y_raw <= t1, 0, np.where(y_raw <= t2, 1, 2))
        class_labels = ['low', 'mid', 'high']
        gate_src = 'auto-tertile'

    class_counts = np.bincount(y_class, minlength=3)
    if any(class_counts < 5):
        print(f'{ch_name}: SKIPPED (class too small: {class_counts})')
        continue

    y_pred = cross_val_predict(
        RandomForestClassifier(**rf_kwargs), X_morph, y_class, cv=cv)
    bal_acc = balanced_accuracy_score(y_class, y_pred)

    forward_results[ch_name] = {
        'balanced_accuracy': bal_acc,
        'y_true': y_class,
        'y_pred': y_pred,
        'class_labels': class_labels,
        'gate_src': gate_src,
    }
    print(f'{ch_name} ({gate_src}): bal_acc={bal_acc:.3f}')

# Test confusion matrices plot
n_ch = len(forward_results)
if n_ch > 0:
    fig, axes = get_subplots(1, n_ch, figsize=(5 * n_ch, 4.5))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    for ax, (ch_name, res) in zip(axes.flat, forward_results.items()):
        cm = confusion_matrix(res['y_true'], res['y_pred'])
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
    plt.close(fig)

# Test feature importance plot
if n_ch > 0:
    fig, axes = get_subplots(1, n_ch, figsize=(5 * n_ch, 5))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    for ax, ch_name in zip(axes.flat, forward_results.keys()):
        res = forward_results[ch_name]
        rf = RandomForestClassifier(**rf_kwargs)
        rf.fit(X_morph, res['y_true'])
        imp = rf.feature_importances_
        top_idx = np.argsort(imp)[-15:]
        ax.barh(range(len(top_idx)), imp[top_idx])
    plt.close(fig)

# REVERSE: Intensity -> cluster
y_cluster = results_df.loc[valid_mask, 'cluster'].values
cluster_mask = y_cluster >= 0
X_int_clean = X_intens[cluster_mask]
y_cl_clean = y_cluster[cluster_mask].astype(int)

le = LabelEncoder()
y_encoded = le.fit_transform(y_cl_clean)

y_pred = cross_val_predict(
    RandomForestClassifier(**rf_kwargs), X_int_clean, y_encoded, cv=cv)
bal_acc = balanced_accuracy_score(y_encoded, y_pred)
n_classes = len(le.classes_)
chance = 1.0 / n_classes

print(f'Reverse: bal_acc={bal_acc:.3f} (chance={chance:.3f}, {n_classes} clusters)')

# Test reverse confusion matrix plot
cm = confusion_matrix(y_encoded, y_pred)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
fig, ax = get_subplots(1, 1, figsize=(6, 5))
ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)
plt.close(fig)

# Test reverse feature importance
rf_rev = RandomForestClassifier(**rf_kwargs)
rf_rev.fit(X_int_clean, y_encoded)
imp = rf_rev.feature_importances_
top_idx = np.argsort(imp)[-min(15, len(intensity_cols)):]
fig, ax = get_subplots(1, 1, figsize=(6, 5))
ax.barh(range(len(top_idx)), imp[top_idx])
plt.close(fig)

# Summary
print(f'\nForward results: {len(forward_results)} channels')
for ch_name, res in forward_results.items():
    n_cls = len(res['class_labels'])
    print(f'  {ch_name} ({res["gate_src"]}): '
          f'bal_acc={res["balanced_accuracy"]:.3f}, '
          f'chance={1.0/n_cls:.3f}')
print(f'Reverse: bal_acc={bal_acc:.3f}, chance={chance:.3f}')

print('\nTest 4 PASSED')
print()

# =====================================================================
# Test 5: Cluster Representative UMAP
# =====================================================================
print('=' * 60)
print('TEST 5: Cluster Representative UMAP')
print('=' * 60)

from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import to_rgba

# Create mock individual_masks: (label_id, mask_3d, bbox)
mock_masks = []
for lid in results_df['label_id'].values:
    # Random 3D binary mask (small)
    shape = (np.random.randint(8, 20), np.random.randint(10, 30),
             np.random.randint(10, 30))
    mask_3d = np.random.randint(0, 2, shape, dtype=np.uint8)
    bbox = (0, shape[0], 0, shape[1], 0, shape[2])
    mock_masks.append((int(lid), mask_3d, bbox))

pipeline.individual_masks = mock_masks

# Build mask lookup
mask_lookup = {}
for idx, item in enumerate(pipeline.individual_masks):
    mask_lookup[item[0]] = idx

# Use AE features for centroid
feat_cols = [f'AE_{i+1}' for i in range(N_AE)]
cluster_col_vals = results_df['cluster'].values
label_ids_vals = results_df['label_id'].values
umap1_vals = results_df['UMAP1'].values
umap2_vals = results_df['UMAP2'].values

unique_clusters_rep = np.sort(np.unique(
    cluster_col_vals[np.isfinite(cluster_col_vals)]))
unique_clusters_rep = unique_clusters_rep[unique_clusters_rep >= 0]

representatives = {}
for c_id in unique_clusters_rep:
    c_mask = cluster_col_vals == c_id
    c_indices = np.where(c_mask)[0]
    if len(c_indices) == 0:
        continue

    feat_matrix = results_df.loc[c_mask, feat_cols].values.astype(float)
    centroid = feat_matrix.mean(axis=0)
    dists = np.linalg.norm(feat_matrix - centroid, axis=1)
    best_local = np.argmin(dists)
    best_global = c_indices[best_local]

    lid = int(label_ids_vals[best_global])
    ux = float(umap1_vals[best_global])
    uy = float(umap2_vals[best_global])

    if lid in mask_lookup:
        item = pipeline.individual_masks[mask_lookup[lid]]
        mask_3d = item[1]
        mip = mask_3d.max(axis=0).astype(float)
        h, w = mip.shape
        size = max(h, w)
        padded = np.zeros((size, size), dtype=float)
        y_off = (size - h) // 2
        x_off = (size - w) // 2
        padded[y_off:y_off+h, x_off:x_off+w] = mip
        representatives[c_id] = (lid, ux, uy, padded)

assert len(representatives) == len(unique_clusters_rep), \
    f'Missing representatives: {len(representatives)} vs {len(unique_clusters_rep)}'

# Test plot
fig, ax = get_subplots(1, 1, figsize=(14, 10))

cluster_colors_map = {c: CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)]
                      for i, c in enumerate(unique_clusters_rep)}

for c_id in unique_clusters_rep:
    c_mask = cluster_col_vals == c_id
    color = cluster_colors_map[c_id]
    ax.scatter(umap1_vals[c_mask], umap2_vals[c_mask], s=8, alpha=0.25,
               color=color, edgecolors='none')

thumb_size = 48
for c_id, (lid, ux, uy, mip) in representatives.items():
    color = cluster_colors_map.get(c_id, '#888888')
    rgba = np.zeros((*mip.shape, 4), dtype=float)
    r, g, b, _ = to_rgba(color)
    rgba[..., 0] = mip * r
    rgba[..., 1] = mip * g
    rgba[..., 2] = mip * b
    rgba[..., 3] = mip * 0.9

    im = OffsetImage(rgba, zoom=thumb_size / max(mip.shape), interpolation='bilinear')
    ab = AnnotationBbox(im, (ux, uy), frameon=True,
                        bboxprops=dict(edgecolor=color, linewidth=1.5,
                                       facecolor='#1a2332', alpha=0.85),
                        pad=0.15)
    ax.add_artist(ab)

plt.close(fig)

print(f'Representatives: {len(representatives)} clusters')
for c_id in sorted(representatives.keys()):
    lid, ux, uy, mip = representatives[c_id]
    print(f'  C{int(c_id)}: label={lid}, UMAP=({ux:.2f}, {uy:.2f}), '
          f'MIP={mip.shape}')

print('Test 5 PASSED')
print()

# =====================================================================
# Summary
# =====================================================================
print('=' * 60)
print('ALL TESTS PASSED')
print('=' * 60)
