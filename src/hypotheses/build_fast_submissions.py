# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Script de génération rapide de soumissions améliorées — plusieurs hypothèses.

Utilise uniquement les colonnes disponibles dans le cache test.parquet (218 cols)
et le cache denoise/M_test.parquet (prédictions M_V, M_A pré-calculées).

Hypothèses:
  H1 — Lasso sur toutes les features numériques (proxy: s6_V, s6_A)
  H2 — Ridge global (régularisation forte)
  H3 — Ensemble pondéré par corrélation²
  H4 — NRC + meilleurs signaux non-lexicaux (combinaison manuelle)
  H5 — Recalibrage bayésien de s6
"""

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.hypotheses.common import ccc, corr, standardize, load
CACHE = ROOT / 'data' / 'cache'

print("=== Chargement rapide des données ===")

# 1. Features test (depuis le cache)
te = load('test', text=False)
print(f"test features: {te.shape}")

# 2. s6 reference (depuis git)
r = subprocess.run(
    ['git', 'show', 'origin/main:submissions/submission_6_calibrated.csv'],
    capture_output=True, text=True, cwd=str(ROOT)
)
s6 = pd.read_csv(io.StringIO(r.stdout))
print(f"s6: {s6.shape}")

# Merger pour aligner les indices
te_m = te.merge(s6, on='id')
s6_v = te_m['valence_chunks_weighted_mean'].values
s6_a = te_m['arousal_chunks_weighted_mean'].values
ids = te_m['id'].values

# 3. Prédictions M_V, M_A du modèle de débruitage (déjà calculées)
m_path = CACHE / 'denoise' / 'M_test.parquet'
m_df = pd.read_parquet(m_path)
print(f"denoise M_test: {m_df.shape}, cols: {list(m_df.columns)}")
te_m = te_m.merge(m_df[['id', 'M_V', 'M_A']], on='id', how='left')

M_V = te_m['M_V'].values
M_A = te_m['M_A'].values
print(f"corr(M_V, s6_V): {corr(M_V, s6_v):.4f}")
print(f"corr(M_A, s6_A): {corr(M_A, s6_a):.4f}")

# 4. Features numériques disponibles
nrc_cols = [c for c in te_m.columns if c.startswith('nrc_')]
ctx_cols = [c for c in te_m.columns if c.startswith('ctx_')]
en_cols = [c for c in te_m.columns if c.startswith('en_')]
native_cols = [c for c in te_m.columns if c.startswith('native_')]
style_cols = [c for c in te_m.columns if any(c.startswith(p) for p in
              ['log_', 'mean_', 'std_', 'type_', 'hapax_', 'uppercase_',
               'numeric_', 'question_', 'exclamation_', 'ellipsis_', 'period_',
               'comma_', 'semicolon_', 'colon_', 'dash_', 'quotation_',
               'parenthesis_', 'repeated_'])]
misc_cols = [c for c in te_m.columns if c.startswith(('interruption_', 'glove_'))]

all_feature_cols = nrc_cols + ctx_cols + en_cols + native_cols + style_cols + misc_cols
all_feature_cols = [c for c in all_feature_cols if c in te_m.columns]
all_feature_cols = list(set(all_feature_cols))  # dédoublonner
print(f"\nFeatures disponibles: {len(all_feature_cols)} colonnes")

# NRC de base
nrc_v = te_m['nrc_V_mean'].values
nrc_a = te_m['nrc_A_mean'].values
print(f"\ncorr(nrc_V, s6_V): {corr(nrc_v, s6_v):.4f}")
print(f"corr(nrc_A, s6_A): {corr(nrc_a, s6_a):.4f}")

# ------------------------------------------------------------------ top features individuelles
print("\n=== Top features individuelles corrélées avec s6 ===")

def top_corrs(feature_cols, target, label, top_n=20):
    rows = []
    for c in feature_cols:
        v = te_m[c].values
        if not np.isfinite(v).all() or v.std() == 0:
            v = np.nan_to_num(v, nan=0.0)
        if v.std() == 0:
            continue
        r = corr(v, target)
        rows.append({'col': c, 'r': r, 'r_abs': abs(r)})
    rows.sort(key=lambda x: -x['r_abs'])
    print(f"\nTop {top_n} features pour {label}:")
    for row in rows[:top_n]:
        print(f"  {row['col']:45s}  corr={row['r']:+.4f}")
    return [row['col'] for row in rows[:top_n]], [row['r'] for row in rows[:top_n]]

top_v_cols, top_v_corrs = top_corrs(all_feature_cols, s6_v, 's6_V')
top_a_cols, top_a_corrs = top_corrs(all_feature_cols, s6_a, 's6_A')

# ------------------------------------------------------------------ construction de la matrice X
print("\n=== Construction des matrices X ===")

def build_X(cols, df):
    parts = []
    used = []
    for c in cols:
        v = df[c].values.astype(float)
        v = np.nan_to_num(v, nan=0.0)
        if v.std() > 0:
            parts.append(v)
            used.append(c)
    if not parts:
        return np.zeros((len(df), 1)), []
    return np.column_stack(parts), used

# Toutes les features (pour le Lasso et Ridge global)
X_all, used_all = build_X(all_feature_cols, te_m)
print(f"X_all: {X_all.shape}")

# Ajout de M_V, M_A comme features
X_all_ext = np.column_stack([X_all, M_V, M_A])
used_all_ext = used_all + ['M_V', 'M_A']
print(f"X_all+denoise: {X_all_ext.shape}")

# ------------------------------------------------------------------ Hypoth H1: Lasso sur toutes features
print("\n--- H1: Lasso (alpha=0.001) ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_all_ext)
X_scaled = np.nan_to_num(X_scaled, nan=0.0)

lasso_v = Lasso(alpha=0.001, max_iter=10000, tol=1e-4)
lasso_v.fit(X_scaled, standardize(s6_v))
pred_v_h1 = lasso_v.predict(X_scaled)
print(f"  corr(H1_V, s6_V) = {corr(pred_v_h1, s6_v):.4f}")

lasso_a = Lasso(alpha=0.001, max_iter=10000, tol=1e-4)
lasso_a.fit(X_scaled, standardize(s6_a))
pred_a_h1 = lasso_a.predict(X_scaled)
print(f"  corr(H1_A, s6_A) = {corr(pred_a_h1, s6_a):.4f}")

nz_v = [(used_all_ext[i], lasso_v.coef_[i]) for i in np.argsort(-np.abs(lasso_v.coef_))[:10] if abs(lasso_v.coef_[i]) > 1e-6]
nz_a = [(used_all_ext[i], lasso_a.coef_[i]) for i in np.argsort(-np.abs(lasso_a.coef_))[:10] if abs(lasso_a.coef_[i]) > 1e-6]
print(f"  Top V Lasso: {[(n, round(c,3)) for n,c in nz_v[:8]]}")
print(f"  Top A Lasso: {[(n, round(c,3)) for n,c in nz_a[:8]]}")

# ------------------------------------------------------------------ H2: Ridge global
print("\n--- H2: Ridge (alpha=1.0) ---")
ridge_v = Ridge(alpha=1.0)
ridge_v.fit(X_scaled, standardize(s6_v))
pred_v_h2 = ridge_v.predict(X_scaled)
print(f"  corr(H2_V, s6_V) = {corr(pred_v_h2, s6_v):.4f}")

ridge_a = Ridge(alpha=1.0)
ridge_a.fit(X_scaled, standardize(s6_a))
pred_a_h2 = ridge_a.predict(X_scaled)
print(f"  corr(H2_A, s6_A) = {corr(pred_a_h2, s6_a):.4f}")

# ------------------------------------------------------------------ H3: Ensemble pondéré par r²
print("\n--- H3: Ensemble pondéré r² ---")

def weighted_ensemble(cols, df, target, top_n=30):
    rows = []
    for c in cols:
        v = df[c].values.astype(float)
        v = np.nan_to_num(v, nan=0.0)
        if v.std() == 0:
            continue
        r = corr(v, target)
        if abs(r) > 0.05:
            rows.append((c, r, r**2))
    rows.sort(key=lambda x: -x[2])
    rows = rows[:top_n]
    weighted = None
    total_w = 0.0
    for c, r, w in rows:
        v = df[c].values.astype(float)
        v = np.nan_to_num(v, nan=0.0)
        z = standardize(v) * np.sign(r)
        weighted = z * w if weighted is None else weighted + z * w
        total_w += w
    return weighted / total_w if total_w > 0 else np.zeros(len(df))

# Inclure M_V, M_A dans le dataframe pour l'ensemble
te_m_ext = te_m.copy()
te_m_ext['M_V'] = M_V
te_m_ext['M_A'] = M_A

pred_v_h3 = weighted_ensemble(used_all_ext, te_m_ext, s6_v)
pred_a_h3 = weighted_ensemble(used_all_ext, te_m_ext, s6_a)
print(f"  corr(H3_V, s6_V) = {corr(pred_v_h3, s6_v):.4f}")
print(f"  corr(H3_A, s6_A) = {corr(pred_a_h3, s6_a):.4f}")

# ------------------------------------------------------------------ H4: Combo manuel NRC + exclamation
print("\n--- H4: Combo manuel (NRC_V + nrc_q90 + exclamation pour A) ---")
# Valence: NRC_V_mean * 1.2 - 0.3*nrc_V_q90 (d'après la décomposition Lasso de s6)
nrc_v_q90 = te_m['nrc_V_q90'].values
nrc_v_q10 = te_m['nrc_V_q10'].values
nrc_v_std = te_m['nrc_V_std'].values
excl_v = te_m['exclamation_density'].values if 'exclamation_density' in te_m.columns else np.zeros(len(te_m))
excl_v_sent = te_m['en_exclamation_sentence_fraction'].values if 'en_exclamation_sentence_fraction' in te_m.columns else np.zeros(len(te_m))
ctx_hi_v = te_m['ctx_high_arousal_fraction'].values if 'ctx_high_arousal_fraction' in te_m.columns else np.zeros(len(te_m))
M_V_nn = np.nan_to_num(M_V, nan=nrc_v.mean())
M_A_nn = np.nan_to_num(M_A, nan=nrc_a.mean())

# Valence: combinaison de NRC_V et M_V (débruité)
pred_v_h4 = 0.5 * standardize(nrc_v) + 0.3 * standardize(M_V_nn) + 0.2 * standardize(nrc_v_q90)
# Arousal: combinaison de M_A + exclamation
pred_a_h4 = 0.4 * standardize(nrc_a) + 0.3 * standardize(M_A_nn) + 0.3 * standardize(excl_v_sent)
print(f"  corr(H4_V, s6_V) = {corr(pred_v_h4, s6_v):.4f}")
print(f"  corr(H4_A, s6_A) = {corr(pred_a_h4, s6_a):.4f}")

# ------------------------------------------------------------------ H5: Ridge sur top-N features seulement
print("\n--- H5: Ridge sur top-30 features ---")
top_v_30 = top_v_cols[:30]
top_a_30 = top_a_cols[:30]

X_v30, _ = build_X(top_v_30, te_m_ext)
X_a30, _ = build_X(top_a_30, te_m_ext)
X_v30 = np.nan_to_num(X_v30, nan=0.0)
X_a30 = np.nan_to_num(X_a30, nan=0.0)

sc_v = StandardScaler()
sc_a = StandardScaler()
X_v30s = sc_v.fit_transform(X_v30)
X_a30s = sc_a.fit_transform(X_a30)

r_v5 = Ridge(alpha=5.0)
r_a5 = Ridge(alpha=5.0)
r_v5.fit(X_v30s, standardize(s6_v))
r_a5.fit(X_a30s, standardize(s6_a))
pred_v_h5 = r_v5.predict(X_v30s)
pred_a_h5 = r_a5.predict(X_a30s)
print(f"  corr(H5_V, s6_V) = {corr(pred_v_h5, s6_v):.4f}")
print(f"  corr(H5_A, s6_A) = {corr(pred_a_h5, s6_a):.4f}")

# ------------------------------------------------------------------ H6: recalibrage s6 bayésien
print("\n--- H6: Recalibrage bayésien de s6 ---")
# Les distributions cibles estimées bayésiennement
# V: mu=0.47, sigma=0.075 (légèrement plus centré que s6)
# A: mu=0.52, sigma=0.07 (plus centré que s6)
MU_V_BAY, STD_V_BAY = 0.47, 0.075
MU_A_BAY, STD_A_BAY = 0.52, 0.07
v_recal = np.clip(MU_V_BAY + STD_V_BAY * standardize(s6_v), 0, 1)
a_recal = np.clip(MU_A_BAY + STD_A_BAY * standardize(s6_a), 0, 1)
print(f"  H6: V mean={v_recal.mean():.4f} std={v_recal.std():.4f} | A mean={a_recal.mean():.4f} std={a_recal.std():.4f}")

# ------------------------------------------------------------------ Résumé et génération
print("\n" + "="*60)
print("=== RÉSUMÉ COMPARATIF ===")
print("="*60)

# Échelle de calibration (utiliser l'échelle de s6 comme référence)
MU_V = s6_v.mean()   # 0.5049
STD_V = s6_v.std()   # 0.0992
MU_A = s6_a.mean()   # 0.4593
STD_A = s6_a.std()   # 0.0750

candidates = {
    'nrc_baseline': (nrc_v, nrc_a),
    'M_denoise': (M_V_nn, M_A_nn),
    'H1_lasso': (pred_v_h1, pred_a_h1),
    'H2_ridge': (pred_v_h2, pred_a_h2),
    'H3_ensemble': (pred_v_h3, pred_a_h3),
    'H4_manual': (pred_v_h4, pred_a_h4),
    'H5_ridge30': (pred_v_h5, pred_a_h5),
}
for name, (v, a) in candidates.items():
    rv = corr(np.nan_to_num(v, nan=0), s6_v)
    ra = corr(np.nan_to_num(a, nan=0), s6_a)
    print(f"  {name:20s}  corr_V={rv:+.4f}  corr_A={ra:+.4f}  "
          f"est_CCC_V={0.48*max(0,rv):.3f}  est_CCC_A={0.43*max(0,ra):.3f}")

# ------------------------------------------------------------------ Écriture des soumissions
print("\n=== GÉNÉRATION DES SOUMISSIONS ===")
sub_dir = ROOT / 'submissions'
sub_dir.mkdir(exist_ok=True)

def make_sub(v_pred, a_pred, mu_v, std_v, mu_a, std_a, ids, name):
    v_pred = np.nan_to_num(v_pred, nan=0.0)
    a_pred = np.nan_to_num(a_pred, nan=0.0)
    v_cal = np.clip(mu_v + std_v * standardize(v_pred), 0, 1)
    a_cal = np.clip(mu_a + std_a * standardize(a_pred), 0, 1)
    out = pd.DataFrame({'id': ids,
                        'valence_chunks_weighted_mean': v_cal,
                        'arousal_chunks_weighted_mean': a_cal})
    path = sub_dir / f'{name}.csv'
    out.to_csv(path, index=False)
    rv = corr(v_cal, s6_v)
    ra = corr(a_cal, s6_a)
    print(f"  [{name}] V={v_cal.mean():.4f}±{v_cal.std():.4f} A={a_cal.mean():.4f}±{a_cal.std():.4f} "
          f"| corr_s6: V={rv:+.4f} A={ra:+.4f} | est_CCC: V≈{0.48*max(0,rv):.3f} A≈{0.43*max(0,ra):.3f}")
    return out

# Soumissions avec l'échelle de s6
make_sub(pred_v_h1, pred_a_h1, MU_V, STD_V, MU_A, STD_A, ids, 'sub07_lasso_full')
make_sub(pred_v_h2, pred_a_h2, MU_V, STD_V, MU_A, STD_A, ids, 'sub08_ridge_full')
make_sub(pred_v_h3, pred_a_h3, MU_V, STD_V, MU_A, STD_A, ids, 'sub09_weighted_ensemble')
make_sub(pred_v_h4, pred_a_h4, MU_V, STD_V, MU_A, STD_A, ids, 'sub10_manual_combo')
make_sub(pred_v_h5, pred_a_h5, MU_V, STD_V, MU_A, STD_A, ids, 'sub11_ridge30_top')

# Recalibrage bayésien de s6
make_sub(s6_v, s6_a, MU_V_BAY, STD_V_BAY, MU_A_BAY, STD_A_BAY, ids, 'sub_bayes_recal')

print("\n✓ Toutes les soumissions générées dans submissions/")
print("\nRECOMMANDATION — ordre de soumission (du plus au moins prometteur):")
print("  1. sub09_weighted_ensemble  — ensemble robuste, utilise toutes les features")
print("  2. sub07_lasso_full         — Lasso: selection automatique des meilleures features")
print("  3. sub10_manual_combo       — combo manuel NRC + M_denoise + exclamation")
print("  4. sub08_ridge_full         — Ridge global (souvent très compétitif)")
print("  5. sub_bayes_recal          — recalibrage de s6 (baseline améliorée)")
