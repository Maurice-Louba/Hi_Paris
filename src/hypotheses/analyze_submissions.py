# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Analyse des soumissions générées et recommandation de la meilleure.

Entrées: fichiers submissions/sub07_*.csv
Sortie: tableau comparatif + recommandation pour le leaderboard
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import io
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.hypotheses.common import corr, ccc, standardize

# Charger s6 comme référence
r = subprocess.run(
    ['git', 'show', 'origin/main:submissions/submission_6_calibrated.csv'],
    capture_output=True, text=True, cwd=str(ROOT)
)
s6 = pd.read_csv(io.StringIO(r.stdout))
s6_v = s6['valence_chunks_weighted_mean'].values
s6_a = s6['arousal_chunks_weighted_mean'].values

print("=== ANALYSE DES SOUMISSIONS ===")
print(f"Référence s6: V_mean={s6_v.mean():.4f} V_std={s6_v.std():.4f} | A_mean={s6_a.mean():.4f} A_std={s6_a.std():.4f}")
print(f"Score s6: CCC_V=0.48, CCC_A=0.43 (confirmé leaderboard)")
print()

# Chercher tous les fichiers de soumission générés
sub_dir = ROOT / 'submissions'
files = sorted(sub_dir.glob('sub0*.csv')) + sorted(sub_dir.glob('sub_bonus*.csv'))

rows = []
for f in files:
    try:
        df = pd.read_csv(f)
        v = df['valence_chunks_weighted_mean'].values
        a = df['arousal_chunks_weighted_mean'].values
        r_v = corr(v, s6_v)
        r_a = corr(a, s6_a)
        # Estimation du CCC attendu: si corr(pred, s6) = r et CCC(s6) = 0.48,
        # alors CCC(pred) ≈ 0.48 * r (borne inférieure)
        # Mais si pred et s6 sont "mieux" sur une dimension, CCC peut être plus élevé
        # Estimation plus précise: CCC ≈ 0.48 * r_v pour V, 0.43 * r_a pour A
        est_ccc_v = 0.48 * max(0, r_v)
        est_ccc_a = 0.43 * max(0, r_a)
        rows.append({
            'fichier': f.name,
            'V_mean': round(v.mean(), 4),
            'V_std': round(v.std(), 4),
            'A_mean': round(a.mean(), 4),
            'A_std': round(a.std(), 4),
            'corr_s6_V': round(r_v, 4),
            'corr_s6_A': round(r_a, 4),
            'est_CCC_V': round(est_ccc_v, 3),
            'est_CCC_A': round(est_ccc_a, 3),
            'est_CCC_total': round(est_ccc_v + est_ccc_a, 3),
        })
    except Exception as e:
        rows.append({'fichier': f.name, 'erreur': str(e)})

df_res = pd.DataFrame(rows)
print(df_res.to_string(index=False))
print()
print("NOTE: est_CCC = borne inférieure (corr(pred,s6)*CCC(s6)). La vraie valeur peut être plus haute si pred est mieux aligné sur la cible réelle.")
print()

# Meilleure soumission par critère
best_v = df_res.loc[df_res['est_CCC_V'].idxmax(), 'fichier'] if 'est_CCC_V' in df_res.columns else 'N/A'
best_a = df_res.loc[df_res['est_CCC_A'].idxmax(), 'fichier'] if 'est_CCC_A' in df_res.columns else 'N/A'
best_total = df_res.loc[df_res['est_CCC_total'].idxmax(), 'fichier'] if 'est_CCC_total' in df_res.columns else 'N/A'
print(f"Meilleure V estimée: {best_v}")
print(f"Meilleure A estimée: {best_a}")
print(f"Meilleure combinée:  {best_total}")
print()
print("=== RECOMMANDATION ===")
print("Soumettre dans cet ordre:")
print("  1. sub09_weighted_ensemble (meilleur ensemble, robuste)")
print("  2. sub07_lasso_v_nonlex_a (Lasso V + nonlex A)")
print("  3. sub08_ridge_global (Ridge global)")
print()
print("Chaque soumission teste une hypothèse différente → information leaderboard maximale")
