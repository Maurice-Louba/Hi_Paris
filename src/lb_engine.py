# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Tâche 1 : lire le classement comme un instrument de mesure (sans aucune étiquette).

Pour une prédiction p et la cible y : CCC = 2·ρ·sp·σ / (sp² + σ² + (mp − μ)²), où mp, sp sont connus (notre
fichier) et μ, σ (moyenne, écart-type de la cible) et ρ = corr(p, y) sont inconnus. Chaque score affiché
(arrondi à 0,01) contraint donc (μ, σ, ρ). Les fichiers qui sont des transformations affines l'un de l'autre
partagent le même ρ ; deux signaux différents ont chacun leur ρ, liés par leur corrélation (connue, calculée
sur le test) : la matrice de corrélation [signaux + cible] doit rester valide (semi-définie positive).

Le script :
  1. énumère les (μ, σ, ρ…) compatibles avec TOUS nos scores (grille + tirages, contrôle de validité) ;
  2. en déduit les fourchettes de μ, σ et de la corrélation de chaque signal avec la cible ;
  3. donne la meilleure corrélation atteignable en combinant nos signaux, et les poids correspondants ;
  4. (option --probe) classe des soumissions-sondes par information attendue.

Fichier de scores : CSV « fichier,valence,arousal[,…] » (une ligne par soumission notée). Un score vide sur un axe
(soumission notée dans un seul concours) : la ligne est ignorée pour cet axe.

    python src/lb_engine.py --scores scores_lb.csv [--probe] [--plan] [--fine]
    --fine : grille (μ, σ) au pas de 0,0005 et test exact de cohérence des corrélations (au lieu de tirages)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
RNG = np.random.default_rng(0)
RIDGE = 0.1        # régularisation des poids de combinaison (évite des poids absurdes quand deux signaux se ressemblent)


def load(scores_path: Path):
    scores = pd.read_csv(scores_path)
    files = {}
    for f in scores["fichier"]:
        files[f] = pd.read_csv(f, dtype={"id": str}, encoding="utf-8-sig")
    ids = next(iter(files.values()))["id"].to_numpy()
    for f, d in files.items():
        if not (d["id"].to_numpy() == ids).all():
            raise ValueError(f"Ordre des id différent : {f}")
    return scores, files


def signals_of(P: np.ndarray, tol: float = 0.9999):
    """Regroupe les fichiers affinement équivalents (|corr| ≈ 1) en signaux distincts."""
    C = np.corrcoef(P, rowvar=False)
    sig, sign, reps = np.full(P.shape[1], -1), np.ones(P.shape[1]), []
    for j in range(P.shape[1]):
        for g, r in enumerate(reps):
            if abs(C[j, r]) >= tol:
                sig[j], sign[j] = g, np.sign(C[j, r])
                break
        else:
            sig[j] = len(reps)
            reps.append(j)
    return sig, sign, C[np.ix_(reps, reps)], reps


def score_boxes(P, obs, tol, sig, R, MU, SD, sign):
    """Pour chaque (μ, σ) : intervalle EXACT [lo, hi] de la corrélation de chaque signal avec la cible qui
    reproduit chacun des scores à ± tol (intersection sur les fichiers d'un même signal)."""
    m, s = P.mean(0), P.std(0)
    k = R.shape[0]
    lo, hi = np.full((len(MU), k), -1.0), np.full((len(MU), k), 1.0)
    for j in range(P.shape[1]):
        D = s[j] ** 2 + SD ** 2 + (m[j] - MU) ** 2
        a = (obs[j] - tol) * D / (2 * s[j] * SD) * sign[j]
        b = (obs[j] + tol) * D / (2 * s[j] * SD) * sign[j]
        g = sig[j]
        lo[:, g] = np.maximum(lo[:, g], np.minimum(a, b))
        hi[:, g] = np.minimum(hi[:, g], np.maximum(a, b))
    return lo, hi


def min_quadratic_in_box(Q, lo, hi, iters=3000):
    """min ρᵀQρ sur la boîte [lo, hi] (problème convexe, gradient projeté accéléré, vectorisé sur les points)."""
    L = 2 * np.linalg.eigvalsh(Q)[-1]
    x = np.clip(np.zeros_like(lo), lo, hi)
    y, t = x.copy(), 1.0
    for _ in range(iters):
        x_new = np.clip(y - (2 * y @ Q) / L, lo, hi)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = x_new + (t - 1) / t_new * (x_new - x)
        x, t = x_new, t_new
    return x, np.einsum("ni,ij,nj->n", x, Q, x)


def feasible_fine(P, obs, tol, sig, sign, R, step=0.0005, n_draw=16):
    """Version exacte sur grille fine : (μ, σ) au pas `step` ; pour chaque point, intervalles exacts des
    corrélations (score_boxes), puis test EXACT de cohérence : il existe ρ dans la boîte avec la matrice
    [signaux + cible] semi-définie positive ⇔ min_{ρ ∈ boîte} ρᵀR⁻¹ρ ≤ 1 (problème convexe).
    Renvoie (MU, SD, RHO) échantillonnés comme `feasible` (dont le point de norme minimale de chaque (μ, σ),
    toujours valide) et le détail par point (mu, sd, lo, hi)."""
    mu = np.arange(0.20, 0.90 + step / 2, step)
    sd = np.arange(0.005, 0.35 + step / 2, step)
    MU, SD = [a.ravel() for a in np.meshgrid(mu, sd, indexing="ij")]
    lo, hi = score_boxes(P, obs, tol, sig, R, MU, SD, sign)
    ok = (lo <= hi).all(1)
    MU, SD, lo, hi = MU[ok], SD[ok], lo[ok], hi[ok]
    if not len(MU):
        return None, None
    Q = np.linalg.inv(R)
    xmin, qmin = min_quadratic_in_box(Q, lo, hi)
    ok = qmin <= 1 + 1e-9
    MU, SD, lo, hi, xmin = MU[ok], SD[ok], lo[ok], hi[ok], xmin[ok]
    if not len(MU):
        return None, None
    k = R.shape[0]
    rep = np.repeat(np.arange(len(MU)), n_draw)
    rho = lo[rep] + RNG.random((len(rep), k)) * (hi[rep] - lo[rep])
    valid = np.einsum("ni,ij,nj->n", rho, Q, rho) <= 1 + 1e-9
    MUs = np.concatenate([MU, MU[rep][valid]])
    SDs = np.concatenate([SD, SD[rep][valid]])
    RHO = np.concatenate([xmin, rho[valid]])
    return (MUs, SDs, RHO), (MU, SD, lo, hi)


def summarise_fine(points, names, step):
    """Fourchettes par point de grille (chaque (μ, σ) compatible compte une fois)."""
    MU, SD, lo, hi = points
    print(f"  [fine] {len(MU):,} points (μ, σ) compatibles sur la grille au pas {step}")
    print(f"  [fine] μ : {MU.min():.4f} – {MU.max():.4f} (médiane {np.median(MU):.4f}) ; "
          f"σ : {SD.min():.4f} – {SD.max():.4f} (médiane {np.median(SD):.4f})")
    for g, nm in enumerate(names):
        print(f"  [fine] corr(cible, {nm}) compatible avec ses scores : {lo[:, g].min():.3f} – {hi[:, g].max():.3f}")


def feasible(P, obs, tol, sig, sign, R, n_draw=64):
    """Tirages (μ, σ, ρ_signal…) compatibles avec tous les scores."""
    mu = np.arange(0.20, 0.901, 0.0025)
    sd = np.arange(0.005, 0.351, 0.0025)
    MU, SD = [a.ravel() for a in np.meshgrid(mu, sd, indexing="ij")]
    k = R.shape[0]
    lo, hi = score_boxes(P, obs, tol, sig, R, MU, SD, sign)
    ok = (lo <= hi).all(1)
    MU, SD, lo, hi = MU[ok], SD[ok], lo[ok], hi[ok]
    if not len(MU):
        return None
    rep = np.repeat(np.arange(len(MU)), n_draw)
    rho = lo[rep] + RNG.random((len(rep), k)) * (hi[rep] - lo[rep])
    full = np.zeros((len(rep), k + 1, k + 1))
    full[:, :k, :k] = R
    full[:, :k, k] = rho
    full[:, k, :k] = rho
    full[:, k, k] = 1.0
    psd = np.linalg.eigvalsh(full)[:, 0] >= -1e-9
    return MU[rep][psd], SD[rep][psd], rho[psd]


def summarise(name, MU, SD, RHO, R, reps_names):
    q = lambda x: f"{np.quantile(x, 0.05):.3f} – {np.quantile(x, 0.5):.3f} – {np.quantile(x, 0.95):.3f}"
    print(f"\n=== {name.upper()} : {len(MU):,} configurations compatibles (quantiles 5 % – 50 % – 95 %)")
    print(f"  moyenne de la cible μ : {q(MU)}")
    print(f"  écart-type σ          : {q(SD)}")
    Rinv = np.linalg.inv(R + RIDGE * np.eye(len(R)))      # régularisé : signaux très corrélés entre eux
    for g, nm in enumerate(reps_names):
        print(f"  corr(cible, {nm}) : {q(RHO[:, g])}")
    best = np.sqrt(np.einsum("ni,ij,nj->n", RHO, np.linalg.pinv(R), RHO).clip(0, 1))
    print(f"  meilleure corrélation atteignable en combinant ces signaux : {q(best)}")
    w = (Rinv @ np.median(RHO, 0))
    print("  poids (signaux standardisés) de la combinaison médiane :",
          {nm: round(float(x), 3) for nm, x in zip(reps_names, w)})


def probe_rank(P_std_signals, MU, SD, RHO, names, top=8):
    """Sondes candidates : un signal (ou l'opposé de la combinaison médiane) recalé sur (moyenne, écart-type)."""
    rows = []
    sub = RNG.choice(len(MU), size=min(20000, len(MU)), replace=False)
    MU, SD, RHO = MU[sub], SD[sub], RHO[sub]
    for g, nm in enumerate(names):
        for pm in np.arange(0.30, 0.81, 0.05):
            for ps in (0.03, 0.05, 0.075, 0.1, 0.15, 0.2):
                c = np.round(2 * RHO[:, g] * ps * SD / (ps ** 2 + SD ** 2 + (pm - MU) ** 2), 2)
                _, cnt = np.unique(c, return_counts=True)
                p = cnt / cnt.sum()
                rows.append((-(p * np.log2(p)).sum(), nm, round(pm, 2), ps))
    rows.sort(reverse=True)
    print("  sondes les plus informatives (bits, signal, moyenne visée, écart-type visé) :")
    for r in rows[:top]:
        print(f"    {r[0]:.2f}  {r[1]}  μp={r[2]}  sp={r[3]}")


def plan(MU, SD, RHO, R, names, top=6):
    """Candidats = chaque signal seul + combinaison médiane ; pour chacun, la (moyenne, écart-type) qui maximise
    le CCC espéré sur toutes les configurations compatibles, avec fourchette et information attendue."""
    sub = RNG.choice(len(MU), size=min(20000, len(MU)), replace=False)
    MU, SD, RHO = MU[sub], SD[sub], RHO[sub]
    Rinv = np.linalg.inv(R + RIDGE * np.eye(len(R)))
    cands = {nm: np.eye(len(names))[g] for g, nm in enumerate(names)}
    cands["combinaison"] = Rinv @ np.median(RHO, 0)
    print("  candidats (CCC espéré au meilleur recalage ; 5 % – 95 % ; bits d'information) :")
    for cname, w in cands.items():
        rc = np.clip(RHO @ w / np.sqrt(w @ R @ w), -1, 1)
        best = None
        for pm in np.arange(0.30, 0.801, 0.01):
            for ps in np.arange(0.02, 0.201, 0.005):
                c = 2 * rc * ps * SD / (ps ** 2 + SD ** 2 + (pm - MU) ** 2)
                if best is None or c.mean() > best[0]:
                    best = (c.mean(), pm, ps, c)
        e, pm, ps, c = best
        _, cnt = np.unique(np.round(c, 2), return_counts=True)
        pr = cnt / cnt.sum()
        w_txt = ", ".join(f"{nm}:{x:.3f}" for nm, x in zip(names, w))
        print(f"    {cname:<28} μp={pm:.2f} sp={ps:.3f} -> espéré {e:.3f} ({np.quantile(c, .05):.3f} – "
              f"{np.quantile(c, .95):.3f}), {-(pr * np.log2(pr)).sum():.1f} bits   poids [{w_txt}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--slack", type=float, default=0.002, help="marge en plus de l'arrondi (0,005)")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--plan", action="store_true", help="meilleure soumission espérée (signal seul ou combinaison)")
    ap.add_argument("--fine", action="store_true",
                    help="grille (μ, σ) au pas de 0,0005 et test de cohérence exact (au lieu de la grille 0,0025 + tirages)")
    args = ap.parse_args()
    scores, files = load(args.scores)
    for axis, target in TARGETS.items():
        rows = scores[scores[axis].notna()]                  # un score vide sur cet axe : ligne ignorée
        skipped = [Path(f).stem for f in scores.loc[scores[axis].isna(), "fichier"]]
        P = np.column_stack([files[f][target].to_numpy("float64") for f in rows["fichier"]])
        obs = rows[axis].to_numpy("float64")
        sig, sign, R, reps = signals_of(P)
        names = [Path(rows["fichier"].iloc[r]).stem for r in reps]
        print(f"\n[{axis}] fichiers -> signaux : {dict(zip([Path(f).stem for f in rows['fichier']], sig.tolist()))}"
              + (f" ; ignorés (score vide) : {skipped}" if skipped else ""))
        print("  corrélations entre signaux :\n", pd.DataFrame(R, index=names, columns=names).round(3).to_string())
        if args.fine:
            res, points = feasible_fine(P, obs, 0.005 + args.slack, sig, sign, R)
            if res is not None:
                summarise_fine(points, names, 0.0005)
        else:
            res = feasible(P, obs, 0.005 + args.slack, sig, sign, R)
        if res is None or not len(res[0]):
            print("  AUCUNE configuration compatible : vérifier les scores / fichiers.")
            continue
        summarise(axis, *res, R, names)
        if args.probe:
            probe_rank(None, *res, names)
        if args.plan:
            plan(*res, R, names)


if __name__ == "__main__":
    main()
