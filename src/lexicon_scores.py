# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Tâche 1 : recalcul des scores de valence / arousal avec le lexique NRC VAD (autorisé par les
organisateurs le 28/11), morceau par morceau, puis moyenne pondérée (« chunks weighted mean »).

Hypothèse : la cible = lexique NRC VAD (v1 ou v2.1, à départager) appliqué à des morceaux du
texte, puis moyenne pondérée des morceaux. Sortie dans [0, 1] (consigne des organisateurs, 28/11).
Les variables nrc_* fournies viennent de la v1 sur la traduction anglaise et n'atteignent que 0,27 / 0,13.

Le lexique n'est pas un modèle pré-entraîné : c'est une table mot -> score (licence : usage non
commercial, recherche ou enseignement). On ne l'inclut pas dans le dépôt.

Commandes :
  # 1) contrôle d'implémentation : avec le lexique v1, la moyenne sur tout le texte (sans morceaux)
  #    doit retrouver nrc_V_mean / nrc_A_mean des discours anglais (Communes, Congrès)
  python src/lexicon_scores.py validate --input data/train.parquet --lexicon <NRC-VAD v1.txt> --rows 50000

  # 2) prédictions pour une soumission
  python src/lexicon_scores.py predict --input data/test.parquet --lexicon <NRC-VAD v2.1.txt> \\
      [--lexicon-fr <fichier de traductions> --fr-column French] \\
      --chunk tokens:128 --weight tokens --empty neutral --template y_test_sample.csv --output sub.csv

Options de découpage (à départager au leaderboard) :
  --chunk none | sentence | tokens:N      (texte entier, phrases, fenêtres de N mots)
  --weight tokens | hits                   (poids d'un morceau : nombre de mots, ou de mots reconnus)
  --empty neutral | skip                   (morceau sans mot reconnu : vaut le neutre, ou est ignoré)
  --scale native | minus1to1 | zero1to1    (échelle de sortie)
"""
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
FRENCH_SOURCES = {"assemblee", "senat"}
WORD = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)
SENTENCE = re.compile(r"(?<=[.!?…;:])\s+")
MAX_MWE = 4


# ----------------------------------------------------------------------------- lexique
def read_lexicon(path: Path, term_column: str | None = None) -> pd.DataFrame:
    """Lit un fichier NRC VAD (tabulé). Repère les colonnes terme / valence / arousal quel que soit l'en-tête."""
    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    if raw.shape[1] < 3:
        raise ValueError(f"{path.name} : format inattendu ({raw.shape[1]} colonnes).")
    lower = {c.lower().strip(): c for c in raw.columns}
    val = next((lower[c] for c in lower if c.startswith("valence")), None)
    aro = next((lower[c] for c in lower if c.startswith("arousal")), None)
    if val is None or aro is None:            # fichier sans en-tête : terme, V, A, D
        raw = pd.read_csv(path, sep="\t", header=None, dtype=str, keep_default_na=False, quoting=3)
        raw.columns = ["term", "valence", "arousal", "dominance"][: raw.shape[1]] + \
            [f"c{i}" for i in range(max(0, raw.shape[1] - 4))]
        term, val, aro = "term", "valence", "arousal"
    else:
        term = term_column or raw.columns[0]
    lexicon = pd.DataFrame({
        "term": raw[term].map(normalize),
        "valence": pd.to_numeric(raw[val], errors="coerce"),
        "arousal": pd.to_numeric(raw[aro], errors="coerce"),
    }).dropna()
    lexicon = lexicon[lexicon["term"].str.len() > 0]
    return lexicon.groupby("term", as_index=False)[["valence", "arousal"]].mean()


def lexicon_scale(lexicon: pd.DataFrame) -> str:
    return "minus1to1" if lexicon[["valence", "arousal"]].min().min() < -0.01 else "zero1to1"


def to_dict(lexicon: pd.DataFrame) -> dict:
    return {t: (v, a) for t, v, a in lexicon[["term", "valence", "arousal"]].itertuples(index=False)}


# ----------------------------------------------------------------------------- texte
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("’", "'").replace("`", "'")
    return " ".join(text.split())


def tokens_of(text: str, french: bool) -> list:
    words = WORD.findall(normalize(text))
    if french:   # « l'économie » -> « l' », « économie » : on garde le mot plein
        words = [part for w in words for part in w.split("'") if part]
    return words


def chunks_of(text: str, mode: str, french: bool) -> list:
    if mode == "none":
        return [tokens_of(text, french)]
    if mode == "sentence":
        return [t for t in (tokens_of(s, french) for s in SENTENCE.split(str(text))) if t]
    size = int(mode.split(":")[1])
    words = tokens_of(text, french)
    return [words[i:i + size] for i in range(0, len(words), size)] or [[]]


def match(words: list, lex: dict, mwe: bool) -> list:
    """Scores des termes reconnus ; expressions de plusieurs mots d'abord (plus longue d'abord)."""
    hits, i = [], 0
    while i < len(words):
        found = False
        if mwe:
            for n in range(min(MAX_MWE, len(words) - i), 1, -1):
                key = " ".join(words[i:i + n])
                if key in lex:
                    hits.append(lex[key])
                    i, found = i + n, True
                    break
        if not found:
            if words[i] in lex:
                hits.append(lex[words[i]])
            i += 1
    return hits


def score_text(text, lex, neutral, chunk, weight, empty, mwe, french):
    """(valence, arousal, nombre de mots reconnus) d'un discours."""
    totals, weights, n_hits = np.zeros(2), 0.0, 0
    for words in chunks_of(text, chunk, french):
        hits = match(words, lex, mwe)
        n_hits += len(hits)
        if hits:
            value = np.mean(hits, axis=0)
        elif empty == "neutral" and words:
            value = np.array([neutral, neutral])
        else:
            continue
        w = len(hits) if weight == "hits" else len(words)
        totals += w * value
        weights += w
    if weights == 0:
        return neutral, neutral, 0
    return totals[0] / weights, totals[1] / weights, n_hits


def score_frame(frame, lex_en, lex_fr, neutral, chunk, weight, empty):
    out = np.empty((len(frame), 3))
    sources = frame["source"].astype(str).to_numpy()
    texts = frame["clean_text"].fillna("").astype(str).to_numpy()
    for i, (text, source) in enumerate(zip(texts, sources)):
        french = source in FRENCH_SOURCES
        lex = lex_fr if (french and lex_fr is not None) else lex_en
        out[i] = score_text(text, lex, neutral, chunk, weight, empty, mwe=not french, french=french)
        if i and i % 50_000 == 0:
            print(f"  {i:,} discours", flush=True)
    return out


def rescale(values: np.ndarray, native: str, wanted: str) -> np.ndarray:
    if wanted == "native" or wanted == native:
        return values
    return 2 * values - 1 if wanted == "minus1to1" else (values + 1) / 2


# ----------------------------------------------------------------------------- commandes
def load_lexicons(args):
    lex_en = read_lexicon(args.lexicon)
    native = lexicon_scale(lex_en)
    lex_fr = None
    if args.lexicon_fr:
        lex_fr = read_lexicon(args.lexicon_fr, term_column=args.fr_column)
        if lexicon_scale(lex_fr) != native:
            lex_fr[["valence", "arousal"]] = rescale(lex_fr[["valence", "arousal"]].to_numpy(), lexicon_scale(lex_fr), native)
    neutral = 0.0 if native == "minus1to1" else 0.5
    print(f"Lexique : {len(lex_en):,} termes, échelle {native}"
          + (f" ; français : {len(lex_fr):,} termes" if lex_fr is not None else " ; français : lexique anglais (à défaut)"))
    return to_dict(lex_en), (to_dict(lex_fr) if lex_fr is not None else None), native, neutral


def cmd_validate(args):
    frame = pd.read_parquet(args.input, columns=["clean_text", "source", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"])
    frame = frame[frame["source"].isin(["uk_commons", "us_congress"])].sample(n=args.rows, random_state=0)
    lex_en, _, native, neutral = load_lexicons(args)
    scores = score_frame(frame, lex_en, None, neutral, "none", "hits", "skip")
    v, a = rescale(scores[:, 0], native, "zero1to1"), rescale(scores[:, 1], native, "zero1to1")
    report = {
        "corr_valence_vs_nrc_V_mean": float(np.corrcoef(v, frame["nrc_V_mean"])[0, 1]),
        "corr_arousal_vs_nrc_A_mean": float(np.corrcoef(a, frame["nrc_A_mean"])[0, 1]),
        "ecart_moyen_valence": float(np.mean(np.abs(v - frame["nrc_V_mean"]))),
        "corr_log_hits": float(np.corrcoef(np.log1p(scores[:, 2]), frame["nrc_hit_count_log"])[0, 1]),
    }
    print(json.dumps(report, indent=2))
    print("Lecture : corrélations > 0,95 et écart moyen < 0,01 = même lexique (v1) et même découpage en mots que les"
          " variables fournies (discours anglais).")


def cmd_predict(args):
    start = time.time()
    frame = pd.read_parquet(args.input, columns=["id", "clean_text", "source"])
    if args.nrows:
        frame = frame.head(args.nrows)
    lex_en, lex_fr, native, neutral = load_lexicons(args)
    scores = score_frame(frame, lex_en, lex_fr, neutral, args.chunk, args.weight, args.empty)
    out = pd.DataFrame({"id": frame["id"].astype("string").reset_index(drop=True)})
    out[TARGETS["valence"]] = rescale(scores[:, 0], native, args.scale).astype("float32")
    out[TARGETS["arousal"]] = rescale(scores[:, 1], native, args.scale).astype("float32")
    if args.template and not args.nrows:
        template = pd.read_csv(args.template, dtype={"id": "string"})
        if list(out.columns) != list(template.columns):
            raise ValueError(f"En-têtes différents du gabarit : {list(template.columns)}")
        if len(out) != len(template) or not (out["id"].astype(str).to_numpy() == template["id"].astype(str).to_numpy()).all():
            raise ValueError("Ordre des id différent du gabarit.")
    out.to_csv(args.output, index=False)
    stats = out.iloc[:, 1:].agg(["mean", "std"]).round(3).to_dict()
    by_source = pd.DataFrame(out.iloc[:, 1:].to_numpy(), columns=["V", "A"]).groupby(frame["source"].to_numpy()).mean().round(3)
    print(f"{len(out):,} prédictions -> {args.output} en {time.time() - start:.0f} s ; {stats}")
    print("Moyennes par parlement :\n", by_source)
    print("Discours sans aucun mot reconnu :", f"{(scores[:, 2] == 0).mean():.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--lexicon", type=Path, required=True, help="NRC VAD anglais (v1 ou v2.1), fichier .txt tabulé")
        p.add_argument("--lexicon-fr", type=Path, default=None, help="traductions françaises du lexique (optionnel)")
        p.add_argument("--fr-column", default=None, help="nom de la colonne du mot français dans --lexicon-fr")
    p_val = sub.choices["validate"]
    p_val.add_argument("--rows", type=int, default=50_000)
    p_pred = sub.choices["predict"]
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--template", type=Path, default=None)
    p_pred.add_argument("--chunk", default="none", help="none | sentence | tokens:N")
    p_pred.add_argument("--weight", choices=["tokens", "hits"], default="tokens")
    p_pred.add_argument("--empty", choices=["neutral", "skip"], default="neutral")
    p_pred.add_argument("--scale", choices=["native", "minus1to1", "zero1to1"], default="zero1to1",
                        help="échelle de sortie ; les organisateurs demandent [0, 1]")
    p_pred.add_argument("--nrows", type=int, default=None)
    args = parser.parse_args()
    cmd_validate(args) if args.command == "validate" else cmd_predict(args)


if __name__ == "__main__":
    main()
