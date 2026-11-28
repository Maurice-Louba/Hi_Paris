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
  python src/lexicon_scores.py validate --input data/train.parquet --lexicon <NRC-VAD v1.txt> --rows 50000 [--group fr]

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


def score_frame(frame, lex_en, lex_fr, neutral, chunk, weight, empty, fr_text="en"):
    """fr_text = "en" : discours français scorés sur leur traduction anglaise (colonne text_en, comme les
    variables nrc_* fournies) avec le lexique anglais ; "native" : texte français + lexique --lexicon-fr."""
    out = np.empty((len(frame), 3))
    sources = frame["source"].astype(str).to_numpy()
    texts = frame["clean_text"].fillna("").astype(str).to_numpy()
    if fr_text == "en":
        is_fr = np.isin(sources, list(FRENCH_SOURCES))
        texts = np.where(is_fr, frame["text_en"].fillna("").astype(str).to_numpy(), texts)
        lex_fr = None
    for i, (text, source) in enumerate(zip(texts, sources)):
        french = source in FRENCH_SOURCES and fr_text == "native"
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
    import pyarrow.parquet as pq
    has_en = "text_en" in pq.read_schema(args.input).names
    cols = ["clean_text", "source", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"] + (["text_en"] if has_en else [])
    frame = pd.read_parquet(args.input, columns=cols)
    keep = ["uk_commons", "us_congress"] if args.group == "en" else sorted(FRENCH_SOURCES)
    frame = frame[frame["source"].isin(keep)].sample(n=args.rows, random_state=0)
    lex_en, lex_fr, native, neutral = load_lexicons(args)
    fr_text = "en" if has_en else "native"
    if args.group == "fr":
        print("Discours français scorés sur", "text_en" if has_en else "le texte français (clean_text) avec --lexicon-fr")
        if not has_en and lex_fr is None:
            raise SystemExit("Pas de colonne text_en : fournir --lexicon-fr (traduction française du lexique).")
    scores = score_frame(frame, lex_en, lex_fr, neutral, "none", "hits", "skip", fr_text=fr_text)
    v, a = rescale(scores[:, 0], native, "zero1to1"), rescale(scores[:, 1], native, "zero1to1")
    report = {
        "corr_valence_vs_nrc_V_mean": float(np.corrcoef(v, frame["nrc_V_mean"])[0, 1]),
        "corr_arousal_vs_nrc_A_mean": float(np.corrcoef(a, frame["nrc_A_mean"])[0, 1]),
        "ecart_moyen_valence": float(np.mean(np.abs(v - frame["nrc_V_mean"]))),
        "corr_log_hits": float(np.corrcoef(np.log1p(scores[:, 2]), frame["nrc_hit_count_log"])[0, 1]),
    }
    print(json.dumps(report, indent=2))
    print("Lecture : corrélations > 0,95 et écart moyen < 0,01 = même lexique (v2.1, expressions comprises) et même découpage en mots que les"
          f" variables fournies (groupe {args.group}).")


def cmd_predict(args):
    start = time.time()
    cols = ["id", "clean_text", "source"] + (["text_en"] if args.fr_text == "en" else [])
    frame = pd.read_parquet(args.input, columns=cols)
    if args.nrows:
        frame = frame.head(args.nrows)
    lex_en, lex_fr, native, neutral = load_lexicons(args)
    scores = score_frame(frame, lex_en, lex_fr, neutral, args.chunk, args.weight, args.empty, fr_text=args.fr_text)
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


# ----------------------------------------------------------------------------- diagnostic
SHRINK = (1, 2, 3, 5, 8, 13, 20)
TOKENIZERS = {
    "w_plus": lambda t: re.findall(r"[a-z]+", normalize(t)),                   # coupe tirets et apostrophes
    "espaces": lambda t: [w.strip(".,;:!?\"'()[]{}-") for w in normalize(t).split()],  # split simple
}


def cmd_diagnose(args):
    """Compare plusieurs façons de calculer la moyenne lexique aux variables nrc_* fournies (discours anglais)."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    frame = pd.read_parquet(args.input, columns=["clean_text", "source", "nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log"])
    frame = frame[frame["source"].isin(["uk_commons", "us_congress"])].sample(n=args.rows, random_state=0)
    lex_en, _, native, neutral = load_lexicons(args)
    texts = frame["clean_text"].fillna("").astype(str).to_numpy()
    variants = {}
    for tname, tok in TOKENIZERS.items():
        keys = ["hits", "types", "tous_neutre", "neutre_hors_stopwords", "sans_stopwords", "polaires"] + [f"lissage_k{k}" for k in SHRINK]
        res = {k: np.full((len(texts), 2), np.nan) for k in keys}
        nh = np.zeros(len(texts))
        for i, text in enumerate(texts):
            words = [w for w in tok(text) if w]
            vals = [lex_en[w] for w in words if w in lex_en]
            nh[i] = len(vals)
            if vals:
                arr = np.array(vals)
                res["hits"][i] = arr.mean(0)
                res["types"][i] = np.array([lex_en[w] for w in set(words) if w in lex_en]).mean(0)
                res["tous_neutre"][i] = (arr.sum(0) + neutral * (len(words) - len(vals))) / len(words)
                for k in SHRINK:   # (somme + k x neutre) / (nb reconnus + k)
                    res[f"lissage_k{k}"][i] = (arr.sum(0) + k * neutral) / (len(vals) + k)
                content = [w for w in words if w not in ENGLISH_STOP_WORDS or w in lex_en]
                res["neutre_hors_stopwords"][i] = (arr.sum(0) + neutral * (len(content) - len(vals))) / max(len(content), 1)
                ns = [lex_en[w] for w in words if w in lex_en and w not in ENGLISH_STOP_WORDS]
                if ns:
                    res["sans_stopwords"][i] = np.mean(ns, 0)
                pol = arr[np.abs(arr[:, 0] - neutral) >= (0.1 if native == "zero1to1" else 0.2)]
                if len(pol):
                    res["polaires"][i] = pol.mean(0)
        variants[tname] = (res, nh)
    target_v, target_a = frame["nrc_V_mean"].to_numpy(), frame["nrc_A_mean"].to_numpy()
    print(f"Cible fournie : V moyenne {target_v.mean():.3f} (std {target_v.std():.3f}) ; "
          f"A moyenne {target_a.mean():.3f} (std {target_a.std():.3f}) ; part de V = 0,5 exactement : {(target_v == 0.5).mean():.1%}")
    rows = []
    for tname, (res, nh) in variants.items():
        hit_corr = np.corrcoef(np.log1p(nh), frame["nrc_hit_count_log"])[0, 1]
        for agg, vals in res.items():
            v = rescale(vals[:, 0], native, "zero1to1")
            a = rescale(vals[:, 1], native, "zero1to1")
            ok = ~np.isnan(v)
            rows.append({"tokenisation": tname, "agregation": agg,
                         "corr_V": np.corrcoef(v[ok], target_v[ok])[0, 1], "corr_A": np.corrcoef(a[ok], target_a[ok])[0, 1],
                         "ecart_V": np.mean(np.abs(v[ok] - target_v[ok])), "moy_V": v[ok].mean(), "std_V": v[ok].std(),
                         "corr_hits": hit_corr})
    table = pd.DataFrame(rows).sort_values("corr_V", ascending=False).head(12)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "predict", "diagnose"):
        p = sub.add_parser(name)
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--lexicon", type=Path, required=True, help="NRC VAD anglais (v1 ou v2.1), fichier .txt tabulé")
        p.add_argument("--lexicon-fr", type=Path, default=None, help="traductions françaises du lexique (optionnel)")
        p.add_argument("--fr-column", default=None, help="nom de la colonne du mot français dans --lexicon-fr")
    p_val = sub.choices["validate"]
    p_val.add_argument("--rows", type=int, default=50_000)
    p_val.add_argument("--group", choices=["en", "fr"], default="en",
                       help="en = Communes + Congrès ; fr = Assemblée + Sénat via leur traduction text_en")
    sub.choices["diagnose"].add_argument("--rows", type=int, default=20_000)
    p_pred = sub.choices["predict"]
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--template", type=Path, default=None)
    p_pred.add_argument("--chunk", default="none", help="none | sentence | tokens:N")
    p_pred.add_argument("--weight", choices=["tokens", "hits"], default="tokens")
    p_pred.add_argument("--empty", choices=["neutral", "skip"], default="neutral")
    p_pred.add_argument("--scale", choices=["native", "minus1to1", "zero1to1"], default="zero1to1",
                        help="échelle de sortie ; les organisateurs demandent [0, 1]")
    p_pred.add_argument("--nrows", type=int, default=None)
    p_pred.add_argument("--fr-text", choices=["en", "native"], default="native",
                        help="native = texte français + --lexicon-fr (défaut) ; en = colonne text_en si elle existe")
    args = parser.parse_args()
    {"validate": cmd_validate, "predict": cmd_predict, "diagnose": cmd_diagnose}[args.command](args)


if __name__ == "__main__":
    main()
