# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Family 'nonlex': the target (probably a model reading the text) responds to pragmatic, rhetorical and
stylistic cues that the NRC lexicon mean misses.

Every candidate is built from NON-lexical provided features only (punctuation, length, en_* / native_* marker
densities, stage cues, GloVe means for the glove* axes); NRC enters only to residualize the data-driven axes.

Language / transcription confounds (measured, see the __main__ diagnostics):
  * en_* markers, NRC and GloVe are computed on an English MACHINE TRANSLATION for the French speeches; native_*
    markers on the original text. In French speeches the en/native pairs correlate only 0.2-0.8 (certainty 0.2,
    positive frames 0.3, negation 0.6-0.7), in English ones 0.7-1.0 for most pairs (hedging vs uncertainty
    0.25-0.47: different word lists). '!' and '?' survive the translation (0.99).
    `*_bi` candidates average the en and native rate of each cue (hedge on which text the instrument read),
    `vprag_nat` uses native lists only.
  * '!' exists only in French transcripts (23-29 % of speeches; 0.2-0.4 % in Hansard / Congressional Record), so
    every exclamation candidate is a FRENCH-ONLY contrast (pooled corr ~ 0.7 x the within-French corr).
  * Two cues named in the brief are artefacts here and are built only to document the rejection (`atypo`):
    repeated_punctuation_density = ellipses (trailing / cut-off speech; no '!!', '?!' or '??' anywhere), and
    uppercase_word_fraction = acronyms (TVA, LPM, NHS) plus, in US speeches, the speaker prefix "Mr. NAME."
    (corr(uppercase, 1 / n_words) = 0.91 in us_congress: a pure length variable there).
  * Stage cues are rare keyword flags (applause 0.9 % of Assemblee speeches, interruption 1.3 %, with false hits
    such as "contrat interrompu").
So every candidate is CENTERED WITHIN PARLIAMENT (train_s means) and scaled by its POOLED within-parliament std:
no between-parliament component (the parliament offsets of the target are a separate question, family 'groups').

Cue composites are LENGTH-NEUTRAL: each cue enters as its rate relative to its typical rate when present,
r = min(x / median nonzero x, CAP); a bilingual cue is the mean of its en and native rates. A rate has the same
expectation for a 3-word interjection and a 500-word speech, and it is what a chunk-weighted mean of a text model
would respond to (share of chunks carrying the cue). CAP bounds the leverage of 1-3 word texts.

Test-set structure (matters for every family): the train/test split is GROUPED BY TEXT, so each high-frequency
formula fell entirely on one side ("Très bien !" 8,185 test rows, "Eh oui !", "Défavorable.", "Will the Minister
give way?"...). Texts with >= 20 test copies are 11.5 % of the test rows but carry ~49 % of NRC_V's and ~34 % of
NRC_A's test variance; train-fitted residualizations are therefore NOT orthogonal to NRC on test (the screening
files of combine.py take the OLS residual on the full test anyway).

Candidates (columns '<name>__V' / '<name>__A'; each oriented so that its hypothesis predicts corr(c, y) > 0):
  valence
    vpolite    + thanks, cooperation, positive frames, applause (stage cue, half weight)
    vconflict  - (negation, confrontation, negative frames, contrast/2, hedging/2, interruption cues/2)
    vprag      all cues of vpolite and vconflict (politeness vs conflict register)
    vprag_bi   vprag with en and native rates averaged for negation, frames, hedging, contrast
    vprag_nat  native lists only (frames, negations, contrast, uncertainty, stage cues): original-text register
  arousal
    aexcl      share of exclamative sentences (French transcripts only)
    apunct     exclamations + half-weighted questions
    arhet      emphasis, intensifiers, certainty/2, 2nd person, confrontation, negation/2, stage cues
               - hedging, downtoners
    arhet_bi   arhet with en/native averaged for 2nd person, negation, certainty, hedging
    aheat      (z(apunct) + z(arhet)) / 2: heated register, balanced union of the two channels
    ayou       2nd-person address alone (en/native averaged)
    astage     stage cues alone (applause, laughter, interruption flags)
    atypo      typographic emphasis as named in the brief: repeated punctuation + uppercase beyond the US speaker
               prefix (REJECTED: ellipses and acronyms, see above)
    aformal    - formality (word length, words per sentence, numbers, legal punctuation, polite address), dense z
  data-driven (fitted on train_s, linear in the features, deterministic per row)
    fac1..fac6 varimax factors of ~57 style / marker features residualized on NRC V and A within parliament
    glove1..3  principal axes of the 50 GloVe means residualized on NRC V and A within parliament
               (both oriented by their train_s correlation with vprag (V) / aheat (A): the sign is a weak prior)

Diagnostics (python -m src.hypotheses.fam_nonlex, ~3-4 min): on the TEST set corr with NRC (all rows, unique texts,
per parliament), new-information share vs NRC, vs [NRC, M] (M = non-lexical LightGBM cached by fam_denoise) and vs
[NRC, length, parliament]; share of variance carried by formula rows; overlap with the other families' candidates
(construct:cmp_sent / vader_sent / vneg, construct:avader_sent / apunct / aexcl, lexstats:vneg_wres / vabs /
crossA_wres, length) as correlations of the NRC-residuals (what a screening slot would share); on train_s the
label-free theta report (H1 = y follows the latent lexical level) and the partial corr given NRC with the
out-of-fold word-n-gram ridge of fam_text (a reference instrument that reads every word: the 'y follows the
realized words' proxy); finally the two-regime prior table for corr(candidate, y).
Caveat: marker words that are NRC lexicon words too (thank, not, no...) and GloVe means share the speech's
word-sampling noise with NRC, so their theta numbers are biased upwards (cov(c, e) > 0 is assumed 0); the explicit
dependence of the residualized axes on the speech's own NRC is accounted for (own_weight, finite difference).

Screening results (python -m src.hypotheses.fam_nonlex; RECOMMENDED below):
  V  vprag: corr 0.20 with NRC (0.28 on distinct texts), new information 0.96 (0.96 after length + parliament,
     0.95 after construct:cmp_sent), only 6.5 % of its variance on formula rows; lexical support beyond NRC
     (partial with the out-of-fold word ridge of fam_text 0.29, i.e. overlap ~0.3 with text:ridge / text:eb).
  A  aexcl: the '!' channel, French only; SAME hypothesis as text:exclam (NRC-residual corr 0.90, train_s
     out-of-fold) and as the '!' part of construct:apunct (0.88 on test, whose caps term is the US speaker prefix):
     screen ONE of them; aexcl is the exact cue. 40 % of its test variance sits on formulas, 20 % is length.
  A  arhet: rhetorical intensity, orthogonal to every other family's candidate (residual corr <= 0.1).
  Rejected: atypo (artefacts), astage (1 % prevalence), ayou (inside arhet), apunct (adds procedural questions
  to aexcl), aheat (= mix of aexcl and arhet: redundant once both are screened), aformal (length / construct
  overlap, ambiguous sign), *_bi / vprag_nat (0.91-0.95 / 0.48-0.72 correlated variants of the en versions),
  fac* / glove* (arbitrary sign; their theta signal is the denoising channel of the denoise / text families).
  At the V posterior scale (0.70, 0.127) the orth vprag column clips 2.2 % of rows at 1 (rank order kept).

The fitted state (~40 s, factor analysis on 200k rows) is persisted in models/nonlex/state.joblib and reused when the
configuration and the train sample are unchanged.
"""
import argparse
import hashlib
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, FactorAnalysis

from .common import CACHE, DIMS, ROOT, SEED, SOURCES, corr, incremental, load, nrc, theta_report

NEEDS_TEXT = False
MODEL_DIR = ROOT / "models" / "nonlex"
STATE_PATH = MODEL_DIR / "state.joblib"
VERSION = 2
CAP = 4.0                                # cue rate cap, in units of the cue's typical rate when present
SPARSE_ZERO_SHARE = 0.20                 # factor features with more zeros than this are log-compressed
ZCLIP = 10.0                             # clip of standardized features fed to the factor models (leverage)
N_FAC, N_GLOVE = 6, 3
FORMULA_MIN = 20                         # a text repeated >= 20 times in the test = formula (diagnostic only)
FR = ("assemblee", "senat")
# corr(NRC, y) of the two leaderboard regimes compatible with #1 / #2: (a) target mean near the NRC mean,
# (b) far branch (target mean far from NRC's, y follows the realized words)
REGIMES = {"a": {"V": 0.33, "A": 0.15}, "b": {"V": 0.60, "A": 0.50}}

# bilingual cues: mean of the en (machine translation for French speeches) and native (original text) rates
NEG = ("en_negation_density", "native_negations_density")
POS_FRAME = ("en_positive_frame_density", "native_positive_frame_density")
NEG_FRAME = ("en_negative_frame_density", "native_negative_frame_density")
HEDGE = ("en_hedging_density", "native_uncertainty_density")
CONTRAST = ("en_contrast_density", "native_contrast_density")
CERTAIN = ("en_certainty_density", "native_certainty_density")
YOU = ("en_pronoun_you_density", "native_second_person_density")
CAPS_EXCESS = "caps_excess"              # derived: uppercase words beyond the US speaker prefix, per word

_POLITE = {"en_thanks_density": 1, "en_cooperation_density": 1, "en_positive_frame_density": 1,
           "native_applause_cue": 0.5}
_CONFLICT = {"en_negation_density": -1, "en_confrontation_density": -1, "en_negative_frame_density": -1,
             "en_contrast_density": -0.5, "en_hedging_density": -0.5,
             "interruption_cue_present": -0.5, "native_interruption_cue": -0.5}
_PUNCT = {"en_exclamation_sentence_fraction": 1, "en_question_sentence_fraction": 0.5}
_RHET = {"en_emphasis_density": 1, "en_intensifier_density": 1, "en_certainty_density": 0.5,
         "en_pronoun_you_density": 1, "en_confrontation_density": 1, "en_negation_density": 0.5,
         "interruption_cue_present": 1, "native_applause_cue": 1, "native_laughter_cue": 1,
         "native_interruption_cue": 1, "en_hedging_density": -1, "en_downtoner_density": -1}
_BI = {"en_negation_density": NEG, "en_positive_frame_density": POS_FRAME, "en_negative_frame_density": NEG_FRAME,
       "en_hedging_density": HEDGE, "en_contrast_density": CONTRAST, "en_certainty_density": CERTAIN,
       "en_pronoun_you_density": YOU}


def _bilingual(comp: dict) -> dict:
    return {_BI.get(c, c): w for c, w in comp.items()}


# name: (dim, {cue: signed weight}); a cue is a feature, a tuple of features (mean rate) or a derived feature
COMPOSITES = {
    "vpolite": ("V", _POLITE),
    "vconflict": ("V", _CONFLICT),
    "vprag": ("V", {**_POLITE, **_CONFLICT}),
    "vprag_bi": ("V", _bilingual({**_POLITE, **_CONFLICT})),
    "vprag_nat": ("V", {"native_positive_frame_density": 1, "native_applause_cue": 0.5,
                        "native_negations_density": -1, "native_negative_frame_density": -1,
                        "native_contrast_density": -0.5, "native_uncertainty_density": -0.5,
                        "native_interruption_cue": -0.5}),
    "aexcl": ("A", {"en_exclamation_sentence_fraction": 1}),
    "apunct": ("A", _PUNCT),
    "arhet": ("A", _RHET),
    "arhet_bi": ("A", _bilingual(_RHET)),
    "ayou": ("A", {YOU: 1}),
    "astage": ("A", {"interruption_cue_present": 1, "native_interruption_cue": 1, "native_applause_cue": 1,
                     "native_laughter_cue": 1}),
    "atypo": ("A", {"repeated_punctuation_density": 1, CAPS_EXCESS: 1}),
}
# balanced unions: mean of the parts' standardized values (a plain rate sum would let arhet's 12 cues swamp
# apunct's 2: corr 0.97 with arhet in the first screening run)
UNIONS_Z = {"aheat": ("A", ["apunct", "arhet"])}
# standardized-feature composite (dense features): components z-scored within parliament, clipped at +-4
DENSE = {"aformal": ("A", {"mean_word_length": -1, "mean_words_per_sentence": -1, "numeric_token_fraction": -1,
                           "parenthesis_density": -0.5, "colon_density": -0.5, "semicolon_density": -0.5,
                           "en_polite_address_density": -1})}

FACTOR_FEATURES = [
    # length / structure
    "log_n_words", "log_n_sentences", "mean_words_per_sentence", "std_words_per_sentence", "mean_word_length",
    "std_word_length", "type_token_ratio", "native_long_word_fraction", "native_titlecase_word_fraction",
    "numeric_token_fraction", "uppercase_word_fraction", "native_sentence_length_skew", "en_word_bigram_repetition",
    # punctuation
    "en_question_sentence_fraction", "en_exclamation_sentence_fraction", "ellipsis_density", "period_density",
    "comma_density", "semicolon_density", "colon_density", "dash_density", "quotation_density",
    "parenthesis_density", "repeated_punctuation_density", "native_punctuation_entropy",
    # stage cues
    "interruption_cue_present", "native_applause_cue", "native_laughter_cue", "native_bracketed_stage_density",
    # pronouns
    "en_pronoun_i_density", "en_pronoun_we_density", "en_pronoun_you_density", "en_pronoun_they_density",
    "en_possessive_density",
    # rhetorical markers
    "en_negation_density", "en_hedging_density", "en_certainty_density", "en_obligation_density",
    "en_permission_density", "en_future_density", "en_past_density", "en_conditional_density",
    "en_contrast_density", "en_causal_density", "en_consequence_density", "en_additive_density",
    "en_positive_frame_density", "en_negative_frame_density", "en_thanks_density", "en_confrontation_density",
    "en_cooperation_density", "en_evidence_density", "en_comparison_density", "en_polite_address_density",
    "en_emphasis_density", "en_intensifier_density", "en_downtoner_density",
]
GLOVE = [f"glove_mean_{i:02d}" for i in range(50)]

DESCRIPTIONS = {
    "vpolite": "V+: thanks, cooperation, positive-frame and applause cue rates (centered within parliament)",
    "vconflict": "V+: minus negation/confrontation/negative-frame/contrast/hedging/interruption cue rates",
    "vprag": "V+: pragmatic valence = politeness cues minus conflict cues (length-neutral rates)",
    "vprag_bi": "V+: vprag with en (translation) and native (original) rates averaged where both lists exist",
    "vprag_nat": "V+: native-language lists only (frames, negations, contrast, uncertainty, stage cues)",
    "aexcl": "A+: share of exclamative sentences (transcribed exclamations; French parliaments only)",
    "apunct": "A+: exclamative sentences + half-weighted interrogative sentences",
    "arhet": "A+: emphasis, intensifiers, certainty, 2nd person, confrontation, negation, stage cues - hedges",
    "arhet_bi": "A+: arhet with en/native rates averaged for 2nd person, negation, certainty, hedging",
    "aheat": "A+: heated register = (z(apunct) + z(arhet)) / 2 (balanced union)",
    "ayou": "A+: 2nd-person address rate (en/native averaged)",
    "astage": "A+: stage cues (applause, laughter, interruption keyword flags)",
    "atypo": "A+: repeated punctuation + uppercase beyond the US speaker prefix (artefacts: ellipses, acronyms)",
    "aformal": "A+: minus formality (word length, sentence length, numbers, legal punctuation, polite address)",
}
DESCRIPTIONS.update({f"fac{i + 1}": f"varimax factor {i + 1} of style/markers residualized on NRC (sign: aligned"
                                    " with vprag for V, aheat for A)" for i in range(N_FAC)})
DESCRIPTIONS.update({f"glove{i + 1}": f"GloVe principal axis {i + 1} residualized on NRC (sign: aligned with vprag"
                                      " for V, aheat for A)" for i in range(N_GLOVE)})
CAND_DIM = {**{n: d for n, (d, _) in COMPOSITES.items()}, **{n: d for n, (d, _) in DENSE.items()},
            **{n: d for n, (d, _) in UNIONS_Z.items()}}

# Judgment prior of the PARTIAL correlation p = corr(c, y | NRC) (lo, mid, hi ~ 5 / 50 / 95 %) per regime.
# corr(c, y) = r * rho + sqrt(1 - r^2) * sqrt(1 - rho^2) * p, r = corr(c, NRC) on test, rho = REGIMES.
# Label-free evidence behind the numbers (first screening run, see PRIOR_NOTES): the lexical channel of vprag is
# positive (partial with the out-of-fold word ridge given NRC 0.29 on train_s; H1 partial 0.17, biased up by shared
# word noise); the exclamation channel has NO lexical support (ridge partial -0.05: the words of exclamative speeches
# are not more arousing than NRC_A says), so aexcl's p rests entirely on the instrument reacting to '!'.
_DD = {"a": (-0.06, 0.0, 0.06), "b": (-0.05, 0.0, 0.05)}
PRIOR_P = {
    "vprag": {"a": (-0.03, 0.12, 0.28), "b": (-0.05, 0.07, 0.20)},
    "vprag_bi": {"a": (-0.03, 0.11, 0.27), "b": (-0.05, 0.07, 0.20)},
    "vpolite": {"a": (-0.04, 0.07, 0.18), "b": (-0.04, 0.04, 0.13)},
    "vconflict": {"a": (-0.05, 0.08, 0.22), "b": (-0.05, 0.05, 0.16)},
    "vprag_nat": {"a": (-0.05, 0.06, 0.18), "b": (-0.05, 0.03, 0.12)},
    "aexcl": {"a": (-0.08, 0.10, 0.30), "b": (-0.08, 0.06, 0.22)},
    "apunct": {"a": (-0.06, 0.08, 0.27), "b": (-0.06, 0.05, 0.20)},
    "arhet": {"a": (-0.05, 0.04, 0.14), "b": (-0.04, 0.03, 0.12)},
    "arhet_bi": {"a": (-0.05, 0.04, 0.14), "b": (-0.04, 0.03, 0.12)},
    "aheat": {"a": (-0.06, 0.09, 0.25), "b": (-0.06, 0.06, 0.19)},
    "ayou": {"a": (-0.05, 0.03, 0.10), "b": (-0.05, 0.02, 0.08)},
    "astage": {"a": (-0.03, 0.01, 0.05), "b": (-0.03, 0.01, 0.04)},
    "atypo": {"a": (-0.05, 0.0, 0.04), "b": (-0.05, 0.0, 0.04)},
    "aformal": {"a": (-0.10, 0.04, 0.18), "b": (-0.10, 0.02, 0.14)},
}
PRIOR_NOTES = {
    "V": "text valence models reward thanks / welcome / support and penalise negation, blame and refusal beyond the "
         "mean lexicon value; NRC already sees most cue words (thank, welcome, not), so the residual partial is "
         "modest; wrong-signed cases exist ('I do not oppose the amendment'); lower in regime (b) where y follows "
         "the same realized words as NRC",
    "A": "'!' is the strongest textual arousal cue of neural text models and LLM raters, ignored by a pure lexicon "
         "reading; it exists only in French transcripts (pooled partial ~0.7 x the within-French one) and 40 % of "
         "aexcl's test variance sits on formulas ('Tres bien !' 8,185 rows, 'Eh oui !', 'Exactement !', 'Mais non !'), "
         "so a text model that regresses 1-3 word inputs to a calm baseline would make it negative; "
         "questions are often procedural ('Will the Minister give way?' 1,234 test rows); rhetorical markers are "
         "sparse keyword lists",
}
# Shortlist for the leaderboard (at most 3 per target), ranked; the rest is documented in the diagnostics.
RECOMMENDED = {"V": ["vprag"], "A": ["aexcl", "arhet"]}


# ------------------------------------------------------------------ helpers
def _src(df) -> np.ndarray:
    return df["source"].astype(str).to_numpy()


def _derived(df: pd.DataFrame, name: str) -> np.ndarray:
    if name == CAPS_EXCESS:
        nw = np.maximum(np.expm1(df["log_n_words"].to_numpy(float)), 1.0)
        up = df["uppercase_word_fraction"].to_numpy(float) * nw            # uppercase word count
        prefix = np.where(_src(df) == "us_congress", 1.0, 0.0)            # "Mr. NAME." opens every US speech
        return np.maximum(up - prefix, 0.0) / nw
    raise KeyError(name)


def _feature(df: pd.DataFrame, name: str) -> np.ndarray:
    return _derived(df, name) if name == CAPS_EXCESS else df[name].to_numpy(float)


def _members(cue) -> tuple:
    return cue if isinstance(cue, tuple) else (cue,)


def _center_scale_fit(v: np.ndarray, src: np.ndarray) -> dict:
    """Within-parliament centers and pooled within-parliament std of a vector (train)."""
    out = {"center": {s: float(v[src == s].mean()) for s in SOURCES}}
    out["center"]["_pooled"] = float(np.mean(list(out["center"].values())))
    within = sum(((v[src == s] - out["center"][s]) ** 2).sum() for s in SOURCES)
    out["sd"] = float(np.sqrt(within / len(v))) or 1.0
    return out


def _center_scale(v: np.ndarray, src: np.ndarray, cs: dict) -> np.ndarray:
    """Unknown parliament (e.g. Italy) -> pooled center."""
    c = np.array([cs["center"].get(s, cs["center"]["_pooled"]) for s in src])
    return (v - c) / cs["sd"]


def _compress(x, scale):
    return np.log1p(np.clip(x, 0, None) / scale) if scale else np.asarray(x, float)


def _fit_features(train: pd.DataFrame, cols: list, compress: bool = True) -> dict:
    """Per feature: log-compression scale (sparse ones), within-parliament centers, pooled within std."""
    src = _src(train)
    st = {"cols": list(cols), "scale": {}, "center": {}}
    T = np.empty((len(train), len(cols)))
    for j, c in enumerate(cols):
        x = train[c].to_numpy(float)
        if compress and (x == 0).mean() > SPARSE_ZERO_SHARE and (x >= 0).all():
            st["scale"][c] = float(np.median(x[x > 0]))
        T[:, j] = _compress(x, st["scale"].get(c))
    within = np.zeros(len(cols))
    for s in SOURCES:
        m = src == s
        st["center"][s] = T[m].mean(0)
        within += ((T[m] - st["center"][s]) ** 2).sum(0)
    st["center"]["_pooled"] = np.mean([st["center"][s] for s in SOURCES], axis=0)
    sd = np.sqrt(within / len(train))
    st["sd"] = np.where(sd > 0, sd, 1.0)
    return st


def _standardized(df: pd.DataFrame, st: dict) -> np.ndarray:
    src = _src(df)
    T = np.column_stack([_compress(df[c].to_numpy(float), st["scale"].get(c)) for c in st["cols"]])
    C = np.vstack([st["center"].get(s, st["center"]["_pooled"]) for s in src]) if len(src) else T[:0]
    return (T - C) / st["sd"]


def _nrc_design(df) -> np.ndarray:
    return np.column_stack([nrc(df, "V"), nrc(df, "A")])


def _fit_resid(Z: np.ndarray, X: np.ndarray, src: np.ndarray) -> dict:
    """Per-parliament OLS of every standardized feature on [1, NRC_V, NRC_A] (pooled fallback)."""
    B = {}
    for s in SOURCES:
        m = src == s
        D = np.column_stack([np.ones(m.sum()), X[m]])
        B[s] = np.linalg.lstsq(D, Z[m], rcond=None)[0]
    B["_pooled"] = np.mean([B[s] for s in SOURCES], axis=0)
    return B


def _resid(Z: np.ndarray, X: np.ndarray, src: np.ndarray, B: dict) -> np.ndarray:
    out = np.empty_like(Z)
    for s in np.unique(src):
        m = src == s
        D = np.column_stack([np.ones(m.sum()), X[m]])
        out[m] = Z[m] - D @ B.get(s, B["_pooled"])
    return out


# ------------------------------------------------------------------ composites
def _rates(df: pd.DataFrame, typical: dict, comp: dict) -> np.ndarray:
    """Signed weighted mean of capped cue rates min(x / typical, CAP) (bilingual cue = mean of its members)."""
    w = np.array(list(comp.values()), float)
    cols = []
    for cue in comp:
        mem = _members(cue)
        cols.append(sum(np.clip(_feature(df, c) / typical[c], 0, CAP) for c in mem) / len(mem))
    return np.column_stack(cols) @ w / np.abs(w).sum()


def _raw_composites(df: pd.DataFrame, state: dict) -> dict:
    raw = {name: _rates(df, state["typical"], comp) for name, (_, comp) in COMPOSITES.items()}
    for name, (_, comp) in DENSE.items():
        Z = np.clip(_standardized(df, state["dense"][name]), -4, 4)
        w = np.array([comp[c] for c in state["dense"][name]["cols"]], float)
        raw[name] = Z @ w / np.abs(w).sum()
    return raw


def _config_key(train: pd.DataFrame) -> str:
    """Fingerprint of the configuration and of the train sample (a stale persisted state is refitted)."""
    cfg = repr((VERSION, CAP, SPARSE_ZERO_SHARE, ZCLIP, N_FAC, N_GLOVE, sorted(COMPOSITES.items()),
                sorted(DENSE.items()), sorted(UNIONS_Z.items()), FACTOR_FEATURES,
                len(train), int(train["id"].astype("int64").sum())))
    return hashlib.md5(cfg.encode()).hexdigest()


def _fit(train: pd.DataFrame) -> dict:
    t0 = time.time()
    src = _src(train)
    cue_cols = sorted({c for _, comp in COMPOSITES.values() for cue in comp for c in _members(cue)})
    state = {"typical": {}, "dense": {}, "comp": {}}
    for c in cue_cols:                                 # typical rate when present (pooled over parliaments)
        x = _feature(train, c)
        state["typical"][c] = float(np.median(x[x > 0])) if (x > 0).any() else 1.0
    for name, (_, comp) in DENSE.items():
        state["dense"][name] = _fit_features(train, list(comp), compress=True)
    raw = _raw_composites(train, state)
    for name, v in raw.items():
        state["comp"][name] = _center_scale_fit(v, src)
    comps = {name: _center_scale(v, src, state["comp"][name]) for name, v in raw.items()}
    for name, (_, parts) in UNIONS_Z.items():
        u = sum(comps[p_] for p_ in parts) / len(parts)
        state["comp"][name] = _center_scale_fit(u, src)
        comps[name] = _center_scale(u, src, state["comp"][name])

    # data-driven factors: style / markers residualized on NRC within parliament, varimax FA
    X = _nrc_design(train)
    state["fac_feat"] = _fit_features(train, FACTOR_FEATURES, compress=True)
    Z = np.clip(_standardized(train, state["fac_feat"]), -ZCLIP, ZCLIP)
    state["fac_B"] = _fit_resid(Z, X, src)
    fa = FactorAnalysis(n_components=N_FAC, rotation="varimax", random_state=SEED)
    F = fa.fit_transform(_resid(Z, X, src, state["fac_B"]))
    state["fa"] = fa
    # GloVe axes residualized on NRC
    state["glove_feat"] = _fit_features(train, GLOVE, compress=False)
    G = np.clip(_standardized(train, state["glove_feat"]), -ZCLIP, ZCLIP)
    state["glove_B"] = _fit_resid(G, X, src)
    pca = PCA(n_components=N_GLOVE, random_state=SEED)
    P = pca.fit_transform(_resid(G, X, src, state["glove_B"]))
    state["pca"] = pca
    # orientation (weak prior): align with the hypothesis composite of each dimension
    state["orient"], state["dd_scale"] = {}, {}
    for kind, M_ in (("fac", F), ("glove", P)):
        for j in range(M_.shape[1]):
            name = f"{kind}{j + 1}"
            state["dd_scale"][name] = _center_scale_fit(M_[:, j], src)
            for dim, ref in (("V", comps["vprag"]), ("A", comps["aheat"])):
                state["orient"][(name, dim)] = 1.0 if corr(M_[:, j], ref) >= 0 else -1.0
    state["fit_seconds"] = time.time() - t0
    return state


def fit(train: pd.DataFrame, refit: bool = False) -> dict:
    """Constants learnt on the train sample (no target exists); reloads models/nonlex/state.joblib when the
    configuration and the train sample are unchanged."""
    key = _config_key(train)
    if STATE_PATH.exists() and not refit:
        state = joblib.load(STATE_PATH)
        if state.get("key") == key:
            return state
    state = _fit(train)
    state["key"] = key
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(state, STATE_PATH)
    return state


def transform(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Per-row deterministic (fitted constants only): works on any subset of rows."""
    src = _src(df)
    out = {}
    for name, v in _raw_composites(df, state).items():
        out[f"{name}__{CAND_DIM[name]}"] = _center_scale(v, src, state["comp"][name])
    for name, (dim, parts) in UNIONS_Z.items():
        u = sum(out[f"{p_}__{dim}"] for p_ in parts) / len(parts)
        out[f"{name}__{dim}"] = _center_scale(u, src, state["comp"][name])
    X = _nrc_design(df)
    F = state["fa"].transform(_resid(np.clip(_standardized(df, state["fac_feat"]), -ZCLIP, ZCLIP), X, src,
                                     state["fac_B"]))
    P = state["pca"].transform(_resid(np.clip(_standardized(df, state["glove_feat"]), -ZCLIP, ZCLIP), X, src,
                                      state["glove_B"]))
    for kind, M_ in (("fac", F), ("glove", P)):
        for j in range(M_.shape[1]):
            name = f"{kind}{j + 1}"
            v = _center_scale(M_[:, j], src, state["dd_scale"][name])
            for dim in DIMS:
                out[f"{name}__{dim}"] = state["orient"][(name, dim)] * v
    return pd.DataFrame(out, index=df.index)


# ------------------------------------------------------------------ diagnostics
def _between_share(c, src) -> float:
    s = pd.Series(c).groupby(src).transform("mean").to_numpy()
    return float(s.var() / c.var())


def _dummies(src: np.ndarray) -> np.ndarray:
    return np.column_stack([(src == s).astype(float) for s in SOURCES[1:]])


def _resid_on(c, basis: np.ndarray) -> np.ndarray:
    return incremental(np.asarray(c, float), basis.T)["resid"]


def _partial(c, z, basis: np.ndarray) -> float:
    """corr(c, z | basis) (OLS residuals, intercept included)."""
    return corr(_resid_on(c, basis), _resid_on(z, basis))


def _load_m(split: str, ids: np.ndarray) -> pd.DataFrame | None:
    p = CACHE / "denoise" / f"M_{split}.parquet"
    if not p.exists():
        return None
    m = pd.read_parquet(p, columns=["id", "M_V", "M_A"])
    if len(m) != len(ids) or not (m["id"].to_numpy() == ids).all():
        m = m.set_index("id").reindex(ids).reset_index()
    return m


def _text_structure(ids: np.ndarray, n_top: int = 15) -> tuple[np.ndarray, np.ndarray, list]:
    """Per test row: number of test copies of its text, first-copy flag (one row per distinct text);
    and (text, count, first row) of the n_top most frequent texts."""
    t = pd.read_parquet(CACHE / "test_text.parquet")
    assert (t["id"].to_numpy() == ids).all()
    h = pd.Series(pd.util.hash_pandas_object(t["clean_text"], index=False).to_numpy())
    cnt = h.map(h.value_counts()).to_numpy()
    first = ~h.duplicated().to_numpy()
    top = []
    for key, n in h.value_counts().head(n_top).items():
        i = int(np.flatnonzero(h.to_numpy() == key)[0])
        top.append((str(t["clean_text"].iloc[i]), int(n), i))
    return cnt, first, top


def _references(test: pd.DataFrame, train: pd.DataFrame) -> dict:
    """Candidates of the other families used for the overlap check (test), and length variables."""
    from . import fam_construct, fam_lexstats
    refs = {"V": {}, "A": {}}
    con = fam_construct.transform(test, fam_construct.fit(train))
    for k in ("cmp_sent", "vader_sent", "vneg"):
        refs["V"][f"construct:{k}"] = con[f"{k}__V"].to_numpy(float)
    for k in ("avader_sent", "apunct", "aexcl", "cmp_sent"):
        refs["A"][f"construct:{k}"] = con[f"{k}__A"].to_numpy(float)
    del con
    lex = fam_lexstats.transform(test, fam_lexstats.fit(train))
    refs["V"]["lexstats:crossA_wres"] = lex["crossA_wres__V"].to_numpy(float)
    for k in ("vneg_wres", "vabs"):
        refs["A"][f"lexstats:{k}"] = lex[f"{k}__A"].to_numpy(float)
    del lex
    for dim in DIMS:
        refs[dim]["log_n_words"] = test["log_n_words"].to_numpy(float)
    return refs


def _oof_ridge(train: pd.DataFrame) -> dict | None:
    """fam_text out-of-fold word-n-gram ridge (reproduces NRC from every word) on train_s, if present."""
    p = ROOT / "models" / "text" / "oof_train_s.npz"
    if not p.exists():
        return None
    z = np.load(p)
    ids = train["id"].to_numpy("int64")
    pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"]).reindex(ids).to_numpy()
    if np.isnan(pos).any():
        return None
    pos = pos.astype(int)
    return {d: z[f"ridge__{d}"][pos] for d in DIMS}


def prior_table(r_cx: dict) -> pd.DataFrame:
    """corr(c, y) implied by the PRIOR_P partials in both regimes, given r = corr(c, NRC) on test."""
    rows = []
    for col, r in r_cx.items():
        name, dim = col.split("__")
        pr = PRIOR_P.get(name, _DD)
        row = {"cand": name, "dim": dim, "corr_nrc": r}
        for reg, rhos in REGIMES.items():
            rho = rhos[dim]
            lo, mid, hi = pr[reg]
            f = np.sqrt(1 - r ** 2) * np.sqrt(1 - rho ** 2)
            row[f"p_{reg}"] = f"{lo:+.2f}/{mid:+.2f}/{hi:+.2f}"
            row[f"corr_y_{reg}"] = f"{r * rho + f * lo:+.2f}/{r * rho + f * mid:+.2f}/{r * rho + f * hi:+.2f}"
            row[f"Ep2_{reg}"] = mid ** 2 + ((hi - lo) / 3.3) ** 2      # ~90 % interval -> sd
        rows.append(row)
    return pd.DataFrame(rows)


def own_weight(df: pd.DataFrame, state: dict, dim: str, eps: float = 1e-4) -> pd.DataFrame:
    """d candidate / d own NRC_<dim> mean, per row (finite difference): 0 for the cue composites, the
    residualization slope for the factor / GloVe axes (they subtract a fit on the speech's own NRC)."""
    d = df.copy()
    d[f"nrc_{dim}_mean"] = d[f"nrc_{dim}_mean"].astype(float) + eps
    return (transform(d, state) - transform(df, state)) / eps


def factor_loadings(state: dict, top: int = 7) -> None:
    W = state["fa"].components_
    cols = state["fac_feat"]["cols"]
    for j in range(W.shape[0]):
        o = np.argsort(-np.abs(W[j]))[:top]
        print(f"  fac{j + 1}: " + ", ".join(f"{cols[i].replace('_density', '')} {W[j, i]:+.2f}" for i in o)
              + f"   (orient V {state['orient'][(f'fac{j + 1}', 'V')]:+.0f}, A {state['orient'][(f'fac{j + 1}', 'A')]:+.0f})")


def describe_axes(df: pd.DataFrame, cands: pd.DataFrame, names: list, top: int = 6) -> None:
    """Interpret data-driven axes by their within-parliament correlation with the raw interpretable features."""
    src = _src(df)
    for name in names:
        v = cands[f"{name}__V"].to_numpy()
        r = []
        for c in FACTOR_FEATURES:
            x = df[c].to_numpy(float)
            rs = [np.corrcoef(v[src == s], x[src == s])[0, 1] for s in SOURCES if x[src == s].std() > 0]
            r.append(np.mean(rs) if rs else 0.0)
        r = np.array(r)
        o = np.argsort(-np.abs(r))[:top]
        print(f"  {name} (V orientation): "
              + ", ".join(f"{FACTOR_FEATURES[i].replace('_density', '')} {r[i]:+.2f}" for i in o))


def diagnostics(state: dict, train: pd.DataFrame):
    t0 = time.time()
    test = load("test")
    t1 = time.time()
    ct = transform(test, state)
    t_full = time.time() - t1
    sub = test.sample(10_000, random_state=SEED)
    t1 = time.time()
    c10 = transform(sub, state)
    t_10k = time.time() - t1
    assert np.allclose(c10.to_numpy(), ct.loc[sub.index].to_numpy()), "transform depends on the scored rows"
    print(f"transform: test {len(test):,} rows {t_full:.1f}s, 10k rows {t_10k:.2f}s (identical to the full-test "
          f"values row by row); fit {state['fit_seconds']:.1f}s")
    src_te = _src(test)
    m_te = _load_m("test", test["id"].to_numpy())
    cnt, uniq, top = _text_structure(test["id"].to_numpy())
    formula = cnt >= FORMULA_MIN
    print(f"test rows in texts repeated >= {FORMULA_MIN} times: {formula.mean():.3f} "
          + str({s: round(float(formula[src_te == s].mean()), 3) for s in SOURCES}))
    refs = _references(test, train)
    D = _dummies(src_te)
    length = np.column_stack([test["log_n_words"].to_numpy(float), 10.0 / (test["n_hits"].to_numpy(float) + 10.0)])
    cr = transform(train, state)
    w_own = {dim: own_weight(train, state, dim) for dim in DIMS}
    src_tr = _src(train)
    ridge = _oof_ridge(train)
    rows, over = [], []
    for col in ct.columns:
        name, dim = col.split("__")
        c, x = ct[col].to_numpy(), nrc(test, dim)
        cc = c - c.mean()
        r = {"cand": name, "dim": dim, "corr_nrc": corr(c, x), "corr_nrc_uniq": corr(c[uniq], x[uniq]),
             "new_vs_nrc": incremental(c, x)["new_info_share"]}
        per = [corr(c[src_te == s], x[src_te == s]) for s in SOURCES]
        r["corr_nrc_min"], r["corr_nrc_max"] = min(per), max(per)
        if m_te is not None:
            mm = m_te[f"M_{dim}"].to_numpy(float)
            r["corr_M"] = corr(c, mm)
            r["new_vs_nrc_M"] = incremental(c, np.vstack([x, mm]))["new_info_share"]
        r["new_vs_nrc_len"] = incremental(c, np.vstack([x, length.T, D.T]))["new_info_share"]
        r["formula_var"] = float((cc[formula] ** 2).sum() / (cc ** 2).sum())
        r["between"] = _between_share(c, src_te)
        fr = np.isin(src_te, FR)
        r["sd_fr_over_en"] = float(np.std(c[fr]) / np.std(c[~fr]))
        # train_s: label-free theta channel (own weight = d c / d own NRC: 0 for the cue composites)
        ctr, xtr = cr[col].to_numpy(), nrc(train, dim)
        w = w_own[dim][col].to_numpy()
        w = 0.0 if np.abs(w).max() < 1e-9 else w
        th = theta_report(ctr, train, dim, own_weight=w)
        beta = np.cov(ctr, xtr)[0, 1] / xtr.var()
        thp = theta_report(ctr - beta * xtr, train, dim, own_weight=w - beta)
        rho_ty = REGIMES["a"][dim] / th["corr_theta_nrc"]          # corr(theta, y) under H1 in regime (a)
        r["corr_theta"], r["partial_theta"] = th["corr_theta"], thp["corr_theta"]
        r["H1a_corr_y"], r["H1a_partial_y"] = th["corr_theta"] * rho_ty, thp["corr_theta"] * rho_ty
        if ridge is not None:                                       # reference instrument reading every word
            Btr = np.column_stack([xtr, _dummies(src_tr)])
            r["ridge_partial"] = _partial(ctr, ridge[dim], Btr)
        rows.append(r)
        # overlap with the other families: correlation of the residuals on NRC (what two screening slots share)
        rc = _resid_on(c, x[:, None])
        o = {"cand": name, "dim": dim}
        for ref, v in refs[dim].items():
            o[ref] = corr(rc, _resid_on(v, x[:, None]))
        main_ref = "construct:cmp_sent" if dim == "V" else "construct:avader_sent"
        o[f"new_vs_nrc+{main_ref.split(':')[1]}"] = incremental(c, np.vstack([x, refs[dim][main_ref]]))[
            "new_info_share"]
        over.append(o)
    out, over = pd.DataFrame(rows), pd.DataFrame(over)
    tops = []
    for text, n, i in top:
        tops.append({"text": text[:42], "n": n, "src": src_te[i][:4], "nrcV": nrc(test, "V")[i],
                     "nrcA": nrc(test, "A")[i], **{k: ct[k].iloc[i] for k in
                                                   ["vprag__V", "vprag_bi__V", "vconflict__V", "vpolite__V",
                                                    "aexcl__A", "apunct__A", "arhet__A", "aheat__A",
                                                    "aformal__A"]}})
    # en vs native agreement of the bilingual variants, French speeches only
    fr = np.isin(src_te, FR)
    agree = {f"corr({a}, {b}) FR/EN": (round(corr(ct[a][fr], ct[b][fr]), 3), round(corr(ct[a][~fr], ct[b][~fr]), 3))
             for a, b in (("vprag__V", "vprag_bi__V"), ("vprag__V", "vprag_nat__V"), ("arhet__A", "arhet_bi__A"))}
    print(f"diagnostics in {time.time() - t0:.0f}s")
    return out, over, ct, test, pd.DataFrame(tops), agree


def print_prior(ct: pd.DataFrame, test: pd.DataFrame) -> None:
    print("\nPRIOR (judgment) for the partial p = corr(c, y | NRC), lo/mid/hi, and the implied corr(c, y);")
    print(f"regime a: corr(NRC, y) = {REGIMES['a']}; regime b: {REGIMES['b']}")
    pt = prior_table({c: corr(ct[c].to_numpy(), nrc(test, c.split('__')[1])) for c in ct.columns})
    print(pt.round(4).sort_values(["dim", "Ep2_a"], ascending=[False, False]).to_string(index=False))
    for d, note in PRIOR_NOTES.items():
        print(f"  {d}: {note}")
    print("\nRECOMMENDED (ranked): " + "; ".join(f"{d}: " + ", ".join(f"nonlex:{c}" for c in cs)
                                              for d, cs in RECOMMENDED.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", action="store_true", help="print extreme train speeches for the composites")
    ap.add_argument("--refit", action="store_true", help="refit and overwrite models/nonlex/state.joblib")
    ap.add_argument("--prior", action="store_true", help="only the two-regime prior table (~30 s)")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 40)
    t0 = time.time()
    train = load("train_s", text=args.examples)
    state = fit(train, refit=args.refit)
    if args.prior:
        test = load("test")
        ct = transform(test, state)
        print_prior(ct, test)
        print(f"total {time.time() - t0:.0f}s")
        return
    print(f"fit {state['fit_seconds']:.1f}s (state {STATE_PATH.relative_to(ROOT)}); typical cue rates: "
          + ", ".join(f"{k.replace('_density', '')} {v:.3g}" for k, v in state["typical"].items()))
    print("varimax factor loadings (style / markers residualized on NRC):")
    factor_loadings(state)
    out, over, ct, test, tops, agree = diagnostics(state, train)
    print("\ninterpretation of data-driven axes (within-parliament corr with raw features, test):")
    describe_axes(test, ct, [f"fac{i + 1}" for i in range(N_FAC)] + [f"glove{i + 1}" for i in range(N_GLOVE)])
    print("\nTEST fingerprint (corr with NRC, new-information shares, formula share) + train_s theta / ridge:")
    print(out.round(3).to_string(index=False))
    print("\nOVERLAP (test): correlation of NRC-residuals with the other families' candidates and with length")
    print(over.round(2).to_string(index=False))
    print("\nen vs native agreement (FR, EN):", agree)
    print("\nmain candidates on the 15 most frequent test texts (identical text -> identical value):")
    print(tops.round(2).to_string(index=False))
    for d in DIMS:
        cols = [c for c in ct.columns if c.endswith(f"__{d}") and not c.startswith(("fac", "glove"))]
        print(f"\ncorrelations between {d} composites (test):")
        print(ct[cols].corr().round(2).to_string())
    print_prior(ct, test)
    if args.examples:
        cr = transform(train, state)
        src = _src(train)
        for col in ["vprag__V", "aheat__A"]:
            v = cr[col].to_numpy()
            for s in SOURCES:
                m = np.flatnonzero(src == s)
                o = m[np.argsort(v[m], kind="stable")]
                for lab, idx in (("TOP", o[-3:][::-1]), ("BOTTOM", o[:3])):
                    for i in idx:
                        print(f"{col} {s} {lab} {v[i]:+.2f} | {str(train['clean_text'].iloc[i])[:150]!r}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
