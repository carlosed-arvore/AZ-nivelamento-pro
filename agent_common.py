
import re, numpy as np, pandas as pd, statistics as stats

# ===== Public constants =====
MAX_CHARS = 15000
PAGE_SAMPLES = 12
SAMPLE_STRATEGY = "HMT"   # Head–Middle–Tail

# ===== Tokenization helpers =====
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")
VOWELS = set(list("aeiouáéíóúâêôãõàäëïöüAEIOUÁÉÍÓÚÂÊÔÃÕÀÄËÏÖÜ"))

ADV_CONNECTIVES = set("""because although however whereas moreover nevertheless therefore furthermore unless despite since while whenever wherever notwithstanding consequently albeit hence nonetheless whereby""".split())
SUB_CONJ = set("""because although whereas unless since while whenever wherever though even though provided that so that in order that after before until once as long as as if as though""".split())

def safe_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s[:MAX_CHARS]

def split_sentences(text: str):
    parts = re.split(r"[.!?]+[\s\n]", text)
    return [p.strip() for p in parts if p.strip()]

def tokenize(text: str):
    return WORD_RE.findall(text)

def count_syllables(word: str) -> int:
    w = word.strip()
    if not w: return 0
    cnt, prev_v = 0, False
    for ch in w:
        is_v = ch in VOWELS
        if is_v and not prev_v:
            cnt += 1
        prev_v = is_v
    return max(1, cnt)

def flesch_like(avg_syllables_per_word: float, avg_words_per_sentence: float) -> float:
    return 206.835 - 84.6*avg_syllables_per_word - 1.015*avg_words_per_sentence

def quote_ratio(text: str) -> float:
    quotes = text.count('“') + text.count('”') + text.count('"') + text.count("'")
    sentences = max(1, len(split_sentences(text)))
    return quotes / sentences

def proper_noun_ratio(text: str) -> float:
    tokens = tokenize(text)
    if not tokens: return 0.0
    caps = [t for t in tokens if t[:1].isupper() and not t.isupper()]
    return len(caps)/len(tokens)

def percentile(vals, p):
    if not vals: return 0.0
    a = np.array(vals, dtype=float)
    return float(np.percentile(a, p))

# ===== Public: compute_features =====
def compute_features(text: str):
    sents = split_sentences(text)
    tokens = tokenize(text)
    if not tokens or not sents:
        return None
    sent_lengths = [len(tokenize(s)) for s in sents]
    avg_sent_len = float(np.mean(sent_lengths))
    p50_sent = percentile(sent_lengths, 50)
    p90_sent = percentile(sent_lengths, 90)
    words = [w.lower() for w in tokens]
    avg_word_len = float(np.mean([len(w) for w in words])) if words else 0
    sylls = [count_syllables(w) for w in words]
    avg_syll = float(np.mean(sylls)) if sylls else 0
    ttr = len(set(words)) / max(1, len(words))
    long_word_ratio = sum(1 for w in words if len(w) >= 9) / max(1, len(words))
    connectives = sum(1 for w in words if w in ADV_CONNECTIVES)
    sub_conj = sum(1 for w in words if w in SUB_CONJ)
    commas_per_sent = text.count(",") / max(1, len(sents))
    q_ratio = quote_ratio(text)
    pn_ratio = proper_noun_ratio(text)
    fre = flesch_like(avg_syll, avg_sent_len)
    return {
        "avg_sent_len": avg_sent_len,
        "p50_sent": p50_sent,
        "p90_sent": p90_sent,
        "avg_word_len": avg_word_len,
        "avg_syll": avg_syll,
        "ttr": float(ttr),
        "long_word_ratio": float(long_word_ratio),
        "connectives": int(connectives),
        "sub_conj": int(sub_conj),
        "commas_per_sent": float(commas_per_sent),
        "quote_ratio": float(q_ratio),
        "proper_noun_ratio": float(pn_ratio),
        "flesch_like": float(fre),
        "num_sents": int(len(sents)),
        "num_tokens": int(len(words)),
    }

# ===== Mapping to A–Z =====
def map_to_band(avg_sent_len: float):
    # Dominante em comprimento médio de frase (robusto)
    if avg_sent_len <= 6:
        return ("A", "D")
    if avg_sent_len <= 10:
        return ("E", "I")
    if avg_sent_len <= 14:
        return ("J", "M")
    if avg_sent_len <= 19:
        return ("N", "S")
    return ("T", "Z")

def refine_letter(band_start: str, band_end: str, feats: dict):
    letters = [chr(c) for c in range(ord(band_start), ord(band_end) + 1)]
    score = 0.0
    score += 0.8 * min(1.0, feats.get("long_word_ratio", 0.0) * 5)
    score += 0.6 * min(1.0, feats.get("ttr", 0.0) * 2)
    score += 0.4 * min(1.0, feats.get("commas_per_sent", 0.0) / 2)   # peso reduzido
    score += 0.5 * min(1.0, (feats.get("connectives", 0) + feats.get("sub_conj", 0)) / 10)
    score -= 0.3 * min(1.0, feats.get("quote_ratio", 0.0))          # diálogo puxa levemente para baixo
    idx = int(round(score * (len(letters) - 1)))
    return letters[max(0, min(len(letters) - 1, idx))]

# ===== Public: level_from_features =====
def level_from_features(feats: dict):
    band = map_to_band(feats["avg_sent_len"])
    letter = refine_letter(band[0], band[1], feats)
    return letter, band

# ===== Public: confidence_from_consistency =====
def confidence_from_consistency(feature_sets):
    if not feature_sets: return 0.4
    keys = ["avg_sent_len","p90_sent","long_word_ratio","commas_per_sent"]
    vals = {k: [] for k in keys}
    for f in feature_sets:
        for k in keys:
            vals[k].append(f.get(k,0.0))
    parts = []
    for k in keys:
        v = vals[k]
        if len(v) >= 2:
            try: parts.append(1.0/(1.0 + stats.pstdev(v)))
            except Exception: parts.append(0.7)
        else:
            parts.append(0.7)
    return float(max(0.1, min(0.99, sum(parts)/len(parts))))

# ===== Public: justify =====
def justify(level: str, band: tuple, feats: dict, rubric_df: pd.DataFrame):
    row = None
    if "Nível" in rubric_df.columns:
        r = rubric_df[rubric_df["Nível"].astype(str).str.upper()==level]
        if not r.empty:
            row = r.iloc[0].to_dict()
    parts = []
    parts.append(f"Frases: média {feats['avg_sent_len']:.1f} (p90 {feats['p90_sent']:.0f}); complexidade {'alta' if feats['avg_sent_len']>=15 else 'baixa' if feats['avg_sent_len']<=6 else 'moderada'}.")
    if feats["commas_per_sent"]>0.3 or (feats["connectives"]+feats["sub_conj"])>=2:
        parts.append("Conectivos/subordinação e vírgulas sugerem orações compostas.")
    else:
        parts.append("Poucos conectivos; frases diretas.")
    if feats["long_word_ratio"]>=0.08:
        parts.append("Vocabulário com proporção relevante de palavras longas (≥9 letras).")
    else:
        parts.append("Vocabulário majoritariamente de alta frequência.")
    if feats["quote_ratio"]>=0.5:
        parts.append("Muitos diálogos (indicador de menor densidade expositiva).")
    if row:
        parts.append(f"Alinhado à rubrica do nível {level}: {row.get('Frase e Estrutura','')} | {row.get('Vocabulário','')}")
    return " ".join(parts)

def preclean_for_sentences(text: str) -> str:
    # Quebra de linha interna -> ponto quando não há pontuação
    text = re.sub(r"(\S)\n(\S)", r"\1. \2", text)
    # Marcadores de lista viram ponto
    text = re.sub(r"(•|·|-)\s+", ". ", text)
    # Espaços múltiplos
    return re.sub(r"\s+", " ", text).strip()
