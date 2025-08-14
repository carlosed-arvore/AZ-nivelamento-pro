
import os
import re
from io import BytesIO

import pandas as pd
import streamlit as st

from agent_common import (
    compute_features,
    level_from_features,
    justify,
    preclean_for_sentences,
    confidence_from_consistency,
)

try:
    import PyPDF2
except Exception:
    PyPDF2 = None

try:
    from ebooklib import epub
    from bs4 import BeautifulSoup
except Exception:
    epub = None
    BeautifulSoup = None

# ---------------- Page config ----------------
st.set_page_config(page_title="Agente A–Z (Pro) — F&P (Diagnóstico)", layout="wide")
st.title("🤖 Agente A–Z (Pro) — Fountas & Pinnell — Diagnóstico")

# ---------------- Load rubric ----------------
RUBRIC_PATHS = [
    "data/rubrica_az.xlsx",
    "data/rubrica_az.csv",
    "data/rubrica_az_template.xlsx",
]

rubric_df = None
for p in RUBRIC_PATHS:
    if os.path.exists(p):
        try:
            if p.endswith(".xlsx"):
                xl = pd.ExcelFile(p)
                sheet_name = next((s for s in xl.sheet_names if "fountas" in s.lower()), xl.sheet_names[0])
                rubric_df = pd.read_excel(xl, sheet_name=sheet_name)
            else:
                rubric_df = pd.read_csv(p)
            # normalize headers
            ren = {}
            for col in rubric_df.columns:
                lc = str(col).strip().lower()
                if "nível" in lc or "nivel" in lc:
                    ren[col] = "Nível"
                elif "frase" in lc or "estrutura" in lc:
                    ren[col] = "Frase e Estrutura"
                elif "vocab" in lc:
                    ren[col] = "Vocabulário"
                elif "imagem" in lc:
                    ren[col] = "Imagens"
            rubric_df = rubric_df.rename(columns=ren)
            break
        except Exception as e:
            st.warning(f"Falha ao ler rubrica em {p}: {e}")

if rubric_df is None or not {"Nível", "Frase e Estrutura", "Vocabulário", "Imagens"}.issubset(set(rubric_df.columns)):
    st.error("Rubrica não encontrada (adicione data/rubrica_az.xlsx ou .csv).")
    st.stop()

st.success(f"Rubrica carregada: {len(rubric_df)} níveis.")

# ---------------- Sidebar config ----------------
st.sidebar.header("Configurações")
fast_mode = st.sidebar.toggle("⚡ Modo rápido (H-M-T)", value=True)
max_chars = st.sidebar.slider("Máx. caracteres por arquivo", 5_000, 60_000, 15_000, 1000)
max_pages_sample = st.sidebar.slider("Páginas por PDF (modo rápido)", 6, 30, 12, 1)
timeout_s = st.sidebar.slider("Tempo limite por arquivo (s)", 5, 90, 20, 1)
diag = st.sidebar.toggle("Mostrar diagnóstico detalhado", value=True)

# ---------------- Utils ----------------
def is_isbn_name(name: str) -> bool:
    base = re.sub(r"\.[^.]+$", "", name)
    only = re.sub(r"[^0-9Xx]", "", base)
    return bool(re.fullmatch(r"(?:\d{10}|\d{13}|\d{9}[0-9Xx])", only))

def extract_isbn(name: str) -> str:
    base = re.sub(r"\.[^.]+$", "", name)
    only = re.sub(r"[^0-9Xx]", "", base)
    return only or base

def sample_pages(n_pages, k):
    if n_pages <= k:
        return list(range(n_pages))
    h = list(range(min(4, max(1, n_pages // 3))))
    m_start = max(n_pages // 2 - 2, 0)
    m = list(range(m_start, min(m_start + 4, n_pages)))
    t_start = max(n_pages - 4, 0)
    t = list(range(t_start, n_pages))
    cand = sorted(set(h + m + t))
    import random
    while len(cand) < k:
        r = random.randint(0, n_pages - 1)
        if r not in cand:
            cand.append(r)
    return cand[:k]

GLOSSARY_FLAGS = ["glossary", "index", "contents", "copyright", "published", "acknowledg", "references"]

def looks_like_backmatter(text: str) -> bool:
    t = text.lower()
    flags = sum(1 for k in GLOSSARY_FLAGS if k in t)
    digits = sum(ch.isdigit() for ch in t)
    slashes = t.count("/") + t.count("\\")
    return flags >= 2 or (flags >= 1 and (digits > 40 or slashes > 10))

def read_pdf_multi(file, max_chars, max_pages_sample, timeout_s, fast_mode) -> tuple[str, list]:
    if PyPDF2 is None:
        return "", []
    import time
    start = time.time()
    try:
        reader = PyPDF2.PdfReader(file)
        n = len(reader.pages)
        pages = sample_pages(n, max_pages_sample) if fast_mode else list(range(n))
        text_parts, total = [], 0
        used_pages = []
        for i in pages:
            if time.time() - start > timeout_s:
                break
            try:
                t = reader.pages[i].extract_text() or ""
            except Exception:
                t = ""
            if t:
                if looks_like_backmatter(t):
                    continue  # pula glossário/índice
                text_parts.append(t)
                used_pages.append(i)
                total += len(t)
            if total >= max_chars:
                break
        return (" ".join(text_parts)[:max_chars], used_pages)
    except Exception:
        return "", []

def read_epub_multi(file, max_chars, timeout_s) -> tuple[str, list]:
    if epub is None or BeautifulSoup is None:
        return "", []
    import time
    start = time.time()
    try:
        book = epub.read_epub(file)
        spine_docs = [it for it in book.get_items() if it.get_type() == 9]
        picks = []
        if spine_docs:
            picks = [spine_docs[0], spine_docs[len(spine_docs) // 2], spine_docs[-1]]
        text_parts, total = [], 0
        used = []
        for idx, it in enumerate(picks or spine_docs):
            if time.time() - start > timeout_s:
                break
            try:
                soup = BeautifulSoup(it.get_body_content(), "html.parser")
                t = soup.get_text(" ", strip=True)
            except Exception:
                t = ""
            if t:
                if looks_like_backmatter(t):
                    continue
                text_parts.append(t)
                used.append(idx)
                total += len(t)
            if total >= max_chars:
                break
        return (" ".join(text_parts)[:max_chars], used)
    except Exception:
        return "", []

@st.cache_data(show_spinner=False, ttl=1800)
def cached_extract_text(file_bytes: bytes, ext: str, seed: int, max_chars:int, max_pages_sample:int, timeout_s:int, fast_mode:bool):
    import random, io
    random.seed(seed)
    f = io.BytesIO(file_bytes)
    if ext == ".pdf":
        return read_pdf_multi(f, max_chars, max_pages_sample, timeout_s, fast_mode)
    elif ext == ".epub":
        return read_epub_multi(f, max_chars, timeout_s)
    return "", []

# ---------------- Detectors ----------------
ACTIVITY_HINTS = [
    "color", "colour", "draw", "cut", "paste", "trace", "match", "find",
    "circle", "write", "connect the dots", "maze", "puzzle", "spot the difference",
    "sticker", "activity", "game", "coloring", "colouring"
]

def is_activity_book(raw_text: str, feats: dict) -> bool:
    t = raw_text.lower()
    hits = sum(1 for k in ACTIVITY_HINTS if k in t)
    return (
        hits >= 5
        or (feats.get("avg_sent_len", 0) <= 10 and hits >= 3)
        or (feats.get("quote_ratio", 0.0) <= 0.05 and hits >= 4)
    )

SEARCH_FIND_HINTS = [
    "can you find", "find and circle", "find and color", "find santa", "spot the",
    "search and find", "where is", "can you see", "look for", "count the",
    "hidden", "hidden object", "seek and find", "find him", "find her"
]

def is_search_find_book(raw_text: str, feats: dict) -> bool:
    t = raw_text.lower()
    words = max(1, feats.get("num_tokens", 0))
    hits = sum(t.count(k) for k in SEARCH_FIND_HINTS)
    density = hits / (words / 200)
    many_questions = raw_text.count("?") / max(1, feats.get("num_sents", 1)) >= 0.25
    low_dialogue = feats.get("quote_ratio", 0.0) <= 0.05
    return density >= 2.0 or (hits >= 4 and many_questions and low_dialogue)

def is_nonfiction_expository(raw_text: str, feats: dict) -> bool:
    t = raw_text.lower()
    flags = sum(1 for k in ["contents","glossary","index","published","copyright",
                            "introduction","chapter","encyclopedia","reference"]
                if k in t)
    return feats.get("proper_noun_ratio",0) >= 0.12 or flags >= 2

# ---------------- UI ----------------
st.header("📥 Envie seus livros (PDF/EPUB) — nomeados por ISBN")
books = st.file_uploader("Arraste e solte aqui", type=["pdf", "epub"], accept_multiple_files=True)
if books:
    st.write(pd.DataFrame({
        "Arquivo": [b.name for b in books],
        "ISBN": [extract_isbn(b.name) for b in books],
        "Nome parece ISBN?": ["Sim" if is_isbn_name(b.name) else "Não" for b in books],
    }))

if st.button("▶️ Analisar"):
    if not books:
        st.warning("Envie pelo menos um arquivo.")
    else:
        results = []
        feature_sets = []
        prog = st.progress(0.0)

        for i, b in enumerate(books):
            isbn = extract_isbn(b.name)
            ext = os.path.splitext(b.name)[1].lower()

            with st.spinner(f"Extraindo {b.name}…"):
                file_bytes = b.read()
                raw_text, used_pages = cached_extract_text(file_bytes, ext, seed=42, max_chars=max_chars, max_pages_sample=max_pages_sample, timeout_s=timeout_s, fast_mode=fast_mode)

            # higiene antes das métricas
            text = preclean_for_sentences(raw_text)

            if len(text) < 500:
                results.append({
                    "ISBN": isbn,
                    "Arquivo": b.name,
                    "Nível": "?",
                    "Confiança": 0.1,
                    "Justificativa": "Arquivo sem camada de texto/escaneado. Envie versão com OCR.",
                    "Evidências": "",
                })
                prog.progress((i + 1) / len(books))
                continue

            feats = compute_features(text)
            feature_sets.append(feats)

            # --------- Decision with safeguards ---------
            if is_activity_book(text, feats) or is_search_find_book(text, feats):
                if feats["avg_sent_len"] <= 8 and feats["p90_sent"] <= 12:
                    band = ("A", "D")
                    level = "A" if feats["avg_sent_len"] <= 5 else "B"
                else:
                    level, band = level_from_features(feats)
                    if band[1] > "D":
                        band = ("A", "D")
                        level = "B"
            else:
                level, band = level_from_features(feats)

            # Expository guard-rail
            if is_nonfiction_expository(text, feats) and (feats.get("avg_sent_len",0) >= 12 or feats.get("p50_sent",0) >= 12):
                # garante mínimo em J-M para textos expositivos com frases longas
                if band[1] < "J":
                    band = ("J","M")
                    level = "J"

            just = justify(level, band, feats, rubric_df)
            evid = [
                f"avg_sent_len={feats['avg_sent_len']:.1f} (p50={feats['p50_sent']:.0f}, p90={feats['p90_sent']:.0f})",
                f"flesch_like={feats['flesch_like']:.1f}",
                f"long_word_ratio={feats['long_word_ratio']:.2f}",
                f"conn={feats['connectives']}, sub={feats['sub_conj']}, commas/sent={feats['commas_per_sent']:.2f}",
                f"quote_ratio={feats['quote_ratio']:.2f}, proper_noun_ratio={feats['proper_noun_ratio']:.2f}",
            ]

            # ---- Diagnostics panel ----
            if diag:
                with st.expander(f"🔎 Diagnóstico — {b.name}", expanded=False):
                    st.write({
                        "Páginas amostradas": used_pages,
                        "Trecho analisado (primeiros 400 chars)": text[:400],
                        "Métricas": feats,
                    })

            results.append({
                "ISBN": isbn,
                "Arquivo": b.name,
                "Nível": level,
                "Confiança": 0.75,
                "Justificativa": just,
                "Evidências": " | ".join(evid),
            })
            prog.progress((i + 1) / len(books))

        # ajuste de confiança por consistência do lote
        if len(feature_sets) >= 2:
            conf_batch = confidence_from_consistency(feature_sets)
            for r in results:
                r["Confiança"] = round(min(0.99, max(0.1, r["Confiança"] * 0.5 + conf_batch * 0.5)), 2)

        st.subheader("Resultados")
        df_out = pd.DataFrame(results)
        st.dataframe(df_out, use_container_width=True)

        csv = df_out.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ CSV", data=csv, file_name="nivelamento_az.csv", mime="text/csv")

        xbuf = BytesIO()
        with pd.ExcelWriter(xbuf, engine="xlsxwriter") as writer:
            df_out.to_excel(writer, index=False, sheet_name="Nivelamento")
        st.download_button(
            "⬇️ XLSX",
            data=xbuf.getvalue(),
            file_name="nivelamento_az.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
