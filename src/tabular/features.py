"""Biến mỗi bài báo thành một hàng số: [phong cách (19) | SVD(TF-IDF) (200)].

Tất cả bước "học từ dữ liệu" (TF-IDF, SVD, QuantileTransformer) chỉ fit trên train.
Đặc trưng phong cách không có bước học nên tính một lần cho toàn bộ văn bản (không rò rỉ).
"""
import re
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import ROOT

CACHE = ROOT / "data" / "tabular_cache"
DATASET_V2 = ROOT / "data" / "clean_v2" / "en_v2.csv"
STYLE_COLS = ["n_chars", "n_words", "n_sents", "n_excl", "n_quest", "quote_ratio", "upper_ratio",
              "digit_ratio", "caps_run_words", "avg_word_len", "words_per_sent",
              # 8 cột mở rộng
              "type_token_ratio", "sent_len_std", "comma_ratio", "colon_semicolon_ratio", "paren_ratio",
              "dash_ratio", "long_word_ratio", "capitalized_word_ratio"]
TFIDF_KW = dict(ngram_range=(1, 2), max_features=30000, sublinear_tf=True, min_df=2)
SVD_DIM = 200

_WORD = re.compile(r"[A-Za-z0-9']+")
_SENT = re.compile(r"[.!?]+(?:\s|$)")
_CAPS = re.compile(r"\b[A-Z]{2,}\b")
_CAPS_RUN = re.compile(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})+\b")


def load_data() -> pd.DataFrame:
    """Đọc bộ dữ liệu v2 (scripts/build_dataset_v2.py): văn bản đã xoá dấu vết nguồn tin, đúng 200 từ/bài,
    cân bằng theo chủ đề, kèm cột `group` (nhóm bài gần trùng). Nhãn: 0 = Fake, 1 = Real."""
    df = pd.read_csv(DATASET_V2).dropna(subset=["text", "label"])
    df = df[df["text"].astype(str).str.strip() != ""].reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    print(f"Số mẫu: {len(df)} | Fake(0)={int((df.label == 0).sum())} ({(df.label == 0).mean():.1%}) | "
          f"Real(1)={int((df.label == 1).sum())} ({(df.label == 1).mean():.1%}) | {df.group.nunique()} nhóm")
    CACHE.mkdir(parents=True, exist_ok=True)
    return df


def style_features(texts) -> np.ndarray:
    rows = []
    for t in texts:
        n_chars = max(len(t), 1)
        words = _WORD.findall(t)
        n_words = max(len(words), 1)
        n_sents = max(len(_SENT.findall(t)), 1)
        letters = sum(c.isalpha() for c in t)
        run_words = sum(len(m.group(0).split()) for m in _CAPS_RUN.finditer(t))
        sent_lens = [len(_WORD.findall(x)) for x in _SENT.split(t) if x.strip()] or [0]
        rows.append([
            len(t), len(words), n_sents, t.count("!"), t.count("?"),
            (t.count('"') + t.count("“") + t.count("”")) / n_chars,
            sum(c.isupper() for c in t) / max(letters, 1),
            sum(c.isdigit() for c in t) / n_chars,
            run_words,
            sum(len(w) for w in words) / n_words,
            n_words / n_sents,
            len({w.lower() for w in words}) / n_words,                          # đa dạng từ vựng
            float(np.std(sent_lens)),                                           # độ lệch độ dài câu
            t.count(",") / n_chars,
            (t.count(":") + t.count(";")) / n_chars,
            (t.count("(") + t.count(")")) / n_chars,
            (t.count("-") + t.count("—") + t.count("–")) / n_chars,
            sum(len(w) >= 7 for w in words) / n_words,                          # tỉ lệ từ dài
            sum(w[0].isupper() for w in words) / n_words,                       # tỉ lệ từ viết hoa đầu
        ])
    return np.asarray(rows, dtype=np.float32)


def get_style(df) -> np.ndarray:
    f = CACHE / "style_v2.npy"
    if f.exists() and len(np.load(f, mmap_mode="r")) == len(df):
        return np.load(f)
    X = style_features(df["text"].tolist())
    np.save(f, X)
    return X


def fit_tfidf_svd(train_texts, test_texts, seed):
    """Fit TF-IDF + SVD CHỈ trên train, rồi transform test.
    Trả về (tfidf_train, tfidf_test, svd_train, svd_test, giây TF-IDF, giây SVD)."""
    t0 = time.time()
    vec = TfidfVectorizer(**TFIDF_KW)
    Ttr = vec.fit_transform(train_texts)
    Tte = vec.transform(test_texts)
    t_tfidf = time.time() - t0
    svd = TruncatedSVD(n_components=SVD_DIM, random_state=seed)
    Str = svd.fit_transform(Ttr).astype(np.float32)
    Ste = svd.transform(Tte).astype(np.float32)
    return Ttr, Tte, Str, Ste, t_tfidf, time.time() - t0 - t_tfidf


def per_doc_seconds() -> dict:
    """Chi phí tạo đặc trưng phong cách cho MỘT bài (đo trên 1500 bài, lưu cache), để quy ra thời gian
    cho n bài. Đặc trưng phong cách không có bước 'học' nên chỉ tính theo số bài."""
    import json
    f = CACHE / "per_doc_seconds.json"
    if f.exists():
        return json.load(open(f))
    df = load_data().sample(1500, random_state=0)
    t0 = time.time(); style_features(df["text"].tolist())
    out = {"style": (time.time() - t0) / len(df)}
    json.dump(out, open(f, "w"))
    return out
