"""Biến mỗi bài báo thành một hàng số: [phong cách (9) | SVD(TF-IDF) (200)].

Tất cả bước "học từ dữ liệu" (TF-IDF, SVD, QuantileTransformer) chỉ fit trên train.
Đặc trưng phong cách không có bước học nên tính một lần cho toàn bộ văn bản (không rò rỉ).
"""
import json
import re
import time
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import ROOT

# --- Cấu hình & Đường dẫn ---
CACHE = ROOT / "data" / "tabular_cache"
DATASET_V2 = ROOT / "data" / "clean_v2" / "en_v2.csv"

# 9 đặc trưng có thông tin. 10 cột còn lại (n_words, n_excl, n_quest, quote_ratio, upper_ratio, caps_run_words,
# colon_semicolon_ratio, paren_ratio, dash_ratio, capitalized_word_ratio) là hằng số sau khi chuẩn hoá nên đã bỏ.
STYLE_COLS = [
    "n_chars", "n_sents", "digit_ratio", "avg_word_len", "words_per_sent",
    "type_token_ratio", "sent_len_std", "comma_ratio", "long_word_ratio",
]

TFIDF_KW = {
    "ngram_range": (1, 2),
    "max_features": 30000,
    "sublinear_tf": True,
    "min_df": 2,
}
SVD_DIM = 200

# --- Biểu thức chính quy (Regex) ---
WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")
SENT_PATTERN = re.compile(r"[.!?]+(?:\s|$)")


def load_data() -> pd.DataFrame:
    """Đọc và làm sạch cơ bản bộ dữ liệu v2."""
    df = pd.read_csv(DATASET_V2).dropna(subset=["text", "label"])
    df = df[df["text"].astype(str).str.strip() != ""].reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    fake_ratio = (df.label == 0).mean()
    real_ratio = (df.label == 1).mean()
    print(
        f"Số mẫu: {len(df)} | "
        f"Fake(0)={int((df.label == 0).sum())} ({fake_ratio:.1%}) | "
        f"Real(1)={int((df.label == 1).sum())} ({real_ratio:.1%}) | "
        f"{df.group.nunique()} nhóm"
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    return df


def _extract_single_doc_style(text: str) -> list[float]:
    """Trích xuất 9 đặc trưng phong cách cho một văn bản đơn lẻ."""
    safe_chars = max(len(text), 1)
    words = WORD_PATTERN.findall(text)
    n_words = len(words)
    safe_words = max(n_words, 1)
    n_sents = max(len(SENT_PATTERN.findall(text)), 1)
    sent_lengths = [len(WORD_PATTERN.findall(s)) for s in SENT_PATTERN.split(text) if s.strip()] or [0]

    # Ánh xạ rõ ràng tên đặc trưng -> giá trị để tránh lệch cột với STYLE_COLS
    features = {
        "n_chars": len(text),
        "n_sents": n_sents,
        "digit_ratio": sum(c.isdigit() for c in text) / safe_chars,
        "avg_word_len": sum(len(w) for w in words) / safe_words,
        "words_per_sent": n_words / n_sents,
        "type_token_ratio": len({w.lower() for w in words}) / safe_words,
        "sent_len_std": float(np.std(sent_lengths)),
        "comma_ratio": text.count(",") / safe_chars,
        "long_word_ratio": sum(len(w) >= 7 for w in words) / safe_words,
    }
    return [features[col] for col in STYLE_COLS]


def style_features(texts: Iterable[str]) -> np.ndarray:
    """Chuyển danh sách văn bản thành ma trận đặc trưng phong cách (N x 9)."""
    rows = [_extract_single_doc_style(text) for text in texts]
    return np.asarray(rows, dtype=np.float32)


def get_style(df: pd.DataFrame) -> np.ndarray:
    """Lấy đặc trưng phong cách từ cache hoặc tính mới nếu chưa có."""
    cache_file = CACHE / "style_v2.npy"
    if cache_file.exists() and np.load(cache_file, mmap_mode="r").shape == (len(df), len(STYLE_COLS)):
        return np.load(cache_file)

    X_style = style_features(df["text"].tolist())
    np.save(cache_file, X_style)
    return X_style


def fit_tfidf_svd(train_texts, test_texts, seed: int):
    """Fit TF-IDF và SVD chỉ trên tập train, sau đó biến đổi tập test."""
    # Bước 1: TF-IDF (Ma trận thưa 30.000 chiều)
    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(**TFIDF_KW)
    tfidf_train = vectorizer.fit_transform(train_texts)
    tfidf_test = vectorizer.transform(test_texts)
    tfidf_seconds = time.perf_counter() - t0

    # Bước 2: TruncatedSVD (Nén xuống 200 chiều)
    t1 = time.perf_counter()
    svd = TruncatedSVD(n_components=SVD_DIM, random_state=seed)
    svd_train = svd.fit_transform(tfidf_train).astype(np.float32)
    svd_test = svd.transform(tfidf_test).astype(np.float32)
    svd_seconds = time.perf_counter() - t1

    return tfidf_train, tfidf_test, svd_train, svd_test, tfidf_seconds, svd_seconds


def per_doc_seconds() -> dict[str, float]:
    """Đo chi phí thời gian trung bình để trích xuất đặc trưng phong cách cho 1 văn bản."""
    cache_file = CACHE / "per_doc_seconds.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    sample_df = load_data().sample(1500, random_state=0)
    t0 = time.perf_counter()
    style_features(sample_df["text"].tolist())

    benchmark = {"style": (time.perf_counter() - t0) / len(sample_df)}
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)
    return benchmark
