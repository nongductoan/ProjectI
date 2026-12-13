"""Dựng bộ dữ liệu v2 từ data/clean/en_misinfo_clean.csv (đầu ra của clean_data.py).

Chạy:  python scripts/build_dataset_v2.py
Các bước:
  1-3. Xoá chi tiết đoán nguồn và thời điểm, chuẩn hoá chữ, bỏ câu đầu rồi lấy đúng N_WORDS từ.
  4.   Chia bài thành K_TOPICS cụm chủ đề (K-Means, không dùng nhãn), mỗi cụm lấy số bài giả bằng số bài thật.
  5.   Gom các bài gần trùng (cosine TF-IDF > DUP_COS) vào cùng một `group` để không bị chia sang hai phía train/test.
Đầu ra: data/clean_v2/en_v2.csv (cột text, label, group, topic).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.masking import (MAY_MARCH_RE, MEDIA_RE, MEDIA_UPPER, MONTH_RE, WEEKDAY_RE,  # noqa: E402
                         YEAR_RE)

SRC_PATH = ROOT / "data" / "clean" / "en_misinfo_clean.csv"
OUT_PATH = ROOT / "data" / "clean_v2" / "en_v2.csv"

N_WORDS = 200          # số từ mỗi bài
K_TOPICS = 40          # số cụm chủ đề
MIN_PER_CLASS = 40     # cụm có ít hơn ngần này bài ở một lớp thì bị loại
DUP_COS = 0.6          # ngưỡng cosine để coi hai bài là gần trùng
SEED = 0
TOPIC_SVD_DIM = 100    # chỉ dùng để chia cụm chủ đề, khác với SVD 200 chiều của đặc trưng mô hình
SIMILARITY_CHUNK = 2000

HTML_ENTITY = re.compile(r"&\s*(nbsp|amp|quot|lt|gt|#\d+)\s*;", re.I)
HANDLE = re.compile(r"[@#]\s*\w+")
LEAD_ON = re.compile(r"\b(on|last|next|this|every|each)\s+(?=(?:monday|tuesday|wednesday|thursday|friday|"
                     r"saturday|sunday)s?\b)", re.I)
SENT = re.compile(r"(?<=[.!?])\s+")


def scrub(text: str) -> str:
    """Xoá chi tiết cho phép đoán nguồn và thời điểm."""
    text = HANDLE.sub(" ", HTML_ENTITY.sub(" ", text))
    text = LEAD_ON.sub(" ", text)
    for pattern in (MEDIA_UPPER, MEDIA_RE, WEEKDAY_RE, MAY_MARCH_RE, MONTH_RE, YEAR_RE):
        text = pattern.sub(" ", text)
    return text


def normalize(text: str) -> str:
    """Chỉ còn chữ thường, số, dấu chấm và dấu phẩy; dấu câu dính vào từ đứng trước."""
    text = re.sub(r"[!?]+", ".", text.lower())
    text = re.sub(r"[^a-z0-9.,\s]", " ", text)
    return " ".join(re.sub(r"\s*([.,])\s*(?:[.,]\s*)*", r"\1 ", text).split())


def window(text: str, n_words: int = N_WORDS):
    """Bỏ câu đầu, lấy n_words từ kế tiếp; None nếu bài không đủ dài."""
    sentences = SENT.split(text)
    words = " ".join(sentences[1:] if len(sentences) > 1 else sentences).split()
    return " ".join(words[:n_words]) if len(words) >= n_words else None


def label_counts(df: pd.DataFrame) -> dict:
    return df.label.value_counts().to_dict()


def assign_topics(texts: pd.Series) -> np.ndarray:
    """Phân bài thành K_TOPICS cụm theo nội dung (TF-IDF, SVD, K-Means), không dùng nhãn."""
    tfidf = TfidfVectorizer(stop_words="english", min_df=10, max_features=30000, sublinear_tf=True)
    reduced = TruncatedSVD(TOPIC_SVD_DIM, random_state=SEED).fit_transform(tfidf.fit_transform(texts))
    reduced /= np.linalg.norm(reduced, axis=1, keepdims=True) + 1e-9
    kmeans = MiniBatchKMeans(K_TOPICS, random_state=SEED, n_init=5, batch_size=4096)
    return kmeans.fit_predict(reduced)


def balance_by_topic(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Trong mỗi cụm lấy số bài giả bằng số bài thật; bỏ cụm có một lớp quá ít bài."""
    rng = np.random.RandomState(SEED)
    keep, dropped = [], []
    for topic, group in df.groupby("topic"):
        n_fake, n_real = int((group.label == 0).sum()), int((group.label == 1).sum())
        if min(n_fake, n_real) < MIN_PER_CLASS:
            dropped.append((int(topic), n_fake, n_real))
            continue
        for label in (0, 1):
            keep += list(rng.choice(group.index[group.label == label], min(n_fake, n_real), replace=False))
    return df.loc[sorted(keep)].reset_index(drop=True), dropped


def assign_duplicate_groups(texts: pd.Series) -> np.ndarray:
    """Gom các bài có cosine TF-IDF > DUP_COS vào cùng một nhóm (thành phần liên thông)."""
    tfidf = TfidfVectorizer(stop_words="english", min_df=3, sublinear_tf=True).fit_transform(texts)
    n = tfidf.shape[0]
    rows, cols = [], []
    for start in range(0, n, SIMILARITY_CHUNK):
        similarity = (tfidf[start:start + SIMILARITY_CHUNK] @ tfidf.T).toarray()
        similarity[np.arange(similarity.shape[0]), np.arange(start, start + similarity.shape[0])] = 0
        r, c = np.where(similarity > DUP_COS)
        rows += list(r + start)
        cols += list(c)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--words", type=int, default=N_WORDS, help="số từ mỗi bài (mặc định 200)")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(SRC_PATH).dropna(subset=["text"])
    print(f"Đầu vào: {len(df)} bài {label_counts(df)}", flush=True)

    df["text"] = [window(normalize(scrub(t)), args.words) for t in df.text]
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    print(f"Sau bước 1-3 (cửa sổ {args.words} từ): {len(df)} bài {label_counts(df)}", flush=True)

    df["topic"] = assign_topics(df.text)
    df, dropped = balance_by_topic(df)
    print(f"Sau cân bằng chủ đề: {len(df)} bài {label_counts(df)} | "
          f"cụm bị loại (cụm, Fake, Real): {dropped}", flush=True)

    df["group"] = assign_duplicate_groups(df.text)
    n_groups = df.group.nunique()
    print(f"{n_groups} nhóm cho {len(df)} bài ({len(df) - n_groups} bài là bản gần trùng)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[["text", "label", "group", "topic"]].to_csv(args.out, index=False)
    print(f"Đã ghi {args.out}")


if __name__ == "__main__":
    main()
