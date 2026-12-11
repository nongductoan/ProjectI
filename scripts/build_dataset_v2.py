"""Dựng bộ dữ liệu v2: loại các "đường tắt" (dấu vết nguồn tin) để mô hình buộc phải học từ nội dung.

Chạy:  python scripts/build_dataset_v2.py        (khoảng 10 phút)
Đầu vào : data/clean/en_misinfo_clean.csv   (đã qua clean_data.py: bỏ trùng, ký tự lạ, tên hãng tin dạng thẻ...)
Đầu ra  : data/clean_v2/en_v2.csv            (cột: text, label, group, topic)

Các bước (thứ tự rất quan trọng):
  1. Xoá HẲN (không đổi tên) tên báo, ngày trong tuần, tháng, năm, thực thể HTML, @ và #.
  2. Chuẩn hoá dấu câu: chữ thường, ! và ? thành dấu chấm, chỉ giữ chữ, số, dấu chấm và dấu phẩy.
     Lý do: tin giả của bộ ISOT bị lọc hết ký tự ngoài ASCII khi thu thập nên mất ngoặc kép; không khôi phục
     được, cách duy nhất là bỏ ngoặc kép (và các dấu chênh lệch khác) ở cả hai lớp.
  3. Bỏ câu đầu (dateline, câu mở đầu kiểu hãng tin) rồi lấy đúng N_WORDS từ kế tiếp:
     cắt luôn phần đuôi/chân trang và làm mọi bài dài bằng nhau.
  4. Cân bằng chủ đề: gom bài thành K_TOPICS cụm; trong mỗi cụm lấy số bài Fake bằng số bài Real.
     Nhờ đó từ vựng chủ đề (tin thế giới, bầu cử...) không còn đoán được nhãn.
  5. Gom bài gần trùng (cosine > DUP_COS) thành nhóm để chia train/test THEO NHÓM.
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

SRC = ROOT / "data" / "clean" / "en_misinfo_clean.csv"
OUT = ROOT / "data" / "clean_v2" / "en_v2.csv"
N_WORDS, K_TOPICS, MIN_PER_CLASS, DUP_COS, SEED = 200, 40, 40, 0.6, 0

HTML = re.compile(r"&\s*(nbsp|amp|quot|lt|gt|#\d+)\s*;", re.I)
HANDLE = re.compile(r"[@#]\s*\w+")
LEAD_ON = re.compile(r"\b(on|last|next|this|every|each)\s+(?=(?:monday|tuesday|wednesday|thursday|friday|"
                     r"saturday|sunday)s?\b)", re.I)
SENT = re.compile(r"(?<=[.!?])\s+")


def scrub(t: str) -> str:
    """Bước 1: xoá chi tiết cho phép đoán nguồn và thời điểm."""
    t = HANDLE.sub(" ", HTML.sub(" ", t))
    t = LEAD_ON.sub(" ", t)
    for rx in (MEDIA_UPPER, MEDIA_RE, WEEKDAY_RE, MAY_MARCH_RE, MONTH_RE, YEAR_RE):
        t = rx.sub(" ", t)
    return t


def normalize(t: str) -> str:
    """Bước 2: chỉ còn chữ thường, số, dấu chấm và dấu phẩy; dấu câu dính vào từ đứng trước."""
    t = re.sub(r"[!?]+", ".", t.lower())
    t = re.sub(r"[^a-z0-9.,\s]", " ", t)
    return " ".join(re.sub(r"\s*([.,])\s*(?:[.,]\s*)*", r"\1 ", t).split())


def window(t: str):
    """Bước 3: bỏ câu đầu, lấy N_WORDS từ kế tiếp; None nếu bài không đủ dài."""
    s = SENT.split(t)
    w = " ".join(s[1:] if len(s) > 1 else s).split()
    return " ".join(w[:N_WORDS]) if len(w) >= N_WORDS else None


def main():
    global N_WORDS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=N_WORDS, help="số từ mỗi bài (mặc định 200)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    N_WORDS, OUT = a.words, a.out
    df = pd.read_csv(SRC).dropna(subset=["text"])
    print(f"Đầu vào: {len(df)} bài {df.label.value_counts().to_dict()}", flush=True)
    df["text"] = [window(normalize(scrub(t))) for t in df.text]
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    print(f"Sau bước 1-3 (cửa sổ {N_WORDS} từ): {len(df)} bài {df.label.value_counts().to_dict()}", flush=True)

    # Bước 4: cân bằng chủ đề (phân cụm không dùng nhãn)
    vec = TfidfVectorizer(stop_words="english", min_df=10, max_features=30000, sublinear_tf=True)
    X = vec.fit_transform(df.text)
    Z = TruncatedSVD(100, random_state=SEED).fit_transform(X)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    df["topic"] = MiniBatchKMeans(K_TOPICS, random_state=SEED, n_init=5, batch_size=4096).fit_predict(Z)
    rng, keep, dropped = np.random.RandomState(SEED), [], []
    for c, g in df.groupby("topic"):
        n0, n1 = int((g.label == 0).sum()), int((g.label == 1).sum())
        if min(n0, n1) < MIN_PER_CLASS:
            dropped.append((int(c), n0, n1)); continue
        for lab in (0, 1):
            keep += list(rng.choice(g.index[g.label == lab], min(n0, n1), replace=False))
    df = df.loc[sorted(keep)].reset_index(drop=True)
    print(f"Sau cân bằng chủ đề: {len(df)} bài {df.label.value_counts().to_dict()} | cụm bị loại (cụm, Fake, Real): {dropped}",
          flush=True)

    # Bước 5: nhóm bài gần trùng
    T = TfidfVectorizer(stop_words="english", min_df=3, sublinear_tf=True).fit_transform(df.text)
    n, rows, cols = T.shape[0], [], []
    for i in range(0, n, 2000):
        S = (T[i:i + 2000] @ T.T).toarray()
        S[np.arange(S.shape[0]), np.arange(i, i + S.shape[0])] = 0
        r, c = np.where(S > DUP_COS)
        rows += list(r + i); cols += list(c)
    df["group"] = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)),
                                       directed=False)[1]
    print(f"{df.group.nunique()} nhóm cho {n} bài ({n - df.group.nunique()} bài là bản gần trùng)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df[["text", "label", "group", "topic"]].to_csv(OUT, index=False)
    print(f"Đã ghi {OUT}")


if __name__ == "__main__":
    main()
