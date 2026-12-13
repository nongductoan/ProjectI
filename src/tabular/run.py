"""So sánh các mô hình trên bộ dữ liệu v2, 3 seed (0, 1, 2), chia train/test THEO NHÓM bài gần trùng:
  1. Logistic Regression + TF-IDF thưa (baseline)
  2. XGBoost và TabM trên bảng đặc trưng, ở hai phiên bản: chỉ [SVD(TF-IDF) 200 cột] và [phong cách 9 | SVD 200]
Hai phiên bản giúp biết đặc trưng phong cách còn đóng góp gì sau khi đã xoá dấu vết nguồn tin.

Chạy:  python -m src.tabular.run                     (đầy đủ, 3 seed; dùng GPU nếu có, không thì CPU)
       python -m src.tabular.run --seeds 0 --quick   (chạy thử nhanh)
Kết quả ghi dần vào reports/tabular/runs.csv (chạy lại sẽ bỏ qua phần đã xong) và tổng hợp vào summary.csv.
Mọi bước học từ dữ liệu (TF-IDF, SVD, scaler) chỉ fit trên train rồi transform test.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from src.config import BASELINE_PARAMS, REPORT_DIR
from src.tabular import features as F
from src.tabular import models as M

OUT_DIR = REPORT_DIR / "tabular"
DEFAULT_SEEDS = [0, 1, 2]
N_SPLITS = 5                # chia 5 phần, lấy 1 phần làm tập kiểm tra (~20%)
QUICK_SAMPLE_SIZE = 6000

LOGREG = "Logistic Regression"
LOGREG_FEATURES = "TF-IDF (thưa)"
SVD_ONLY = "SVD"
STYLE_SVD = "phong cách+SVD"
SUMMARY_METRICS = ["accuracy", "precision_fake", "recall_fake", "f1_fake", "f1_macro"]


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Các chỉ số đánh giá với tin giả (lớp 0) là lớp dương."""
    pred = (probs >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, pos_label=0, average="binary", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision_fake": precision,
        "recall_fake": recall,
        "f1_fake": f1,
        "f1_macro": f1_score(y_true, pred, average="macro"),
    }


def split(y: np.ndarray, seed: int, groups: np.ndarray):
    """Một lần chia ~80/20 phân tầng THEO NHÓM: các bài gần trùng luôn nằm cùng một phía.
    Dùng chung cho mọi mô hình (và cho save_models.py)."""
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return next(splitter.split(np.zeros(len(y)), y, groups))


class ResultLog:
    """Ghi dần từng kết quả ra CSV và nhớ những lần chạy đã xong để bỏ qua khi chạy lại."""

    def __init__(self, path: Path):
        self.path = path
        self.done = pd.read_csv(path) if path.exists() else pd.DataFrame()
        self.rows = self.done.to_dict("records")

    def has(self, seed: int, model: str, features: str) -> bool:
        if self.done.empty:
            return False
        match = (self.done.seed == seed) & (self.done.model == model) & (self.done.features == features)
        return bool(match.any())

    def add(self, seed, model, features, probs, y_true, fit_s, pred_s, note, feat_s) -> None:
        """feat_s = thời gian tạo đặc trưng (train + test); total_s = feat_s + fit_s."""
        row = {
            "seed": seed, "model": model, "features": features,
            "feat_s": round(feat_s, 1), "fit_s": round(fit_s, 1),
            "total_s": round(feat_s + fit_s, 1), "predict_s": round(pred_s, 2),
            "note": note, **metrics(y_true, probs),
        }
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
        print(f"  [{seed}] {model:20s} {features:15s} acc={row['accuracy']:.4f} "
              f"F1fake={row['f1_fake']:.4f} fit={fit_s:.0f}s {note}", flush=True)


def summarize(runs: pd.DataFrame, path: Path) -> None:
    """Trung bình và độ lệch chuẩn qua các seed, ghi ra summary.csv."""
    grouped = runs.groupby(["model", "features"])
    summary = grouped[SUMMARY_METRICS].agg(["mean", "std"]).round(4)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    for col in ("feat_s", "fit_s", "total_s"):
        summary[col] = grouped[col].mean().round(1)
    summary["predict_s"] = grouped["predict_s"].mean().round(2)
    summary["n_seeds"] = grouped.size()
    summary = summary.reset_index()
    summary.to_csv(path, index=False, encoding="utf-8-sig")

    show_cols = ["model", "features", "accuracy_mean", "f1_fake_mean", "f1_fake_std",
                 "f1_macro_mean", "total_s", "n_seeds"]
    print("\n" + summary[show_cols].to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--quick", action="store_true", help=f"chỉ lấy {QUICK_SAMPLE_SIZE} mẫu để chạy thử")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    log = ResultLog(OUT_DIR / f"runs{suffix}.csv")

    df = F.load_data()
    style = F.get_style(df)
    labels, texts, groups = df["label"].values, df["text"].values, df["group"].values
    if args.quick:
        keep = np.random.RandomState(0).choice(len(df), QUICK_SAMPLE_SIZE, replace=False)
        texts, labels, style, groups = texts[keep], labels[keep], style[keep], groups[keep]
    style_seconds = F.per_doc_seconds()["style"] * len(labels)   # ước lượng cho train + test

    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        idx_train, idx_test = split(labels, seed, groups)
        y_train, y_test = labels[idx_train], labels[idx_test]
        tfidf_train, tfidf_test, svd_train, svd_test, tfidf_s, svd_s = F.fit_tfidf_svd(
            texts[idx_train], texts[idx_test], seed
        )
        print(f"  train {len(idx_train)} / test {len(idx_test)} | TF-IDF {tfidf_s:.0f}s + SVD {svd_s:.0f}s",
              flush=True)

        if not log.has(seed, LOGREG, LOGREG_FEATURES):
            t0 = time.time()
            logreg = LogisticRegression(C=BASELINE_PARAMS["logreg_c"], max_iter=1000).fit(tfidf_train, y_train)
            probs = logreg.predict_proba(tfidf_test)[:, 1]
            log.add(seed, LOGREG, LOGREG_FEATURES, probs, y_test, time.time() - t0, 0, "", tfidf_s)

        # Hai bảng đặc trưng: chỉ SVD, và phong cách + SVD (kèm thời gian tạo đặc trưng của từng bảng)
        tables = {
            SVD_ONLY: (svd_train, svd_test, tfidf_s + svd_s),
            STYLE_SVD: (np.hstack([style[idx_train], svd_train]),
                        np.hstack([style[idx_test], svd_test]),
                        style_seconds + tfidf_s + svd_s),
        }
        for features, (X_train, X_test, feat_s) in tables.items():
            for name, run_model in [("XGBoost", M.run_xgboost), ("TabM", M.run_tabm)]:
                if log.has(seed, name, features):
                    continue
                probs, fit_s, pred_s, note = run_model(X_train, y_train, X_test, seed)
                log.add(seed, name, features, probs, y_test, fit_s, pred_s, note, feat_s)

    summarize(pd.DataFrame(log.rows), OUT_DIR / f"summary{suffix}.csv")


if __name__ == "__main__":
    main()
