"""Các thí nghiệm bổ sung cho báo cáo (3 seed, cùng cách chia với run.py):
  1. Logistic Regression trên đúng bảng [phong cách | SVD] của XGBoost và TabM, để so sánh cùng đầu vào.
  2. Logistic Regression TF-IDF sau khi xoá các từ tường thuật (said, told, mr...).
  3. Độ hiệu chỉnh xác suất (ECE) của Logistic Regression, có và không dùng Platt scaling (seed 0).
  4. Các bài đoán sai với độ tin cậy cao nhất, và tỉ lệ bài chứa "said" trong từng nhóm đúng/sai (seed 0).

Chạy:  python -m src.tabular.extra
Kết quả ghi vào reports/tabular/extra_*.csv.
"""
import re

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import BASELINE_PARAMS, REPORT_DIR
from src.tabular import features as F
from src.tabular.run import metrics, split

OUT_DIR = REPORT_DIR / "tabular"
SEEDS = (0, 1, 2)
REPORTING_WORDS = ["said", "says", "say", "told", "added", "mr", "ms", "mrs", "according"]
REPORTING_PATTERN = re.compile(r"\b(?:" + "|".join(REPORTING_WORDS) + r")\b")
N_ERROR_EXAMPLES = 12
ERROR_TEXT_CHARS = 600


def ece(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error cho xác suất của nhãn dự đoán."""
    confidence = np.maximum(probs, 1 - probs)
    correct = (probs >= 0.5).astype(int) == y_true
    edges = np.linspace(0.5, 1.0, bins + 1)
    bin_idx = np.clip(np.digitize(confidence, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        in_bin = bin_idx == b
        if in_bin.any():
            total += abs(correct[in_bin].mean() - confidence[in_bin].mean()) * in_bin.mean()
    return total


def logreg_on_feature_table(X_train, X_test, y_train, y_test) -> dict:
    """LR trên bảng 209 cột; chuẩn hoá trước vì LR nhạy với thang đo."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X_train, y_train)
    return metrics(y_test, model.predict_proba(X_test)[:, 1])


def logreg_without_reporting_words(stripped_texts, idx_train, idx_test, y_train, y_test) -> dict:
    """Xoá từ tường thuật ở cả train và test, rồi huấn luyện lại LR trên TF-IDF."""
    vectorizer = TfidfVectorizer(**F.TFIDF_KW)
    tfidf_train = vectorizer.fit_transform(stripped_texts[idx_train])
    tfidf_test = vectorizer.transform(stripped_texts[idx_test])
    model = LogisticRegression(C=BASELINE_PARAMS["logreg_c"], max_iter=1000).fit(tfidf_train, y_train)
    return metrics(y_test, model.predict_proba(tfidf_test)[:, 1])


def calibration_report(tfidf_train, tfidf_test, y_train, y_test) -> np.ndarray:
    """So LR gốc với Platt scaling (CV 5 phần trong train). Trả về xác suất của LR gốc."""
    C = BASELINE_PARAMS["logreg_c"]
    raw = LogisticRegression(C=C, max_iter=1000).fit(tfidf_train, y_train).predict_proba(tfidf_test)[:, 1]
    platt = CalibratedClassifierCV(LogisticRegression(C=C, max_iter=1000), method="sigmoid", cv=5)
    calibrated = platt.fit(tfidf_train, y_train).predict_proba(tfidf_test)[:, 1]

    rows = [
        {
            "model": name,
            "ece": ece(y_test, probs),
            "brier": brier_score_loss(y_test, probs),
            **metrics(y_test, probs),
            "share_conf_gt_99": float((np.maximum(probs, 1 - probs) > 0.99).mean()),
        }
        for name, probs in [("LR gốc", raw), ("LR + Platt", calibrated)]
    ]
    pd.DataFrame(rows).round(4).to_csv(OUT_DIR / "extra_calibration.csv", index=False, encoding="utf-8-sig")
    return raw


def error_analysis(raw_probs, y_test, test_texts) -> None:
    """Lưu các bài sai với độ tin cậy cao nhất và in tỉ lệ bài có từ "said" theo từng nhóm đúng/sai."""
    wrong = np.where((raw_probs >= 0.5).astype(int) != y_test)[0]
    wrong = wrong[np.argsort(-np.abs(raw_probs[wrong] - 0.5))][:N_ERROR_EXAMPLES]
    pd.DataFrame({
        "label": y_test[wrong],
        "p_real": raw_probs[wrong].round(3),
        "text": [test_texts[i][:ERROR_TEXT_CHARS] for i in wrong],
    }).to_csv(OUT_DIR / "extra_errors.csv", index=False, encoding="utf-8-sig")

    has_said = np.array([bool(re.search(r"\bsaid\b", text)) for text in test_texts])
    groups = {
        "tin thật bị báo giả": (y_test == 1) & (raw_probs < 0.5),
        "tin thật đúng": (y_test == 1) & (raw_probs >= 0.5),
        "tin giả lọt": (y_test == 0) & (raw_probs >= 0.5),
        "tin giả đúng": (y_test == 0) & (raw_probs < 0.5),
    }
    print("'said' trong " + " | ".join(f"{name}: {has_said[mask].mean():.2f}" for name, mask in groups.items()))


def main() -> None:
    df = F.load_data()
    style, labels = F.get_style(df), df["label"].values
    texts, groups = df["text"].values, df["group"].values
    stripped_texts = np.array([REPORTING_PATTERN.sub(" ", t) for t in texts])
    rows = []

    for seed in SEEDS:
        idx_train, idx_test = split(labels, seed, groups)
        y_train, y_test = labels[idx_train], labels[idx_test]
        tfidf_train, tfidf_test, svd_train, svd_test, _, _ = F.fit_tfidf_svd(texts[idx_train], texts[idx_test], seed)

        X_train = np.hstack([style[idx_train], svd_train])
        X_test = np.hstack([style[idx_test], svd_test])
        rows.append({"seed": seed, "exp": "LR phong cách+SVD",
                     **logreg_on_feature_table(X_train, X_test, y_train, y_test)})
        rows.append({"seed": seed, "exp": "LR TF-IDF bỏ từ tường thuật",
                     **logreg_without_reporting_words(stripped_texts, idx_train, idx_test, y_train, y_test)})
        print(rows[-2]["f1_fake"], rows[-1]["f1_fake"], flush=True)

        if seed == 0:
            raw_probs = calibration_report(tfidf_train, tfidf_test, y_train, y_test)
            error_analysis(raw_probs, y_test, texts[idx_test])

    results = pd.DataFrame(rows)
    results.round(4).to_csv(OUT_DIR / "extra_runs.csv", index=False, encoding="utf-8-sig")
    summary = results.groupby("exp")[["accuracy", "f1_fake", "f1_macro"]].agg(["mean", "std"]).round(4)
    print(summary.to_string())


if __name__ == "__main__":
    main()
