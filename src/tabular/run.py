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

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

from src.config import BASELINE_PARAMS, REPORT_DIR
from src.tabular import features as F
from src.tabular import models as M

OUT = REPORT_DIR / "tabular"
SVD_ONLY, STYLE_SVD = "SVD", "phong cách+SVD"


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    # "fake" là lớp 0 nên tính precision/recall/F1 với pos_label=0
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, pos_label=0, average="binary",
                                                    zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision_fake=pr, recall_fake=rc, f1_fake=f1,
                f1_macro=f1_score(y, pred, average="macro"))


def split(y, seed, groups):
    """Một lần chia ~80/20 phân tầng THEO NHÓM: các bài gần trùng luôn nằm cùng một phía.
    Dùng chung cho mọi mô hình (và cho save_models.py)."""
    sk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return next(sk.split(np.zeros(len(y)), y, groups))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true", help="chỉ lấy 6000 mẫu để chạy thử")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs_csv = OUT / ("runs_quick.csv" if args.quick else "runs.csv")
    done = pd.read_csv(runs_csv) if runs_csv.exists() else pd.DataFrame()
    rows = done.to_dict("records")

    df = F.load_data()
    style = F.get_style(df)
    y_all, texts, groups = df["label"].values, df["text"].values, df["group"].values
    if args.quick:
        keep = np.random.RandomState(0).choice(len(df), 6000, replace=False)
        texts, y_all, style, groups = texts[keep], y_all[keep], style[keep], groups[keep]
    pd_s = F.per_doc_seconds()

    def have(seed, model, feats):
        return len(done) and ((done.seed == seed) & (done.model == model) & (done.features == feats)).any()

    def record(seed, model, feats, p, yte, fit, pred, note, feat_s):
        # feat_s = thời gian tạo đặc trưng (train + test), total_s = feat_s + fit
        r = dict(seed=seed, model=model, features=feats, feat_s=round(feat_s, 1), fit_s=round(fit, 1),
                 total_s=round(feat_s + fit, 1), predict_s=round(pred, 2), note=note, **metrics(yte, p))
        rows.append(r)
        pd.DataFrame(rows).to_csv(runs_csv, index=False)
        print(f"  [{seed}] {model:20s} {feats:15s} acc={r['accuracy']:.4f} F1fake={r['f1_fake']:.4f} "
              f"fit={fit:.0f}s {note}", flush=True)

    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        idx_tr, idx_te = split(y_all, seed, groups)
        ytr, yte = y_all[idx_tr], y_all[idx_te]
        Ttr, Tte, Str, Ste, t_tfidf, t_svd = F.fit_tfidf_svd(texts[idx_tr], texts[idx_te], seed)
        print(f"  train {len(idx_tr)} / test {len(idx_te)} | TF-IDF {t_tfidf:.0f}s + SVD {t_svd:.0f}s", flush=True)
        t_style = pd_s["style"] * len(y_all)                    # ước lượng cho train + test

        if not have(seed, "Logistic Regression", "TF-IDF (thưa)"):
            t0 = time.time()
            m = LogisticRegression(C=BASELINE_PARAMS["logreg_c"], max_iter=1000).fit(Ttr, ytr)
            record(seed, "Logistic Regression", "TF-IDF (thưa)", m.predict_proba(Tte)[:, 1], yte,
                   time.time() - t0, 0, "", t_tfidf)

        tables = {SVD_ONLY: (Str, Ste, t_tfidf + t_svd),
                  STYLE_SVD: (np.hstack([style[idx_tr], Str]), np.hstack([style[idx_te], Ste]),
                              t_style + t_tfidf + t_svd)}
        for feats, (Xtr, Xte, feat_s) in tables.items():
            for name, fn in [("XGBoost", M.run_xgboost), ("TabM", M.run_tabm)]:
                if have(seed, name, feats):
                    continue
                p, fit, pred, note = fn(Xtr, ytr, Xte, seed)
                record(seed, name, feats, p, yte, fit, pred, note, feat_s)
    summarize(pd.DataFrame(rows), OUT / ("summary_quick.csv" if args.quick else "summary.csv"))


def summarize(r, path):
    g = r.groupby(["model", "features"])
    cols = ["accuracy", "precision_fake", "recall_fake", "f1_fake", "f1_macro"]
    s = g[cols].agg(["mean", "std"]).round(4)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    for c in ("feat_s", "fit_s", "total_s"):
        s[c] = g[c].mean().round(1)
    s["predict_s"] = g["predict_s"].mean().round(2)
    s["n_seeds"] = g.size()
    s = s.reset_index()
    s.to_csv(path, index=False, encoding="utf-8-sig")
    print("\n" + s[["model", "features", "accuracy_mean", "f1_fake_mean", "f1_fake_std", "f1_macro_mean",
                    "total_s", "n_seeds"]].to_string(index=False))


if __name__ == "__main__":
    main()
