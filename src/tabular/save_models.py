"""Huấn luyện lần cuối rồi LƯU cả 3 mô hình để dự đoán mà không cần train lại.

Chạy:  python -m src.tabular.save_models          (dùng đúng lần chia của seed 0, cần GPU, vài phút)
Mỗi file gồm cả TF-IDF (+ SVD, + QuantileTransformer cho TabM) đã fit trên train:
  models/B_logreg.joblib   models/B_xgb.joblib   models/B_tabm.joblib
Ngoài ra ghi vào reports/tabular/: saved_models_test.csv (kết quả trên tập test của seed 0, để kiểm tra),
importance_xgb_style_svd.csv (độ quan trọng cột của XGBoost) và top_words_logreg.csv (từ nổi bật của LR).
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import BASELINE_PARAMS, MODEL_DIR, REPORT_DIR
from src.tabular import features as F
from src.tabular import models as M
from src.tabular.run import metrics, split

SEED = 0


def main():
    df = F.load_data()
    style, y, texts, groups = F.get_style(df), df["label"].values, df["text"].values, df["group"].values
    idx_tr, idx_te = split(y, SEED, groups)
    ytr, yte = y[idx_tr], y[idx_te]
    MODEL_DIR.mkdir(exist_ok=True)
    out_dir = REPORT_DIR / "tabular"
    out_dir.mkdir(parents=True, exist_ok=True)

    vec = TfidfVectorizer(**F.TFIDF_KW)
    Ttr, Tte = vec.fit_transform(texts[idx_tr]), None
    Tte = vec.transform(texts[idx_te])
    rows = []

    # 1. Logistic Regression + TF-IDF
    lr = LogisticRegression(C=BASELINE_PARAMS["logreg_c"], max_iter=1000).fit(Ttr, ytr)
    joblib.dump(Pipeline([("tfidf", vec), ("clf", lr)]), MODEL_DIR / "B_logreg.joblib")
    rows.append(dict(model="Logistic Regression", **metrics(yte, lr.predict_proba(Tte)[:, 1])))
    vocab, coef = vec.get_feature_names_out(), lr.coef_[0]
    o = coef.argsort()
    pd.DataFrame({"fake_word": vocab[o[:40]], "fake_weight": coef[o[:40]].round(3),
                  "real_word": vocab[o[::-1][:40]], "real_weight": coef[o[::-1][:40]].round(3)}
                 ).to_csv(out_dir / "top_words_logreg.csv", index=False)

    # 2-3. Bảng [phong cách | SVD] cho XGBoost và TabM
    svd = TruncatedSVD(n_components=F.SVD_DIM, random_state=SEED).fit(Ttr)
    Xtr = np.hstack([style[idx_tr], svd.transform(Ttr).astype(np.float32)])
    Xte = np.hstack([style[idx_te], svd.transform(Tte).astype(np.float32)])

    p, fit, _, _, xgb = M.run_xgboost(Xtr, ytr, Xte, SEED, return_model=True)
    joblib.dump({"vec": vec, "svd": svd, "model": xgb}, MODEL_DIR / "B_xgb.joblib")
    rows.append(dict(model="XGBoost", fit_s=round(fit, 1), **metrics(yte, p)))

    p, fit, _, note, (net, qt) = M.run_tabm(Xtr, ytr, Xte, SEED, return_model=True)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    joblib.dump({"vec": vec, "svd": svd, "qt": qt, "state_dict": state, "n_features": Xtr.shape[1]},
                MODEL_DIR / "B_tabm.joblib")
    rows.append(dict(model="TabM", fit_s=round(fit, 1), note=note, **metrics(yte, p)))

    gain = xgb.get_booster().get_score(importance_type="gain")
    names = F.STYLE_COLS + [f"svd_{i}" for i in range(F.SVD_DIM)]
    imp = pd.DataFrame({"feature": names, "gain": [gain.get(f"f{i}", 0.0) for i in range(len(names))]})
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp.sort_values("gain", ascending=False).to_csv(out_dir / "importance_xgb_style_svd.csv", index=False)
    print(f"Importance: khối phong cách chiếm {imp[imp.feature.isin(F.STYLE_COLS)].gain_share.sum():.1%}")

    out = pd.DataFrame(rows)
    out.round(4).to_csv(out_dir / "saved_models_test.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
