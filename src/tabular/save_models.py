"""Huấn luyện lần cuối rồi LƯU cả 3 mô hình để dự đoán mà không cần train lại.

Chạy:  python -m src.tabular.save_models          (dùng đúng lần chia của seed 0, vài phút; dùng GPU nếu có)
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
TOP_WORDS = 40
OUT_DIR = REPORT_DIR / "tabular"


def save_logreg(vectorizer, tfidf_train, tfidf_test, y_train, y_test) -> dict:
    """Huấn luyện Logistic Regression, lưu cả pipeline và bảng từ nổi bật của hai lớp."""
    logreg = LogisticRegression(C=BASELINE_PARAMS["logreg_c"], max_iter=1000).fit(tfidf_train, y_train)
    joblib.dump(Pipeline([("tfidf", vectorizer), ("clf", logreg)]), MODEL_DIR / "B_logreg.joblib")

    vocab, coef = vectorizer.get_feature_names_out(), logreg.coef_[0]
    order = coef.argsort()
    fake_idx, real_idx = order[:TOP_WORDS], order[::-1][:TOP_WORDS]
    pd.DataFrame({
        "fake_word": vocab[fake_idx], "fake_weight": coef[fake_idx].round(3),
        "real_word": vocab[real_idx], "real_weight": coef[real_idx].round(3),
    }).to_csv(OUT_DIR / "top_words_logreg.csv", index=False)

    return {"model": "Logistic Regression", **metrics(y_test, logreg.predict_proba(tfidf_test)[:, 1])}


def save_xgboost(vectorizer, svd, X_train, X_test, y_train, y_test):
    probs, fit_s, _, _, model = M.run_xgboost(X_train, y_train, X_test, SEED, return_model=True)
    joblib.dump({"vec": vectorizer, "svd": svd, "model": model}, MODEL_DIR / "B_xgb.joblib")
    return {"model": "XGBoost", "fit_s": round(fit_s, 1), **metrics(y_test, probs)}, model


def save_tabm(vectorizer, svd, X_train, X_test, y_train, y_test) -> dict:
    probs, fit_s, _, note, (net, scaler) = M.run_tabm(X_train, y_train, X_test, SEED, return_model=True)
    state_dict = {name: tensor.cpu() for name, tensor in net.state_dict().items()}
    joblib.dump(
        {"vec": vectorizer, "svd": svd, "qt": scaler, "state_dict": state_dict, "n_features": X_train.shape[1]},
        MODEL_DIR / "B_tabm.joblib",
    )
    return {"model": "TabM", "fit_s": round(fit_s, 1), "note": note, **metrics(y_test, probs)}


def save_importance(xgb_model) -> None:
    """Độ quan trọng (gain) của từng cột trong XGBoost, và phần của khối đặc trưng phong cách."""
    gain = xgb_model.get_booster().get_score(importance_type="gain")
    names = F.STYLE_COLS + [f"svd_{i}" for i in range(F.SVD_DIM)]
    importance = pd.DataFrame({
        "feature": names,
        "gain": [gain.get(f"f{i}", 0.0) for i in range(len(names))],
    })
    importance["gain_share"] = importance["gain"] / importance["gain"].sum()
    importance.sort_values("gain", ascending=False).to_csv(OUT_DIR / "importance_xgb_style_svd.csv", index=False)

    style_share = importance[importance.feature.isin(F.STYLE_COLS)].gain_share.sum()
    print(f"Importance: khối phong cách chiếm {style_share:.1%}")


def main() -> None:
    df = F.load_data()
    style, labels = F.get_style(df), df["label"].values
    texts, groups = df["text"].values, df["group"].values
    idx_train, idx_test = split(labels, SEED, groups)
    y_train, y_test = labels[idx_train], labels[idx_test]
    MODEL_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vectorizer = TfidfVectorizer(**F.TFIDF_KW)
    tfidf_train = vectorizer.fit_transform(texts[idx_train])
    tfidf_test = vectorizer.transform(texts[idx_test])
    results = [save_logreg(vectorizer, tfidf_train, tfidf_test, y_train, y_test)]

    # Bảng [phong cách | SVD] cho XGBoost và TabM
    svd = TruncatedSVD(n_components=F.SVD_DIM, random_state=SEED).fit(tfidf_train)
    X_train = np.hstack([style[idx_train], svd.transform(tfidf_train).astype(np.float32)])
    X_test = np.hstack([style[idx_test], svd.transform(tfidf_test).astype(np.float32)])

    xgb_result, xgb_model = save_xgboost(vectorizer, svd, X_train, X_test, y_train, y_test)
    results.append(xgb_result)
    results.append(save_tabm(vectorizer, svd, X_train, X_test, y_train, y_test))
    save_importance(xgb_model)

    table = pd.DataFrame(results).round(4)
    table.to_csv(OUT_DIR / "saved_models_test.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
