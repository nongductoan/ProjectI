"""Dự đoán một bài báo tiếng Anh bằng cả 3 mô hình đã lưu.

    python -m src.tabular.predict "The Senate voted 51-49 to approve the tax bill ..."

Văn bản được xử lý giống hệt lúc dựng bộ dữ liệu v2 (làm sạch, xoá tên báo/ngày tháng, chỉ giữ chữ thường,
số, dấu chấm và phẩy). Lưu ý: mô hình học trên đoạn 200 từ, nên bài ngắn hơn nhiều sẽ kém tin cậy.
Trả về xác suất là tin THẬT (lớp 1).
"""
import sys
from functools import lru_cache

import joblib
import numpy as np

from src.config import LABEL_NAMES, MODEL_DIR, ROOT
from src.tabular.features import style_features

sys.path.insert(0, str(ROOT / "scripts"))
from build_dataset_v2 import N_WORDS, SENT, normalize, scrub  # noqa: E402
from clean_data import clean_en  # noqa: E402

DEFAULT_SAMPLE = (
    "The Senate voted 51-49 to approve the tax bill, sending the legislation to the House of Representatives "
    "for a final vote next week, officials said. Lawmakers from both parties spent months negotiating the "
    "details, and the White House said the president would sign it as soon as it reaches his desk."
)


def prepare(text: str) -> str:
    """Bài đủ dài thì bỏ câu đầu và lấy N_WORDS từ kế tiếp (như lúc train); bài ngắn thì giữ nguyên."""
    normalized = normalize(scrub(clean_en(text)))
    sentences = SENT.split(normalized)
    after_first = " ".join(sentences[1:]).split() if len(sentences) > 1 else []
    words = after_first if len(after_first) >= N_WORDS else normalized.split()
    return " ".join(words[:N_WORDS])


@lru_cache(maxsize=None)
def _load(name: str):
    return joblib.load(MODEL_DIR / f"B_{name}.joblib")


def _feature_table(bundle: dict, text: str) -> np.ndarray:
    """Bảng [phong cách | SVD] của một bài, dùng cho XGBoost và TabM."""
    svd = bundle["svd"].transform(bundle["vec"].transform([text]))
    return np.hstack([style_features([text]), svd])


def predict_logreg(text: str) -> float:
    return float(_load("logreg").predict_proba([text])[0, 1])


def predict_xgb(text: str) -> float:
    bundle = _load("xgb")
    bundle["model"].set_params(device="cpu")   # model train trên GPU, dự đoán 1 bài thì chạy CPU cho gọn
    return float(bundle["model"].predict_proba(_feature_table(bundle, text))[0, 1])


def predict_tabm(text: str) -> float:
    import torch
    from tabm import TabM

    bundle = _load("tabm")
    net = TabM.make(n_num_features=bundle["n_features"], d_out=1)
    net.load_state_dict(bundle["state_dict"])
    net.eval()
    x = torch.tensor(bundle["qt"].transform(_feature_table(bundle, text)), dtype=torch.float32)
    with torch.no_grad():   # sigmoid từng thành viên rồi mới trung bình
        return float(torch.sigmoid(net(x).squeeze(-1)).mean())


def explain_logreg(text: str, k: int = 10) -> list[tuple[str, float]]:
    """Những từ ảnh hưởng nhiều nhất tới quyết định của Logistic Regression cho văn bản đã xử lý `text`.
    Đóng góp = giá trị TF-IDF của từ trong bài x trọng số của từ trong mô hình.
    Dương: kéo bài về phía Real; âm: kéo về phía Fake."""
    pipeline = _load("logreg")
    vectorizer, classifier = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    x = vectorizer.transform([text])
    vocab = vectorizer.get_feature_names_out()
    contributions = [(vocab[j], float(value * classifier.coef_[0][j])) for j, value in zip(x.indices, x.data)]
    return sorted(contributions, key=lambda item: abs(item[1]), reverse=True)[:k]


def predict_all(text: str) -> dict[str, dict]:
    prepared = prepare(text)
    probs = {
        "Logistic Regression": predict_logreg(prepared),
        "XGBoost": predict_xgb(prepared),
        "TabM": predict_tabm(prepared),
    }
    return {name: {"label": LABEL_NAMES[int(p >= 0.5)], "prob_real": round(p, 4)} for name, p in probs.items()}


if __name__ == "__main__":
    sample = " ".join(sys.argv[1:]) or DEFAULT_SAMPLE
    for name, result in predict_all(sample).items():
        print(f"{name:20s} {result['label']:4s} P(Real)={result['prob_real']}")
