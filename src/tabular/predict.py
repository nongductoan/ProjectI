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


def prepare(text: str) -> str:
    """Bài đủ dài thì bỏ câu đầu và lấy N_WORDS từ kế tiếp (như lúc train); bài ngắn thì giữ nguyên."""
    t = normalize(scrub(clean_en(text)))
    s = SENT.split(t)
    rest = " ".join(s[1:]).split() if len(s) > 1 else []
    words = rest if len(rest) >= N_WORDS else t.split()
    return " ".join(words[:N_WORDS])


@lru_cache(maxsize=None)
def _load(name):
    return joblib.load(MODEL_DIR / f"B_{name}.joblib")


def _table(bundle, t):
    return np.hstack([style_features([t]), bundle["svd"].transform(bundle["vec"].transform([t]))])


def predict_logreg(t):
    return float(_load("logreg").predict_proba([t])[0, 1])


def predict_xgb(t):
    b = _load("xgb")
    b["model"].set_params(device="cpu")   # model train trên GPU, dự đoán 1 bài thì chạy CPU cho gọn
    return float(b["model"].predict_proba(_table(b, t))[0, 1])


def predict_tabm(t):
    import torch
    from tabm import TabM
    b = _load("tabm")
    net = TabM.make(n_num_features=b["n_features"], d_out=1)
    net.load_state_dict(b["state_dict"]); net.eval()
    x = torch.tensor(b["qt"].transform(_table(b, t)), dtype=torch.float32)
    with torch.no_grad():   # sigmoid từng thành viên rồi mới trung bình
        return float(torch.sigmoid(net(x).squeeze(-1)).mean())


def explain_logreg(t: str, k: int = 10) -> list:
    """Những từ ảnh hưởng nhiều nhất tới quyết định của Logistic Regression cho văn bản đã xử lý `t`.
    Đóng góp = giá trị TF-IDF của từ trong bài x trọng số của từ trong mô hình.
    Dương: kéo bài về phía Real; âm: kéo về phía Fake."""
    pipe = _load("logreg")
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([t])
    vocab = vec.get_feature_names_out()
    contrib = [(vocab[j], float(v * clf.coef_[0][j])) for j, v in zip(x.indices, x.data)]
    return sorted(contrib, key=lambda c: abs(c[1]), reverse=True)[:k]


def predict_all(text: str) -> dict:
    t = prepare(text)
    probs = {"Logistic Regression": predict_logreg(t), "XGBoost": predict_xgb(t), "TabM": predict_tabm(t)}
    return {k: {"label": LABEL_NAMES[int(p >= 0.5)], "prob_real": round(p, 4)} for k, p in probs.items()}


if __name__ == "__main__":
    sample = " ".join(sys.argv[1:]) or (
        "The Senate voted 51-49 to approve the tax bill, sending the legislation to the House of Representatives "
        "for a final vote next week, officials said. Lawmakers from both parties spent months negotiating the "
        "details, and the White House said the president would sign it as soon as it reaches his desk.")
    for k, v in predict_all(sample).items():
        print(f"{k:20s} {v['label']:4s} P(Real)={v['prob_real']}")
