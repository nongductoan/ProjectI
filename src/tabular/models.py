"""Hai mô hình bảng: XGBoost và TabM. Mỗi hàm nhận (Xtr, ytr, Xte, seed) và trả về
(xác suất lớp Real của test, giây fit, giây predict, ghi chú)."""
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer


def run_xgboost(Xtr, ytr, Xte, seed, return_model=False):
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.5, tree_method="hist", device="cuda",
                      random_state=seed, eval_metric="logloss")
    t0 = time.time(); m.fit(Xtr, ytr); fit = time.time() - t0
    t0 = time.time(); p = m.predict_proba(Xte)[:, 1]; pred = time.time() - t0
    return (p, fit, pred, "", m) if return_model else (p, fit, pred, "")


def run_tabm(Xtr, ytr, Xte, seed, lr=2e-3, wd=3e-4, batch=256, max_epochs=60, patience=6,
             return_model=False):
    import torch
    import torch.nn.functional as F
    from tabm import TabM
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda")
    t0 = time.time()
    # Tách 10% train làm validation (dừng sớm); scaler fit trên phần train còn lại
    itr, iva = train_test_split(np.arange(len(Xtr)), test_size=0.1, stratify=ytr, random_state=seed)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=200_000,
                             random_state=seed)
    A = torch.tensor(qt.fit_transform(Xtr[itr]), dtype=torch.float32, device=dev)
    V = torch.tensor(qt.transform(Xtr[iva]), dtype=torch.float32, device=dev)
    T = torch.tensor(qt.transform(Xte), dtype=torch.float32, device=dev)
    ya = torch.tensor(ytr[itr], dtype=torch.float32, device=dev)
    yv = torch.tensor(ytr[iva], dtype=torch.float32, device=dev)

    model = TabM.make(n_num_features=Xtr.shape[1], d_out=1).to(dev)
    k = model(A[:2]).shape[1]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def loss_fn(x, y):   # BCE cho từng trong k đầu ra rồi mới lấy trung bình
        logits = model(x).squeeze(-1)                          # (B, k)
        return F.binary_cross_entropy_with_logits(logits, y[:, None].expand(-1, k))

    best, best_state, bad, epochs = float("inf"), None, 0, 0
    for ep in range(max_epochs):
        model.train(); epochs = ep + 1
        perm = torch.randperm(len(A), device=dev)
        for i in range(0, len(A), batch):
            b = perm[i:i + batch]
            opt.zero_grad(); loss_fn(A[b], ya[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(V[i:i + 2048], yv[i:i + 2048]).item() * len(V[i:i + 2048])
                     for i in range(0, len(V), 2048)) / len(V)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    fit = time.time() - t0
    t0 = time.time(); model.eval()
    with torch.no_grad():   # sigmoid từng thành viên rồi mới trung bình xác suất
        p = torch.cat([torch.sigmoid(model(T[i:i + 2048]).squeeze(-1)).mean(1)
                       for i in range(0, len(T), 2048)]).cpu().numpy()
    pred, note = time.time() - t0, f"k={k}, {epochs} epoch, val_loss={best:.4f}"
    return (p, fit, pred, note, (model, qt)) if return_model else (p, fit, pred, note)
