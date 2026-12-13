import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer


def _get_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_xgboost(X_train, y_train, X_test, seed: int, return_model: bool = False):
    """Huấn luyện và đánh giá mô hình XGBoost trên đặc trưng dạng bảng."""
    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.5,
        tree_method="hist",
        device=_get_device(),
        random_state=seed,
        eval_metric="logloss",
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    test_probs = model.predict_proba(X_test)[:, 1]
    pred_seconds = time.perf_counter() - t1

    if return_model:
        return test_probs, fit_seconds, pred_seconds, "", model
    return test_probs, fit_seconds, pred_seconds, ""


def run_tabm(
    X_train,
    y_train,
    X_test,
    seed: int,
    lr: float = 2e-3,
    wd: float = 3e-4,
    batch_size: int = 256,
    max_epochs: int = 60,
    patience: int = 6,
    return_model: bool = False,
):
    """Huấn luyện và đánh giá mô hình mạng nơ-ron TabM với QuantileTransformer."""
    import torch
    import torch.nn.functional as F
    from tabm import TabM

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(_get_device())

    t0 = time.perf_counter()

    # 1. Tách 10% tập train làm validation để dừng sớm; chỉ fit scaler trên 90% train
    idx_train, idx_val = train_test_split(
        np.arange(len(X_train)),
        test_size=0.1,
        stratify=y_train,
        random_state=seed,
    )
    scaler = QuantileTransformer(
        output_distribution="normal",
        n_quantiles=1000,
        subsample=200_000,
        random_state=seed,
    )

    X_tr_tensor = torch.tensor(scaler.fit_transform(X_train[idx_train]), dtype=torch.float32, device=device)
    X_va_tensor = torch.tensor(scaler.transform(X_train[idx_val]), dtype=torch.float32, device=device)
    X_te_tensor = torch.tensor(scaler.transform(X_test), dtype=torch.float32, device=device)

    y_tr_tensor = torch.tensor(y_train[idx_train], dtype=torch.float32, device=device)
    y_va_tensor = torch.tensor(y_train[idx_val], dtype=torch.float32, device=device)

    # 2. Khởi tạo TabM (k thành viên ensemble) và optimizer
    model = TabM.make(n_num_features=X_train.shape[1], d_out=1).to(device)
    n_ensemble = model(X_tr_tensor[:2]).shape[1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def compute_loss(x_batch, y_batch):
        # Tính BCE riêng cho từng thành viên trong k đầu ra trước khi lấy trung bình
        logits = model(x_batch).squeeze(-1)  # Shape: (batch_size, n_ensemble)
        targets = y_batch[:, None].expand(-1, n_ensemble)
        return F.binary_cross_entropy_with_logits(logits, targets)

    # 3. Vòng lặp huấn luyện kèm Early Stopping
    best_val_loss = float("inf")
    best_weights = None
    epochs_no_improve = 0
    epochs_ran = 0

    for epoch in range(max_epochs):
        model.train()
        epochs_ran = epoch + 1
        perm = torch.randperm(len(X_tr_tensor), device=device)

        for start in range(0, len(X_tr_tensor), batch_size):
            batch_idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = compute_loss(X_tr_tensor[batch_idx], y_tr_tensor[batch_idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            total_val_loss = sum(
                compute_loss(X_va_tensor[i : i + 2048], y_va_tensor[i : i + 2048]).item()
                * len(X_va_tensor[i : i + 2048])
                for i in range(0, len(X_va_tensor), 2048)
            )
            val_loss = total_val_loss / len(X_va_tensor)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_weights)
    fit_seconds = time.perf_counter() - t0

    # 4. Dự đoán trên tập Test (sigmoid từng thành viên rồi mới trung bình xác suất)
    t1 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        test_probs = torch.cat([
            torch.sigmoid(model(X_te_tensor[i : i + 2048]).squeeze(-1)).mean(dim=1)
            for i in range(0, len(X_te_tensor), 2048)
        ]).cpu().numpy()

    pred_seconds = time.perf_counter() - t1
    summary_note = f"k={n_ensemble}, {epochs_ran} epoch, val_loss={best_val_loss:.4f}"

    if return_model:
        return test_probs, fit_seconds, pred_seconds, summary_note, (model, scaler)
    return test_probs, fit_seconds, pred_seconds, summary_note
