"""Cấu hình chung của project: đường dẫn và vài hằng số."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
LABEL_NAMES = {0: "Fake", 1: "Real"}

# C của Logistic Regression baseline (TF-IDF thưa). Giữ cố định cho cả 3 seed.
BASELINE_PARAMS = {"logreg_c": 10}
