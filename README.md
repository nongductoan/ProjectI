# Phát hiện tin giả tiếng Anh: dữ liệu sạch đường tắt và so sánh 3 mô hình

Phân loại tin thật (Real = 1) và tin giả (Fake = 0). Điểm đặc biệt của project: trước khi so sánh mô hình, bộ dữ
liệu gốc (Misinfo, khoảng 79.000 bài, lấy từ Kaggle) được **kiểm toán và loại bỏ các "đường tắt"**: dấu vết nguồn tin mà
mô hình có thể học thay vì học nội dung. Nhờ vậy kết quả **phản ánh khả năng hiểu nội dung nhiều hơn** là khả năng nhận ra nguồn tin.

## 1. Phát hiện chính
- Trên bộ dữ liệu gốc, chỉ **một cột** "bài có ngày trong tuần không" đã đoán đúng 75% (đoán bừa: 55%). Các dấu vết khác:
  chữ "said", "Mr./Ms.", dateline, chú thích ảnh, độ dài bài, ngoặc kép (tin giả của bộ ISOT bị lọc hết ký tự
  ngoài ASCII khi thu thập nên mất ngoặc kép), và cả chủ đề (tin thế giới gần như chỉ có ở lớp Real).

## 2. Làm sạch dữ liệu: từ ~79.000 bài gốc xuống 27.480 bài (`data/clean_v2/en_v2.csv`)
Bộ cuối có **13.740 Fake + 13.740 Real**, mỗi bài đúng 200 từ, kèm cột `group` và `topic`.

| Bước | Số bài |
|---|---|
| Dữ liệu gốc (Fake 43.642 + Real 34.946) | 78.588 |
| Làm sạch cơ bản (`scripts/clean_data.py`): bỏ bài trùng, bài dưới 50 từ, bài không phải tiếng Anh, chân trang, ký tự lạ | 59.334 |
| Xoá dấu vết, chuẩn hoá dấu câu, cắt đúng 200 từ (bài ngắn hơn bị loại) | 43.875 |
| Cân bằng theo chủ đề (**bộ cuối**) | **27.480** |

Các bước của `scripts/build_dataset_v2.py`:
1. Xoá hẳn (không đổi tên) tên báo, ngày trong tuần, tháng, năm, thực thể HTML, `@` và `#`.
2. Chuẩn hoá dấu câu: chữ thường, chỉ giữ chữ, số, dấu chấm và phẩy.
3. Bỏ câu đầu (dateline, câu mở đầu kiểu hãng tin) rồi lấy đúng 200 từ kế tiếp (cắt luôn phần đuôi, chân trang).
4. **Cân bằng chủ đề**: 40 cụm chủ đề (phân cụm không dùng nhãn); trong mỗi cụm lấy số bài Fake bằng số bài Real.
5. Gom bài gần trùng (cosine > 0,6) thành nhóm; train/test chia **theo nhóm** để cùng một câu chuyện không nằm ở cả hai phía.

Việc loại bài trùng ở bước làm sạch trước đó (`scripts/clean_data.py`) cũng quan trọng: dữ liệu FAKE gốc có 9.564 bài trùng nguyên văn (22%).

### Kiểm chứng bằng "bộ dò đường tắt"
Mô hình chỉ được nhìn một phần nhỏ của bài; càng gần 0,50 (đoán bừa) thì càng ít đường tắt.

| Bộ dò (chia theo nhóm) | Accuracy |
|---|---|
| Độ dài (ký tự, từ, câu) | 0,586 |
| 5 từ đầu bài | 0,669 |
| 5 từ cuối bài | 0,557 |
| Dấu câu, chữ số, chữ hoa | 0,591 |
| 9 đặc trưng phong cách | 0,642 |
| Toàn văn TF-IDF (tham chiếu) | 0,853 |

Khối đặc trưng phong cách chiếm **9,5%** tổng gain của XGBoost (`importance_xgb_style_svd.csv`).

## 3. Ba mô hình và kết quả (`reports/tabular/summary.csv`, 3 seed, trung bình ± độ lệch chuẩn)
| # | Mô hình | Đặc trưng | File đã lưu |
|---|---|---|---|
| 1 | Logistic Regression (baseline) | TF-IDF thưa (30.000 cột) | `models/B_logreg.joblib` |
| 2 | XGBoost | bảng 209 cột: 9 đặc trưng phong cách + 200 cột SVD của TF-IDF | `models/B_xgb.joblib` |
| 3 | TabM | cùng bảng 209 cột | `models/B_tabm.joblib` |

Chia train/test ~80/20 phân tầng theo nhóm, lặp 3 seed (0, 1, 2). Mọi bước học từ dữ liệu (TF-IDF, SVD, scaler)
chỉ fit trên train. XGBoost và TabM được chạy cả với bảng chỉ có SVD để biết đặc trưng phong cách đóng góp gì.

| Mô hình | Đặc trưng | Accuracy | F1 fake | F1 macro | Thời gian tổng (s) |
|---|---|---|---|---|---|
| Logistic Regression | TF-IDF thưa | 0,8516 ± 0,0030 | 0,8519 ± 0,0022 | 0,8516 | 34 |
| TabM | phong cách + SVD | 0,8487 ± 0,0069 | 0,8506 ± 0,0046 | 0,8486 | 157 |
| TabM | chỉ SVD | 0,8373 ± 0,0074 | 0,8386 ± 0,0044 | 0,8372 | 135 |
| XGBoost | phong cách + SVD | 0,8296 ± 0,0064 | 0,8308 ± 0,0048 | 0,8296 | 137 |
| XGBoost | chỉ SVD | 0,8218 ± 0,0051 | 0,8226 ± 0,0039 | 0,8218 | 113 |

- **Không thể nói TabM hơn Logistic Regression**: chênh lệch nằm trong sai số (độ lệch chuẩn 0,002–0,005; chênh 0,001 F1).
- TabM hơn XGBoost ổn định khoảng 1,8–2,1 điểm F1 ở cả 3 seed.
- Đặc trưng phong cách vẫn thêm 0,7–1,3 điểm, nhưng bộ dò cho thấy chúng còn phản ánh một phần phong cách nguồn tin.
- Thời gian tuyệt đối phụ thuộc tải của máy lúc chạy; chỉ nên so sánh tương đối.

### Quy mô dữ liệu
Đường cong học (F1 macro, LR / XGBoost): 2.200 bài 0,800 / 0,786; 5.500 bài 0,829 / 0,814; 11.000 bài 0,841 / 0,826;
16.500 bài 0,850 / 0,826; 22.000 bài 0,853 / 0,832. Điểm gần chững, nên gấp đôi dữ liệu chỉ tăng khoảng 0,5–1 điểm.
Tập test khoảng 5.500 bài, sai số khoảng ±0,9 điểm: chênh lệch dưới ~1 điểm giữa các mô hình không đáng tin.

## 4. Hạn chế
- **Vẫn còn đường tắt kiểu viết tường thuật.** Từ nổi bật của LR (`reports/tabular/top_words_logreg.csv`) gồm
  `said`, `mr`, `ms`, `added` đẩy bài về phía Real; chữ "said" có ở 70% bài Real so với 39% bài Fake. Mình cố ý
  không xoá vì đó là cách viết tin, nhưng nó là dấu vết của loại nguồn. Các bộ dò vẫn đạt 0,56–0,67.
- **Nhãn nhiều khả năng phản ánh loại nguồn tin** (báo chính thống hay trang không đáng tin) chứ không phải đúng/sai
  của từng nội dung. Đây là suy luận từ dữ liệu (cụm "21st Century Wire", chú thích Getty chỉ có ở lớp Fake...), chưa đối
  chiếu được với mô tả gốc của bộ dữ liệu trên Kaggle. Dữ liệu không có cột nguồn hay ngày nên không chia theo nguồn được.
- **Chưa đánh giá ngoài miền** (không có tập kiểm tra từ nguồn hay chủ đề khác), nên chưa biết mô hình tổng quát được đến đâu.
- Dữ liệu chủ yếu là chính trị và thời sự Mỹ khoảng 2016–2017.
- 3 file model được train trên tập train của seed 0 (kết quả trong `reports/tabular/saved_models_test.csv`).

## 5. Cấu trúc thư mục
```
scripts/clean_data.py          làm sạch dữ liệu thô (tham khảo; cần dữ liệu gốc Misinfo, không kèm theo)
scripts/build_dataset_v2.py    dựng bộ v2 từ data/clean/en_misinfo_clean.csv (file trung gian, không kèm theo)
src/masking.py                 danh sách tên báo, tháng, ngày... dùng khi xoá dấu vết
src/tabular/features.py        đặc trưng phong cách, TF-IDF + SVD
src/tabular/models.py          XGBoost, TabM
src/tabular/run.py             so sánh 3 mô hình, 3 seed
src/tabular/save_models.py     huấn luyện lần cuối và lưu model
src/tabular/predict.py         dự đoán bằng cả 3 mô hình (có giải thích cho LR)
app.py                         demo Streamlit (nhập bài báo, xem kết quả và giải thích của 3 mô hình)
.streamlit/config.toml          màu sắc giao diện của demo
report/bao_cao.tex, bao_cao.pdf  báo cáo đồ án (LaTeX, biên dịch bằng XeLaTeX) và bản PDF
data/clean_v2/                 en_v2.csv (bộ dữ liệu cuối)
models/                        B_logreg.joblib, B_xgb.joblib, B_tabm.joblib
reports/tabular/               summary.csv, runs.csv, importance, top_words, saved_models_test.csv
```

## 6. Cách chạy (Python 3.12+; dùng GPU NVIDIA nếu có, không thì chạy trên CPU; chạy từ thư mục gốc)
```
pip install -r requirements.txt
# (bộ v2 đã có sẵn trong data/clean_v2/. Chỉ khi muốn dựng lại: python scripts/build_dataset_v2.py,
#  cần thêm file trung gian data/clean/en_misinfo_clean.csv, không kèm theo)
python -m src.tabular.run                               # so sánh 3 mô hình, 3 seed (~15 phút)
python -m src.tabular.save_models                       # huấn luyện lại và lưu 3 model (~5 phút)
python -m src.tabular.predict "câu tiếng Anh cần thử"   # dự đoán bằng cả 3 mô hình
python -m streamlit run app.py                           # mở demo web (không cần GPU); KHÔNG chạy bằng `python app.py`. Mở sẵn ví dụ: http://localhost:8501/?vidu=1
```
