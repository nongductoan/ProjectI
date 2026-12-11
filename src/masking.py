"""Hàm che dùng cho bản B.

Ý tưởng: một bài báo không đúng hay sai chỉ vì nó đăng trên Breitbart hay Reuters, hay vì nó
viết năm 2016. Nhưng model lại rất hay dựa vào mấy chi tiết đó. Vì vậy ở bản B, mình thay chúng
bằng một từ chung để model không dùng được nữa:
  - tên báo, hãng tin      thành  xxmedia
  - năm (1990 đến 2029)     thành  xxyear   (dữ liệu dồn vào 2016-2017 nên model dễ học theo năm)
  - tên tháng               thành  xxmonth
  - ngày trong tuần         thành  xxweekday (hãng tin hay viết "on Tuesday", model học theo thói quen này)

Hàm mask_text được gắn thẳng vào TF-IDF (tham số preprocessor), nên nó được lưu cùng model.
Nhờ vậy lúc train, lúc test hay lúc app dự đoán đều tự động che giống hệt nhau, không sợ quên.

Từ thay thế có thêm chữ "xx" ở đầu để không bị trùng với từ thật,
ví dụ "media" trong "mainstream media" vẫn là một từ có nghĩa.
"""
import re

# Danh sách tên báo cần che. Viết cả tên dài trước tên ngắn ("breitbart news" trước "breitbart")
# để regex khớp được cả cụm.
MEDIA = [
    "breitbart news", "breitbart texas", "breitbart london", "breitbart", "reuters",
    "associated press", "new york times", "nytimes", "washington post", "wall street journal",
    "fox news channel", "fox news", "foxnews", "cnn", "msnbc", "nbc news", "abc news", "cbs news",
    "npr", "bbc", "the guardian", "huffington post", "huffpost", "politico", "the hill",
    "daily caller", "daily mail", "daily wire", "infowars", "sputnik news", "sputnik",
    "russia today", "national review", "new york post", "buzzfeed", "vox", "talking points memo",
    "business insider", "the atlantic", "bloomberg", "usa today", "al jazeera", "zero hedge",
    "21st century wire", "activist post", "natural news", "the blaze", "drudge report",
]
# Mấy chữ viết tắt này dễ trùng với từ thường (ví dụ "rt", "ap"), nên chỉ che khi chúng được VIẾT HOA
MEDIA_UPPER = re.compile(r"\b(RT|AP|NYT|WSJ|WaPo)\b")
MEDIA_RE = re.compile(r"\b(" + "|".join(re.escape(m) for m in MEDIA) + r")\b", re.I)

YEAR_RE = re.compile(r"\b(199\d|20[0-2]\d)\b")
# Tên tháng, có cả dạng viết tắt (nov, sept...). Chưa có "may" và "march" vì xử lý riêng ở dưới.
MONTH_RE = re.compile(r"\b(january|february|april|june|july|august|september|october|november|"
                      r"december|jan|feb|apr|jun|jul|aug|sept|sep|oct|nov|dec)\b\.?", re.I)
# "may" (có thể) và "march" (diễu hành) cũng là từ thường, nên chỉ che khi đứng cạnh một con số,
# ví dụ "May 5" hoặc "5 March".
MAY_MARCH_RE = re.compile(r"\b(may|march)\b(?=\s+\d)|(?<=\d\s)(may|march)\b", re.I)
WEEKDAY_RE = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b", re.I)


def mask_text(text: str, lower: bool = True) -> str:
    """Che tên báo, năm, tháng, ngày trong tuần, rồi đưa cả bài về chữ thường.

    Phải tự chuyển chữ thường ở đây vì khi dùng preprocessor riêng,
    TF-IDF sẽ bỏ qua bước lowercase mặc định của nó.
    lower=False giữ nguyên chữ hoa (dùng cho đặc trưng phong cách cần đếm chữ HOA).
    """
    text = MEDIA_UPPER.sub(" xxmedia ", text)
    text = MEDIA_RE.sub(" xxmedia ", text)
    text = YEAR_RE.sub(" xxyear ", text)
    text = MAY_MARCH_RE.sub(" xxmonth ", text)
    text = MONTH_RE.sub(" xxmonth ", text)
    text = WEEKDAY_RE.sub(" xxweekday ", text)
    return text.lower() if lower else text


# Chạy thử: python -m src.masking
if __name__ == "__main__":
    s = ("WASHINGTON - The Senate voted on Tuesday, Nov. 15, 2016, Breitbart News and RT reported. "
         "Officials may meet in March to march on. The mainstream media said on May 5.")
    print(mask_text(s))
