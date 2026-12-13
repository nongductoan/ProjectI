import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data"
OUT = RAW / "clean"
MIN_WORDS = 10             # ngưỡng mặc định của dedup (bài ngắn hơn 10 từ thường chỉ là một cái link)
MISINFO_MIN_WORDS = 50     # riêng bộ Misinfo dùng ngưỡng 50 từ, lý do ghi ở hàm clean_all_misinfo

# ---------------------------------------------------------------- Phần dùng chung
URL = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+")


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")   # tách câu ở chỗ có dấu chấm, chấm hỏi, chấm than
# Nếu hơn 3 bài có phần cuối giống hệt nhau thì đó thường là chân trang chung của website,
# chứ không phải bài bị trùng. Xem hàm dedup.
MAX_TAIL_GROUP = 3


def finish(text: str) -> str:
    """Làm sạch bộ dữ liệu tiếng Anh Misinfo trước khi đưa vào build_dataset_v2.py.

Cách chạy:
    python scripts/clean_data.py

Đầu vào : data/data_new/DataSet_Misinfo_TRUE.csv và DataSet_Misinfo_FAKE.csv (không kèm theo project)
Đầu ra  : data/clean/en_misinfo_clean.csv   (hai cột: text và label, 1 là tin thật, 0 là tin giả)

Ý tưởng chính: nhiều chi tiết như tên hãng tin, chân trang, chú thích ảnh, chữ ký tác giả...
chỉ xuất hiện ở MỘT trong hai nhãn. Nếu để nguyên, model sẽ học thuộc mấy chi tiết đó
(kiểu "có chữ Reuters là tin thật") thay vì học nội dung bài. Nên phải xoá chúng đi.
Hàm clean_en cũng được predict.py dùng cho văn bản người dùng nhập vào demo.
"""
    return " ".join(text.split())


def drop_sentences(text: str, pattern: re.Pattern) -> str:
    """Bỏ nguyên những câu có chứa pattern.

    Lúc đầu mình viết một regex dài để tìm và xoá câu, nhưng nó chạy rất chậm với bài dài
    (phải quét đi quét lại). Tách câu ra trước rồi lọc từng câu thì nhanh hơn hẳn.
    """
    lines = []
    for line in text.split("\n"):
        lines.append(" ".join(s for s in SENT_SPLIT.split(line) if not pattern.search(s)))
    return "\n".join(lines)


def dedup(df: pd.DataFrame, name: str, min_words: int = MIN_WORDS) -> pd.DataFrame:
    """Bỏ bài quá ngắn, bài trùng hoặc gần trùng, và các nhóm bài trùng nhưng lại mang nhãn khác nhau.

    Coi là trùng khi:
      - giống nhau ở 150 ký tự ĐẦU, hoặc
      - giống nhau ở 150 ký tự CUỐI, nhưng chỉ khi nhóm đó có không quá MAX_TAIL_GROUP bài.
        (Có những trang mà bài nào cũng kết thúc bằng cùng một đoạn chân trang. Lần đầu không
        có giới hạn này, mình đã lỡ xoá 111/112 bài của tingia.gov.vn.)
    Việc bỏ trùng phải làm TRƯỚC khi chia train/test, nếu không cùng một bài có thể vừa nằm
    trong train vừa nằm trong test, làm điểm số cao giả tạo.
    """
    n0 = len(df)
    df = df[df["text"].str.split().str.len() >= min_words].copy()
    n1 = len(df)
    # Chuẩn hoá trước khi so: chữ thường, bỏ dấu câu, để vài khác biệt nhỏ không làm sót bài trùng
    norm = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    for key, max_group in ((norm.str[:150], None), (norm.str[-150:], MAX_TAIL_GROUP)):
        key = key.loc[df.index]
        size = key.map(key.value_counts())   # mỗi bài nằm trong nhóm bao nhiêu bài giống nó
        in_scope = size > 1 if max_group is None else (size > 1) & (size <= max_group)
        # Nhóm trùng mà nhãn khác nhau thì không biết nhãn nào đúng, bỏ cả nhóm
        conflict = in_scope & (df.groupby(key)["label"].transform("nunique") > 1)
        # Còn lại thì mỗi nhóm chỉ giữ bài đầu tiên
        dup = in_scope & key.duplicated()
        df = df[~(conflict | dup)]
    df = df.reset_index(drop=True)
    print(f"[{name}] {n0} bài -> bỏ {n0 - n1} bài < {min_words} từ -> "
          f"bỏ {n1 - len(df)} bài trùng/gần trùng/mâu thuẫn -> còn {len(df)}")
    return df


# ---------------------------------------------------------------- Tiếng Anh
# Phần mở đầu "WASHINGTON (Reuters) - " hoặc "(Reuters) - " của tin Reuters.
# Chỉ riêng chữ "Reuters" thôi đã đủ để đoán đúng 99,35% nếu không xoá.
EN_PREFIX = re.compile(r"^.{0,80}?\(Reuters\)\s*-\s*")
# Câu nào có tên Reuters, đoạn miễn trừ trách nhiệm, hay kiểu trình bày riêng của Reuters thì bỏ cả câu
EN_DROP = re.compile(r"Reuters|SAP had no editorial|opinions expressed are|"
                     r"verified Twitter accounts|@realDonaldTrump and @POTUS", re.I)
# Câu "rác" của website: kêu gọi chia sẻ, theo dõi mạng xã hội, giới thiệu tác giả, bản tin email...
# Mấy câu này mình tìm ra bằng cách đếm những câu lặp lại nhiều nhất trong từng nhãn.
EN_BOILER = re.compile(
    r"follow (us|him|her|me|[A-Z]\w+ [A-Z]\w+) on (twitter|facebook)|like and share|share this|"
    r"share on (facebook|twitter)|bookmark the permalink|rss 2\.0|help spread the word|stay updated|"
    r"newsletter|submit your review|last \d+ posts by|email the author|reach (him|her) directly|"
    r"your (morning|evening|weekend) briefing|this briefing|let us know at|what do you want to see here|"
    r"what did you like|want to look back|here s the latest|"
    r"(senior|editor|writer|contributor|correspondent|reporter)[^.]{0,40}\b(at|for) breitbart|"
    r"\b(writes|issues|reports) (about|on|for)[^.]{0,60}\bfor breitbart|"
    r"founding member of the breitbart|is a (published author|satisfied customer)|"
    r"if you appreciate my work|join the resistance|support the trump movement|daily sheeple|"
    r"we encourage you to share|tune in to|leave a reply|posted (on|by) |we are change|"
    r"armed american radio|most influential", re.I)
EN_DATELINE = re.compile(r"^[A-Z][A-Z .,'/]{2,40}\s+-\s+")   # địa danh đầu bài kiểu "WASHINGTON - " (chỉ tin thật có)
PUNCT_RUN = re.compile(r"(\s*[,.;:\-]\s*){2,}")              # cụm dấu câu như ", , ." còn sót lại sau khi xoá chữ
EN_RULES = [
    # Dòng ghi nguồn ảnh của các trang tin giả, ví dụ "Featured image via Getty Images"
    (re.compile(r"(Featured image|Image|Photo|Header image)[^.\n]{0,15}\bvia\b[^.\n]*", re.I), " "),
    (re.compile(r"Featured image[^.\n]*", re.I), " "),  # các biến thể khác: "Featured image by ...", "... is a screenshot"
    (re.compile(r"\b[\w-]+\.(ly|com|org|net|gov|co)/\S*", re.I), " "),  # link rút gọn kiểu bit.ly/...
    (re.compile(r"\[\s*\d{3,4}\s*E[SD]T\s*\]"), " "),   # mốc giờ "[0804 EST]" trong các bài tổng hợp tweet của Reuters
    (re.compile(r"\bVia\s*:[^\n]*", re.I), " "),
    (re.compile(r"Getty Images?", re.I), " "),
    (re.compile(r"21st Century Wire|21WIRE", re.I), " "),
    (re.compile(r"@\w+"), " "),                          # tên tài khoản Twitter
    (re.compile(r"\b(READ MORE|Read more|SUBSCRIBE)\b\s*:?[^.\n]*", re.I), " "),  # lời mời đọc thêm, đăng ký
    (re.compile(r"\bSource\s*:[^\n]*", re.I), " "),
    # Phần còn sót lại của tweet được nhúng vào bài, dạng "... pic. twitter Tên ( ) March 12, 2017"
    (re.compile(r"(https?\s*)?pic\s*\.\s*twitter[^()\n]{0,80}\(\s*\)\s*[A-Z][a-z]+ \d{1,2}, \d{4}"), " "),
    # Tên người đăng và ngày của tweet nhúng, ví dụ "Rick Laferriere ( ) November 28, 2017".
    # Bắt buộc bắt đầu từ chữ viết hoa: bản đầu tiên không có điều kiện này chạy chậm gấp 30 lần.
    (re.compile(r"(?:\b[A-Z][\w.'-]*\s+){0,4}\(\s*\)\s*(?:January|February|March|April|May|June|July|"
                r"August|September|October|November|December) \d{1,2}, \d{4}"), " "),
    (re.compile(r"\bhttps?\b|\bpic\s*\.\s*twitter\b"), " "),
    (re.compile(r"\{\s*snip\s*\}|\bAdvertisement\b|\bh/t\b", re.I), " "),
    (re.compile(r"_{2,}"), " "),                         # dải gạch dưới "_____" dùng để ngăn đoạn trong bài New York Times
    # Chân trang kiểu "For entire story: The Guardian" hay "Read the full story here"
    (re.compile(r"\bFor (the )?entire story\s*:[^.\n]*|\bRead the (entire|full) story (here|at)[^.\n]*",
                re.I), " "),
    # Dòng ngày tháng ở đầu bài, ví dụ "Monday 21 November 2016 by Neil Tollfree".
    # Chỉ lấy đúng 2 chữ sau "by" (họ và tên), lấy nhiều hơn thì ăn luôn chữ đầu tiên của bài.
    (re.compile(r"^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),? \d{1,2} [A-Z][a-z]+ "
                r"\d{4}( by [A-Z][\w.]+ [A-Z][\w.]+)?"), " "),
    # Dấu vết nguồn của tin y tế thật trong CoAID (trang Medscape và HealthDay)
    (re.compile(r"what your doctor is reading on medscape\.?\s*com|healthday news\s*-*", re.I), " "),
]
# Tin giả trong bộ ISOT đã bị lọc hết các ký tự ngoài bảng ASCII, còn tin thật thì vẫn giữ
# (ngoặc kép cong, gạch dài, chữ có dấu như é). Model có thể nhận ra điều này và dựa vào nó,
# nên phải đưa cả hai loại về cùng chuẩn ASCII.
ASCII_MAP = str.maketrans({"“": '"', "”": '"', "„": '"', "–": "-", "—": "-", "…": "...", " ": " "})


def to_ascii(text: str) -> str:
    """Đưa văn bản về toàn ký tự ASCII."""
    text = text.translate(ASCII_MAP)
    # NFKD tách chữ có dấu thành chữ gốc cộng dấu (é thành e cộng dấu sắc), rồi bỏ phần dấu đi
    text = unicodedata.normalize("NFKD", text)
    return text.encode("ascii", "ignore").decode("ascii")


def clean_en(text: str) -> str:
    """Làm sạch một bài tiếng Anh. predict.py cũng dùng đúng hàm này cho văn bản người dùng nhập vào."""
    text = unicodedata.normalize("NFKC", str(text))
    text = URL.sub(" ", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = drop_sentences(EN_PREFIX.sub("", text), EN_DROP)
    text = EN_DATELINE.sub("", drop_sentences(text, EN_BOILER))
    for pattern, repl in EN_RULES:
        text = pattern.sub(repl, text)
    # Tin giả bị mất dấu nháy ("couldn t") trong khi tin thật thì còn ("couldn't").
    # Bỏ hết dấu nháy để cả hai về cùng một dạng.
    text = re.sub(r"[’‘`']", " ", text)
    text = text.replace("U.S.", "US")                     # tin thật hay viết "U.S.", tin giả hay viết "US"
    text = PUNCT_RUN.sub(" ", to_ascii(text))
    return finish(text)


# ---------------------------------------------------------------- Chạy chương trình
MIN_ENGLISH_RATIO = 0.10   # nếu dưới 10% số từ là từ thông dụng tiếng Anh thì coi là bài tiếng nước ngoài


def english_ratio(text: str) -> float:
    """Tỉ lệ số từ là stopword tiếng Anh (the, and, of...) trong bài.
    Bài tiếng Anh bình thường có khoảng 30% đến 50%, bài tiếng Pháp hay Đức thì gần như bằng 0."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in ENGLISH_STOP_WORDS for w in words) / max(1, len(words))


def clean_all_misinfo():
    # 5. Bộ Misinfo Superset, dữ liệu chính của project.
    #    Bộ này đã chứa sẵn ISOT và fake_or_real_news.csv, nên KHÔNG được gộp thêm 2 bộ đó vào.
    src = RAW / "data_new"
    df = pd.concat([pd.read_csv(src / "DataSet_Misinfo_TRUE.csv").assign(label=1),
                    pd.read_csv(src / "DataSet_Misinfo_FAKE.csv").assign(label=0)], ignore_index=True)
    df = df.dropna(subset=["text"])    # có 29 dòng trống trong file TRUE
    df["text"] = df["text"].map(clean_en)
    # Bỏ bài không phải tiếng Anh (có khoảng 560 bài tiếng Pháp, Đức... và đều nằm ở lớp tin giả)
    eng = df["text"].map(english_ratio) >= MIN_ENGLISH_RATIO
    print(f"[misinfo] bỏ {(~eng).sum()} bài không phải tiếng Anh")
    df = df[eng]
    # Dùng ngưỡng 50 từ vì tin giả có rất nhiều bình luận ngắn (17,7% số bài dưới 50 từ,
    # trong khi tin thật chỉ 3,5%). Để lại thì model sẽ học "bài ngắn là tin giả".
    df = dedup(df[["text", "label"]], "misinfo", min_words=MISINFO_MIN_WORDS)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "en_misinfo_clean.csv", index=False, encoding="utf-8")


def main():
    clean_all_misinfo()
    d = pd.read_csv(OUT / "en_misinfo_clean.csv")
    c = d["label"].value_counts().sort_index().to_dict()
    print(f"en_misinfo_clean.csv {len(d):6d} bài | giả(0)={c.get(0, 0)} thật(1)={c.get(1, 0)}")


if __name__ == "__main__":
    main()
