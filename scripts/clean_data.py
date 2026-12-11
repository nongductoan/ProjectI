"""Làm sạch toàn bộ dữ liệu (cả tiếng Việt lẫn tiếng Anh) trước khi đưa vào train.

Cách chạy:
    python scripts/clean_data.py            làm sạch tất cả (khoảng 10 phút, riêng misinfo mất ~9 phút)
    python scripts/clean_data.py misinfo    chỉ làm bộ Misinfo (các lựa chọn khác: vi, en, health)

File gốc trong data/ được giữ nguyên, kết quả ghi ra thư mục data/clean/:
    en_misinfo_clean.csv    dữ liệu chính để train (bộ Misinfo Superset)
    en_health_test.csv      300 bài tin y tế từ CoAID, chia đều 2 lớp, CHỈ dùng để test
    en_clean.csv            bộ ISOT (đã nằm sẵn trong Misinfo nên giờ không dùng nữa)
    vi_clean.csv            bộ tiếng Việt chính
    vi_vnexpress_test.csv   bài VnExpress, file gốc ghi nhãn 0 nhưng thực ra là tin thật nên sửa thành 1
    vi_tingia.csv           bài từ tingia.gov.vn (đây là bài đính chính, không nên coi là tin giả)
File nào cũng chỉ có 2 cột: text và label (1 là tin thật, 0 là tin giả).

Ý tưởng chính: nhiều chi tiết như tên hãng tin, chân trang, chú thích ảnh, chữ ký tác giả...
chỉ xuất hiện ở MỘT trong hai nhãn. Nếu để nguyên, model sẽ học thuộc mấy chi tiết đó
(kiểu "có chữ Reuters là tin thật") thay vì học nội dung bài. Nên phải xoá chúng đi.
"""
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data"
OUT = RAW / "clean"
MIN_WORDS = 10             # bài ngắn hơn 10 từ thì bỏ (thường chỉ là một cái link)
MISINFO_MIN_WORDS = 50     # riêng bộ Misinfo dùng ngưỡng 50 từ, lý do ghi ở hàm clean_all_misinfo

# ---------------------------------------------------------------- Phần dùng chung
URL = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+")
MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")          # link kiểu markdown [chữ](link), chỉ giữ lại phần chữ
SPACES = re.compile(r"[ \t]+")


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")   # tách câu ở chỗ có dấu chấm, chấm hỏi, chấm than
# Nếu hơn 3 bài có phần cuối giống hệt nhau thì đó thường là chân trang chung của website,
# chứ không phải bài bị trùng. Xem hàm dedup.
MAX_TAIL_GROUP = 3


def finish(text: str) -> str:
    """Gộp mọi khoảng trắng và xuống dòng thành một dấu cách duy nhất."""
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


# ---------------------------------------------------------------- Tiếng Việt
# Mỗi dòng là một cặp (mẫu cần tìm, thay bằng gì). Phần lớn là thay bằng dấu cách, tức là xoá đi.
VI_RULES = [
    # Chân trang "Có thể bạn quan tâm:" và cả danh sách bài liên quan phía sau, cắt bỏ hết.
    # Câu này xuất hiện ở hơn 3.000 tin giả nhưng gần như không có ở tin thật.
    (re.compile(r"Có thể bạn quan tâm\s*:?.*", re.S | re.I), " "),
    (re.compile(r"Nội dung chính", re.I), " "),
    # Chú thích ảnh như "Ảnh: Bệnh viện ...", "Ảnh minh họa: ...", xoá tới hết câu
    (re.compile(r"Ảnh( minh hoạ| minh họa)?\s*:[^.\n]*", re.I), " "),
    # Ghi nguồn dịch kiểu "(Theo Times of India)", có khi bị dính chữ "(TheoTimes of India)"
    (re.compile(r"\(\s*Theo[^)\n]{0,80}\)", re.I), " "),
    (re.compile(r"\*?\s*Tên (người bệnh|nhân vật|bệnh nhân)[^.\n]*đã được thay đổi\.?", re.I), " "),
    (re.compile(r"<\s*url\s*>", re.I), " "),
    # Mã nhúng video của trang Đại Kỷ Nguyên, dạng "Video hay videoinfo video3.dkn.tv 920b2d52f"
    (re.compile(r"(Video hay\s*)?videoinfo\s+\S+\s+[0-9a-f]+", re.I), " "),
    (re.compile(r"\bvideoinfo\b", re.I), " "),
    (re.compile(r"Mục lục bài viết\s*(\[\s*hide\s*\])?", re.I), " "),  # mục lục tự động của trang web
    (re.compile(r"(Chuyên mục [^,.\n]{0,30},\s*)?(thời báo\s*)?Đại Kỷ Nguyên", re.I), " "),
    (re.compile(r"\(?\bt/h\b\)?", re.I), " "),          # chữ ký kiểu "Tên tác giả t/h" nằm giữa bài
    (re.compile(r"\bTheo\s*VnExpress\b,?", re.I), " "),  # dòng ghi nguồn
    (re.compile(r"(hình ảnh\s*)?getty( images)?", re.I), " "),
    (re.compile(r"\b[\w-]+(\.[\w-]+)*\.(tv|com|vn|net|org)\b\S*", re.I), " "),  # tên miền đứng trơ trọi
    (re.compile(r"[#*>|`~]+"), " "),                    # ký tự định dạng markdown
]
# Những câu cần bỏ nguyên câu: ghi chú "một số thông tin có thể đã lỗi thời" của bài cũ,
# và chữ tiếng Anh của trình phát video bị lẫn vào nội dung bài.
VI_DROP = re.compile(r"một số thông tin có thể đã lỗi thời|dialog window|modal window|"
                     r"Escape will cancel", re.I)
# Dòng chữ ký tác giả ngắn ở cuối bài, ví dụ "Hoàng Kỳ (T/h)", "Kiên Định t/h", "... biên dịch"
VI_SIGNATURE = re.compile(r"(t/h|tổng hợp|biên dịch|lược dịch)\W*$", re.I)


def clean_vi(text: str) -> str:
    """Làm sạch một bài tiếng Việt."""
    # Chuẩn hoá bảng mã Unicode, để cùng một chữ có dấu không bị lưu thành 2 kiểu khác nhau
    text = unicodedata.normalize("NFC", str(text))
    text = MD_LINK.sub(r"\1", text)
    text = URL.sub(" ", text)
    # Một số nguồn đã tách từ sẵn bằng dấu gạch dưới ("chính_phủ"). Kiểu này chiếm 34% tin giả
    # nhưng chỉ 7% tin thật, nên phải bỏ đi, không thì model học luôn dấu "_".
    text = text.replace("_", " ")
    text = drop_sentences(text, VI_DROP)
    for pattern, repl in VI_RULES:
        text = pattern.sub(repl, text)
    lines = [SPACES.sub(" ", l).strip() for l in text.split("\n")]
    lines = [l for l in lines if l]
    # Dòng cuối mà ngắn (8 từ trở xuống) và trông giống chữ ký thì bỏ, có thể bỏ nhiều dòng liền
    while lines and len(lines[-1].split()) <= 8 and VI_SIGNATURE.search(lines[-1]):
        lines.pop()
    return finish(" ".join(lines))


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
def main(langs):
    OUT.mkdir(exist_ok=True)
    if "vi" in langs:
        clean_all_vi()
    if "en" in langs:
        clean_all_en()
    if "misinfo" in langs:
        clean_all_misinfo()
    if "health" in langs:
        clean_all_health()
    # In tóm tắt số bài mỗi nhãn của tất cả file đầu ra để kiểm tra nhanh
    for f in sorted(OUT.glob("*.csv")):
        d = pd.read_csv(f)
        c = d["label"].value_counts().sort_index().to_dict()
        print(f"{f.name:24s} {len(d):6d} bài | giả(0)={c.get(0, 0)} thật(1)={c.get(1, 0)}")


def clean_all_vi():
    # 1. Bộ tiếng Việt chính. Dùng file gốc data_vi.csv thay vì bản đã làm sạch sẵn,
    #    vì file gốc còn giữ dấu xuống dòng, nhờ đó cắt dòng chữ ký cuối bài chính xác hơn.
    vi = pd.read_csv(RAW / "data_vi.csv")
    vi["text"] = vi["text"].map(clean_vi)
    vi = dedup(vi[["text", "label"]], "vi")
    vi.to_csv(OUT / "vi_clean.csv", index=False, encoding="utf-8")

    # 2. Bài VnExpress: đều là tin thật nhưng file gốc lại ghi nhãn 0, nên sửa hết thành 1.
    #    File này dùng làm tập test bên ngoài.
    vne = pd.read_csv(RAW / "real_vnexpress.csv")
    print(f"[vnexpress] nhãn gốc: {vne['label'].value_counts().to_dict()} -> đặt toàn bộ = 1")
    vne = vne.assign(text=vne["text"].map(clean_vi), label=1)[["text", "label"]]
    vne = dedup(vne, "vnexpress")
    # Bỏ những bài trùng với bộ chính, để tập test này đúng là "chưa từng thấy"
    key = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip().str[:150]
    overlap = key(vne["text"]).isin(set(key(vi["text"])))
    print(f"[vnexpress] bỏ {overlap.sum()} bài trùng với vi_clean")
    vne[~overlap].to_csv(OUT / "vi_vnexpress_test.csv", index=False, encoding="utf-8")

    # 3. Bài từ tingia.gov.vn: bỏ các trang chuyên mục (link không kết thúc bằng .html),
    #    bỏ chữ "Chia sẻ" của nút chia sẻ bị lẫn vào đầu bài, rồi ghép tiêu đề với nội dung.
    tg = pd.read_csv(RAW / "tingia_fake.csv", encoding="utf-8-sig")
    tg = tg[tg["url"].str.endswith(".html")]
    content = tg["content"].str.replace(r"^\s*Chia sẻ\s*", "", regex=True)
    tg = pd.DataFrame({"text": (tg["title"] + ". " + content).map(clean_vi), "label": tg["label"]})
    dedup(tg, "tingia").to_csv(OUT / "vi_tingia.csv", index=False, encoding="utf-8")


def clean_all_en():
    # 4. Bộ ISOT. Giờ không dùng nữa vì nó đã nằm trong Misinfo, giữ lại để tham khảo.
    en = pd.read_csv(RAW / "data_en.csv", encoding="utf-8-sig")
    en["text"] = en["text"].map(clean_en)
    en = dedup(en[["text", "label"]], "en")
    en.to_csv(OUT / "en_clean.csv", index=False, encoding="utf-8")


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
    df.to_csv(OUT / "en_misinfo_clean.csv", index=False, encoding="utf-8")


def clean_all_health():
    # 6. CoAID (tin y tế về COVID-19). Chỉ dùng làm tập test, không train, vì:
    #    tin giả dùng được quá ít (167 bài) và nội dung bài nào cũng bị cắt còn dưới 100 từ.
    import glob
    parts = []
    for f in glob.glob(str(RAW / "data_new" / "News*COVID-19*.csv")):
        if "tweet" in f:            # bỏ các file tweet và trả lời tweet, chỉ lấy file bài báo
            continue
        d = pd.read_csv(f)
        parts.append(pd.DataFrame({"text": d["content"], "label": 0 if "Fake" in f else 1}))
    df = pd.concat(parts, ignore_index=True).dropna(subset=["text"])
    df["text"] = df["text"].astype(str).map(clean_en)
    # Ngưỡng 50 từ ở đây còn giúp loại các trang lỗi lúc thu thập dữ liệu,
    # kiểu "this website is using a security service to protect itself..."
    df = dedup(df, "health", min_words=MISINFO_MIN_WORDS)
    # Bỏ bài nào lỡ trùng với dữ liệu train
    train_path = OUT / "en_misinfo_clean.csv"
    if train_path.exists():
        key = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip().str[:150]
        overlap = key(df["text"]).isin(set(key(pd.read_csv(train_path)["text"])))
        print(f"[health] bỏ {overlap.sum()} bài trùng với en_misinfo_clean")
        df = df[~overlap]
    # Cân bằng 2 lớp: lấy ngẫu nhiên số tin thật bằng đúng số tin giả, để đoán bừa chỉ được 50%
    n = df["label"].value_counts().min()
    df = df.groupby("label", group_keys=False).sample(n=n, random_state=42).reset_index(drop=True)
    df.to_csv(OUT / "en_health_test.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    # Có thể chọn chạy riêng từng phần: vi, en, misinfo, health.
    # Lưu ý chạy health SAU misinfo, vì health cần file en_misinfo_clean.csv để lọc bài trùng.
    main(sys.argv[1:] or ["vi", "en", "misinfo", "health"])
