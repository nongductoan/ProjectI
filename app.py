"""Demo Streamlit: dự đoán một bài báo tiếng Anh là tin thật hay tin giả bằng 3 mô hình đã lưu.

Chạy:  python -m streamlit run app.py          (KHÔNG chạy bằng `python app.py`)
Mở sẵn một ví dụ và tự phân tích:  http://localhost:8501/?vidu=1   (hoặc ?vidu=2)
Không cần GPU (cả 3 mô hình dự đoán trên CPU).
"""
import html
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.tabular.predict import explain_logreg, predict_all, prepare  # noqa: E402

st.set_page_config(
    page_title="Phát hiện tin giả",
    page_icon=(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="#f7f4ee" stroke="#231d18" '
        'stroke-width="1.4"><path d="M4 3h16v18H4z"/><path fill="none" d="M7 7h10M7 11h10M7 15h6"/></svg>'
    ),
    layout="wide",
    initial_sidebar_state="collapsed",
)

REAL, FAKE, WARN = "#1f5a45", "#9e2b1f", "#7a5200"
INK, MUTED, RULE = "#231d18", "#5e5348", "#cdc3b4"
# Mô tả mỗi mô hình theo đúng đặc trưng nó dùng (xem src/tabular/features.py)
MODELS = {
    "Logistic Regression": "Dựa trên từ khóa: cân trọng số TF-IDF của từng từ và cụm hai từ.",
    "XGBoost": "Cây quyết định xét 9 số đo văn phong cùng 200 chiều nén từ TF-IDF (SVD).",
    "TabM": "Nhiều mạng nơ-ron nhỏ cùng đọc bảng số văn phong + SVD rồi lấy trung bình.",
}
SAMPLES = {
    "Tin báo chí": (
        "The Senate voted 51-49 to approve a sweeping tax bill, sending the legislation to the House of "
        "Representatives for a final vote next week, officials said. Lawmakers from both parties spent months "
        "negotiating the details, and the White House said the president would sign the measure as soon as it "
        "reaches his desk. Democrats criticized the plan, saying it would add to the federal deficit and mostly "
        "benefit large corporations, while Republican leaders argued that it would boost growth and create "
        "jobs. The bill would lower the corporate tax rate and change deductions for individuals, according to "
        "a summary released by the committee. Analysts said the final vote was expected to be close, and "
        "several members of the party had not yet said how they would vote. A spokesman for the House speaker "
        "said the chamber would take up the bill as soon as it received the text from the Senate."
    ),
    "Bài giật gân": (
        "Now we have another case that needs to be shared far and wide. A woman posted a graphic photo of her "
        "son on Facebook and the mainstream media will never show you this! The liberals are pathetic and "
        "disgusting, and they are lying to you about everything. Wake up America, because this is the truth "
        "they are hiding from all of us. Share this before they delete it, because the elites do not want you "
        "to know what is really happening in our country right now. Everyone is talking about this bombshell "
        "and nobody in the press will tell you the real story behind the scandal. It is completely insane that "
        "they think we are stupid enough to believe their rant, and the real patriots will not stay silent any "
        "longer. Tell your friends and family about this right now, because the truth is finally coming out "
        "and the corrupt establishment is terrified of what happens next."
    ),
}

PAGE_CSS = """
<style>
  @import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Playfair+Display:wght@600;800&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap");
  :root {
    --paper: #f7f4ee; --ink: #231d18; --muted: #5e5348; --rule: #cdc3b4;
    --real: #1f5a45; --fake: #9e2b1f; --warn: #7a5200;
    --display: "Playfair Display", Cambria, "Times New Roman", serif;
    --body: "Source Serif 4", Cambria, "Times New Roman", serif;
    --mono: "IBM Plex Mono", Consolas, "Courier New", monospace;
  }
  .stApp { background: var(--paper); color: var(--ink); }
  .stApp [data-testid="stMarkdownContainer"] { font-family: var(--body); }
  .stApp p, .stApp li, .stApp textarea, .stApp button p { font-family: var(--body); }
  .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
  #MainMenu, footer { visibility: hidden; }
  header[data-testid="stHeader"] { background: transparent; }
  [data-testid="stHeaderActionElements"] { display: none; }
  .stApp h1, .stApp h2, .stApp h3 { font-family: var(--display); color: var(--ink); }

  /* Đầu báo */
  .kicker { font-family: var(--mono); font-size: .76rem; letter-spacing: .1em; text-transform: uppercase;
            color: var(--fake); border-top: 4px solid var(--ink); padding-top: .5rem; }
  .stApp .masthead h1 { font-size: 3rem; font-weight: 800; line-height: 1.12; margin: .2rem 0 .1rem; padding: 0; }
  .stApp .masthead .dek { font-size: 1.08rem; color: var(--muted); margin: 0 0 .7rem; }
  .facts { font-family: var(--mono); font-size: .76rem; color: var(--muted); padding: .4rem 0;
           border-top: 1px solid var(--ink); border-bottom: 1px solid var(--ink); margin-bottom: .8rem; }

  /* Đề mục */
  .sec { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
         border-bottom: 1px solid var(--ink); padding-bottom: .3rem; margin-bottom: .2rem; }
  .sec span:first-child { font-family: var(--display); font-weight: 600; font-size: 1.25rem; }
  .sec span:last-child { font-family: var(--mono); font-size: .74rem; color: var(--muted); }

  /* Ô nhập */
  div[data-testid="stTextArea"] [data-baseweb="textarea"],
  div[data-testid="stTextArea"] [data-baseweb="base-input"] { background: transparent; border-radius: 0; }
  div[data-testid="stTextArea"] [data-baseweb="textarea"] { border: 1px solid var(--rule); border-bottom: 2px solid var(--ink); }
  div[data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within { border-color: var(--ink); }
  div[data-testid="stTextArea"] textarea { background: transparent; font-size: .95rem; line-height: 1.55; color: var(--ink); padding: .65rem .75rem; }
  div[data-testid="stTextArea"] textarea::placeholder { color: var(--muted); opacity: 1; }

  /* Nút */
  div[data-testid="stButton"] button[kind="tertiary"] { padding: 0; min-height: 0; border: 0; color: var(--ink); }
  div[data-testid="stButton"] button[kind="tertiary"] p { font-size: .92rem; text-decoration: underline;
    text-decoration-thickness: 1px; text-underline-offset: 4px; }
  div[data-testid="stButton"] button[kind="tertiary"]:hover { color: var(--fake); }
  div[data-testid="stButton"] button[kind="primary"] { background: var(--ink); border: 1px solid var(--ink);
    border-radius: 2px; color: var(--paper); }
  div[data-testid="stButton"] button[kind="primary"]:hover { background: var(--fake); border-color: var(--fake); }
  div[data-testid="stButton"] button[kind="primary"]:disabled { background: transparent; border: 1px dashed var(--muted); color: var(--muted); }

  .count { display: flex; justify-content: space-between; gap: .75rem; flex-wrap: wrap; font-family: var(--mono);
           font-size: .76rem; margin: -.55rem 0 -.35rem; }

  /* Kết luận */
  .verdict { padding: .5rem 0 .9rem; border-bottom: 3px double var(--ink); }
  .verdict .eyebrow { font-family: var(--mono); font-size: .76rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
  .verdict .word { font-family: var(--display); font-weight: 800; font-size: clamp(3rem, 7vw, 5.6rem);
                   line-height: 1.15; letter-spacing: -.01em; }
  .verdict .line { display: flex; justify-content: space-between; flex-wrap: wrap; gap: .4rem 1.5rem; font-size: 1.05rem; }
  .verdict .avg { font-family: var(--mono); font-size: .84rem; color: var(--muted); }
  .note { border-left: 3px solid var(--warn); padding: .1rem 0 .1rem .75rem; margin-top: .8rem; color: var(--warn); font-size: .93rem; }

  /* Bảng mô hình */
  .mrow { display: grid; grid-template-columns: minmax(200px, 2fr) 3fr; gap: 1.5rem; align-items: center;
          padding: .8rem 0; border-bottom: 1px solid var(--rule); }
  .mrow .name { font-family: var(--display); font-weight: 600; font-size: 1.1rem; }
  .mrow .desc { font-size: .88rem; color: var(--muted); line-height: 1.4; }
  .mrow .preal { font-family: var(--mono); font-size: .74rem; color: var(--muted); margin-top: .2rem; }
  .axis { position: relative; height: 44px; }
  .axis .base { position: absolute; left: 0; right: 0; top: 21px; height: 1px; background: var(--ink); }
  .axis .tick { position: absolute; top: 17px; width: 1px; height: 9px; background: var(--ink); }
  .axis .tick.mid { top: 9px; height: 25px; }
  .axis .mark { position: absolute; top: 3px; width: 4px; height: 37px; margin-left: -2px; }
  .axis .val { position: absolute; top: -3px; font-family: var(--mono); font-weight: 600; font-size: 1.25rem;
               white-space: nowrap; background: var(--paper); padding: 0 .2rem; line-height: 1.2; }
  .axis .val small { font-size: .72rem; font-weight: 500; margin-left: .35rem; }
  .ends { display: flex; justify-content: space-between; font-family: var(--mono); font-size: .72rem; color: var(--muted); }

  /* Chưa có kết quả */
  .empty { padding-top: .8rem; }
  .empty .head { font-family: var(--display); font-weight: 600; font-size: 2.3rem; line-height: 1.25; margin-bottom: .6rem; }
  .stApp .empty p { max-width: 34rem; color: var(--muted); }

  /* Tab */
  .stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--ink); margin-top: 1.4rem; }
  .stTabs [data-baseweb="tab"] { padding: .4rem 0; }
  .stTabs [data-baseweb="tab"] p { font-size: 1rem; }
  .stTabs [aria-selected="true"] p { font-weight: 600; }
  .stTabs [data-baseweb="tab-highlight"] { background: var(--fake); height: 3px; }
  .stTabs [data-baseweb="tab-border"] { display: none; }

  .side { border-left: 1px solid var(--rule); padding-left: 1.3rem; font-size: .93rem; }
  .side h4, .col h4 { font-family: var(--display); font-size: 1.1rem; margin: 0 0 .4rem; padding: 0; }
  .side .fine { font-size: .84rem; color: var(--muted); }
  .key { display: flex; justify-content: space-between; flex-wrap: wrap; gap: .5rem; font-family: var(--mono);
         font-size: .76rem; color: var(--muted); margin-bottom: .6rem; }
  .key b { font-weight: 500; margin-right: 1.2rem; padding-bottom: 1px; border-bottom: 3px solid; }
  .seen { font-size: 1.05rem; line-height: 1.95; max-width: 62rem; padding-bottom: .8rem; border-bottom: 1px solid var(--rule); }
  .hl { border-bottom: 2px solid; padding: 0 2px; }

  .stApp table.scores { width: 100%; border-collapse: collapse; margin: 0 0 .4rem; }
  .stApp table.scores th, .stApp table.scores td { border: 0; border-bottom: 1px solid var(--rule); padding: .45rem .6rem .45rem 0; text-align: right; }
  .stApp table.scores th { font-family: var(--mono); font-size: .74rem; font-weight: 500; color: var(--muted); border-bottom-color: var(--ink); }
  .stApp table.scores td { font-family: var(--mono); }
  .stApp table.scores th:first-child, .stApp table.scores td:first-child { text-align: left; font-family: var(--body); }
  .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--muted); opacity: 1; }
  .fine-print { font-size: .86rem; color: var(--muted); }
  .col { border-top: 1px solid var(--ink); padding-top: .7rem; font-size: .93rem; }
  .foot { font-family: var(--mono); font-size: .74rem; color: var(--muted); margin-top: 2rem; padding-top: .6rem; border-top: 4px solid var(--ink); }

  @media (max-width: 640px) {
    .stApp .masthead h1 { font-size: 2.2rem; }
    .mrow { grid-template-columns: 1fr; gap: .4rem; }
    .side { border-left: 0; padding-left: 0; }
  }
</style>
"""

st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- Dữ liệu và mô hình
@st.cache_data(show_spinner=False)
def load_summary():
    """Đọc bảng tổng hợp chỉ số kiểm thử của các mô hình từ CSV nếu có."""
    f = ROOT / "reports" / "tabular" / "summary.csv"
    return pd.read_csv(f) if f.exists() else None


@st.cache_data(show_spinner=False)
def analyze(text: str):
    """Tiền xử lý văn bản, chạy dự đoán 3 mô hình và trích xuất giải thích Logistic Regression."""
    prepared = prepare(text)
    return predict_all(text), prepared, explain_logreg(prepared, 25)


def set_text(t: str):
    """Cập nhật nội dung văn bản trong session_state và xóa kết quả phân tích cũ."""
    st.session_state["text"] = t
    st.session_state.pop("result", None)


def percent(x: float) -> str:
    return f"{x:.1%}".replace(".", ",")  # dấu thập phân kiểu Việt Nam


def render_model_row(name: str, description: str, prob_real: float) -> str:
    """Tạo HTML cho một dòng kết quả: mô tả bên trái, trục xác suất đơn sắc bên phải."""
    is_real = prob_real >= 0.5
    color = REAL if is_real else FAKE
    conf = prob_real if is_real else 1 - prob_real
    conf_text = "&gt;99,9%" if conf > 0.999 else percent(conf)
    pos = prob_real * 100
    # con số đặt sát vạch, về phía còn chỗ trống
    side = f"right:calc({100 - pos:.1f}% + 9px)" if is_real else f"left:calc({pos:.1f}% + 9px)"
    ticks = "".join(
        f'<div class="tick{" mid" if t == 50 else ""}" style="left:{t}%"></div>' for t in (0, 25, 50, 75, 100)
    )
    p_text = f"{prob_real:.2f}".replace(".", ",")
    return (
        f'<div class="mrow">'
        f'<div><div class="name">{html.escape(name)}</div><div class="desc">{html.escape(description)}</div>'
        f'<div class="preal">P(thật) = {p_text}</div></div>'
        f'<div><div class="axis"><div class="base"></div>{ticks}'
        f'<div class="mark" style="left:{pos:.1f}%;background:{color}"></div>'
        f'<div class="val" style="{side};color:{color}">{conf_text}<small>{"thật" if is_real else "giả"}</small></div></div>'
        f'<div class="ends"><span>Giả</span><span>ngưỡng 0,5</span><span>Thật</span></div></div>'
        f'</div>'
    )


def section(title: str, hint: str) -> None:
    st.markdown(f'<div class="sec"><span>{title}</span><span>{hint}</span></div>', unsafe_allow_html=True)


# Mở sẵn ví dụ qua URL (?vidu=1 hoặc ?vidu=2) để trình bày demo nhanh
if "text" not in st.session_state:
    st.session_state["text"] = ""
    v = st.query_params.get("vidu")
    if v in ("1", "2"):
        st.session_state["text"] = list(SAMPLES.values())[int(v) - 1]
        st.session_state["auto"] = True

# ---------------------------------------------------------------- Phần đầu trang
st.markdown(
    """
<div class="masthead">
<div class="kicker">Đồ án · Phát hiện tin giả tiếng Anh</div>
<h1>Tin này thật hay giả?</h1>
<p class="dek">Dán một bài báo tiếng Anh. Ba mô hình chấm riêng từng bài, rồi chỉ ra những từ đã đẩy kết luận về một phía.</p>
<div class="facts">Học từ 27.480 bài, cân bằng 50/50 · 3 mô hình · đọc tối đa 200 từ mỗi bài · đã xoá dấu vết nguồn tin</div>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([1, 2], gap="large")

# ---------------------------------------------------------------- Cột trái: nhập bài
with left:
    section("Bài cần xét", "tiếng Anh")
    with st.container(horizontal=True, gap="medium"):
        for name, sample in SAMPLES.items():
            st.button(name, help="Nạp bài ví dụ vào ô bên dưới", on_click=set_text, args=(sample,), type="tertiary")
        st.button("Xoá", on_click=set_text, args=("",), type="tertiary")

    text = st.text_area(
        "Nội dung bài báo",
        key="text",
        height=188,
        label_visibility="collapsed",
        placeholder="Dán bài báo tiếng Anh vào đây, nên từ khoảng 150 từ.",
    )
    n_raw = len(re.findall(r"[A-Za-z0-9']+", text))
    count_color = REAL if n_raw >= 150 else (WARN if n_raw >= 60 else MUTED)
    if n_raw >= 150:
        count_hint = "đủ để chấm ổn định"
    elif n_raw >= 60:
        count_hint = "hơi ngắn, nên khoảng 150 từ trở lên"
    elif n_raw:
        count_hint = "quá ngắn để chấm ổn định"
    else:
        count_hint = "chưa có bài"
    st.markdown(
        f'<div class="count" style="color:{count_color}"><span>{n_raw} từ — {count_hint}</span></div>',
        unsafe_allow_html=True,
    )
    clicked = st.button("Phân tích bài báo", type="primary", width="stretch", disabled=not text.strip())

    if (clicked or st.session_state.pop("auto", False)) and text.strip():
        with st.spinner("Ba mô hình đang đọc bài..."):
            st.session_state["result"] = (text, *analyze(text))

result = st.session_state.get("result")
if result and result[0] != text:  # nội dung đã đổi sau lần phân tích trước
    result = None

# ---------------------------------------------------------------- Cột phải: kết quả
with right:
    if not result:
        section("Kết luận", "đang chờ bài")
        st.markdown(
            """
<div class="empty">
<div class="head">Chưa có bài nào để xét.</div>
<p>Dán bài vào ô bên trái hoặc mở một bài ví dụ, rồi bấm <b>Phân tích bài báo</b>.</p>
<p>Mỗi mô hình trả về xác suất bài là <b>tin thật</b>: vạch nằm càng về bên phải càng nghiêng về Thật, càng về bên trái càng nghiêng về Giả.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        _, res, prepared, contrib = result
        probs = {k: v["prob_real"] for k, v in res.items()}
        n_real = sum(p >= 0.5 for p in probs.values())
        avg = sum(probs.values()) / len(probs)
        if n_real in (0, 3):
            is_real = n_real == 3
            c, word = (REAL, "TIN THẬT") if is_real else (FAKE, "TIN GIẢ")
            sub = f"3 mô hình, cả 3 đều nghiêng về {'Thật' if is_real else 'Giả'}."
        else:
            c, word = WARN, "CHƯA CHẮC"
            sub = f"3 mô hình chia phe: {n_real} nghiêng về Thật, {3 - n_real} về Giả. Đừng tin kết quả này."

        section("Kết luận", "vạch càng sang phải càng thật")
        st.markdown(
            f'<div class="verdict"><div class="word" style="color:{c}">{word}</div>'
            f'<div class="line"><span>{sub}</span>'
            f'<span class="avg">xác suất tin thật trung bình {avg:.0%}</span></div></div>',
            unsafe_allow_html=True,
        )

        n_prep = len(prepared.split())
        if n_prep < 100:
            st.markdown(
                f'<div class="note">Sau khi xử lý bài chỉ còn <b>{n_prep} từ</b>. Mô hình học trên đoạn 200 từ '
                "nên với bài ngắn kết quả kém tin cậy.</div>",
                unsafe_allow_html=True,
            )

        rows = "".join(render_model_row(name, MODELS[name], p) for name, p in probs.items())
        st.markdown(rows, unsafe_allow_html=True)

# ---------------------------------------------------------------- Phần dưới: giải thích và thông tin
tab1, tab2, tab3 = st.tabs(["Giải thích kết quả", "Văn bản mô hình nhìn thấy", "Về mô hình"])

with tab1:
    if not result:
        st.caption("Chưa có bài: phân tích xong, những từ nặng ký nhất sẽ hiện ở đây.")
    else:
        _, _, prepared, contrib = result
        df = pd.DataFrame(contrib[:12], columns=["word", "contrib"])
        df["hướng"] = df.contrib.map(lambda x: "kéo về Thật" if x > 0 else "kéo về Giả")
        c1, c2 = st.columns([2, 1], gap="large")
        with c1:
            chart = (
                alt.Chart(df)
                .mark_bar(height=13)
                .encode(
                    x=alt.X("contrib:Q", title="Đóng góp (âm: kéo về Giả · dương: kéo về Thật)"),
                    y=alt.Y("word:N", sort=alt.EncodingSortField("contrib", order="descending"), title=None),
                    color=alt.Color(
                        "hướng:N",
                        legend=None,
                        scale=alt.Scale(domain=["kéo về Thật", "kéo về Giả"], range=[REAL, FAKE]),
                    ),
                    tooltip=[
                        alt.Tooltip("word:N", title="Từ"),
                        alt.Tooltip("contrib:Q", title="Đóng góp", format=".3f"),
                        alt.Tooltip("hướng:N", title="Hướng"),
                    ],
                )
                .properties(height=max(240, 30 * len(df)), background="transparent")
                .configure_view(strokeWidth=0)
                .configure_axis(
                    labelFont="IBM Plex Mono, Consolas, monospace",
                    titleFont="IBM Plex Mono, Consolas, monospace",
                    labelFontSize=12,
                    titleFontSize=11,
                    titleFontWeight="normal",
                    labelColor=INK,
                    titleColor=MUTED,
                    gridColor=RULE,
                    domainColor=INK,
                    tickColor=INK,
                )
            )
            st.altair_chart(chart, width="stretch", theme=None)
        with c2:
            st.markdown(
                """
<div class="side">
<h4>Đọc biểu đồ thế nào</h4>
<p>Đây là giải thích của <b>Logistic Regression</b>, mô hình duy nhất trong ba mô hình có trọng số rõ ràng cho từng từ.</p>
<p>Thanh <b style="color:#1f5a45">xanh rêu</b> kéo bài về phía tin thật, thanh <b style="color:#9e2b1f">đỏ son</b> kéo về phía tin giả.</p>
<p>Đóng góp = TF-IDF của từ trong bài × trọng số mô hình.</p>
<p class="fine">Các từ tường thuật như <i>said</i>, <i>mr</i>, <i>ms</i> thường nghiêng về tin thật vì đó là văn phong báo chí, không phải bằng chứng nội dung đúng.</p>
</div>
""",
                unsafe_allow_html=True,
            )

with tab2:
    if not result:
        st.caption("Chưa có bài: phân tích xong, đoạn văn đã tiền xử lý sẽ hiện ở đây.")
    else:
        _, _, prepared, contrib = result
        uni = [(w, v) for w, v in contrib if " " not in w and w not in ENGLISH_STOP_WORDS]
        top = max((abs(v) for _, v in uni), default=1) or 1
        weights = {w: v for w, v in uni[:15] if abs(v) >= 0.15 * top}  # chỉ tô các từ ảnh hưởng rõ
        spans = []
        for tok in prepared.split():
            core = tok.strip(".,")
            v = weights.get(core)
            if v is None:
                spans.append(html.escape(tok))
            else:
                a = 0.10 + 0.22 * abs(v) / top
                rgb = "31,90,69" if v > 0 else "158,43,31"
                spans.append(
                    f'<span class="hl" style="background:rgba({rgb},{a:.2f});border-color:rgb({rgb})" '
                    f'title="{html.escape(core)}: {v:+.3f}">{html.escape(tok)}</span>'
                )
        st.markdown(
            f'<div class="key"><span><b style="border-color:{REAL};color:{REAL}">từ kéo về Thật</b>'
            f'<b style="border-color:{FAKE};color:{FAKE}">từ kéo về Giả</b></span>'
            f'<span>{len(prepared.split())} từ sau xử lý · nền đậm hơn = ảnh hưởng mạnh hơn</span></div>'
            f'<div class="seen">{" ".join(spans)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="fine-print">Trước khi đưa vào mô hình, văn bản được xử lý giống hệt lúc huấn luyện: xoá tên báo, '
            "ngày tháng, chỉ giữ chữ thường, chữ số, dấu chấm và phẩy; bài đủ dài thì bỏ câu đầu và lấy 200 từ kế tiếp.</p>",
            unsafe_allow_html=True,
        )

with tab3:
    summ = load_summary()
    if summ is not None:
        vn = lambda x: f"{x:.3f}".replace(".", ",")  # dấu thập phân kiểu Việt Nam
        rows = ""
        for name, feats in [("Logistic Regression", "TF-IDF (thưa)"), ("XGBoost", "phong cách+SVD"), ("TabM", "phong cách+SVD")]:
            r = summ[(summ.model == name) & (summ.features == feats)]
            if len(r):
                r = r.iloc[0]
                rows += (
                    f"<tr><td>{name}</td><td>{vn(r.f1_fake_mean)}</td>"
                    f"<td>± {vn(r.f1_fake_std)}</td><td>{vn(r.accuracy_mean)}</td></tr>"
                )
        st.markdown(
            '<p>Trên tập kiểm tra, trung bình 3 lần chia dữ liệu:</p>'
            '<table class="scores"><thead><tr><th>Mô hình</th><th>F1 (tin giả)</th><th>Độ lệch</th><th>Accuracy</th></tr></thead>'
            f"<tbody>{rows}</tbody></table>"
            '<p class="fine-print">Chênh lệch giữa Logistic Regression và TabM nằm trong sai số đo, nên không thể nói mô hình nào hơn.</p>',
            unsafe_allow_html=True,
        )

    i1, i2 = st.columns(2, gap="large")
    with i1:
        st.markdown(
            """
<div class="col">
<h4>Dữ liệu huấn luyện</h4>
<p>Bộ <b>Misinfo</b> (khoảng 79.000 bài) được làm sạch còn <b>27.480 bài</b>, cân bằng 50/50 trong từng chủ đề và chuẩn hóa đúng 200 từ mỗi bài. Các dấu vết giúp nhận diện nguồn tin (tên báo, ngày tháng, dấu câu đặc trưng, câu mở đầu kiểu hãng tin, chân trang...) đã được loại bỏ.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            """
<div class="col">
<h4>Hạn chế cần biết</h4>
<p>Nhãn của bộ dữ liệu nhiều khả năng phản ánh <i>loại nguồn tin</i> hơn là tính đúng/sai của từng sự kiện, và mô hình chỉ được kiểm tra trên tin chính trị – thời sự Mỹ giai đoạn 2016–2017. Với bài ngoài chủ đề hoặc quá ngắn, kết quả có thể sai lệch. <b>Đây là demo học thuật, không dùng để kết luận tin thật hay giả ngoài thực tế.</b></p>
</div>
""",
            unsafe_allow_html=True,
        )

st.markdown('<div class="foot">Logistic Regression · XGBoost · TabM — demo học thuật phát hiện tin giả</div>', unsafe_allow_html=True)
