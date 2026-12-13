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
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.tabular.predict import explain_logreg, predict_all, prepare  # noqa: E402

st.set_page_config(page_title="Phát hiện tin giả", page_icon="📰", layout="wide",
                   initial_sidebar_state="collapsed")

REAL, FAKE, WARN = "#059669", "#dc2626", "#d97706"
MODELS = {"Logistic Regression": "TF-IDF", "XGBoost": "Phong cách + SVD", "TabM": "Phong cách + SVD"}
SAMPLES = {
    "📰 Tin báo chí": (
        "The Senate voted 51-49 to approve a sweeping tax bill, sending the legislation to the House of "
        "Representatives for a final vote next week, officials said. Lawmakers from both parties spent months "
        "negotiating the details, and the White House said the president would sign the measure as soon as it "
        "reaches his desk. Democrats criticized the plan, saying it would add to the federal deficit and mostly "
        "benefit large corporations, while Republican leaders argued that it would boost growth and create "
        "jobs. The bill would lower the corporate tax rate and change deductions for individuals, according to "
        "a summary released by the committee. Analysts said the final vote was expected to be close, and "
        "several members of the party had not yet said how they would vote. A spokesman for the House speaker "
        "said the chamber would take up the bill as soon as it received the text from the Senate."),
    "⚠️ Bài giật gân": (
        "Now we have another case that needs to be shared far and wide. A woman posted a graphic photo of her "
        "son on Facebook and the mainstream media will never show you this! The liberals are pathetic and "
        "disgusting, and they are lying to you about everything. Wake up America, because this is the truth "
        "they are hiding from all of us. Share this before they delete it, because the elites do not want you "
        "to know what is really happening in our country right now. Everyone is talking about this bombshell "
        "and nobody in the press will tell you the real story behind the scandal. It is completely insane that "
        "they think we are stupid enough to believe their rant, and the real patriots will not stay silent any "
        "longer. Tell your friends and family about this right now, because the truth is finally coming out "
        "and the corrupt establishment is terrified of what happens next."),
}

PAGE_CSS = f"""
<style>
  .block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1200px; }}
  #MainMenu, footer {{ visibility: hidden; }}
  .hero {{ background: linear-gradient(120deg, #312e81 0%, #4f46e5 55%, #7c3aed 100%); color: #fff;
           border-radius: 18px; padding: 1.6rem 2rem; margin-bottom: 1.4rem;
           box-shadow: 0 10px 30px rgba(79,70,229,.25); }}
  .hero h1 {{ color: #fff; font-size: 2rem; margin: .2rem 0 .3rem 0; padding: 0; }}
  .hero p {{ color: #e0e7ff; margin: 0; font-size: 1rem; }}
  .hero-tag {{ display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
               border-radius: 999px; padding: .15rem .7rem; font-size: .78rem; letter-spacing: .03em; }}
  .hero-stats {{ display: flex; gap: .6rem; flex-wrap: wrap; margin-top: 1rem; }}
  .hero-stat {{ background: rgba(255,255,255,.12); border-radius: 12px; padding: .45rem .9rem; font-size: .85rem; }}
  .hero-stat b {{ font-size: 1.05rem; margin-right: .25rem; }}
  .step {{ font-weight: 700; font-size: 1.05rem; color: #312e81; margin: .1rem 0 .5rem 0; }}
  .step span {{ display: inline-flex; width: 1.6rem; height: 1.6rem; border-radius: 50%; background: #4f46e5;
                color: #fff; align-items: center; justify-content: center; font-size: .85rem; margin-right: .45rem; }}
  .verdict {{ border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: 1rem; border: 1px solid; }}
  .verdict .lbl {{ font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; opacity: .8; }}
  .verdict .big {{ font-size: 1.7rem; font-weight: 800; margin: .1rem 0; }}
  .verdict .sub {{ font-size: .92rem; opacity: .9; }}
  .mcard {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 16px; padding: 1rem 1.1rem;
            box-shadow: 0 2px 10px rgba(17,24,39,.05); height: 100%; }}
  .mname {{ font-weight: 700; font-size: 1rem; color: #111827; min-height: 2.6em; line-height: 1.3; }}
  .mfeat {{ font-size: .78rem; color: #6b7280; margin-bottom: .7rem; }}
  .badge {{ display: inline-block; font-weight: 700; font-size: .8rem; letter-spacing: .04em; color: #fff;
            border-radius: 999px; padding: .22rem .75rem; }}
  .conf {{ font-size: 1.9rem; font-weight: 800; margin-top: .5rem; line-height: 1.1; }}
  .conf-l {{ font-size: .78rem; color: #6b7280; margin-bottom: .7rem; }}
  .track {{ position: relative; height: 10px; border-radius: 999px;
            background: linear-gradient(90deg, {FAKE} 0%, #fca5a5 35%, #e5e7eb 50%, #6ee7b7 65%, {REAL} 100%); }}
  .needle {{ position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 3px; background: #111827;
             transform: translateX(-2px); box-shadow: 0 0 0 2px #fff; }}
  .scale {{ display: flex; justify-content: space-between; font-size: .72rem; color: #6b7280; margin-top: .35rem; }}
  .empty {{ border: 2px dashed #c7d2fe; border-radius: 16px; padding: 2rem 1.5rem; background: #fff;
            color: #4b5563; }}
  .empty h4 {{ margin-top: 0; color: #312e81; }}
  .empty li {{ margin-bottom: .35rem; }}
  .hl {{ border-radius: 4px; padding: 0 2px; }}
  .textbox {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 1rem 1.2rem;
              line-height: 1.9; font-size: .95rem; }}
  .legend span {{ display: inline-block; border-radius: 4px; padding: 0 .4rem; margin-right: .5rem; font-size: .82rem; }}
  .kpi {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 14px; padding: .9rem 1rem; }}
  .kpi .n {{ font-size: .85rem; color: #6b7280; }}
  .kpi .v {{ font-size: 1.5rem; font-weight: 800; color: #111827; }}
  .kpi .s {{ font-size: .78rem; color: #6b7280; }}
  .foot {{ text-align: center; color: #9ca3af; font-size: .8rem; margin-top: 2rem; }}
</style>
"""

st.markdown(PAGE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- Dữ liệu và mô hình
@st.cache_data(show_spinner=False)
def load_summary():
    f = ROOT / "reports" / "tabular" / "summary.csv"
    return pd.read_csv(f) if f.exists() else None


@st.cache_data(show_spinner=False)
def analyze(text: str):
    prepared = prepare(text)
    return predict_all(text), prepared, explain_logreg(prepared, 25)


def set_text(t: str):
    st.session_state["text"] = t
    st.session_state.pop("result", None)


# Mở sẵn ví dụ qua URL (?vidu=1 hoặc ?vidu=2) để trình bày demo nhanh
if "text" not in st.session_state:
    st.session_state["text"] = ""
    v = st.query_params.get("vidu")
    if v in ("1", "2"):
        st.session_state["text"] = list(SAMPLES.values())[int(v) - 1]
        st.session_state["auto"] = True

# ---------------------------------------------------------------- Phần đầu trang
st.markdown("""
<div class="hero">
  <span class="hero-tag">ĐỒ ÁN · PHÁT HIỆN TIN GIẢ TIẾNG ANH</span>
  <h1>📰 Tin này thật hay giả?</h1>
  <p>Dán một bài báo tiếng Anh, ba mô hình học máy sẽ cùng đánh giá và giải thích từ nào ảnh hưởng tới quyết định.</p>
  <div class="hero-stats">
    <div class="hero-stat"><b>3</b>mô hình</div>
    <div class="hero-stat"><b>27.480</b>bài huấn luyện, cân bằng 50/50</div>
    <div class="hero-stat"><b>200</b>từ mỗi bài</div>
    <div class="hero-stat">Đã loại bỏ dấu vết nguồn tin</div>
  </div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([5, 6], gap="large")

# ---------------------------------------------------------------- Cột trái: nhập bài
with left:
    st.markdown('<div class="step"><span>1</span>Nhập bài báo</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    for col, (name, sample) in zip((b1, b2), SAMPLES.items()):
        col.button(name, help="Nạp bài ví dụ vào ô bên dưới", on_click=set_text, args=(sample,), width="stretch")
    b3.button("🗑️ Xoá", on_click=set_text, args=("",), width="stretch")

    text = st.text_area("Nội dung bài báo", key="text", height=320, label_visibility="collapsed",
                        placeholder="Dán bài báo tiếng Anh vào đây (nên từ khoảng 150 từ trở lên)...")
    n_raw = len(re.findall(r"[A-Za-z0-9']+", text))
    color = REAL if n_raw >= 150 else (WARN if n_raw >= 60 else "#9ca3af")
    st.markdown(f'<div style="font-size:.85rem;color:{color};margin-top:-.4rem">● {n_raw} từ'
                f'{" · đủ dài để mô hình đánh giá tốt" if n_raw >= 150 else " · nên dài hơn để kết quả đáng tin"}'
                '</div>', unsafe_allow_html=True)
    st.write("")
    clicked = st.button("Phân tích bài báo", type="primary", width="stretch", disabled=not text.strip())

    if (clicked or st.session_state.pop("auto", False)) and text.strip():
        with st.spinner("Ba mô hình đang đọc bài..."):
            st.session_state["result"] = (text, *analyze(text))

result = st.session_state.get("result")
if result and result[0] != text:      # nội dung đã đổi sau lần phân tích trước
    result = None

# ---------------------------------------------------------------- Cột phải: kết quả
with right:
    st.markdown('<div class="step"><span>2</span>Kết quả</div>', unsafe_allow_html=True)
    if not result:
        st.markdown("""
        <div class="empty">
          <h4>Kết quả sẽ hiện ở đây</h4>
          <ol>
            <li>Dán một bài báo tiếng Anh, hoặc bấm một <b>ví dụ</b> có sẵn.</li>
            <li>Bấm <b>Phân tích bài báo</b>.</li>
            <li>Xem kết luận của từng mô hình, mức độ đồng thuận, và phần giải thích bên dưới.</li>
          </ol>
          <p style="font-size:.85rem;color:#6b7280;margin:0">Mỗi mô hình trả về xác suất bài là <b>tin thật</b>.
          Kim trên thanh màu càng lệch về phải thì càng giống tin thật, lệch về trái thì càng giống tin giả.</p>
        </div>""", unsafe_allow_html=True)
    else:
        _, res, prepared, contrib = result
        probs = {k: v["prob_real"] for k, v in res.items()}
        n_real = sum(p >= 0.5 for p in probs.values())
        avg = sum(probs.values()) / len(probs)
        if n_real in (0, 3):
            is_real = n_real == 3
            c, word = (REAL, "TIN THẬT") if is_real else (FAKE, "TIN GIẢ")
            bg = "#ecfdf5" if is_real else "#fef2f2"
            sub = f"Cả 3 mô hình đồng ý · xác suất tin thật trung bình {avg:.0%}"
        else:
            c, word, bg = WARN, "CHƯA CHẮC CHẮN", "#fffbeb"
            sub = f"Các mô hình không thống nhất ({n_real}/3 cho là tin thật) · nên xem kết quả này kém tin cậy"
        st.markdown(f'<div class="verdict" style="background:{bg};border-color:{c}33;color:{c}">'
                    f'<div class="lbl">Kết luận chung</div><div class="big">{word}</div>'
                    f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)

        n_prep = len(prepared.split())
        if n_prep < 100:
            st.warning(f"Văn bản chỉ còn **{n_prep} từ** sau khi xử lý. Mô hình học trên đoạn 200 từ nên kết quả "
                       "với bài ngắn kém tin cậy.")

        cols = st.columns(3, gap="small")
        for col, (name, p) in zip(cols, probs.items()):
            is_real = p >= 0.5
            c = REAL if is_real else FAKE
            conf = p if is_real else 1 - p
            col.markdown(f"""
            <div class="mcard">
              <div class="mname">{name}</div><div class="mfeat">{MODELS[name]}</div>
              <span class="badge" style="background:{c}">{"TIN THẬT" if is_real else "TIN GIẢ"}</span>
              <div class="conf" style="color:{c}">{"&gt;99,9%" if conf > 0.999 else f"{conf:.1%}".replace(".", ",")}</div>
              <div class="conf-l">độ tin cậy của mô hình</div>
              <div class="track"><div class="needle" style="left:{p * 100:.1f}%"></div></div>
              <div class="scale"><span>Giả</span><span>P(thật) = {p:.2f}</span><span>Thật</span></div>
            </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- Phần dưới: giải thích và thông tin
st.write("")
tab1, tab2, tab3 = st.tabs(["🔍 Giải thích kết quả", "📝 Văn bản mô hình nhìn thấy", "ℹ️ Về mô hình và dữ liệu"])

with tab1:
    if not result:
        st.caption("Phân tích một bài báo để xem những từ ảnh hưởng nhiều nhất tới quyết định.")
    else:
        _, _, prepared, contrib = result
        df = pd.DataFrame(contrib[:12], columns=["word", "contrib"])
        df["hướng"] = df.contrib.map(lambda x: "kéo về Thật" if x > 0 else "kéo về Giả")
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            chart = (alt.Chart(df).mark_bar(cornerRadius=4, height=16)
                     .encode(x=alt.X("contrib:Q", title="Đóng góp  (âm: kéo về Giả  ·  dương: kéo về Thật)"),
                             y=alt.Y("word:N", sort=alt.EncodingSortField("contrib", order="descending"),
                                     title=None, axis=alt.Axis(labelFontSize=13)),
                             color=alt.Color("hướng:N", legend=None,
                                             scale=alt.Scale(domain=["kéo về Thật", "kéo về Giả"],
                                                             range=[REAL, FAKE])),
                             tooltip=[alt.Tooltip("word:N", title="Từ"),
                                      alt.Tooltip("contrib:Q", title="Đóng góp", format=".3f"),
                                      alt.Tooltip("hướng:N", title="Hướng")])
                     .properties(height=max(220, 30 * len(df))))
            st.altair_chart(chart, width="stretch")
        with c2:
            st.markdown("**Cách đọc biểu đồ**")
            st.markdown("Đây là giải thích của **Logistic Regression**, mô hình duy nhất trong ba mô hình có trọng "
                        "số rõ ràng cho từng từ.\n\n"
                        "- Thanh **xanh**: từ kéo bài về phía tin thật.\n"
                        "- Thanh **đỏ**: từ kéo bài về phía tin giả.\n\n"
                        "Đóng góp = giá trị TF-IDF của từ trong bài × trọng số của từ trong mô hình.")
            st.caption("Lưu ý: các từ kiểu tường thuật như *said*, *mr*, *ms* thường kéo về phía tin thật. Đó là "
                       "phong cách viết của báo chí, không phải bằng chứng nội dung là đúng.")

with tab2:
    if not result:
        st.caption("Phân tích một bài báo để xem văn bản sau khi xử lý.")
    else:
        _, _, prepared, contrib = result
        uni = [(w, v) for w, v in contrib if " " not in w and w not in ENGLISH_STOP_WORDS]
        top = max((abs(v) for _, v in uni), default=1) or 1
        weights = {w: v for w, v in uni[:15] if abs(v) >= 0.15 * top}   # chỉ tô các từ ảnh hưởng rõ
        spans = []
        for tok in prepared.split():
            core = tok.strip(".,")
            v = weights.get(core)
            if v is None:
                spans.append(html.escape(tok))
            else:
                a = 0.15 + 0.55 * abs(v) / top
                rgb = "5,150,105" if v > 0 else "220,38,38"
                spans.append(f'<span class="hl" style="background:rgba({rgb},{a:.2f})" '
                             f'title="{html.escape(core)}: {v:+.3f}">{html.escape(tok)}</span>')
        st.markdown('<div class="legend"><span style="background:rgba(5,150,105,.35)">từ kéo về Thật</span>'
                    '<span style="background:rgba(220,38,38,.35)">từ kéo về Giả</span>'
                    f'<span style="color:#6b7280">{len(prepared.split())} từ · chỉ tô những từ ảnh hưởng rõ nhất · đậm hơn = mạnh hơn</span></div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="textbox">{" ".join(spans)}</div>', unsafe_allow_html=True)
        st.caption("Trước khi đưa vào mô hình, văn bản được xử lý giống hệt lúc huấn luyện: xoá tên báo, ngày tháng, "
                   "chỉ giữ chữ thường, chữ số, dấu chấm và phẩy; bài đủ dài thì bỏ câu đầu và lấy 200 từ kế tiếp.")

with tab3:
    summ = load_summary()
    if summ is not None:
        st.markdown("**Điểm F1 (lớp tin giả) trên tập kiểm tra, trung bình 3 lần chia dữ liệu**")
        kcols = st.columns(3)
        for col, (name, feats) in zip(kcols, [("Logistic Regression", "TF-IDF (thưa)"),
                                              ("XGBoost", "phong cách+SVD"), ("TabM", "phong cách+SVD")]):
            r = summ[(summ.model == name) & (summ.features == feats)]
            if len(r):
                r = r.iloc[0]
                vn = lambda x: f"{x:.3f}".replace(".", ",")      # dấu thập phân kiểu Việt Nam
                col.markdown(f'<div class="kpi"><div class="n">{name}</div>'
                             f'<div class="v">{vn(r.f1_fake_mean)}</div>'
                             f'<div class="s">± {vn(r.f1_fake_std)} · accuracy {vn(r.accuracy_mean)}</div></div>',
                             unsafe_allow_html=True)
        st.caption("Chênh lệch giữa Logistic Regression và TabM nằm trong sai số đo, nên không thể nói mô hình nào hơn.")
    st.markdown("""
**Dữ liệu.** Bộ Misinfo (khoảng 79.000 bài) được làm sạch còn **27.480 bài**, cân bằng 50/50 trong từng chủ đề,
mỗi bài đúng 200 từ, sau khi xoá các dấu vết giúp đoán nguồn tin (tên báo, ngày tháng, dấu câu đặc trưng, câu mở đầu
kiểu hãng tin, chân trang...).

**Hạn chế.** Nhãn của bộ dữ liệu nhiều khả năng phản ánh *loại nguồn tin* chứ không phải đúng/sai của từng nội dung,
và mô hình chỉ được kiểm tra trên chính trị, thời sự Mỹ khoảng 2016–2017. Với bài ngoài chủ đề này hoặc bài quá ngắn,
kết quả có thể sai. **Đây là sản phẩm học thuật, không dùng để kết luận một tin là đúng hay sai.**
""")

st.markdown('<div class="foot">Logistic Regression · XGBoost · TabM — demo học thuật</div>', unsafe_allow_html=True)
