import base64
import os
import re
import docx
import speech_recognition as sr
import streamlit as st

st.set_page_config(
    page_title="Замын цагдаагийн AI туслах",
    page_icon="🛡️",
    layout="wide"
)

def find_latest_video():
    vids = [
        f for f in os.listdir(".")
        if f.lower().endswith((".mp4", ".mov", ".webm"))
        and not f.startswith("temp_")
    ]
    if not vids:
        return None
    vids.sort(key=lambda f: os.path.getmtime(f), reverse=True)
    return vids[0]

def get_video_mime(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mov":
        return "video/quicktime"
    if ext == ".webm":
        return "video/webm"
    return "video/mp4"

video_path = find_latest_video()

# --- 🎬 АРЫН ХӨДӨЛГӨӨНТ БИЧЛЭГ ---
if video_path:
    with open(video_path, "rb") as vf:
        b64_video = base64.b64encode(vf.read()).decode()
    mime_type = get_video_mime(video_path)
    st.markdown(f"""
        <style>
        .bg-video-wrap {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            z-index: -2;
            overflow: hidden;
            pointer-events: none;
        }}
        .bg-video-wrap video {{
            width: 100%;
            height: 100%;
            object-fit: cover;
        }}
        .bg-video-overlay {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background: rgba(5, 11, 20, 0.72);
            z-index: -1;
            pointer-events: none;
        }}
        .stApp {{
            background: transparent !important;
        }}
        </style>
        <div class="bg-video-wrap">
            <video autoplay loop muted playsinline>
                <source src="data:{mime_type};base64,{b64_video}" type="{mime_type}">
            </video>
        </div>
        <div class="bg-video-overlay"></div>
    """, unsafe_allow_html=True)

# --- 🎨 ХӨХ ӨНГӨТЭЙ ТЕХНОЛОГИЙН ДИЗАЙН БОЛОН CSS ---
st.markdown("""
    <style>
    .stApp {{
        color: #e0f2fe;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }}
    .hero-container {{
        text-align: center;
        padding: 30px 20px;
        background: rgba(13, 27, 42, 0.82);
        border-radius: 15px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 180, 216, 0.35);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
        margin-bottom: 30px;
    }}
    .main-title {{
        font-size: 2.8rem;
        background: linear-gradient(90deg, #38bdf8, #00b4d8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        margin-bottom: 5px;
    }}
    .sub-title {{
        font-size: 1.3rem;
        color: #93c5fd;
        font-weight: 500;
        letter-spacing: 1px;
    }}
    .stTextInput input {{
        background-color: rgba(27, 38, 59, 0.9) !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        border: 2px solid #00b4d8 !important;
        padding: 12px !important;
        font-size: 1.1rem !important;
    }}
    .result-card {{
        background: rgba(27, 38, 59, 0.88);
        padding: 22px;
        border-radius: 12px;
        border-left: 6px solid #00b4d8;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5);
        margin-bottom: 20px;
        backdrop-filter: blur(6px);
        border-top: 1px solid rgba(255, 255, 255, 0.06);
    }}
    .result-header-row {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 12px;
    }}
    .law-badge {{
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.92rem;
        font-weight: 600;
    }}
    .nav-link-box a {{
        color: #7dd3fc !important;
        text-decoration: none;
        font-size: 0.98rem;
        display: block;
        padding: 6px 0;
    }}
    .nav-link-box a:hover {{
        color: #38bdf8 !important;
        text-decoration: underline;
    }}
    mark.hl {{
        background-color: rgba(56, 189, 248, 0.28);
        color: #ffffff;
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: 600;
    }}
    [data-testid="stSidebar"] {{
        background-color: rgba(11, 19, 43, 0.95);
    }}
    </style>
""".replace("{{", "{").replace("}}", "}"), unsafe_allow_html=True)

def find_docx_file():
    preferred = ["huuli.docx", "хууль.docx", "zorchil.docx"]
    for name in preferred:
        if os.path.exists(name):
            return name
    all_docx = [f for f in os.listdir(".") if f.lower().endswith(".docx") and not f.startswith("~$")]
    return all_docx[0] if all_docx else None

def find_latest_logo():
    imgs = [
        f for f in os.listdir(".")
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        and not f.startswith("temp_")
    ]
    if not imgs:
        return None
    imgs.sort(key=lambda f: os.path.getmtime(f), reverse=True)
    return imgs[0]

def get_law_label(fname):
    if not fname:
        return "Зөрчлийн тухай хууль 14.7"
    low = fname.lower()
    if "huuli" in low or "хууль" in low or "zorchil" in low:
        return "Зөрчлийн тухай хууль 14.7"
    return os.path.splitext(fname)[0]

logo_path = find_latest_logo()
file_name = find_docx_file()
law_label = get_law_label(file_name)

with st.sidebar:
    if logo_path:
        st.image(logo_path, width=140)
    else:
        st.image("https://img.icons8.com/color/144/police-badge.png", width=140)

    st.markdown("<h2 style='color: #38bdf8; font-size: 1.2rem; margin-top: 10px;'>Тээврийн Цагдаагийн Алба</h2>", unsafe_allow_html=True)
    st.markdown("""
        <div class="nav-link-box">
            <a href="https://transportation.police.gov.mn/" target="_blank">🌐 ТЦА албан ёсны цахим хуудас</a>
            <a href="https://transportation.police.gov.mn/feedback" target="_blank">✉️ ТЦА холбоо барих</a>
            <a href="https://police.gov.mn/" target="_blank">🛡️ Цагдаагийн ерөнхий газар</a>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("📌 **Системийн мэдээлэл:**")
    st.success(f"Эх сурвалж: {law_label}\nФайл: {file_name if file_name else 'Олдоогүй'}")

st.markdown("""
    <div class="hero-container">
        <div class="main-title">🛡️ Замын цагдаагийн AI туслах</div>
        <div class="sub-title">Зөрчлийн тухай хуулийн холбогдох заалтууд</div>
    </div>
""", unsafe_allow_html=True)

@st.cache_data
def read_docx(path):
    try:
        doc = docx.Document(path)
        items = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    items.append(row_text)
        return items
    except Exception:
        return None

def highlight_terms(text, terms):
    safe_text = text
    for term in sorted(set(t for t in terms if len(t) > 1), key=len, reverse=True):
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        safe_text = pattern.sub(lambda m: f"<mark class='hl'>{m.group(0)}</mark>", safe_text)
    return safe_text

paragraphs = read_docx(file_name) if file_name else None

if paragraphs is None or len(paragraphs) == 0:
    st.error("⚠️ Хуулийн `.docx` файл олдсонгүй эсвэл хоосон байна. Зүүн талын Files цэсээр `.docx` файлаа оруулна уу.")
else:
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("##### ⌨️ Текст болон түлхүүр үгээр хайх")
        text_query = st.text_input(
            "Заалт эсвэл түлхүүр үг бичнэ үү (Жишээ нь: 14.7, согтууруулах, хурд):",
            placeholder="Энд бичнэ үү...",
            label_visibility="collapsed"
        )

    with col2:
        st.markdown("##### 🎤 Дуу хоолойгоор ярьж хайх")
        audio_data = st.audio_input("Микрофон дээр дарж ярина уу")

    active_query = ""
    if text_query:
        active_query = text_query
    elif audio_data is not None:
        st.audio(audio_data)
        audio_path = "temp_voice.wav"
        with open(audio_path, "wb") as f:
            f.write(audio_data.getbuffer())

        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(audio_path) as source:
                audio_content = recognizer.record(source)
                transcribed_text = recognizer.recognize_google(audio_content, language="mn-MN")
                active_query = transcribed_text
                st.success(f"🗣️ **Таны хэлсэн нь:** '{transcribed_text}'")
        except sr.UnknownValueError:
            st.warning("⚠️ Дуу хоолой тодорхой бус байна. Дахин тодорхой ярьж үзнэ үү.")
        except sr.RequestError:
            st.warning("⚠️ Дуу таних үйлчилгээтэй холбогдоход алдаа гарлаа.")
        except Exception as e:
            st.warning(f"⚠️ Алдаа гарлаа: {e}")

    if active_query:
        st.markdown("---")
        st.markdown(f"### 📊 '{active_query}' хайлтын илэрцүүд:")

        query_words = active_query.strip().lower().split()
        matched_results = [p for p in paragraphs if any(word in p.lower() for word in query_words if len(word) > 1)]

        if not matched_results:
            matched_results = [p for p in paragraphs if active_query.strip().lower() in p.lower()]

        if matched_results:
            for idx, res in enumerate(matched_results[:10], 1):
                highlighted = highlight_terms(res, query_words)
                st.markdown(f"""
                    <div class="result-card">
                        <div class="result-header-row">
                            <b style="color: #38bdf8; font-size: 1.1rem;">📍 Илэрц #{idx}</b>
                            <span class="law-badge">📘 {law_label}</span>
                        </div>
                        <span style="font-size: 1.05rem; line-height: 1.6;">{highlighted}</span>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.warning(f"🔍 '{active_query}' гэсэн утгаар хуулийн файлаас илэрц олдсонгүй. Өөр түлхүүр үгээр хайж үзнэ үү.")
