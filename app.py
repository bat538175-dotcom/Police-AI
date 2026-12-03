import base64
import os
import re
import docx
import speech_recognition as sr
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Замын цагдаагийн AI туслах",
    page_icon="🛡️",
    layout="wide"
)

# Төлөв хадгалах хувьсагчид
if "section" not in st.session_state:
    st.session_state.section = "home"  # "home", "law", "official_docs"
if "selected_law_file" not in st.session_state:
    st.session_state.selected_law_file = None
if "selected_doc_file" not in st.session_state:
    st.session_state.selected_doc_file = None


def find_latest_video():
    vids = [
        f for f in os.listdir(BASE_DIR)
        if f.lower().endswith((".mp4", ".mov", ".webm"))
        and not f.startswith("temp_")
    ]
    if not vids:
        return None
    vids.sort(key=lambda f: os.path.getmtime(os.path.join(BASE_DIR, f)), reverse=True)
    return os.path.join(BASE_DIR, vids[0])


def get_video_mime(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mov":
        return "video/quicktime"
    if ext == ".webm":
        return "video/webm"
    return "video/mp4"


video_path = find_latest_video()

# --- 🎬 АРЫН ХӨДӨЛГӨӨНТ БИЧЛЭГ (25MB хүртэлх хэмжээтэй бол ачаална) ---
if video_path and os.path.getsize(video_path) <= 25 * 1024 * 1024:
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
            background: rgba(5, 11, 20, 0.74);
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

st.markdown("""
    <style>
    .stApp {
        color: #e0f2fe;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .hero-container {
        text-align: center;
        padding: 26px 20px;
        background: rgba(13, 27, 42, 0.84);
        border-radius: 15px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 180, 216, 0.35);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
        margin-bottom: 26px;
    }
    .main-title {
        font-size: 2.6rem;
        background: linear-gradient(90deg, #38bdf8, #00b4d8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        margin-bottom: 6px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #93c5fd;
        font-weight: 500;
        letter-spacing: 0.8px;
    }
    .menu-card {
        background: rgba(20, 35, 56, 0.9);
        border: 1.5px solid rgba(56, 189, 248, 0.4);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 14px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }
    .menu-card-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #7dd3fc;
        margin-bottom: 8px;
    }
    .menu-card-desc {
        font-size: 1rem;
        color: #cbd5e1;
        line-height: 1.5;
    }
    .stTextInput input {
        background-color: rgba(27, 38, 59, 0.92) !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        border: 2px solid #00b4d8 !important;
        padding: 12px !important;
        font-size: 1.05rem !important;
    }
    .result-card {
        background: rgba(27, 38, 59, 0.9);
        padding: 20px;
        border-radius: 12px;
        border-left: 6px solid #00b4d8;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5);
        margin-bottom: 18px;
        backdrop-filter: blur(6px);
        border-top: 1px solid rgba(255, 255, 255, 0.06);
    }
    .result-header-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 10px;
    }
    .law-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .nav-link-box a {
        color: #7dd3fc !important;
        text-decoration: none;
        font-size: 0.98rem;
        display: block;
        padding: 6px 0;
    }
    .nav-link-box a:hover {
        color: #38bdf8 !important;
        text-decoration: underline;
    }
    mark.hl {
        background-color: rgba(56, 189, 248, 0.28);
        color: #ffffff;
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: 600;
    }
    [data-testid="stSidebar"] {
        background-color: rgba(11, 19, 43, 0.95);
    }
    </style>
""", unsafe_allow_html=True)


def get_display_title(path, category="law"):
    fname = os.path.basename(path)
    low = fname.lower()
    if category == "law" and ("huuli" in low or "хууль" in low or "zorchil" in low):
        return "Зөрчлийн тухай хууль 14.7"
    clean = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ").strip()
    return clean if clean else fname


def find_law_files():
    # Хуулийн файлууд: 'албан' эсвэл 'alban' ороогүй .docx файлууд болон албан бичгийн хавтаснаас бусад .docx
    docs = []
    for f in sorted(os.listdir(BASE_DIR)):
        p = os.path.join(BASE_DIR, f)
        if os.path.isfile(p) and f.lower().endswith(".docx") and not f.startswith("~$"):
            low = f.lower()
            if "alban" not in low and "албан" not in low:
                docs.append(p)
    # Хэрэв дээрх нөхцөлөөр хоосон гарвал бүх .docx файлыг авна
    if not docs:
        docs = [
            os.path.join(BASE_DIR, f)
            for f in sorted(os.listdir(BASE_DIR))
            if os.path.isfile(os.path.join(BASE_DIR, f))
            and f.lower().endswith(".docx")
            and not f.startswith("~$")
        ]
    return docs


def find_official_doc_files():
    docs = []
    sub_dir = os.path.join(BASE_DIR, "alban_bichig")
    if os.path.isdir(sub_dir):
        for f in sorted(os.listdir(sub_dir)):
            p = os.path.join(sub_dir, f)
            if os.path.isfile(p) and f.lower().endswith(".docx") and not f.startswith("~$"):
                docs.append(p)

    for f in sorted(os.listdir(BASE_DIR)):
        p = os.path.join(BASE_DIR, f)
        if os.path.isfile(p) and f.lower().endswith(".docx") and not f.startswith("~$"):
            low = f.lower()
            if "alban" in low or "албан" in low:
                docs.append(p)

    return docs


def find_latest_logo():
    imgs = [
        os.path.join(BASE_DIR, f)
        for f in os.listdir(BASE_DIR)
        if os.path.isfile(os.path.join(BASE_DIR, f))
        and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        and not f.startswith("temp_")
    ]
    if not imgs:
        return None
    imgs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return imgs[0]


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


def render_search_ui(doc_path, category_label, placeholder_text, key_prefix):
    doc_title = get_display_title(doc_path, category="official" if category_label == "Албан бичиг" else "law")
    paragraphs = read_docx(doc_path)

    st.markdown(f"#### 📌 Сонгогдсон: **{doc_title}** (`{os.path.basename(doc_path)}`)")

    if paragraphs is None or len(paragraphs) == 0:
        st.error("⚠️ Файлыг уншихад алдаа гарлаа эсвэл хоосон байна.")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("##### ⌨️ Текст болон түлхүүр үгээр хайх")
        text_query = st.text_input(
            placeholder_text,
            placeholder=placeholder_text,
            label_visibility="collapsed",
            key=f"{key_prefix}_text_input"
        )

    with col2:
        st.markdown("##### 🎤 Дуу хоолойгоор ярьж хайх")
        audio_data = st.audio_input("Микрофон дээр дарж ярина уу", key=f"{key_prefix}_audio_input")

    active_query = ""
    if text_query:
        active_query = text_query
    elif audio_data is not None:
        st.audio(audio_data)
        audio_path = os.path.join(BASE_DIR, f"temp_voice_{key_prefix}.wav")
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
                            <span class="law-badge">📘 {category_label}: {doc_title}</span>
                        </div>
                        <span style="font-size: 1.05rem; line-height: 1.6;">{highlighted}</span>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.warning(f"🔍 '{active_query}' гэсэн утгаар илэрц олдсонгүй. Өөр түлхүүр үгээр хайж үзнэ үү.")


logo_path = find_latest_logo()
law_files = find_law_files()
official_files = find_official_doc_files()

with st.sidebar:
    if logo_path:
        st.image(logo_path, width=140)
    else:
        st.image("https://img.icons8.com/color/144/police-badge.png", width=140)

    st.markdown("<h2 style='color: #38bdf8; font-size: 1.2rem; margin-top: 10px;'>Тээврийн Цагдаагийн Алба</h2>", unsafe_allow_html=True)

    if st.button("🏠 Үндсэн нүүр", use_container_width=True, key="side_home_btn"):
        st.session_state.section = "home"
        st.rerun()

    if st.button("⚖️ Хууль эрх зүй", use_container_width=True, key="side_law_btn"):
        st.session_state.section = "law"
        st.rerun()

    if st.button("📄 Албан бичиг", use_container_width=True, key="side_doc_btn"):
        st.session_state.section = "official_docs"
        st.rerun()

    st.markdown("""
        <div class="nav-link-box" style="margin-top: 12px;">
            <a href="https://transportation.police.gov.mn/" target="_blank">🌐 ТЦА албан ёсны цахим хуудас</a>
            <a href="https://transportation.police.gov.mn/feedback" target="_blank">✉️ ТЦА холбоо барих</a>
            <a href="https://police.gov.mn/" target="_blank">🛡️ Цагдаагийн ерөнхий газар</a>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("📌 **Системийн мэдээлэл:**")
    st.info(f"Хуулийн файл: {len(law_files)} ширхэг\nАлбан бичгийн файл: {len(official_files)} ширхэг")

st.markdown("""
    <div class="hero-container">
        <div class="main-title">🛡️ Замын цагдаагийн AI туслах</div>
        <div class="sub-title">Хууль эрх зүй болон албан бичгийн хайлтын систем</div>
    </div>
""", unsafe_allow_html=True)

# --- 1. ҮНДСЭН НҮҮР ХЭСЭГ ---
if st.session_state.section == "home":
    st.markdown("### 🔹 Үндсэн цэс — Сонголтоо хийнэ үү")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
            <div class="menu-card">
                <div class="menu-card-title">⚖️ Хууль эрх зүй</div>
                <div class="menu-card-desc">
                    Хуулийн жагсаалтаас сонгон заалт, түлхүүр үг болон дуу хоолойгоор хайх хэсэг.
                </div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("⚖️ Хууль эрх зүй нээх", use_container_width=True, type="primary"):
            st.session_state.section = "law"
            st.rerun()

    with c2:
        st.markdown("""
            <div class="menu-card">
                <div class="menu-card-title">📄 Албан бичиг</div>
                <div class="menu-card-desc">
                    Албан бичиг, тушаал, зааврын баримтуудаас хайлт хийж шалгах хэсэг.
                </div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("📄 Албан бичиг нээх", use_container_width=True, type="primary"):
            st.session_state.section = "official_docs"
            st.rerun()

# --- 2. ХУУЛЬ ЭРХ ЗҮЙ ЦОНХ ---
elif st.session_state.section == "law":
    if st.button("⬅️ Үндсэн нүүр рүү буцах"):
        st.session_state.section = "home"
        st.session_state.selected_law_file = None
        st.rerun()

    st.markdown("### ⚖️ Хууль эрх зүй — Хуулиа сонгоно уу")

    if not law_files:
        st.warning("⚠️ Хуулийн `.docx` файл олдсонгүй. Хавтас дотор `.docx` файлаа оруулна уу.")
    else:
        # Хуулийн нэрсийн товчнууд (одоо байгаа хуулиуд болон цаашид нэмэгдэх хуулиуд энд гарна)
        cols = st.columns(min(3, len(law_files)))
        for idx, lf in enumerate(law_files):
            title = get_display_title(lf, category="law")
            with cols[idx % len(cols)]:
                if st.button(f"📘 {title}", use_container_width=True, key=f"law_select_{idx}"):
                    st.session_state.selected_law_file = lf
                    st.rerun()

        if st.session_state.selected_law_file is None:
            st.session_state.selected_law_file = law_files[0]

        st.markdown("---")
        render_search_ui(
            doc_path=st.session_state.selected_law_file,
            category_label="Хууль эрх зүй",
            placeholder_text="Заалт эсвэл түлхүүр үг бичнэ үү (Жишээ нь: 14.7, согтууруулах, хурд)...",
            key_prefix="law"
        )

# --- 3. АЛБАН БИЧИГ ЦОНХ ---
elif st.session_state.section == "official_docs":
    if st.button("⬅️ Үндсэн нүүр рүү буцах"):
        st.session_state.section = "home"
        st.session_state.selected_doc_file = None
        st.rerun()

    st.markdown("### 📄 Албан бичиг")

    if not official_files:
        st.info(
            "📂 Албан бичгийн файл одоогоор олдсонгүй байна.\n\n"
            "Цаашид албан бичгүүд нэмэх бол GitHub repository дотор **`alban_bichig`** хавтас үүсгээд дотор нь `.docx` файлуудаа хийх "
            "эсвэл файлын нэрийг нь **`alban_...docx`** / **`албан_...docx`** гэж нэрлээд оруулахад энд автоматаар сонголт болон гарч ирнэ."
        )
    else:
        cols = st.columns(min(3, len(official_files)))
        for idx, of in enumerate(official_files):
            title = get_display_title(of, category="official")
            with cols[idx % len(cols)]:
                if st.button(f"📄 {title}", use_container_width=True, key=f"doc_select_{idx}"):
                    st.session_state.selected_doc_file = of
                    st.rerun()

        if st.session_state.selected_doc_file is None:
            st.session_state.selected_doc_file = official_files[0]

        st.markdown("---")
        render_search_ui(
            doc_path=st.session_state.selected_doc_file,
            category_label="Албан бичиг",
            placeholder_text="Албан бичгийн дугаар, огноо эсвэл түлхүүр үг бичнэ үү...",
            key_prefix="doc"
        )
