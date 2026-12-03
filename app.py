import base64
import hashlib
import hmac
import json
import os
import re
import time
import uuid
import docx
import speech_recognition as sr
import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from accident_dashboard import render_accident_dashboard
except Exception:
    render_accident_dashboard = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_DIR = os.path.join(BASE_DIR, "archive_files")
ARCHIVE_META_PATH = os.path.join(BASE_DIR, "archive_index.json")

os.makedirs(ARCHIVE_DIR, exist_ok=True)

st.set_page_config(
    page_title="Замын цагдаагийн AI туслах",
    page_icon="🛡️",
    layout="wide"
)

if "section" not in st.session_state:
    st.session_state.section = "home"  # "home", "law", "official_docs", "dashboard"
if "selected_law_file" not in st.session_state:
    st.session_state.selected_law_file = None
if "doc_tab" not in st.session_state:
    st.session_state.doc_tab = "archive_search"  # "archive_search", "archive_create"
if "docs_unlocked" not in st.session_state:
    st.session_state.docs_unlocked = False
if "failed_pin_attempts" not in st.session_state:
    st.session_state.failed_pin_attempts = 0
if "lockout_until" not in st.session_state:
    st.session_state.lockout_until = 0.0
if "last_voice_law_query" not in st.session_state:
    st.session_state.last_voice_law_query = ""


def get_configured_doc_pin():
    try:
        if "official_docs" in st.secrets and "pin" in st.secrets["official_docs"]:
            return str(st.secrets["official_docs"]["pin"]).strip()
        if "OFFICIAL_DOCS_PIN" in st.secrets:
            return str(st.secrets["OFFICIAL_DOCS_PIN"]).strip()
    except Exception:
        pass
    return str(os.environ.get("OFFICIAL_DOCS_PIN", "2026")).strip()


def verify_pin(entered_pin):
    expected_pin = get_configured_doc_pin()
    entered_digest = hashlib.sha256((entered_pin or "").strip().encode("utf-8")).digest()
    expected_digest = hashlib.sha256(expected_pin.encode("utf-8")).digest()
    return hmac.compare_digest(entered_digest, expected_digest)


def load_archive_records():
    if not os.path.exists(ARCHIVE_META_PATH):
        return []
    try:
        with open(ARCHIVE_META_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_archive_records(records):
    with open(ARCHIVE_META_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def find_latest_video():
    vids = [
        f for f in os.listdir(BASE_DIR)
        if os.path.isfile(os.path.join(BASE_DIR, f))
        and f.lower().endswith((".mp4", ".mov", ".webm"))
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
        padding: 24px 20px;
        background: rgba(13, 27, 42, 0.84);
        border-radius: 15px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 180, 216, 0.35);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
        margin-bottom: 24px;
    }
    .main-title {
        font-size: 2.5rem;
        background: linear-gradient(90deg, #38bdf8, #00b4d8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        margin-bottom: 6px;
    }
    .sub-title {
        font-size: 1.15rem;
        color: #93c5fd;
        font-weight: 500;
        letter-spacing: 0.6px;
    }
    .menu-card {
        background: rgba(20, 35, 56, 0.9);
        border: 1.5px solid rgba(56, 189, 248, 0.4);
        border-radius: 16px;
        padding: 22px;
        margin-bottom: 12px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }
    .menu-card-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #7dd3fc;
        margin-bottom: 6px;
    }
    .menu-card-desc {
        font-size: 0.98rem;
        color: #facc15;
        line-height: 1.5;
        font-weight: 500;
    }
    .stTextInput input {
        background-color: rgba(27, 38, 59, 0.92) !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        border: 2px solid #00b4d8 !important;
        padding: 12px !important;
        font-size: 1.02rem !important;
    }
    .result-card {
        background: rgba(27, 38, 59, 0.92);
        padding: 18px;
        border-radius: 12px;
        border-left: 6px solid #00b4d8;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5);
        margin-bottom: 16px;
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
        font-size: 0.88rem;
        font-weight: 600;
    }
    .nav-link-box a {
        color: #7dd3fc !important;
        text-decoration: none;
        font-size: 0.96rem;
        display: block;
        padding: 5px 0;
    }
    .nav-link-box a:hover {
        color: #38bdf8 !important;
        text-decoration: underline;
    }
    mark.hl {
        background-color: rgba(56, 189, 248, 0.32);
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


def get_display_title(path):
    fname = os.path.basename(path)
    low = fname.lower()
    if any(k in low for k in ("zam", "hudulguun", "хөдөлгөөн", "аюулгүй", "zhakh", "zhab")):
        return "Замын хөдөлгөөний аюулгүй байдлын тухай хууль"
    if any(k in low for k in ("huuli", "хууль", "zorchil", "зөрчил")):
        return "Зөрчлийн тухай хууль 14.7"
    clean = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ").strip()
    return clean if clean else fname


def is_readable_docx(path):
    try:
        _ = docx.Document(path)
        return True
    except Exception:
        return False


def find_law_files():
    docs = []
    for f in sorted(os.listdir(BASE_DIR)):
        p = os.path.join(BASE_DIR, f)
        if os.path.isfile(p) and not f.startswith("~$") and not f.startswith("temp_"):
            low = f.lower()
            if "alban" in low or "албан" in low:
                continue
            if low.endswith(".docx") or ("zam" in low and "huuli" in low):
                if is_readable_docx(p):
                    docs.append(p)
    return docs


def find_latest_logo():
    logo_candidates = []
    for f in os.listdir(BASE_DIR):
        p = os.path.join(BASE_DIR, f)
        if os.path.isfile(p) and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and not f.startswith("temp_"):
            if "лого" in f.lower() or "logo" in f.lower() or "badge" in f.lower():
                logo_candidates.append(p)
    if not logo_candidates:
        for f in os.listdir(BASE_DIR):
            p = os.path.join(BASE_DIR, f)
            if os.path.isfile(p) and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and not f.startswith("temp_"):
                logo_candidates.append(p)
    if not logo_candidates:
        return None
    logo_candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return logo_candidates[0]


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


def read_pdf_text(path):
    if PdfReader is None:
        return []
    try:
        reader = PdfReader(path)
        pages = []
        for idx, page in enumerate(reader.pages, 1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Хуудас {idx}] {txt}")
        return pages
    except Exception:
        return []


def extract_searchable_text(path, file_type):
    if file_type == "docx":
        items = read_docx(path) or []
        return "\n".join(items)
    if file_type == "pdf":
        pages = read_pdf_text(path)
        return "\n".join(pages)
    return ""


def highlight_terms(text, terms):
    safe_text = text
    for term in sorted(set(t for t in terms if len(t) > 1), key=len, reverse=True):
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        safe_text = pattern.sub(lambda m: f"<mark class='hl'>{m.group(0)}</mark>", safe_text)
    return safe_text


def transcribe_mongolian_audio(audio_bytes_io, temp_filename="temp_voice_law.wav"):
    audio_path = os.path.join(BASE_DIR, temp_filename)
    with open(audio_path, "wb") as f:
        f.write(audio_bytes_io.getbuffer())

    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_path) as source:
        audio_content = recognizer.record(source)
        return recognizer.recognize_google(audio_content, language="mn-MN")


def render_official_docs_gate():
    st.markdown("### 🔐 Албан бичиг — Нууц кодоор нэвтрэх")
    st.info("Албан бичгийн архив болон баримтын санд хандахын тулд эрх бүхий нууц кодоо оруулна уу.")

    now = time.time()
    if now < st.session_state.lockout_until:
        remaining = int(st.session_state.lockout_until - now) + 1
        st.error(f"⛔ Буруу код олон удаа оруулсан тул {remaining} секундийн дараа дахин оролдоно уу.")
        return False

    with st.form("official_docs_pin_form"):
        entered_pin = st.text_input(
            "Нууц код",
            type="password",
            placeholder="Нууц кодоо бичнэ үү..."
        )
        unlock_clicked = st.form_submit_button("🔓 Нэвтрэх", type="primary", use_container_width=True)

    if unlock_clicked:
        if verify_pin(entered_pin):
            st.session_state.docs_unlocked = True
            st.session_state.failed_pin_attempts = 0
            st.session_state.lockout_until = 0.0
            st.success("✅ Нууц код баталгаажлаа.")
            st.rerun()
        else:
            st.session_state.failed_pin_attempts += 1
            if st.session_state.failed_pin_attempts >= 5:
                st.session_state.lockout_until = time.time() + 30.0
                st.session_state.failed_pin_attempts = 0
                st.error("⛔ Нууц код 5 удаа буруу орлоо. 30 секунд түр хүлээнэ үү.")
            else:
                left = 5 - st.session_state.failed_pin_attempts
                st.error(f"⚠️ Нууц код буруу байна. Үлдсэн оролдлого: {left}")
            st.rerun()

    return False


def render_law_search_ui(doc_path):
    doc_title = get_display_title(doc_path)
    paragraphs = read_docx(doc_path)

    st.markdown(f"#### 📌 Сонгогдсон хууль: **{doc_title}** (`{os.path.basename(doc_path)}`)")

    if not paragraphs:
        st.error("⚠️ Хуулийн файлыг уншихад алдаа гарлаа эсвэл хоосон байна.")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("##### ⌨️ Текст болон түлхүүр үгээр хайх")
        text_query = st.text_input(
            "Заалт эсвэл түлхүүр үг бичнэ үү",
            placeholder="Жишээ нь: 14.7, жолооч, хурд, явган зорчигч...",
            label_visibility="collapsed",
            key="law_text_input"
        )

    with col2:
        st.markdown("##### 🎤 Дуу хоолойгоор ярьж хайх")
        audio_data = st.audio_input("Микрофон дээр дарж ярина уу", key="law_audio_input")

    voice_query = ""
    if audio_data is not None:
        st.audio(audio_data)
        try:
            transcribed_text = transcribe_mongolian_audio(audio_data, "temp_voice_law.wav")
            st.session_state.last_voice_law_query = transcribed_text
            voice_query = transcribed_text
            st.success(f"🗣️ **Таны хэлсэн нь:** '{transcribed_text}'")
        except sr.UnknownValueError:
            st.warning("⚠️ Дуу хоолой тодорхой бус байна. Дахин тодорхой ярьж үзнэ үү.")
        except sr.RequestError:
            st.warning("⚠️ Дуу таних үйлчилгээтэй холбогдоход алдаа гарлаа.")
        except Exception as e:
            st.warning(f"⚠️ Алдаа гарлаа: {e}")
    elif st.session_state.last_voice_law_query and not text_query:
        voice_query = st.session_state.last_voice_law_query

    active_query = (text_query or voice_query or "").strip()

    if active_query:
        st.markdown("---")
        st.markdown(f"### 📊 '{active_query}' хайлтын илэрцүүд:")

        query_words = [w for w in active_query.lower().split() if len(w) > 0]
        matched_results = [p for p in paragraphs if any(word in p.lower() for word in query_words if len(word) > 1)]

        if not matched_results:
            matched_results = [p for p in paragraphs if active_query.lower() in p.lower()]

        if matched_results:
            st.caption(f"Нийт `{len(matched_results)}` заалт/мөр олдлоо (эхний `{min(len(matched_results), 20)}` илэрцийг харуулж байна).")
            for idx, res in enumerate(matched_results[:20], 1):
                highlighted = highlight_terms(res, query_words)
                st.markdown(f"""
                    <div class="result-card">
                        <div class="result-header-row">
                            <b style="color: #38bdf8; font-size: 1.08rem;">📍 Илэрц #{idx}</b>
                            <span class="law-badge">📘 {doc_title}</span>
                        </div>
                        <span style="font-size: 1.04rem; line-height: 1.6;">{highlighted}</span>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.warning(f"🔍 '{active_query}' гэсэн утгаар илэрц олдсонгүй. Өөр түлхүүр үгээр хайж үзнэ үү.")


def render_archive_create_ui():
    st.markdown("### ➕ Албан бичгийн архив үүсгэх (Word / PDF / Зураг)")
    st.caption("Файлдаа нэр өгч хадгалснаар хадгалсан нэрийн түлхүүр үгээр хайх боломжтой. Сервер дахин асах үед өгөгдөл цэвэрлэгдэхээс сэргийлж чухал баримтаа GitHub/Google Drive дээр нөөцөлнө үү.")

    with st.form("create_archive_form", clear_on_submit=True):
        doc_name = st.text_input(
            "Албан бичгийн хадгалах нэр *",
            placeholder="Жишээ нь: 2026-12-03 Ажлын удирдамж эсвэл Замын хөдөлгөөний албан бичиг"
        )
        uploaded_file = st.file_uploader(
            "Файл сонгох (Word .docx, PDF .pdf, эсвэл Зураг .png, .jpg, .jpeg, .webp) *",
            type=["docx", "pdf", "png", "jpg", "jpeg", "webp"]
        )
        submitted = st.form_submit_button("💾 Архивт хадгалах", type="primary", use_container_width=True)

    if submitted:
        clean_name = (doc_name or "").strip()
        if not clean_name:
            st.error("⚠️ Албан бичгийн хадгалах нэрийг заавал бичнэ үү.")
            return
        if uploaded_file is None:
            st.error("⚠️ Word, PDF эсвэл Зураг файлаа сонгоно уу.")
            return

        orig_ext = os.path.splitext(uploaded_file.name)[1].lower().lstrip(".")
        file_type = "image" if orig_ext in ("png", "jpg", "jpeg", "webp") else orig_ext
        unique_id = uuid.uuid4().hex[:8]
        stored_filename = f"{unique_id}.{orig_ext}"
        stored_path = os.path.join(ARCHIVE_DIR, stored_filename)

        with open(stored_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        extracted_text = extract_searchable_text(stored_path, file_type)
        records = load_archive_records()
        records.insert(0, {
            "id": unique_id,
            "name": clean_name,
            "file_type": file_type,
            "original_filename": uploaded_file.name,
            "stored_path": os.path.join("archive_files", stored_filename),
            "text_content": extracted_text
        })
        save_archive_records(records)
        st.success(f"✅ **'{clean_name}'** нэртэйгээр архивын санд амжилттай хадгалагдлаа!")


def render_archive_search_ui():
    records = load_archive_records()

    st.markdown("### 🔎 Албан бичгийн архиваас хадгалсан нэрээр хайх")
    st.caption("Хадгалсан нэрийн түлхүүр үгээр хайна (жишээ нь: удирдамж, 2026, албан бичиг).")

    col1, col2 = st.columns([3, 1])
    with col1:
        name_query = st.text_input(
            "Хадгалсан нэрийн түлхүүр үг",
            placeholder="Хадгалсан нэрийн түлхүүр үг бичнэ үү...",
            label_visibility="collapsed",
            key="archive_name_search_input"
        )
    with col2:
        type_filter = st.selectbox(
            "Төрөл",
            options=["Бүгд", "Word (docx)", "PDF (pdf)", "Зураг"],
            label_visibility="collapsed",
            key="archive_type_filter"
        )

    if records:
        st.download_button(
            label="📥 Архивын бүртгэлийн файл татах (archive_index.json)",
            data=json.dumps(records, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="archive_index.json",
            mime="application/json"
        )

    if not records:
        st.info("📂 Албан бичгийн архивын сан одоогоор хоосон байна. **'➕ Архив үүсгэх'** товчоор баримтаа нэмнэ үү.")
        return

    filtered = []
    q_words = [w for w in name_query.strip().lower().split() if len(w) > 0]

    for rec in records:
        ftype = rec.get("file_type", "")
        if type_filter == "Word (docx)" and ftype != "docx":
            continue
        if type_filter == "PDF (pdf)" and ftype != "pdf":
            continue
        if type_filter == "Зураг" and ftype != "image":
            continue

        rec_name = (rec.get("name") or "").lower()
        if not q_words:
            filtered.append(rec)
        else:
            if any(w in rec_name for w in q_words):
                filtered.append(rec)

    st.markdown(f"**Нийт олдсон баримт:** `{len(filtered)}` ширхэг")

    for rec in filtered:
        rec_name = rec.get("name", "Нэргүй")
        ftype = rec.get("file_type", "file").upper()
        full_file_path = os.path.join(BASE_DIR, rec.get("stored_path", ""))
        highlighted_name = highlight_terms(rec_name, q_words)

        st.markdown(f"""
            <div class="result-card">
                <div class="result-header-row">
                    <span style="font-size: 1.15rem; font-weight: 700; color: #7dd3fc;">🗂️ {highlighted_name}</span>
                    <span class="law-badge">Төрөл: {ftype}</span>
                </div>
                <div style="font-size: 0.9rem; color: #94a3b8;">Эх файл: {rec.get("original_filename", "")}</div>
            </div>
        """, unsafe_allow_html=True)

        with st.expander(f"📂 '{rec_name}' баримтыг харах / агуулга шалгах", expanded=False):
            if os.path.exists(full_file_path):
                with open(full_file_path, "rb") as fp:
                    file_bytes = fp.read()

                st.download_button(
                    label=f"⬇️ Файл татах ({rec.get('original_filename', rec_name)})",
                    data=file_bytes,
                    file_name=rec.get("original_filename", f"{rec_name}.{rec.get('file_type', 'bin')}"),
                    key=f"dl_{rec.get('id')}"
                )

                if rec.get("file_type") == "image":
                    st.image(full_file_path, caption=rec_name, use_container_width=True)
                elif rec.get("file_type") in ("docx", "pdf"):
                    txt_content = rec.get("text_content") or extract_searchable_text(full_file_path, rec.get("file_type"))
                    if txt_content:
                        st.text_area("Баримтын текст агуулга", value=txt_content, height=220, key=f"txt_{rec.get('id')}")
                    else:
                        st.info("Текст задлах боломжгүй эсвэл зурган PDF файл байна. Дээрх товчоор татаж үзнэ үү.")
            else:
                st.warning("Сервер дахин ачаалсан тул файл түр санах ойноос цэвэрлэгдсэн байна. Дахин оруулж хадгална уу.")


logo_path = find_latest_logo()
law_files = find_law_files()
archive_records = load_archive_records()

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

    if st.button("🚦 Зам тээврийн осол (Дашбоурд)", use_container_width=True, key="side_dash_btn"):
        st.session_state.section = "dashboard"
        st.rerun()

    if st.session_state.docs_unlocked:
        if st.button("🔒 Албан бичиг түгжих", use_container_width=True, key="side_lock_btn"):
            st.session_state.docs_unlocked = False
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
    st.info(f"Хуулийн файл: {len(law_files)} ширхэг\nАрхивлагдсан албан бичиг: {len(archive_records)} ширхэг")

st.markdown("""
    <div class="hero-container">
        <div class="main-title">🛡️ Замын цагдаагийн AI туслах</div>
        <div class="sub-title">Хууль эрх зүй болон албан бичгийн архивын систем</div>
    </div>
""", unsafe_allow_html=True)

if st.session_state.section == "home":
    st.markdown("### 🔹 Үндсэн цэс — Сонголтоо хийнэ үү")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
            <div class="menu-card">
                <div class="menu-card-title">⚖️ Хууль эрх зүй</div>
                <div class="menu-card-desc" style="color: #facc15;">
                    Хуулийн нэрсээс сонгон заалт, түлхүүр үг болон дуу хоолойгоор хайх цонх.
                </div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("⚖️ Хууль эрх зүй нээх", use_container_width=True, type="primary"):
            st.session_state.section = "law"
            st.rerun()

    with c2:
        st.markdown("""
            <div class="menu-card">
                <div class="menu-card-title">📄 Албан бичиг (Нууц кодтой)</div>
                <div class="menu-card-desc" style="color: #facc15;">
                    Нууц кодоор нэвтэрч Word, PDF, зураг оруулан архив үүсгэх болон хадгалсан нэрээр хайх цонх.
                </div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("📄 Албан бичиг нээх", use_container_width=True, type="primary"):
            st.session_state.section = "official_docs"
            st.rerun()

    with c3:
        st.markdown("""
            <div class="menu-card">
                <div class="menu-card-title">🚦 Зам тээврийн осол (Дашбоурд)</div>
                <div class="menu-card-desc" style="color: #facc15;">
                    21 аймаг ба Улаанбаатарын осол, нас баралт, гэмтэл, шалтгаан, хэлбэр, гараг, цагийн график.
                </div>
            </div>
        """, unsafe_allow_html=True)
        if st.button("🚦 Дашбоурд нээх", use_container_width=True, type="primary"):
            st.session_state.section = "dashboard"
            st.rerun()

elif st.session_state.section == "law":
    if st.button("⬅️ Үндсэн нүүр рүү буцах"):
        st.session_state.section = "home"
        st.session_state.selected_law_file = None
        st.session_state.last_voice_law_query = ""
        st.rerun()

    st.markdown("### ⚖️ Хууль эрх зүй — Хуулийн жагсаалт")

    if not law_files:
        st.warning("⚠️ Хуулийн `.docx` файл олдсонгүй.")
    else:
        cols = st.columns(min(3, len(law_files)))
        for idx, lf in enumerate(law_files):
            title = get_display_title(lf)
            with cols[idx % len(cols)]:
                if st.button(f"📘 {title}", use_container_width=True, key=f"law_select_{idx}"):
                    st.session_state.selected_law_file = lf
                    st.rerun()

        if st.session_state.selected_law_file is None:
            st.session_state.selected_law_file = law_files[0]

        st.markdown("---")
        render_law_search_ui(st.session_state.selected_law_file)

elif st.session_state.section == "official_docs":
    if st.button("⬅️ Үндсэн нүүр рүү буцах"):
        st.session_state.section = "home"
        st.rerun()

    if not st.session_state.docs_unlocked:
        render_official_docs_gate()
    else:
        st.markdown("### 📄 Албан бичиг")

        b1, b2, b3 = st.columns([2, 2, 1])
        with b1:
            if st.button("🔎 Архиваас нэрээр хайх", use_container_width=True, type="primary" if st.session_state.doc_tab == "archive_search" else "secondary"):
                st.session_state.doc_tab = "archive_search"
                st.rerun()
        with b2:
            if st.button("➕ Архив үүсгэх (Word / PDF / Зураг)", use_container_width=True, type="primary" if st.session_state.doc_tab == "archive_create" else "secondary"):
                st.session_state.doc_tab = "archive_create"
                st.rerun()
        with b3:
            if st.button("🔒 Түгжих", use_container_width=True):
                st.session_state.docs_unlocked = False
                st.rerun()

        st.markdown("---")

        if st.session_state.doc_tab == "archive_create":
            render_archive_create_ui()
        else:
            render_archive_search_ui()

elif st.session_state.section == "dashboard":
    if st.button("⬅️ Үндсэн нүүр рүү буцах"):
        st.session_state.section = "home"
        st.rerun()

    if render_accident_dashboard is not None:
        render_accident_dashboard()
    else:
        st.error("`accident_dashboard.py` файлыг ачаалж чадсангүй. Файлын нэр болон синтакс алдаа байгаа эсэхийг шалгана уу.")
