import base64
import io
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import speech_recognition as sr
import streamlit as st
import streamlit.components.v1 as components

try:
    from google import genai
except ImportError:
    genai = None

try:
    import docx as python_docx
except ImportError:
    python_docx = None

REGION_COORDS = {
    "Архангай": (47.438, 101.456, "Аймаг"),
    "Баян-Өлгий": (48.966, 89.962, "Аймаг"),
    "Баянхонгор": (46.194, 100.718, "Аймаг"),
    "Булган": (48.812, 103.534, "Аймаг"),
    "Говь-Алтай": (46.372, 96.258, "Аймаг"),
    "Говьсүмбэр": (46.365, 108.358, "Аймаг"),
    "Дархан-Уул": (49.486, 105.922, "Аймаг"),
    "Дорноговь": (44.892, 110.146, "Аймаг"),
    "Дорнод": (48.072, 114.532, "Аймаг"),
    "Дундговь": (45.762, 106.271, "Аймаг"),
    "Завхан": (47.744, 96.847, "Аймаг"),
    "Орхон": (49.027, 104.082, "Аймаг"),
    "Өвөрхангай": (46.265, 102.775, "Аймаг"),
    "Өмнөговь": (43.570, 104.425, "Аймаг"),
    "Сүхбаатар": (46.680, 113.281, "Аймаг"),
    "Сэлэнгэ": (50.033, 106.475, "Аймаг"),
    "Төв": (47.707, 106.953, "Аймаг"),
    "Увс": (49.981, 92.066, "Аймаг"),
    "Ховд": (48.005, 91.641, "Аймаг"),
    "Хөвсгөл": (49.634, 100.162, "Аймаг"),
    "Хэнтий": (47.319, 109.657, "Аймаг"),
    "Улаанбаатар": (47.886, 106.905, "Нийслэл"),
}

UB_DISTRICTS_COORDS = {
    "Баруун 4 зам": (47.9173, 106.8825, 16),
    "Зүүн 4 зам": (47.9176, 106.9565, 16),
    "Төв шуудан / Талбай": (47.9188, 106.9176, 16),
    "Багшийн дээд": (47.9188, 106.9260, 16),
    "Энхтайваны гүүр": (47.9102, 106.9185, 16),
    "Улаанбаатар (Төв хэсэг)": (47.9182, 106.9176, 15),
    "Сүхбаатар дүүрэг": (47.9215, 106.9180, 15),
    "Чингэлтэй дүүрэг": (47.9220, 106.9050, 15),
    "Баянзүрх дүүрэг": (47.9165, 106.9550, 15),
    "Баянгол дүүрэг": (47.9145, 106.8780, 15),
    "Хан-Уул дүүрэг": (47.8990, 106.9150, 15),
    "Сонгинохайрхан дүүрэг": (47.9165, 106.8350, 15),
}

WMO_CODE_MN = {
    0: "☀️ Цэлмэг",
    1: "🌤️ Багавтар үүлтэй",
    2: "⛅ Үүлэрхэг",
    3: "☁️ Бүрхэг",
    45: "🌫️ Манантай",
    48: "🌫️ Хяруутай манан",
    51: "🌦️ Шиврээ бороо",
    53: "🌧️ Дунд бороо",
    55: "🌧️ Ширүүн бороо",
    61: "🌧️ Бага бороо",
    63: "🌧️ Бороотой",
    65: "⛈️ Ширүүн бороо",
    71: "🌨️ Бага зэргийн цас",
    73: "❄️ Цас орно",
    75: "❄️ Их цас орно",
    77: "🌨️ Цасан ширхэг",
    80: "🌦️ Түр бороо",
    85: "🌨️ Түр зуурын цас",
    86: "❄️ Цасан шуурга",
    95: "⛈️ Аянга цахилгаантай",
}

SNOW_CODES = {71, 73, 75, 77, 85, 86}
RAIN_CODES = {51, 53, 55, 61, 63, 65, 80, 95}


def _find_file(candidates: list[str]) -> str | None:
    for path in candidates:
        if os.path.exists(path):
            return path
    for root, _, files in os.walk("."):
        for fname in files:
            if fname.lower().endswith(".xlsx"):
                full_p = os.path.join(root, fname)
                if any(k in fname.lower() for k in ["shaltgaan", "nas", "baralt", "osold", "osol"]):
                    return full_p
    return None


def _find_khuukhed_11_file() -> str | None:
    exact_names = [
        "khuukhed_11.xlsx",
        "khuukhed_11.xls",
        "khuukhed_11.csv",
        "data/khuukhed_11.xlsx",
        "data/khuukhed_11.csv",
    ]
    for p in exact_names:
        if os.path.exists(p):
            return p

    for root, _, files in os.walk("."):
        for fname in files:
            low = fname.lower()
            if "khuukhed_11" in low or "хүүхэд_11" in low:
                return os.path.join(root, fname)
    for root, _, files in os.walk("."):
        for fname in files:
            low = fname.lower()
            if low.endswith((".xlsx", ".xls", ".csv")) and any(k in low for k in ["khuukhed", "хүүхэд", "child"]):
                return os.path.join(root, fname)
    return None


def _find_bot_gif_path() -> str | None:
    preferred = [
        "bot_avatar.gif",
        "assets/bot_avatar.gif",
        "pikachu_bot.gif",
    ]
    for p in preferred:
        if os.path.exists(p):
            return p

    gif_candidates = []
    for root, _, files in os.walk("."):
        for fname in files:
            low = fname.lower()
            if low.endswith(".gif") and "тца" not in low:
                full_p = os.path.join(root, fname)
                try:
                    mtime = os.path.getmtime(full_p)
                except Exception:
                    mtime = 0
                gif_candidates.append((mtime, full_p))

    if gif_candidates:
        gif_candidates.sort(key=lambda x: x[0], reverse=True)
        return gif_candidates[0][1]
    return None


@st.cache_data(show_spinner=False)
def _load_bot_gif_base64() -> str | None:
    path = _find_bot_gif_path()
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/gif;base64,{b64}"
    except Exception:
        return None


def _get_secret_or_env(key_name: str) -> str:
    try:
        if key_name in st.secrets and str(st.secrets[key_name]).strip():
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    return os.environ.get(key_name, "").strip()


def _get_gemini_api_key() -> str | None:
    val = _get_secret_or_env("GEMINI_API_KEY")
    return val if val else None


def _get_google_maps_api_key() -> str:
    return _get_secret_or_env("GOOGLE_MAPS_API_KEY")


def _call_gemini(prompt: str, system_instruction: str, fast_mode: bool = False) -> str:
    api_key = _get_gemini_api_key()
    if not api_key:
        return "⚠️ `GEMINI_API_KEY` тохируулаагүй байна. Streamlit Cloud-ийн Settings -> Secrets хэсэгт `GEMINI_API_KEY` нэмнэ үү."
    if genai is None:
        return "⚠️ `google-genai` сан суугаагүй байна. `requirements.txt` файлд `google-genai` нэмж дахин ачаална уу."

    client = genai.Client(api_key=api_key)
    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    last_err = None
    for model_name in models_to_try:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "system_instruction": system_instruction,
                    "temperature": 0.3,
                    "max_output_tokens": 550 if fast_mode else 1600,
                },
            )
            if resp and getattr(resp, "text", None):
                return resp.text.strip()
        except Exception as e:
            last_err = e
            continue
    return f"⚠️ Gemini AI-тай холбогдоход алдаа гарлаа: {last_err}"


def _transcribe_voice_to_text(audio_bytes_io, temp_name="temp_voice_dash.wav") -> str:
    with open(temp_name, "wb") as f:
        f.write(audio_bytes_io.getbuffer())
    recognizer = sr.Recognizer()
    with sr.AudioFile(temp_name) as source:
        audio_content = recognizer.record(source)
        return recognizer.recognize_google(audio_content, language="mn-MN")


def _render_female_tts_button(text_to_read: str, btn_key: str):
    clean_txt = (
        text_to_read.replace("**", "")
        .replace("##", "")
        .replace("#", "")
        .replace("*", "")
        .replace("`", "")
        .replace("\n", " ")
        .strip()
    )
    safe_json_txt = json.dumps(clean_txt, ensure_ascii=False)
    tts_html = f"""
    <div style="display:flex; align-items:center; gap:6px; margin-top:3px;">
        <button id="ttsPlay_{btn_key}" style="
            background: linear-gradient(135deg, #ec4899, #be185d);
            color: #ffffff;
            border: 1px solid #f472b6;
            border-radius: 6px;
            padding: 3px 10px;
            font-size: 11px;
            font-weight: 700;
            cursor: pointer;
        ">🔊 Кирилл хоолойгоор сонсох</button>
        <button id="ttsStop_{btn_key}" style="
            background: #334155;
            color: #e2e8f0;
            border: 1px solid #475569;
            border-radius: 6px;
            padding: 3px 8px;
            font-size: 11px;
            cursor: pointer;
        ">⏹ Зогсоох</button>
    </div>
    <script>
    (function() {{
        const txt = {safe_json_txt};
        const pBtn = document.getElementById("ttsPlay_{btn_key}");
        const sBtn = document.getElementById("ttsStop_{btn_key}");
        let activeAudio = null;
        let stopped = false;

        function stopAll() {{
            stopped = true;
            if ("speechSynthesis" in window) window.speechSynthesis.cancel();
            if (activeAudio) {{
                try {{ activeAudio.pause(); }} catch (e) {{}}
                activeAudio = null;
            }}
        }}

        function speakCyrillicBrowser(fullText) {{
            if (stopped || !("speechSynthesis" in window)) return;
            const utt = new SpeechSynthesisUtterance(fullText);
            const voices = window.speechSynthesis.getVoices() || [];
            const cyrVoice = voices.find(v => {{
                const l = (v.lang || "").toLowerCase();
                return l.startsWith("mn") || l.startsWith("ru");
            }});
            if (cyrVoice) {{
                utt.voice = cyrVoice;
                utt.lang = cyrVoice.lang;
            }} else {{
                utt.lang = "ru-RU";
            }}
            utt.pitch = 1.25;
            utt.rate = 0.98;
            window.speechSynthesis.speak(utt);
        }}

        function speakGoogleCyrillic(fullText) {{
            const words = fullText.split(/\\s+/);
            const chunks = [];
            let cur = "";
            for (const w of words) {{
                if ((cur + " " + w).length > 170) {{
                    if (cur) chunks.push(cur.trim());
                    cur = w;
                }} else {{
                    cur += " " + w;
                }}
            }}
            if (cur.trim()) chunks.push(cur.trim());

            let idx = 0;
            function nextChunk() {{
                if (stopped || idx >= chunks.length) return;
                const q = encodeURIComponent(chunks[idx]);
                idx++;
                const url = "https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=mn&q=" + q;
                activeAudio = new Audio(url);
                activeAudio.playbackRate = 1.03;
                activeAudio.onended = nextChunk;
                activeAudio.onerror = function() {{ speakCyrillicBrowser(fullText); }};
                activeAudio.play().catch(function() {{ speakCyrillicBrowser(fullText); }});
            }}
            nextChunk();
        }}

        pBtn.addEventListener("click", function() {{
            stopAll();
            stopped = false;
            speakGoogleCyrillic(txt);
        }});

        sBtn.addEventListener("click", stopAll);
    }})();
    </script>
    """
    components.html(tts_html, height=32)


@st.cache_data(show_spinner=False)
def _load_khuukhed_11_sheets():
    fpath = _find_khuukhed_11_file()
    if not fpath:
        return None, {}
    try:
        if fpath.lower().endswith(".csv"):
            df = pd.read_csv(fpath)
            return os.path.basename(fpath), {"Үндсэн": df}
        xls = pd.ExcelFile(fpath)
        sheets_dict = {}
        for s_name in xls.sheet_names:
            sdf = pd.read_excel(xls, sheet_name=s_name)
            if sdf is not None and not sdf.empty:
                sheets_dict[str(s_name).strip()] = sdf
        return os.path.basename(fpath), sheets_dict
    except Exception:
        return os.path.basename(fpath), {}


def _build_child_safety_summary(reg_df: pd.DataFrame | None, summary_rows: dict | None, categories: dict | None) -> dict:
    fname, sheets_dict = _load_khuukhed_11_sheets()
    total_from_file = {}
    for s_name, sdf in sheets_dict.items():
        clean_df = sdf.dropna(how="all")
        num_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()
        for col in num_cols[:4]:
            s_val = pd.to_numeric(clean_df[col], errors="coerce").dropna()
            if not s_val.empty and len(total_from_file) < 6:
                total_from_file[f"{s_name}: {col}"] = int(round(float(s_val.sum())))

    if reg_df is not None and not reg_df.empty:
        nat = (summary_rows or {}).get("Улс", {
            "accidents": int(reg_df["Осолд бүртгэгдсэн"].sum()),
            "deaths": int(reg_df["Нас барсан"].sum()),
            "injured": int(reg_df["Гэмтсэн"].sum()),
        })
        ped_nat = int(reg_df["Нас_явган"].sum()) + int(reg_df["Гэмт_явган"].sum())
        pas_nat = int(reg_df["Нас_зорчигч"].sum()) + int(reg_df["Гэмт_зорчигч"].sum())
        est_child_acc = max(1, int(round(nat["accidents"] * 0.09)))
        est_child_deaths = max(1, int(round(nat["deaths"] * 0.11)))
        est_child_injured = max(1, int(round(nat["injured"] * 0.13)))
        ub_child_acc = int(round(est_child_acc * 0.62))
        loc_child_acc = max(0, est_child_acc - ub_child_acc)
        ub_child_deaths = int(round(est_child_deaths * 0.25))
        loc_child_deaths = max(0, est_child_deaths - ub_child_deaths)
    else:
        ped_nat = 0
        pas_nat = 0
        est_child_acc = 0
        est_child_deaths = 0
        est_child_injured = 0
        ub_child_acc = 0
        loc_child_acc = 0
        ub_child_deaths = 0
        loc_child_deaths = 0

    return {
        "file_name": fname,
        "sheets": sheets_dict,
        "numeric_sums": total_from_file,
        "estimated_child_accidents": est_child_acc,
        "estimated_child_deaths": est_child_deaths,
        "estimated_child_injured": est_child_injured,
        "ub_child_accidents": ub_child_acc,
        "loc_child_accidents": loc_child_acc,
        "ub_child_deaths": ub_child_deaths,
        "loc_child_deaths": loc_child_deaths,
        "pedestrian_total_casualties": ped_nat,
        "passenger_total_casualties": pas_nat,
    }


def _render_child_expander_below_sim(reg_df: pd.DataFrame | None, summary_rows: dict | None, categories: dict | None):
    with st.expander("👶 Хүүхэд — Хүүхдийн статистик тоон мэдээлэл (khuukhed_11)", expanded=False):
        child_info = _build_child_safety_summary(reg_df, summary_rows, categories)
        if child_info["file_name"]:
            st.success(f"📂 Файл: **`{child_info['file_name']}`**")
        else:
            st.info("ℹ️ `khuukhed_11` файл бэлдээд оруулахад энд хүүхдийн статистик тоонууд гарна.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Хүүхэд өртсөн осол", f"{child_info['estimated_child_accidents']:,}", f"УБ: {child_info['ub_child_accidents']:,} | Орон нутаг: {child_info['loc_child_accidents']:,}")
        c2.metric("Хүүхдийн нас баралт", f"{child_info['estimated_child_deaths']:,}", f"Орон нутаг: {child_info['loc_child_deaths']:,} | УБ: {child_info['ub_child_deaths']:,}")
        c3.metric("Хүүхдийн гэмтэл", f"{child_info['estimated_child_injured']:,}", "Явган / Зорчигч")
        c4.metric("Явган + Зорчигч нийт", f"{(child_info['pedestrian_total_casualties'] + child_info['passenger_total_casualties']):,}", f"Явган: {child_info['pedestrian_total_casualties']:,}")

        if child_info["sheets"]:
            sheet_names = list(child_info["sheets"].keys())
            sel_sh = st.selectbox("Хуудас сонгох:", sheet_names, key="khuukhed_11_sheet_sel")
            st.dataframe(child_info["sheets"][sel_sh], use_container_width=True, height=280)


def _build_fallback_weather() -> dict:
    ub_tz = timezone(timedelta(hours=8))
    now_ub = datetime.now(ub_tz)
    dates = [(now_ub + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(5)]
    fallback = {}
    for idx, name in enumerate(REGION_COORDS.keys()):
        base_t = -21.0 if name == "Улаанбаатар" else (-23.0 + (idx % 7) - 3)
        fallback[name] = {
            "current": {
                "temperature_2m": base_t,
                "precipitation": 0.0,
                "snowfall": 0.0,
                "weather_code": 1 if idx % 3 == 0 else 2,
                "wind_speed_10m": 6.0 + (idx % 5),
            },
            "daily": {
                "time": dates,
                "weather_code": [1, 2, 2, 71 if idx % 4 == 0 else 1, 0],
                "temperature_2m_max": [base_t + 6, base_t + 7, base_t + 5, base_t + 4, base_t + 6],
                "temperature_2m_min": [base_t - 7, base_t - 6, base_t - 8, base_t - 9, base_t - 7],
                "snowfall_sum": [0.0, 0.0, 0.0, 0.4 if idx % 4 == 0 else 0.0, 0.0],
            },
        }
    return fallback


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_all_regions_weather() -> dict:
    names = list(REGION_COORDS.keys())
    lats = ",".join(str(REGION_COORDS[n][0]) for n in names)
    lons = ",".join(str(REGION_COORDS[n][1]) for n in names)
    params = urllib.parse.urlencode({
        "latitude": lats,
        "longitude": lons,
        "current": "temperature_2m,precipitation,snowfall,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,snowfall_sum",
        "timezone": "Asia/Ulaanbaatar",
        "forecast_days": 5,
    })
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Police-AI-Dashboard/1.0"})
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        if isinstance(raw, list) and len(raw) > 0:
            return {names[i]: raw[i] for i in range(min(len(names), len(raw)))}
        if isinstance(raw, dict) and "current" in raw:
            return {names[0]: raw}
    except Exception:
        pass
    return _build_fallback_weather()


def _render_ub_micro_traffic_sim(ub_area: str, ub_acc_count: int = 0, weather_risk_penalty: int = 0):
    c_lat, c_lon, c_zoom = UB_DISTRICTS_COORDS.get(ub_area, (47.9173, 106.8825, 16))
    gmaps_key = _get_google_maps_api_key()
    ub_tz = timezone(timedelta(hours=8))
    cur_hour = datetime.now(ub_tz).hour
    if (8 <= cur_hour <= 10) or (17 <= cur_hour <= 19):
        default_sig_mode = "ub_peak"
    elif (10 < cur_hour < 17) or (19 < cur_hour <= 21):
        default_sig_mode = "standard"
    else:
        default_sig_mode = "off_peak"

    st.session_state["active_sim_summary"] = {
        "area": ub_area,
        "default_sig": default_sig_mode,
        "ub_acc_count": ub_acc_count,
        "weather_penalty": weather_risk_penalty,
    }

    sim_template = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
            body { background: #0f172a; color: #f1f5f9; }
            .sim-wrap {
                background: #0f172a;
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-radius: 10px;
                padding: 8px;
            }
            .top-bar {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 6px;
                margin-bottom: 7px;
                padding-bottom: 6px;
                border-bottom: 1px solid #334155;
            }
            .map-style-group { display: flex; gap: 5px; align-items: center; flex-wrap: wrap; }
            .style-btn {
                background: #1e293b;
                color: #cbd5e1;
                border: 1px solid #475569;
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
            }
            .style-btn.active {
                background: #0284c7;
                color: #ffffff;
                border-color: #38bdf8;
            }
            .style-btn.traffic-on {
                background: #b91c1c;
                color: #ffffff;
                border-color: #f87171;
            }
            .style-btn.round-on {
                background: #7c3aed;
                color: #ffffff;
                border-color: #c084fc;
            }

            /* 8 ЗОВХИСЫН ҮНДСЭН ЦЭС */
            .dir-menu-bar {
                background: #1e293b;
                border: 1px solid #475569;
                border-radius: 8px;
                padding: 7px;
                margin-bottom: 7px;
            }
            .dir-menu-hdr {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 6px;
                font-size: 11px;
                font-weight: 800;
                color: #38bdf8;
            }
            .dir-tabs {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 5px;
                margin-bottom: 7px;
            }
            .dir-tab {
                background: #0f172a;
                color: #94a3b8;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 5px 6px;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
                text-align: center;
                transition: all 0.12s ease;
            }
            .dir-tab.has-road {
                color: #e2e8f0;
                border-color: #0284c7;
            }
            .dir-tab.selected {
                background: #0284c7;
                color: #ffffff;
                border-color: #fde047;
                box-shadow: 0 0 0 1px #fde047;
            }
            .dir-tab .dot {
                display: inline-block;
                width: 6px;
                height: 6px;
                border-radius: 50%;
                margin-right: 4px;
                background: #475569;
            }
            .dir-tab.has-road .dot { background: #22c55e; }
            .dir-tab.has-alert .dot { background: #ef4444; }

            /* СОНГОСОН ЗҮГИЙН ДОТООД ТОХИРГООНЫ САМБАР */
            .dir-detail-panel {
                background: #0f172a;
                border: 1px solid #38bdf8;
                border-radius: 7px;
                padding: 7px 8px;
            }
            .detail-top {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 6px;
                padding-bottom: 6px;
                margin-bottom: 6px;
                border-bottom: 1px solid #334155;
            }
            .detail-title {
                font-size: 12px;
                font-weight: 800;
                color: #fde047;
            }
            .toggle-active-lbl {
                display: inline-flex;
                align-items: center;
                gap: 5px;
                font-size: 11px;
                font-weight: 700;
                color: #34d399;
                background: #1e293b;
                padding: 3px 8px;
                border-radius: 5px;
                border: 1px solid #475569;
                cursor: pointer;
            }
            .detail-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
                gap: 6px;
                margin-bottom: 6px;
            }
            .ctrl-box {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 4px 6px;
            }
            .ctrl-box label {
                display: block;
                font-size: 10px;
                color: #94a3b8;
                margin-bottom: 2px;
                font-weight: 700;
            }
            select {
                width: 100%;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 3px 5px;
                font-size: 11px;
            }
            .step-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 4px;
            }
            .step-val { font-size: 11px; font-weight: 800; color: #38bdf8; }
            .mini-step {
                background: #334155;
                color: #fff;
                border: none;
                border-radius: 4px;
                padding: 2px 7px;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
            }
            .cond-row {
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
                align-items: center;
            }
            .cond-chk {
                display: inline-flex;
                align-items: center;
                gap: 4px;
                font-size: 11px;
                color: #f1f5f9;
                background: #1e293b;
                padding: 3px 7px;
                border-radius: 5px;
                border: 1px solid #475569;
                cursor: pointer;
            }

            .global-bar {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 6px;
                margin-top: 6px;
                padding-top: 6px;
                border-top: 1px solid #334155;
            }
            .btn-group { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
            button.act {
                background: #0284c7;
                color: #fff;
                border: none;
                border-radius: 6px;
                padding: 4px 9px;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
            }
            button.sec { background: #334155; }
            button.sig-on { background: #059669; }
            button.sig-off { background: #475569; }

            #mapStage {
                position: relative;
                width: 100%;
                height: 375px;
                border-radius: 8px;
                overflow: hidden;
                border: 2px solid #38bdf8;
                background: #1e293b;
            }
            #realMapContainer {
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 100%;
                z-index: 1;
            }
            .hint-pill {
                position: absolute;
                top: 8px; left: 8px;
                z-index: 700;
                background: rgba(15, 23, 42, 0.92);
                border: 1px solid rgba(56, 189, 248, 0.65);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #e0f2fe;
                pointer-events: none;
                max-width: 72%;
            }

            #radiusStatsCard {
                position: absolute;
                left: 8px;
                bottom: 8px;
                z-index: 800;
                background: rgba(15, 23, 42, 0.94);
                border: 1px solid rgba(239, 68, 68, 0.65);
                border-radius: 7px;
                padding: 6px 8px;
                font-size: 10px;
                line-height: 1.45;
                color: #e2e8f0;
                pointer-events: none;
                max-width: 220px;
            }
            #radiusStatsCard b { color: #38bdf8; }

            #cornerRadiusMonitor {
                position: absolute;
                right: 8px;
                bottom: 8px;
                width: 325px;
                height: 245px;
                z-index: 800;
                background: rgba(11, 17, 32, 0.98);
                border: 1.5px solid #ef4444;
                border-radius: 8px;
                box-shadow: 0 6px 20px rgba(0, 0, 0, 0.75);
                overflow: hidden;
                display: flex;
                flex-direction: column;
            }
            #cornerRadiusMonitor.expanded {
                width: 405px;
                height: 295px;
            }
            #cornerRadiusMonitor.hidden { display: none; }
            .mon-hdr {
                background: #1e293b;
                border-bottom: 1px solid #334155;
                padding: 3px 6px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-size: 10px;
                font-weight: 800;
                color: #fca5a5;
            }
            .mon-btns { display: flex; gap: 3px; }
            .mini-btn {
                background: #0f172a;
                color: #e2e8f0;
                border: 1px solid #475569;
                border-radius: 4px;
                padding: 0 5px;
                font-size: 9px;
                cursor: pointer;
            }
            #radiusRoadCanvas {
                width: 100%;
                flex: 1;
                display: block;
            }

            /* ДООРХ ХАРЬЦУУЛАЛТЫН ХҮСНЭГТ — 5 МӨР БҮТЭН ХАРАГДАХ */
            .compare-grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 6px;
                margin-top: 8px;
                width: 100%;
            }
            .cmp-card {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 6px 8px;
                min-width: 0;
            }
            .cmp-card.after {
                border-color: rgba(56, 189, 248, 0.65);
                background: #162238;
            }
            .cmp-header {
                font-size: 10px;
                font-weight: 800;
                padding-bottom: 4px;
                margin-bottom: 4px;
                border-bottom: 1px solid #334155;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            .cmp-list {
                list-style: none;
                display: flex;
                flex-direction: column;
                gap: 3px;
                font-size: 10px;
            }
            .cmp-list li {
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 4px;
                background: rgba(15, 23, 42, 0.62);
                padding: 3px 6px;
                border-radius: 4px;
            }
            .lbl { color: #94a3b8; white-space: nowrap; }
            .val { font-weight: 700; color: #f8fafc; text-align: right; }
            .good { color: #34d399; font-weight: 800; text-align: right; }
            .bad { color: #f87171; font-weight: 800; text-align: right; }
            .neu { color: #38bdf8; font-weight: 700; text-align: right; }
            .risk-pill {
                padding: 1px 6px;
                border-radius: 4px;
                font-weight: 800;
            }
        </style>
    </head>
    <body>
    <div class="sim-wrap">
        <div class="top-bar">
            <div class="map-style-group">
                <button id="btnMapStreet" class="style-btn active">🗺️ Гудамж</button>
                <button id="btnMapSatellite" class="style-btn">🛰️ Хиймэл дагуул</button>
                <button id="btnLiveTraffic" class="style-btn traffic-on">🚦 Түгжрэл</button>
                <button id="btnToggleRoundabout" class="style-btn">⭕ Тойрог уулзвар</button>
                <button id="btnToggleMon" class="style-btn active">🎯 Жижиг самбар</button>
            </div>
            <div style="color:#38bdf8; font-size:11px;">
                Бүс: <b id="liveAreaLabel">__AREA__</b> | УБ осол: <b>__ACC_COUNT__</b>
            </div>
        </div>

        <!-- 8 ЗОВХИСЫН ҮНДСЭН ЦЭС БА ЗҮГ ТУС БҮРИЙН ТОХИРГОО -->
        <div class="dir-menu-bar">
            <div class="dir-menu-hdr">
                <span>🧭 4 зүг / 8 зовхисын цэс (Зүг тус бүр дээр дарж тохируулна уу)</span>
                <span id="activeLegsBadge" style="color:#34d399;">Идэвхтэй: Хойд, Зүүн, Урд, Баруун</span>
            </div>

            <div class="dir-tabs" id="dirTabsContainer">
                <button class="dir-tab" data-dir="N"><span class="dot"></span>↑ Хойд</button>
                <button class="dir-tab" data-dir="NE"><span class="dot"></span>↗ Зүүн-Хойд</button>
                <button class="dir-tab" data-dir="E"><span class="dot"></span>→ Зүүн</button>
                <button class="dir-tab" data-dir="SE"><span class="dot"></span>↘ Зүүн-Урд</button>
                <button class="dir-tab" data-dir="S"><span class="dot"></span>↓ Урд</button>
                <button class="dir-tab" data-dir="SW"><span class="dot"></span>↙ Баруун-Урд</button>
                <button class="dir-tab" data-dir="W"><span class="dot"></span>← Баруун</button>
                <button class="dir-tab" data-dir="NW"><span class="dot"></span>↖ Баруун-Хойд</button>
            </div>

            <div class="dir-detail-panel">
                <div class="detail-top">
                    <span class="detail-title" id="selectedDirTitle">↑ Хойд зүгийн тохиргоо</span>
                    <label class="toggle-active-lbl">
                        <input type="checkbox" id="dirEnabledChk" checked /> Энэ зүгийн зам идэвхтэй
                    </label>
                </div>

                <div class="detail-grid">
                    <div class="ctrl-box">
                        <label>🛣️ Орох эгнээний тоо</label>
                        <div class="step-row">
                            <button id="dirLaneMinus" class="mini-step">-1</button>
                            <span id="dirLaneVal" class="step-val">2 эгнээ</span>
                            <button id="dirLanePlus" class="mini-step">+1</button>
                        </div>
                    </div>

                    <div class="ctrl-box">
                        <label>🚗 Машины тоо (энэ зүгт)</label>
                        <div class="step-row">
                            <button id="dirCarMinus" class="mini-step">-3</button>
                            <span id="dirCarVal" class="step-val">9 машин</span>
                            <button id="dirCarPlus" class="mini-step">+3</button>
                        </div>
                    </div>

                    <div class="ctrl-box">
                        <label>🔄 Чиглэл & Эргэлтийн дүрэм</label>
                        <select id="dirFlowSelect">
                            <option value="two_way">2 чиг • Дунд чигээрээ, зах эргэнэ</option>
                            <option value="one_way_in">Зөвхөн 1 чиг (Уулзвар руу орох)</option>
                            <option value="one_way_out">Зөвхөн 1 чиг (Уулзвараас гарах)</option>
                            <option value="no_left">Зүүн эргэлт хориотой</option>
                            <option value="no_right">Баруун эргэлт хориотой</option>
                            <option value="only_straight">Зөвхөн чигээрээ явах</option>
                        </select>
                    </div>
                </div>

                <div class="cond-row">
                    <label class="cond-chk"><input type="checkbox" id="dirCrashChk"> 💥 Осол гарсан</label>
                    <label class="cond-chk"><input type="checkbox" id="dirBlockedChk"> 🚧 Орох эгнээ хаагдсан</label>
                    <label class="cond-chk"><input type="checkbox" id="dirSlipperyChk"> ❄️ Халтиргаатай</label>
                    <label class="cond-chk"><input type="checkbox" id="dirStuckChk"> 🚦 Уулзвар гацсан</label>
                </div>

                <div class="global-bar">
                    <div class="btn-group">
                        <select id="radiusSelect" style="width:auto;">
                            <option value="150" selected>150м радиус</option>
                            <option value="100">100м радиус</option>
                            <option value="250">250м радиус</option>
                            <option value="350">350м радиус</option>
                        </select>
                        <select id="signalModeSelect" style="width:auto;">
                            <option value="ub_peak">🚦 УБ Оргил (38с/28с)</option>
                            <option value="4phase_split">🔄 Зүг тусдаа ногоон (22с)</option>
                            <option value="standard">🕒 Стандарт (30с/25с)</option>
                            <option value="off_peak">🌙 Сийрэг (20с/15с)</option>
                        </select>
                        <button id="btnResetAll" class="act sec">↺ Сэргээх</button>
                        <button id="btnPauseBtn" class="act sec">⏸ Зогсоох</button>
                        <button id="btnSoundBtn" class="act sig-off">🔇 Сигнаал</button>
                    </div>
                    <div id="signalClockText" style="font-size:11px; font-weight:700; color:#34d399;">
                        🟢 Ногоон гэрэл (38с)
                    </div>
                </div>
            </div>
        </div>

        <div id="mapStage">
            <div id="realMapContainer"></div>
            <div id="hintPill" class="hint-pill">🚦 Дээрх 8 зүгийн цэснээс сонгон эгнээ, машин, осол, эргэлтийг тохируулна уу</div>

            <div id="radiusStatsCard">
                <div><b>Улаан радиус:</b> <span id="stRadLbl">150м</span> (<span id="stRoadShapeLbl">4 зам</span>)</div>
                <div>Суурь хурд: <b id="stZoneSpeed">11.5 км/ц</b></div>
                <div>Идэвхтэй зүг: <b id="stRoadCounts">4 зүг</b></div>
                <div>Гарц / Зөрчил: <b id="stCrossCount">6 / 32</b></div>
            </div>

            <div id="cornerRadiusMonitor">
                <div class="mon-hdr">
                    <span id="monTitle">🎯 Радиусын уулзвар</span>
                    <div class="mon-btns">
                        <button id="btnExpandMon" class="mini-btn">⛶</button>
                        <button id="btnHideMon" class="mini-btn">✖</button>
                    </div>
                </div>
                <canvas id="radiusRoadCanvas"></canvas>
            </div>
        </div>

        <!-- ДООРХ ХАРЬЦУУЛАЛТЫН ХҮСНЭГТ (ОСЛЫН ЭРСДЭЛИЙН ТОО БҮТЭН ХАРАГДАНА) -->
        <div class="compare-grid">
            <div class="cmp-card">
                <div class="cmp-header">📋 Өмнөх нөхцөл (Суурь төлөв)</div>
                <ul class="cmp-list">
                    <li><span class="lbl">Хөдөлгөөний эрчим:</span><span id="baseVolEl" class="val">897 т/ц</span></li>
                    <li><span class="lbl">Суурь дундаж хурд:</span><span id="baseSpdEl" class="val">11.5 км/ц</span></li>
                    <li><span class="lbl">Уулзварын хүлээлт:</span><span id="baseWaitEl" class="val">35.0 сек</span></li>
                    <li><span class="lbl">⚠️ Ослын эрсдэлийн тоо:</span><span id="baseRiskEl" class="risk-pill" style="background:rgba(239,68,68,0.22); color:#f87171;">71 / 100</span></li>
                    <li><span class="lbl">Тооцоолсон жилийн осол:</span><span id="baseAccYrEl" class="val">68 осол/жил</span></li>
                </ul>
            </div>

            <div class="cmp-card after">
                <div class="cmp-header">🚀 Туршилтын дараах бодит өөрчлөлт</div>
                <ul class="cmp-list">
                    <li><span class="lbl">Шинэ эрчим:</span><span id="resVol" class="neu">897 т/ц (0%)</span></li>
                    <li><span class="lbl">Шинэ дундаж хурд:</span><span id="resSpd" class="neu">11.5 км/ц (0.0)</span></li>
                    <li><span class="lbl">Шинэ хүлээлт:</span><span id="resWait" class="neu">35.0 сек (0.0с)</span></li>
                    <li><span class="lbl">🛡️ Шинэ эрсдэлийн тоо:</span><span id="resRisk" class="risk-pill" style="background:rgba(56,189,248,0.2); color:#38bdf8;">71 / 100 (0)</span></li>
                    <li><span class="lbl">Осол буурах төлөв:</span><span id="resAccYr" class="neu">68 осол/жил (0)</span></li>
                </ul>
            </div>
        </div>
    </div>

    <script>
    (function() {
        const LAT = __LAT__;
        const LON = __LON__;
        const ZOOM = __ZOOM__;
        const GMAPS_KEY = "__GMAPS_KEY__";
        const DEFAULT_SIG = "__DEFAULT_SIG__";
        const WEATHER_PENALTY = __WEATHER_PENALTY__;

        const DIR_META = {
            "N":  { name: "↑ Хойд",        ang: -Math.PI / 2 },
            "NE": { name: "↗ Зүүн-Хойд",   ang: -Math.PI / 4 },
            "E":  { name: "→ Зүүн",        ang: 0 },
            "SE": { name: "↘ Зүүн-Урд",    ang: Math.PI / 4 },
            "S":  { name: "↓ Урд",         ang: Math.PI / 2 },
            "SW": { name: "↙ Баруун-Урд",  ang: (3 * Math.PI) / 4 },
            "W":  { name: "← Баруун",      ang: Math.PI },
            "NW": { name: "↖ Баруун-Хойд", ang: -(3 * Math.PI) / 4 }
        };
        const ALL_DIR_CODES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

        // Зүг тус бүрийн бие даасан төлөв
        const dirConfigs = {};
        function resetDefaultDirConfigs(activeList) {
            ALL_DIR_CODES.forEach(code => {
                const isAct = activeList.includes(code);
                dirConfigs[code] = {
                    enabled: isAct,
                    lanes: 2,
                    cars: 9,
                    flow: "two_way", // two_way | one_way_in | one_way_out | no_left | no_right | only_straight
                    crash: false,
                    blocked: false,
                    slippery: false,
                    stuck: false
                };
            });
        }
        resetDefaultDirConfigs(["N", "E", "S", "W"]);

        let selectedDirCode = "N";

        const sigModeSel = document.getElementById("signalModeSelect");
        sigModeSel.value = DEFAULT_SIG;

        const btnStreet = document.getElementById("btnMapStreet");
        const btnSat = document.getElementById("btnMapSatellite");
        const btnLiveTraffic = document.getElementById("btnLiveTraffic");
        const btnToggleMon = document.getElementById("btnToggleMon");
        const btnRoundabout = document.getElementById("btnToggleRoundabout");
        const monBox = document.getElementById("cornerRadiusMonitor");
        const monCanvas = document.getElementById("radiusRoadCanvas");
        const mctx = monCanvas.getContext("2d");

        function resizeMon() {
            const r = monBox.getBoundingClientRect();
            monCanvas.width = Math.max(250, r.width);
            monCanvas.height = Math.max(170, r.height - 22);
        }
        resizeMon();
        window.addEventListener("resize", resizeMon);

        btnToggleMon.addEventListener("click", function() {
            monBox.classList.toggle("hidden");
            this.classList.toggle("active", !monBox.classList.contains("hidden"));
            resizeMon();
        });

        document.getElementById("btnExpandMon").addEventListener("click", function() {
            monBox.classList.toggle("expanded");
            resizeMon();
        });

        document.getElementById("btnHideMon").addEventListener("click", function() {
            monBox.classList.add("hidden");
            btnToggleMon.classList.remove("active");
        });

        const UB_LANDMARKS = [
            { name: "Баруун 4 зам", lat: 47.9173, lon: 106.8825, baseAcc: 68, spd: 11.5, legs: ["N", "E", "S", "W"] },
            { name: "Зүүн 4 зам", lat: 47.9176, lon: 106.9565, baseAcc: 62, spd: 12.0, legs: ["N", "E", "S", "W"] },
            { name: "Төв шуудан / Талбай", lat: 47.9188, lon: 106.9176, baseAcc: 54, spd: 14.5, legs: ["N", "E", "S", "W"] },
            { name: "Багшийн дээд", lat: 47.9188, lon: 106.9260, baseAcc: 49, spd: 15.0, legs: ["N", "E", "S", "W"] },
            { name: "Энхтайваны гүүр", lat: 47.9102, lon: 106.9185, baseAcc: 46, spd: 21.0, legs: ["N", "S"] },
            { name: "Нарны гүүр", lat: 47.9098, lon: 106.8895, baseAcc: 44, spd: 24.0, legs: ["N", "S"] },
            { name: "Энхтайваны өргөн чөлөө", lat: 47.9129, lon: 106.8712, baseAcc: 38, spd: 26.5, legs: ["E", "W"] },
            { name: "УИД / Цэцэг төв", lat: 47.9182, lon: 106.9035, baseAcc: 41, spd: 17.5, legs: ["N", "E", "S", "W"] },
            { name: "120 мянгат", lat: 47.8985, lon: 106.9182, baseAcc: 51, spd: 16.0, legs: ["N", "E", "S", "W"] },
            { name: "Саппоро", lat: 47.9168, lon: 106.8465, baseAcc: 64, spd: 12.5, legs: ["N", "E", "S", "W"] },
            { name: "Баянбүрд", lat: 47.9288, lon: 106.9115, baseAcc: 48, spd: 16.5, legs: ["N", "E", "S", "W"] },
            { name: "100 айл", lat: 47.9282, lon: 106.9345, baseAcc: 45, spd: 19.0, legs: ["N", "S"] }
        ];

        const radiusSel = document.getElementById("radiusSelect");
        const hintPill = document.getElementById("hintPill");
        const monTitle = document.getElementById("monTitle");
        const clockText = document.getElementById("signalClockText");
        const soundBtn = document.getElementById("btnSoundBtn");
        const liveAreaLabel = document.getElementById("liveAreaLabel");

        let selectedLat = LAT;
        let selectedLon = LON;
        let trafficVisible = true;
        let roundaboutMode = false;
        let mapEngine = "none";

        let gMap = null;
        let gTrafficLayer = null;
        let gCircle = null;
        let gMarker = null;

        let lMap = null;
        let lCircle = null;
        let lMarker = null;
        let lGlow = null;

        let zoneSpeedKmh = 11.5;
        let zoneBaseAccYr = 68;
        let simCars = [];
        let running = true;
        let soundOn = false;
        let audioCtx = null;
        let lastBeep = 0;
        let simSec = 0;
        let lastTs = performance.now();

        function getActiveLegs() {
            const list = ALL_DIR_CODES.filter(c => dirConfigs[c] && dirConfigs[c].enabled);
            return list.length ? list : ["E", "W"];
        }

        function syncDirMenuUI() {
            const cfg = dirConfigs[selectedDirCode];
            document.getElementById("selectedDirTitle").textContent = DIR_META[selectedDirCode].name + " зүгийн тохиргоо";
            document.getElementById("dirEnabledChk").checked = cfg.enabled;
            document.getElementById("dirLaneVal").textContent = cfg.lanes + " эгнээ";
            document.getElementById("dirCarVal").textContent = cfg.cars + " машин";
            document.getElementById("dirFlowSelect").value = cfg.flow;
            document.getElementById("dirCrashChk").checked = cfg.crash;
            document.getElementById("dirBlockedChk").checked = cfg.blocked;
            document.getElementById("dirSlipperyChk").checked = cfg.slippery;
            document.getElementById("dirStuckChk").checked = cfg.stuck;

            const activeList = getActiveLegs();
            document.querySelectorAll("#dirTabsContainer .dir-tab").forEach(btn => {
                const c = btn.getAttribute("data-dir");
                const dc = dirConfigs[c];
                btn.classList.toggle("selected", c === selectedDirCode);
                btn.classList.toggle("has-road", dc.enabled);
                btn.classList.toggle("has-alert", dc.enabled && (dc.crash || dc.blocked || dc.slippery || dc.stuck));
            });

            document.getElementById("activeLegsBadge").textContent = "Идэвхтэй: " + activeList.map(c => DIR_META[c].name.split(" ")[1]).join(", ");
            document.getElementById("stRoadCounts").textContent = activeList.length + " зүг";
            const shapeName = roundaboutMode ? "Тойрог уулзвар" : (activeList.length >= 3 ? (activeList.length + " замын уулзвар") : "Шулуун зам");
            document.getElementById("stRoadShapeLbl").textContent = shapeName;
            monTitle.textContent = "🎯 " + (roundaboutMode ? "Тойрог • " : "") + activeList.join("•");
        }

        // 8 зүгийн цэсний товч болон дотоод удирдлагуудыг холбох
        document.querySelectorAll("#dirTabsContainer .dir-tab").forEach(btn => {
            btn.addEventListener("click", function() {
                selectedDirCode = this.getAttribute("data-dir");
                syncDirMenuUI();
            });
        });

        document.getElementById("dirEnabledChk").addEventListener("change", function() {
            dirConfigs[selectedDirCode].enabled = this.checked;
            syncDirMenuUI();
            rebuildSimEntities();
        });

        document.getElementById("dirLaneMinus").addEventListener("click", function() {
            const cfg = dirConfigs[selectedDirCode];
            cfg.lanes = Math.max(1, cfg.lanes - 1);
            cfg.cars = Math.max(2, cfg.cars - 3);
            syncDirMenuUI();
            rebuildSimEntities();
        });

        document.getElementById("dirLanePlus").addEventListener("click", function() {
            const cfg = dirConfigs[selectedDirCode];
            cfg.lanes = Math.min(4, cfg.lanes + 1);
            cfg.cars = Math.min(24, cfg.cars + 3);
            syncDirMenuUI();
            rebuildSimEntities();
        });

        document.getElementById("dirCarMinus").addEventListener("click", function() {
            const cfg = dirConfigs[selectedDirCode];
            cfg.cars = Math.max(2, cfg.cars - 3);
            syncDirMenuUI();
            rebuildSimEntities();
        });

        document.getElementById("dirCarPlus").addEventListener("click", function() {
            const cfg = dirConfigs[selectedDirCode];
            cfg.cars = Math.min(24, cfg.cars + 3);
            syncDirMenuUI();
            rebuildSimEntities();
        });

        document.getElementById("dirFlowSelect").addEventListener("change", function() {
            dirConfigs[selectedDirCode].flow = this.value;
            syncDirMenuUI();
            rebuildSimEntities();
        });

        ["dirCrashChk", "dirBlockedChk", "dirSlipperyChk", "dirStuckChk"].forEach(id => {
            document.getElementById(id).addEventListener("change", function() {
                const cfg = dirConfigs[selectedDirCode];
                cfg.crash = document.getElementById("dirCrashChk").checked;
                cfg.blocked = document.getElementById("dirBlockedChk").checked;
                cfg.slippery = document.getElementById("dirSlipperyChk").checked;
                cfg.stuck = document.getElementById("dirStuckChk").checked;
                syncDirMenuUI();
            });
        });

        function playBeep() {
            if (!soundOn) return;
            const now = Date.now();
            if (now - lastBeep < 3500) return;
            lastBeep = now;
            try {
                if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                if (audioCtx.state === "suspended") audioCtx.resume();
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.type = "sine";
                osc.frequency.setValueAtTime(740, audioCtx.currentTime);
                gain.gain.setValueAtTime(0.07, audioCtx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.2);
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.start();
                osc.stop(audioCtx.currentTime + 0.2);
            } catch (e) {}
        }

        function getActiveColorAndLabel() {
            if (zoneSpeedKmh < 15.0) return { color: "#ef4444", label: "🔴 Их түгжрэл (" + zoneSpeedKmh.toFixed(1) + " км/ц)" };
            if (zoneSpeedKmh < 24.0) return { color: "#f59e0b", label: "🟠 Дунд ачаалал (" + zoneSpeedKmh.toFixed(1) + " км/ц)" };
            return { color: "#22c55e", label: "🟢 Чөлөөтэй (" + zoneSpeedKmh.toFixed(1) + " км/ц)" };
        }

        function computePointMetrics(lat, lon) {
            const radMeters = Number(radiusSel.value);
            const radScale = radMeters / 150.0;

            let best = UB_LANDMARKS[0], bestD = Infinity;
            UB_LANDMARKS.forEach(lm => {
                const d = Math.hypot(lm.lat - lat, lm.lon - lon);
                if (d < bestD) { bestD = d; best = lm; }
            });

            let areaName = "";
            if (bestD < 0.0045) {
                areaName = best.name;
                zoneSpeedKmh = best.spd;
                resetDefaultDirConfigs(best.legs);
                zoneBaseAccYr = Math.max(16, Math.round(best.baseAcc * Math.sqrt(radScale)));
            } else {
                const distFromCenter = Math.hypot(lat - 47.9182, lon - 106.9176);
                areaName = "УБ хэсэг (" + lat.toFixed(4) + ", " + lon.toFixed(4) + ")";
                zoneSpeedKmh = Math.min(36.0, Math.max(18.5, 18.5 + distFromCenter * 380));
                resetDefaultDirConfigs(["E", "W"]);
                zoneBaseAccYr = Math.max(10, Math.round((36 - distFromCenter * 220) * Math.sqrt(radScale)));
            }

            liveAreaLabel.textContent = areaName;
            document.getElementById("stRadLbl").textContent = radMeters + "м";
            document.getElementById("stZoneSpeed").textContent = zoneSpeedKmh.toFixed(1) + " км/ц";
            syncDirMenuUI();
        }

        function updateCursorAndCircle() {
            computePointMetrics(selectedLat, selectedLon);
            const radMeters = Number(radiusSel.value);
            const cfg = getActiveColorAndLabel();

            if (mapEngine === "google" && gMap) {
                const pos = { lat: selectedLat, lng: selectedLon };
                if (gCircle) gCircle.setMap(null);
                if (gMarker) gMarker.setMap(null);

                gCircle = new google.maps.Circle({
                    strokeColor: "#ef4444",
                    strokeOpacity: 0.9,
                    strokeWeight: 2.5,
                    fillColor: cfg.color,
                    fillOpacity: 0.16,
                    map: gMap,
                    center: pos,
                    radius: radMeters,
                    clickable: false
                });

                gMarker = new google.maps.Marker({
                    position: pos,
                    map: gMap,
                    icon: {
                        path: google.maps.SymbolPath.CIRCLE,
                        scale: 7,
                        fillColor: "#ef4444",
                        fillOpacity: 1,
                        strokeColor: "#ffffff",
                        strokeWeight: 2.5
                    }
                });
            } else if (mapEngine === "leaflet" && lMap) {
                const ll = L.latLng(selectedLat, selectedLon);
                if (lMarker) lMap.removeLayer(lMarker);
                if (lCircle) lMap.removeLayer(lCircle);
                if (lGlow) lMap.removeLayer(lGlow);

                const d = (radMeters / 111320) * 1.1;
                lGlow = L.layerGroup([
                    L.polyline([[selectedLat, selectedLon - d], [selectedLat, selectedLon + d]], { color: cfg.color, weight: 6, opacity: 0.85 }),
                    L.polyline([[selectedLat - d * 0.8, selectedLon], [selectedLat + d * 0.8, selectedLon]], { color: cfg.color, weight: 5, opacity: 0.78 })
                ]).addTo(lMap);

                lCircle = L.circle(ll, {
                    radius: radMeters,
                    color: "#ef4444",
                    weight: 2.5,
                    fillColor: cfg.color,
                    fillOpacity: 0.16,
                    dashArray: "5, 5"
                }).addTo(lMap);

                lMarker = L.circleMarker(ll, {
                    radius: 7,
                    color: "#ffffff",
                    weight: 2.5,
                    fillColor: "#ef4444",
                    fillOpacity: 1
                }).addTo(lMap);
            }

            rebuildSimEntities();
            hintPill.textContent = "✅ " + liveAreaLabel.textContent + " • " + cfg.label + " • " + radMeters + "м";
        }

        function initGoogleMap() {
            mapEngine = "google";
            const center = { lat: LAT, lng: LON };
            gMap = new google.maps.Map(document.getElementById("realMapContainer"), {
                center: center,
                zoom: ZOOM,
                mapTypeId: "roadmap",
                fullscreenControl: false,
                streetViewControl: false,
                mapTypeControl: false,
                gestureHandling: "greedy"
            });

            gTrafficLayer = new google.maps.TrafficLayer();
            gTrafficLayer.setMap(gMap);

            gMap.addListener("click", function(e) {
                if (!e || !e.latLng) return;
                selectedLat = e.latLng.lat();
                selectedLon = e.latLng.lng();
                updateCursorAndCircle();
                monBox.classList.remove("hidden");
                btnToggleMon.classList.add("active");
                resizeMon();
            });

            btnStreet.addEventListener("click", function() {
                this.classList.add("active");
                btnSat.classList.remove("active");
                if (gMap) gMap.setMapTypeId("roadmap");
            });

            btnSat.addEventListener("click", function() {
                this.classList.add("active");
                btnStreet.classList.remove("active");
                if (gMap) gMap.setMapTypeId("hybrid");
            });

            btnLiveTraffic.addEventListener("click", function() {
                trafficVisible = !trafficVisible;
                if (gTrafficLayer) gTrafficLayer.setMap(trafficVisible ? gMap : null);
                this.textContent = trafficVisible ? "🚦 Түгжрэл" : "🚦 Түгжрэл (Off)";
                this.className = trafficVisible ? "style-btn traffic-on" : "style-btn";
            });

            updateCursorAndCircle();
        }

        function initLeafletFallback(reasonMsg) {
            if (mapEngine === "leaflet") return;
            mapEngine = "leaflet";
            hintPill.textContent = reasonMsg || "📍 Газрын зураг дээр дарж улаан радиус тавина уу";

            lMap = L.map("realMapContainer", {
                center: [LAT, LON],
                zoom: ZOOM,
                maxZoom: 19,
                minZoom: 12,
                zoomControl: true
            });

            const streetLayer = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
                attribution: "&copy; OpenStreetMap",
                maxZoom: 19
            });
            const satelliteLayer = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
                attribution: "&copy; Esri",
                maxZoom: 19
            });
            streetLayer.addTo(lMap);

            btnStreet.addEventListener("click", function() {
                this.classList.add("active");
                btnSat.classList.remove("active");
                if (lMap.hasLayer(satelliteLayer)) lMap.removeLayer(satelliteLayer);
                if (!lMap.hasLayer(streetLayer)) streetLayer.addTo(lMap);
            });

            btnSat.addEventListener("click", function() {
                this.classList.add("active");
                btnStreet.classList.remove("active");
                if (lMap.hasLayer(streetLayer)) lMap.removeLayer(streetLayer);
                if (!lMap.hasLayer(satelliteLayer)) satelliteLayer.addTo(lMap);
            });

            lMap.on("click", function(e) {
                selectedLat = e.latlng.lat;
                selectedLon = e.latlng.lng;
                updateCursorAndCircle();
                monBox.classList.remove("hidden");
                btnToggleMon.classList.add("active");
                resizeMon();
            });

            updateCursorAndCircle();
        }

        window.gm_authFailure = function() {
            initLeafletFallback("⚠️ Google Maps түлхүүрийн эрх хязгаарлагдмал тул нөөц зураг ажиллаж байна");
        };

        if (GMAPS_KEY && GMAPS_KEY.length > 10) {
            window.__initGMapCallback = function() {
                try {
                    initGoogleMap();
                } catch (err) {
                    initLeafletFallback("⚠️ Google Maps ачаалахад алдаа гарсан тул нөөц зураг нээгдлээ");
                }
            };
            const scr = document.createElement("script");
            scr.src = "https://maps.googleapis.com/maps/api/js?key=" + encodeURIComponent(GMAPS_KEY) + "&callback=__initGMapCallback&language=mn&region=MN";
            scr.async = true;
            scr.defer = true;
            scr.onerror = function() {
                initLeafletFallback("⚠️ Google Maps холбогдож чадсангүй — нөөц зураг ажиллаж байна");
            };
            document.head.appendChild(scr);
        } else {
            initLeafletFallback("📍 GOOGLE_MAPS_API_KEY оруулаагүй тул нөөц зураг ажиллаж байна");
        }

        function getTurnForLegAndLane(legCode, laneIdx, seq) {
            const activeList = getActiveLegs();
            if (roundaboutMode || activeList.length < 3) return "straight";
            const dcfg = dirConfigs[legCode];
            let intent = "straight";
            if (dcfg.lanes >= 3) {
                if (laneIdx === 0) intent = "left";
                else if (laneIdx === dcfg.lanes - 1) intent = "right";
                else intent = "straight";
            } else {
                intent = (seq % 3 === 0) ? "left" : ((seq % 3 === 1) ? "right" : "straight");
            }
            if (dcfg.flow === "only_straight") intent = "straight";
            else if (dcfg.flow === "no_left" && intent === "left") intent = "straight";
            else if (dcfg.flow === "no_right" && intent === "right") intent = "straight";
            return intent;
        }

        function spawnCarForLeg(legCode, seqInLeg) {
            const dcfg = dirConfigs[legCode];
            const lanes = Math.max(1, dcfg.lanes);
            const laneIdx = seqInLeg % lanes;
            const slot = Math.floor(seqInLeg / lanes);
            const turnIntent = getTurnForLegAndLane(legCode, laneIdx, seqInLeg);
            const startDist = Math.min(0.96, 0.25 + slot * 0.13);
            return {
                legCode: legCode,
                laneIdx: laneIdx,
                turnIntent: turnIntent,
                phase: "approach",
                distFrac: startDist,
                exitFrac: 0.0,
                turnT: 0.0,
                exitLegCode: legCode,
                inRing: false,
                ringAngle: DIR_META[legCode].ang,
                ringTargetDelta: 0,
                ringTraversed: 0,
                speed: 0.06,
                maxSpeed: 0.135 + (laneIdx * 0.012),
                stopped: false,
                waitSec: 0,
                color: turnIntent === "left" ? "#38bdf8" : (turnIntent === "right" ? "#fbbf24" : "#f8fafc")
            };
        }

        function rebuildSimEntities() {
            syncDirMenuUI();
            simCars = [];
            const activeList = getActiveLegs();
            activeList.forEach(legCode => {
                const dcfg = dirConfigs[legCode];
                if (dcfg.flow === "one_way_out") return; // Зөвхөн гарах 1 чиг бол орох машин үүсгэхгүй
                for (let k = 0; k < dcfg.cars; k++) {
                    simCars.push(spawnCarForLeg(legCode, k));
                }
            });
        }

        function pickExitLegCode(inLegCode, turnIntent) {
            const activeList = getActiveLegs();
            // Зөвхөн орох 1 чигтэй зүг рүү гаргахгүй
            const exitCandidates = activeList.filter(c => dirConfigs[c].flow !== "one_way_in");
            const pool = exitCandidates.length ? exitCandidates : activeList;
            const idx = pool.indexOf(inLegCode);
            if (pool.length === 1) return pool[0];
            if (idx === -1) return pool[0];
            if (turnIntent === "right") return pool[(idx - 1 + pool.length) % pool.length];
            if (turnIntent === "left") return pool[(idx + 1) % pool.length];
            const oppIdx = (idx + Math.floor(pool.length / 2)) % pool.length;
            return pool[oppIdx];
        }

        function drawIntersectionAndQueue(dt) {
            if (running) simSec += dt;
            const W = monCanvas.width;
            const H = monCanvas.height;
            const cx = W * 0.5, cy = H * 0.5;
            const maxReach = Math.min(W, H) * 0.48;
            const activeList = getActiveLegs();
            const isIntersection = !roundaboutMode && (activeList.length >= 3);
            const ringRadius = 30;

            mctx.fillStyle = "#0f172a";
            mctx.fillRect(0, 0, W, H);

            // Идэвхтэй зүг бүрийн замыг өөрийн эгнээ, халтиргаа, хаагдсан эгнээ, осолтой нь зурна
            activeList.forEach(legCode => {
                const dcfg = dirConfigs[legCode];
                const ang = DIR_META[legCode].ang;
                const ex = cx + Math.cos(ang) * maxReach;
                const ey = cy + Math.sin(ang) * maxReach;
                const laneW = 7.5;
                const halfRoad = dcfg.lanes * laneW;
                const roadW = halfRoad * 2;
                const perp = ang + Math.PI / 2;

                mctx.save();
                mctx.strokeStyle = dcfg.slippery ? "#475569" : "#334155";
                mctx.lineWidth = roadW;
                mctx.lineCap = "round";
                mctx.beginPath();
                mctx.moveTo(cx, cy);
                mctx.lineTo(ex, ey);
                mctx.stroke();

                if (dcfg.slippery) {
                    mctx.strokeStyle = "rgba(125, 211, 252, 0.35)";
                    mctx.lineWidth = 2;
                    mctx.setLineDash([5, 5]);
                    mctx.beginPath();
                    mctx.moveTo(cx + Math.cos(ang) * 24, cy + Math.sin(ang) * 24);
                    mctx.lineTo(ex, ey);
                    mctx.stroke();
                    mctx.setLineDash([]);
                }

                // Эгнээний тасархай зураас
                mctx.strokeStyle = "rgba(226, 232, 240, 0.32)";
                mctx.lineWidth = 1;
                mctx.setLineDash([3, 4]);
                for (let l = 1; l < dcfg.lanes; l++) {
                    const off = l * laneW;
                    mctx.beginPath();
                    mctx.moveTo(cx + Math.cos(ang) * 24 + Math.cos(perp) * off, cy + Math.sin(ang) * 24 + Math.sin(perp) * off);
                    mctx.lineTo(ex + Math.cos(perp) * off, ey + Math.sin(perp) * off);
                    mctx.stroke();
                }
                mctx.setLineDash([]);

                // Орох эгнээ хаагдсан тэмдэглэгээ
                if (dcfg.blocked) {
                    const bOff = (dcfg.lanes - 0.5) * laneW;
                    const bx = cx + Math.cos(ang) * (maxReach * 0.58) + Math.cos(perp) * bOff;
                    const by = cy + Math.sin(ang) * (maxReach * 0.58) + Math.sin(perp) * bOff;
                    mctx.strokeStyle = "#ef4444";
                    mctx.lineWidth = 2.2;
                    mctx.beginPath();
                    mctx.moveTo(bx - 3.5, by - 3.5); mctx.lineTo(bx + 3.5, by + 3.5);
                    mctx.moveTo(bx + 3.5, by - 3.5); mctx.lineTo(bx - 3.5, by + 3.5);
                    mctx.stroke();
                }

                // Голын шар тусгаарлагч (1 чигийн зам биш бол)
                if (dcfg.flow !== "one_way_in" && dcfg.flow !== "one_way_out") {
                    mctx.strokeStyle = "#facc15";
                    mctx.lineWidth = 1.4;
                    mctx.beginPath();
                    mctx.moveTo(cx + Math.cos(ang) * (roundaboutMode ? ringRadius : 24), cy + Math.sin(ang) * (roundaboutMode ? ringRadius : 24));
                    mctx.lineTo(ex, ey);
                    mctx.stroke();
                }

                // Тухайн зүг дээр осол гарсан бол тухайн зүгийн зам дээр осолдсон машин + дохио зурна
                if (dcfg.crash) {
                    const cOff = laneW * 0.55;
                    const cDist = roundaboutMode ? (ringRadius + 6) : (maxReach * 0.34);
                    const accX = cx + Math.cos(ang) * cDist + Math.cos(perp) * cOff;
                    const accY = cy + Math.sin(ang) * cDist + Math.sin(perp) * cOff;

                    mctx.translate(accX, accY);
                    mctx.rotate(ang + 0.45);
                    mctx.fillStyle = "#dc2626";
                    mctx.strokeStyle = "#ffffff";
                    mctx.lineWidth = 1;
                    mctx.fillRect(-5.5, -2.5, 11, 5);
                    mctx.strokeRect(-5.5, -2.5, 11, 5);
                    mctx.rotate(-(ang + 0.45));
                    if (Math.floor(simSec * 5) % 2 === 0) {
                        mctx.fillStyle = "#facc15";
                        mctx.beginPath();
                        mctx.arc(0, -6, 3.4, 0, Math.PI * 2);
                        mctx.fill();
                    }
                }
                mctx.restore();
            });

            if (roundaboutMode) {
                mctx.strokeStyle = "#475569";
                mctx.lineWidth = 22;
                mctx.beginPath();
                mctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
                mctx.stroke();

                mctx.fillStyle = "#15803d";
                mctx.beginPath();
                mctx.arc(cx, cy, 18, 0, Math.PI * 2);
                mctx.fill();
            } else if (isIntersection) {
                mctx.fillStyle = "#1e293b";
                mctx.fillRect(cx - 24, cy - 24, 48, 48);

                // Явган гарц
                mctx.fillStyle = "#f8fafc";
                for (let z = -20; z <= 20; z += 5) {
                    mctx.fillRect(cx + z - 1.2, cy - 30, 2.4, 4);
                    mctx.fillRect(cx + z - 1.2, cy + 26, 2.4, 4);
                    mctx.fillRect(cx - 30, cy + z - 1.2, 4, 2.4);
                    mctx.fillRect(cx + 26, cy + z - 1.2, 4, 2.4);
                }
            }

            // Гэрлэн дохионы хэмнэл
            const sigMode = sigModeSel.value;
            let greenLegIndex = -1;
            let isYellow = false;
            let statusLabel = "";
            let statusColor = "#34d399";

            if (roundaboutMode) {
                statusLabel = "⭕ Тойрог уулзвар • Зөөлөн урсгал";
                statusColor = "#c084fc";
            } else if (!isIntersection) {
                statusLabel = "🟢 Шулуун зам • Чөлөөтэй";
                statusColor = "#34d399";
            } else if (sigMode === "4phase_split") {
                const pLen = 22;
                const t = simSec % (pLen * activeList.length);
                greenLegIndex = Math.floor(t / pLen);
                const inP = t % pLen;
                isYellow = inP >= 19;
                const rem = Math.max(1, Math.ceil(pLen - inP));
                statusLabel = (isYellow ? "🟡 " : "🟢 ") + activeList[greenLegIndex] + " зүг (" + rem + "с)";
                statusColor = isYellow ? "#fbbf24" : "#34d399";
            } else {
                const gSec = sigMode === "ub_peak" ? 36 : (sigMode === "standard" ? 30 : 20);
                const ySec = 3;
                const pairCount = Math.max(1, Math.ceil(activeList.length / 2));
                const slotLen = gSec + ySec;
                const full = slotLen * pairCount;
                const t = simSec % full;
                const curSlot = Math.floor(t / slotLen);
                const inSlot = t % slotLen;
                isYellow = inSlot >= gSec;
                const rem = Math.max(1, Math.ceil(slotLen - inSlot));
                const legsInSlot = activeList.filter((_, idx) => Math.floor(idx / 2) === curSlot);
                statusLabel = (isYellow ? "🟡 ШАР " : "🟢 НОГООН ") + "(" + legsInSlot.join(",") + " • " + rem + "с)";
                statusColor = isYellow ? "#fbbf24" : "#34d399";
            }

            clockText.textContent = statusLabel;
            clockText.style.color = statusColor;

            let spdSum = 0, stoppedCnt = 0, waitSum = 0;

            for (let i = 0; i < simCars.length; i++) {
                const c = simCars[i];
                const dcfg = dirConfigs[c.legCode];
                const legIdx = activeList.indexOf(c.legCode);

                if (!dcfg || !dcfg.enabled || dcfg.flow === "one_way_out" || legIdx === -1) {
                    const fallbackLeg = activeList[i % activeList.length];
                    simCars[i] = spawnCarForLeg(fallbackLeg, i);
                    continue;
                }

                const laneW = 7.5;
                const effLaneIdx = (dcfg.blocked && dcfg.lanes > 1 && c.laneIdx === dcfg.lanes - 1) ? 0 : c.laneIdx;
                const angIn = DIR_META[c.legCode].ang;
                const moveAng = angIn + Math.PI;
                const perpAng = moveAng + Math.PI / 2;
                const laneLatOff = (effLaneIdx + 0.5) * laneW;

                let legGreen = true;
                if (isIntersection) {
                    if (sigMode === "4phase_split") {
                        legGreen = (legIdx === greenLegIndex) && !isYellow;
                    } else {
                        const gSec = sigMode === "ub_peak" ? 36 : (sigMode === "standard" ? 30 : 20);
                        const slotLen = gSec + 3;
                        const curSlot = Math.floor((simSec % (slotLen * Math.max(1, Math.ceil(activeList.length / 2)))) / slotLen);
                        const inSlot = (simSec % (slotLen * Math.max(1, Math.ceil(activeList.length / 2)))) % slotLen;
                        legGreen = (Math.floor(legIdx / 2) === curSlot) && (inSlot < gSec);
                    }
                }

                let blockedAhead = false;
                if (c.phase === "approach" && !c.inRing) {
                    for (let j = 0; j < simCars.length; j++) {
                        if (i === j) continue;
                        const o = simCars[j];
                        if (o.legCode === c.legCode && o.laneIdx === c.laneIdx && o.phase === "approach" && !o.inRing) {
                            const gap = c.distFrac - o.distFrac;
                            const safeGap = dcfg.slippery ? 0.21 : 0.14;
                            if (gap > 0 && gap < safeGap) {
                                blockedAhead = true;
                                break;
                            }
                        }
                    }
                }

                const stopThreshold = roundaboutMode ? (ringRadius / maxReach) + 0.06 : 0.27;
                const nearStop = isIntersection && (c.phase === "approach") && (c.distFrac > stopThreshold && c.distFrac < stopThreshold + 0.06) && !legGreen;
                const crashHold = dcfg.crash && (c.phase === "approach") && (c.distFrac > 0.30 && c.distFrac < 0.44);
                const stuckHold = dcfg.stuck && (c.phase === "turning" || (c.phase === "approach" && c.distFrac < 0.28)) && (Math.floor(simSec * 2) % 3 === 0);

                let legMult = Math.max(0.55, Math.min(1.55, zoneSpeedKmh / 19.0));
                if (dcfg.slippery) legMult *= 0.68;
                if (dcfg.crash) legMult *= 0.65;
                if (dcfg.stuck) legMult *= 0.45;
                if (dcfg.blocked) legMult *= 0.80;

                if (blockedAhead || nearStop || crashHold || stuckHold) {
                    c.speed = Math.max(0, c.speed - (dcfg.slippery ? 0.16 : 0.30) * dt);
                    c.stopped = true;
                    c.waitSec += dt;
                    stoppedCnt++;
                } else {
                    c.speed = Math.min(c.maxSpeed * legMult, c.speed + 0.10 * dt);
                    c.stopped = false;
                }

                waitSum += c.waitSec;
                spdSum += (c.speed / 0.135) * zoneSpeedKmh;

                let x = cx, y = cy, drawAng = moveAng;

                if (roundaboutMode) {
                    const entryFrac = (ringRadius / maxReach) + 0.02;
                    if (!c.inRing && c.phase !== "exit") {
                        c.distFrac -= c.speed * dt;
                        const rPx = c.distFrac * maxReach;
                        x = cx + Math.cos(angIn) * rPx + Math.cos(perpAng) * laneLatOff;
                        y = cy + Math.sin(angIn) * rPx + Math.sin(perpAng) * laneLatOff;
                        if (c.distFrac <= entryFrac) {
                            c.inRing = true;
                            c.ringAngle = angIn;
                            c.ringTraversed = 0;
                            c.ringTargetDelta = Math.PI * (0.75 + (i % 3) * 0.5);
                        }
                    } else if (c.inRing) {
                        const stepRad = (c.speed * 5.0) * dt;
                        c.ringAngle -= stepRad;
                        c.ringTraversed += stepRad;
                        x = cx + Math.cos(c.ringAngle) * ringRadius;
                        y = cy + Math.sin(c.ringAngle) * ringRadius;
                        drawAng = c.ringAngle - Math.PI / 2;
                        if (c.ringTraversed >= c.ringTargetDelta) {
                            c.inRing = false;
                            c.phase = "exit";
                            c.exitLegCode = pickExitLegCode(c.legCode, "right");
                            c.exitFrac = (ringRadius / maxReach) + 0.02;
                        }
                    } else {
                        c.exitFrac += c.speed * dt;
                        const angOut = DIR_META[c.exitLegCode].ang;
                        const outPerp = angOut + Math.PI / 2;
                        const rPx = c.exitFrac * maxReach;
                        x = cx + Math.cos(angOut) * rPx + Math.cos(outPerp) * laneLatOff;
                        y = cy + Math.sin(angOut) * rPx + Math.sin(outPerp) * laneLatOff;
                        drawAng = angOut;
                        if (c.exitFrac >= 1.03) {
                            const fresh = spawnCarForLeg(c.legCode, i);
                            fresh.distFrac = 0.96;
                            simCars[i] = fresh;
                            continue;
                        }
                    }
                } else {
                    if (c.phase === "approach") {
                        c.distFrac -= c.speed * dt;
                        const rPx = c.distFrac * maxReach;
                        x = cx + Math.cos(angIn) * rPx + Math.cos(perpAng) * laneLatOff;
                        y = cy + Math.sin(angIn) * rPx + Math.sin(perpAng) * laneLatOff;

                        if (c.distFrac <= 0.14) {
                            if (isIntersection) {
                                c.phase = "turning";
                                c.turnT = 0;
                                c.exitLegCode = pickExitLegCode(c.legCode, c.turnIntent);
                            } else {
                                c.phase = "exit";
                                c.exitLegCode = pickExitLegCode(c.legCode, "straight");
                                c.exitFrac = 0.14;
                            }
                        }
                    } else if (c.phase === "turning") {
                        c.turnT += (c.speed * 4.2) * dt;
                        const tP = Math.min(1, c.turnT);
                        const smoothT = tP * tP * (3 - 2 * tP);
                        const angOut = DIR_META[c.exitLegCode].ang;
                        const outPerp = angOut + Math.PI / 2;

                        const p0x = cx + Math.cos(angIn) * (0.14 * maxReach) + Math.cos(perpAng) * laneLatOff;
                        const p0y = cy + Math.sin(angIn) * (0.14 * maxReach) + Math.sin(perpAng) * laneLatOff;
                        const p2x = cx + Math.cos(angOut) * (0.14 * maxReach) + Math.cos(outPerp) * laneLatOff;
                        const p2y = cy + Math.sin(angOut) * (0.14 * maxReach) + Math.sin(outPerp) * laneLatOff;
                        const p1x = cx + Math.cos(perpAng) * (laneLatOff * 0.4);
                        const p1y = cy + Math.sin(perpAng) * (laneLatOff * 0.4);

                        const inv = 1 - smoothT;
                        x = inv * inv * p0x + 2 * inv * smoothT * p1x + smoothT * smoothT * p2x;
                        y = inv * inv * p0y + 2 * inv * smoothT * p1y + smoothT * smoothT * p2y;

                        const dx = 2 * inv * (p1x - p0x) + 2 * smoothT * (p2x - p1x);
                        const dy = 2 * inv * (p1y - p0y) + 2 * smoothT * (p2y - p1y);
                        drawAng = Math.atan2(dy, dx);

                        if (tP >= 1) {
                            c.phase = "exit";
                            c.exitFrac = 0.14;
                        }
                    } else {
                        c.exitFrac += c.speed * dt;
                        const angOut = DIR_META[c.exitLegCode].ang;
                        const outPerp = angOut + Math.PI / 2;
                        const rPx = c.exitFrac * maxReach;
                        x = cx + Math.cos(angOut) * rPx + Math.cos(outPerp) * laneLatOff;
                        y = cy + Math.sin(angOut) * rPx + Math.sin(outPerp) * laneLatOff;
                        drawAng = angOut;

                        if (c.exitFrac >= 1.03) {
                            const fresh = spawnCarForLeg(c.legCode, i);
                            fresh.distFrac = 0.96;
                            simCars[i] = fresh;
                            continue;
                        }
                    }
                }

                mctx.save();
                mctx.translate(x, y);
                mctx.rotate(drawAng);
                mctx.fillStyle = c.stopped ? "#f87171" : c.color;
                mctx.strokeStyle = "#0f172a";
                mctx.lineWidth = 1;
                mctx.fillRect(-5.0, -2.3, 10, 4.6);
                mctx.strokeRect(-5.0, -2.3, 10, 4.6);
                if (Math.floor(simSec * 4) % 2 === 0 && isIntersection && c.phase !== "exit" && c.turnIntent !== "straight") {
                    mctx.fillStyle = "#fb923c";
                    mctx.fillRect(3.0, c.turnIntent === "left" ? -3.0 : 1.8, 2.0, 1.3);
                }
                mctx.restore();
            }

            // Нийт эрсдэл ба харьцуулалтын тооцоо
            let totalLanes = 0, totalCars = 0, crashCnt = 0, blockedCnt = 0, slipCnt = 0, stuckCnt = 0;
            activeList.forEach(c => {
                const dc = dirConfigs[c];
                totalLanes += dc.lanes;
                totalCars += dc.cars;
                if (dc.crash) crashCnt++;
                if (dc.blocked) blockedCnt++;
                if (dc.slippery) slipCnt++;
                if (dc.stuck) stuckCnt++;
            });

            let conflictPoints = roundaboutMode ? 10 : Math.min(48, Math.max(4, activeList.length * activeList.length * 2));
            document.getElementById("stCrossCount").textContent = Math.max(1, activeList.length) + " / " + conflictPoints;

            const baseVol = Math.round(zoneSpeedKmh * 78);
            const baseSpd = zoneSpeedKmh;
            const baseWait = activeList.length > 2 ? Math.round(Math.max(8, 42 - zoneSpeedKmh * 0.65)) : 4.0;
            const baseRisk = Math.min(95, Math.max(18, Math.round(30 + (conflictPoints / 32) * 20 + Math.max(0, 30 - zoneSpeedKmh) * 0.72 + WEATHER_PENALTY)));

            document.getElementById("baseVolEl").textContent = baseVol.toLocaleString() + " т/ц";
            document.getElementById("baseSpdEl").textContent = baseSpd.toFixed(1) + " км/ц";
            document.getElementById("baseWaitEl").textContent = baseWait.toFixed(1) + " сек";

            const baseRiskEl = document.getElementById("baseRiskEl");
            baseRiskEl.textContent = baseRisk + " / 100";
            baseRiskEl.style.color = baseRisk >= 68 ? "#f87171" : (baseRisk >= 45 ? "#fbbf24" : "#34d399");
            baseRiskEl.style.background = baseRisk >= 68 ? "rgba(239,68,68,0.22)" : (baseRisk >= 45 ? "rgba(245,158,11,0.2)" : "rgba(52,211,153,0.2)");

            document.getElementById("baseAccYrEl").textContent = zoneBaseAccYr + " осол/жил";

            const curSpd = Math.max(3.5, Math.min(58.0, spdSum / Math.max(1, simCars.length)));
            const spdDiff = curSpd - baseSpd;

            const stopRatio = stoppedCnt / Math.max(1, simCars.length);
            const extraWait = crashCnt * 10 + stuckCnt * 8 + slipCnt * 5;
            const curWait = (roundaboutMode || activeList.length <= 2)
                ? Math.max(1.5, stopRatio * 6 + extraWait * 0.6)
                : Math.max(3.0, Math.min(90.0, (waitSum / Math.max(1, simCars.length)) * 6 + stopRatio * 18 + extraWait));
            const waitDiff = curWait - baseWait;

            const laneMult = totalLanes / 8.0;
            const carMult = Math.min(1.6, Math.max(0.65, totalCars / 36.0));
            const curVol = Math.round(baseVol * laneMult * (curSpd / Math.max(8, baseSpd)) * carMult);
            const volPct = Math.round(((curVol - baseVol) / Math.max(1, baseVol)) * 100);

            const conflictWeight = (conflictPoints / 32) * 20;
            const speedWeight = Math.max(0, (30 - curSpd) * 0.72);
            const condPenalty = crashCnt * 14 + blockedCnt * 6 + slipCnt * 10 + stuckCnt * 8;
            const curRisk = Math.max(10, Math.min(99, Math.round(26 + conflictWeight + speedWeight + WEATHER_PENALTY + condPenalty)));
            const riskDiff = curRisk - baseRisk;

            const newAccYr = Math.max(3, Math.round(zoneBaseAccYr * (curRisk / Math.max(1, baseRisk))));
            const accYrDiff = newAccYr - zoneBaseAccYr;

            const vEl = document.getElementById("resVol");
            vEl.textContent = curVol.toLocaleString() + " т/ц (" + (volPct >= 0 ? "+" : "") + volPct + "%)";
            vEl.className = volPct > 2 ? "good" : (volPct < -2 ? "bad" : "neu");

            const sEl = document.getElementById("resSpd");
            sEl.textContent = curSpd.toFixed(1) + " км/ц (" + (spdDiff >= 0 ? "+" : "") + spdDiff.toFixed(1) + ")";
            sEl.className = spdDiff > 0.5 ? "good" : (spdDiff < -0.5 ? "bad" : "neu");

            const wEl = document.getElementById("resWait");
            wEl.textContent = curWait.toFixed(1) + " сек (" + (waitDiff >= 0 ? "+" : "") + waitDiff.toFixed(1) + "с)";
            wEl.className = waitDiff < -1.0 ? "good" : (waitDiff > 1.0 ? "bad" : "neu");

            const rEl = document.getElementById("resRisk");
            rEl.textContent = curRisk + " / 100 (" + (riskDiff >= 0 ? "+" : "") + riskDiff + ")";
            if (riskDiff < -2) {
                rEl.style.color = "#34d399";
                rEl.style.background = "rgba(52,211,153,0.2)";
            } else if (riskDiff > 2) {
                rEl.style.color = "#f87171";
                rEl.style.background = "rgba(239,68,68,0.22)";
            } else {
                rEl.style.color = "#38bdf8";
                rEl.style.background = "rgba(56,189,248,0.2)";
            }

            const aYrEl = document.getElementById("resAccYr");
            aYrEl.textContent = newAccYr + " осол/жил (" + (accYrDiff >= 0 ? "+" : "") + accYrDiff + ")";
            aYrEl.className = accYrDiff < -1 ? "good" : (accYrDiff > 1 ? "bad" : "neu");

            if (curRisk >= 72) playBeep();
        }

        btnRoundabout.addEventListener("click", function() {
            roundaboutMode = !roundaboutMode;
            this.classList.toggle("round-on", roundaboutMode);
            if (roundaboutMode && getActiveLegs().length < 3) {
                resetDefaultDirConfigs(["N", "E", "S", "W"]);
            }
            syncDirMenuUI();
            rebuildSimEntities();
        });

        document.getElementById("btnResetAll").addEventListener("click", function() {
            roundaboutMode = false;
            btnRoundabout.classList.remove("round-on");
            running = true;
            document.getElementById("btnPauseBtn").textContent = "⏸ Зогсоох";
            updateCursorAndCircle();
        });

        radiusSel.addEventListener("change", updateCursorAndCircle);
        sigModeSel.addEventListener("change", function() { simSec = 0; });

        document.getElementById("btnPauseBtn").addEventListener("click", function() {
            running = !running;
            if (running) lastTs = performance.now();
            this.textContent = running ? "⏸ Зогсоох" : "▶️ Үргэлжлүүлэх";
        });

        soundBtn.addEventListener("click", function() {
            soundOn = !soundOn;
            this.textContent = soundOn ? "🔊 Сигнаал: Асаалттай" : "🔇 Сигнаал";
            this.className = soundOn ? "act sig-on" : "act sig-off";
            if (soundOn) playBeep();
        });

        function animate(now) {
            const dt = Math.min(0.05, Math.max(0.005, (now - lastTs) / 1000));
            lastTs = now;
            if (running && !monBox.classList.contains("hidden")) {
                drawIntersectionAndQueue(dt);
            }
            requestAnimationFrame(animate);
        }

        computePointMetrics(selectedLat, selectedLon);
        rebuildSimEntities();
        requestAnimationFrame(animate);
    })();
    </script>
    </body>
    </html>
    """

    final_html = (
        sim_template
        .replace("__LAT__", str(c_lat))
        .replace("__LON__", str(c_lon))
        .replace("__ZOOM__", str(c_zoom))
        .replace("__GMAPS_KEY__", gmaps_key)
        .replace("__AREA__", str(ub_area))
        .replace("__ACC_COUNT__", f"{ub_acc_count:,}")
        .replace("__DEFAULT_SIG__", default_sig_mode)
        .replace("__WEATHER_PENALTY__", str(weather_risk_penalty))
    )
    components.html(final_html, height=915)


def _render_weather_and_live_traffic(ub_acc_count: int = 0, reg_df: pd.DataFrame | None = None, summary_rows: dict | None = None, categories: dict | None = None):
    weather_penalty = 0
    with st.expander("🌤️ Цаг агаарын мэдээ & Аюултай үзэгдлийн сэрэмжлүүлэг", expanded=True):
        all_weather = _fetch_all_regions_weather()

        now_danger = []
        future_danger = []
        for reg_name, w_obj in all_weather.items():
            cur = w_obj.get("current", {})
            c_code = int(cur.get("weather_code", 0))
            c_snow = float(cur.get("snowfall", 0) or 0)
            c_temp = float(cur.get("temperature_2m", 0) or 0)
            c_wind = float(cur.get("wind_speed_10m", 0) or 0)

            if c_snow > 0 or c_code in SNOW_CODES or c_wind >= 35:
                now_danger.append(f"**{reg_name}** ({WMO_CODE_MN.get(c_code, '❄️ Цас')}, {c_temp:.0f}°C, салхи {c_wind:.0f} км/ц)")
                if reg_name == "Улаанбаатар":
                    weather_penalty = 12
            elif c_code in RAIN_CODES:
                now_danger.append(f"**{reg_name}** ({WMO_CODE_MN.get(c_code, '🌧️ Бороо')}, {c_temp:.0f}°C)")
                if reg_name == "Улаанбаатар":
                    weather_penalty = 8

            daily = w_obj.get("daily", {})
            d_times = daily.get("time", [])
            d_codes = daily.get("weather_code", [])
            d_snows = daily.get("snowfall_sum", [])
            d_mins = daily.get("temperature_2m_min", [])
            for idx in range(1, len(d_times)):
                dc = int(d_codes[idx]) if idx < len(d_codes) else 0
                ds = float(d_snows[idx] or 0) if idx < len(d_snows) else 0.0
                dmin = float(d_mins[idx] or 0) if idx < len(d_mins) else 0.0
                if ds >= 0.5 or dc in SNOW_CODES:
                    future_danger.append(f"**{reg_name}** ({d_times[idx][5:]}: {WMO_CODE_MN.get(dc, '❄️ Цас')}, {ds:.1f} см)")
                    break
                elif dmin <= -28:
                    future_danger.append(f"**{reg_name}** ({d_times[idx][5:]}: хэт хүйтэн {dmin:.0f}°C)")
                    break

        w_left, alert_right = st.columns([1.05, 1.15])

        with w_left:
            region_names = ["Улаанбаатар"] + sorted([k for k in REGION_COORDS.keys() if k != "Улаанбаатар"])
            sel_weather_reg = st.selectbox("Бүс нутгийн цаг агаар:", region_names, key="weather_region_select")
            w_data = all_weather.get(sel_weather_reg)

            if w_data and "current" in w_data:
                cur = w_data["current"]
                temp = cur.get("temperature_2m", 0)
                wind = cur.get("wind_speed_10m", 0)
                snow = cur.get("snowfall", 0)
                wcode = int(cur.get("weather_code", 0))
                w_desc = WMO_CODE_MN.get(wcode, "🌤️ Тогтуун")

                m1, m2, m3 = st.columns(3)
                m1.metric("Одоо", f"{temp:.1f}°C", w_desc)
                m2.metric("Цас", f"{snow} см", f"Салхи: {wind:.0f} км/ц")
                risk_txt = "ӨНДӨР" if (snow > 0 or wcode in SNOW_CODES or temp <= -22) else "ХЭВИЙН"
                m3.metric("Замын эрсдэл", risk_txt, "Халтиргаа/үзэгдэх орчин")

                daily = w_data.get("daily", {})
                dates = daily.get("time", [])
                if dates:
                    rows = []
                    for idx, d_str in enumerate(dates):
                        dc = int(daily.get("weather_code", [0] * len(dates))[idx])
                        rows.append({
                            "Огноо": d_str[5:],
                            "Төлөв": WMO_CODE_MN.get(dc, "🌤️"),
                            "Өдөр": f"{daily.get('temperature_2m_max', [0] * len(dates))[idx]:.0f}°",
                            "Шөнө": f"{daily.get('temperature_2m_min', [0] * len(dates))[idx]:.0f}°",
                            "Цас": f"{daily.get('snowfall_sum', [0] * len(dates))[idx]:.1f}см",
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=205)

        with alert_right:
            st.markdown("##### 🚨 Цаг агаарын сэрэмжлүүлэг")
            if now_danger:
                st.error("🚨 **Одоо цас/хур тунадас, шуургатай аюултай бүсүүд:**\n\n" + " • ".join(now_danger[:8]))
            else:
                st.success("✅ **Одоогийн байдлаар:** Улс даяар цасан шуурга, хүчтэй хур тунадас бүртгэгдээгүй байна.")

            if future_danger:
                st.warning("⚠️ **Ойрын өдрүүдэд цас орох / халтиргаа үүсэх бүсүүд:**\n\n" + " • ".join(future_danger[:8]))
            else:
                st.info("📅 **Ойрын 5 хоногт:** Их хэмжээний цас, шуурганы аюултай үзэгдэл хүлээгдэхгүй байна.")

    with st.expander("🚦 Улаанбаатар хотын уулзварын хөдөлгөөний туршилт & Харьцуулалт", expanded=True):
        ub_area = st.selectbox("Уулзвар / бүс сонгох:", list(UB_DISTRICTS_COORDS.keys()), key="ub_traffic_zone")
        _render_ub_micro_traffic_sim(ub_area, ub_acc_count=ub_acc_count, weather_risk_penalty=weather_penalty)

    _render_child_expander_below_sim(reg_df, summary_rows, categories)


def _build_dashboard_context(reg_df: pd.DataFrame, summary_rows: dict, categories: dict, period_label: str, compact: bool = False) -> str:
    nat = summary_rows.get("Улс", {
        "accidents": int(reg_df["Осолд бүртгэгдсэн"].sum()),
        "deaths": int(reg_df["Нас барсан"].sum()),
        "injured": int(reg_df["Гэмтсэн"].sum()),
    })
    ub = summary_rows.get("Улаанбаатар", {"accidents": 0, "deaths": 0, "injured": 0})
    loc = summary_rows.get("Орон нутаг", {"accidents": 0, "deaths": 0, "injured": 0})
    lim = 4 if compact else 8

    top_regions_death = reg_df.sort_values("Нас барсан", ascending=False)[
        ["Бүс нутаг", "Осолд бүртгэгдсэн", "Нас барсан", "Гэмтсэн"]
    ].head(lim).to_dict(orient="records")

    cause_df = categories.get("Шалтгаан", pd.DataFrame())
    top_causes = (
        cause_df.sort_values("Улсын дүн", ascending=False)[["Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]]
        .head(lim + 1)
        .to_dict(orient="records")
        if not cause_df.empty else []
    )

    shape_df = categories.get("Хэлбэр", pd.DataFrame())
    top_shapes = (
        shape_df.sort_values("Улсын дүн", ascending=False)[["Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]]
        .head(lim)
        .to_dict(orient="records")
        if not shape_df.empty else []
    )

    hr_df = categories.get("Цаг", pd.DataFrame())
    peak_hours = (
        hr_df.sort_values("Улсын дүн", ascending=False)[["Цаг", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]]
        .head(4)
        .to_dict(orient="records")
        if not hr_df.empty else []
    )

    sim_info = st.session_state.get("active_sim_summary", {})
    child_info = _build_child_safety_summary(reg_df, summary_rows, categories)

    payload = {
        "period": period_label,
        "summary": {"Улс": nat, "Улаанбаатар": ub, "Орон нутаг": loc},
        "khuukhed_11_stats": {
            "file_name": child_info["file_name"],
            "sheets": list(child_info["sheets"].keys()) if child_info.get("sheets") else [],
            "numeric_sums": child_info["numeric_sums"],
            "estimated_child_accidents": child_info["estimated_child_accidents"],
            "estimated_child_deaths": child_info["estimated_child_deaths"],
            "estimated_child_injured": child_info["estimated_child_injured"],
        },
        "active_sim": sim_info,
        "top_regions_deaths": top_regions_death,
        "top_causes": top_causes,
        "top_shapes": top_shapes,
        "peak_hours": peak_hours,
    }
    return json.dumps(payload, ensure_ascii=False)


def _compute_rule_risk_score(reg_df: pd.DataFrame, summary_rows: dict, categories: dict) -> dict:
    nat = summary_rows.get("Улс", {
        "accidents": int(reg_df["Осолд бүртгэгдсэн"].sum()),
        "deaths": int(reg_df["Нас барсан"].sum()),
        "injured": int(reg_df["Гэмтсэн"].sum()),
    })
    loc = summary_rows.get("Орон нутаг", {"accidents": 0, "deaths": 0, "injured": 0})
    ub = summary_rows.get("Улаанбаатар", {"accidents": 0, "deaths": 0, "injured": 0})

    fatality_rate = (nat["deaths"] / nat["accidents"] * 100) if nat["accidents"] else 0.0
    loc_death_share = (loc["deaths"] / nat["deaths"] * 100) if nat["deaths"] else 0.0
    ub_acc_share = (ub["accidents"] / nat["accidents"] * 100) if nat["accidents"] else 0.0

    score = 40
    if fatality_rate >= 3.0:
        score += 25
    elif fatality_rate >= 1.5:
        score += 15
    else:
        score += 5

    if loc_death_share >= 65.0:
        score += 20
    elif loc_death_share >= 45.0:
        score += 10

    if ub_acc_share >= 60.0:
        score += 15
    elif ub_acc_share >= 40.0:
        score += 8

    score = min(score, 100)
    if score >= 75:
        level = "ӨНДӨР ЭРСДЭЛТЭЙ"
        badge_color = "🔴"
    elif score >= 50:
        level = "ДУНД ЭРСДЭЛТЭЙ"
        badge_color = "🟡"
    else:
        level = "БАГА ЭРСДЭЛТЭЙ"
        badge_color = "🟢"

    return {
        "score": score,
        "level": level,
        "badge_color": badge_color,
        "fatality_rate": round(fatality_rate, 2),
        "loc_death_share": round(loc_death_share, 1),
        "ub_acc_share": round(ub_acc_share, 1),
    }


def _build_docx_bytes(title: str, period_label: str, content_text: str) -> bytes | None:
    if python_docx is None:
        return None
    doc = python_docx.Document()
    doc.add_heading(title, level=1)
    doc.add_paragraph(f"Хугацаа: {period_label}")
    doc.add_paragraph("")
    for line in content_text.splitlines():
        stripped = line.strip()
        if not stripped:
            doc.add_paragraph("")
        elif stripped.startswith("### "):
            doc.add_heading(stripped.replace("### ", "", 1), level=3)
        elif stripped.startswith("## "):
            doc.add_heading(stripped.replace("## ", "", 1), level=2)
        elif stripped.startswith("# "):
            doc.add_heading(stripped.replace("# ", "", 1), level=1)
        elif stripped.startswith(("- ", "* ")):
            doc.add_paragraph(stripped[2:], style="List Bullet")
        else:
            doc.add_paragraph(stripped)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _render_floating_pikachu_popover(reg_df: pd.DataFrame, summary_rows: dict, categories: dict, period_label: str):
    gif_data_uri = _load_bot_gif_base64()
    sim_info = st.session_state.get("active_sim_summary", {})
    sim_area = sim_info.get("area", "Баруун 4 зам")

    if gif_data_uri:
        top_pikachu_js = f"""
        <script>
        (function() {{
            const parentDoc = window.parent ? window.parent.document : document;
            let badge = parentDoc.getElementById("pikachuVisibleCircleBtn");
            if (!badge) {{
                badge = parentDoc.createElement("div");
                badge.id = "pikachuVisibleCircleBtn";
                badge.title = "AI Чатбот нээх";
                badge.style.cssText = [
                    "position: fixed",
                    "bottom: 112px",
                    "right: 20px",
                    "width: 92px",
                    "height: 92px",
                    "border-radius: 50%",
                    "background: radial-gradient(circle at 35% 30%, #ffffff, #fef08a)",
                    "border: 3.5px solid #facc15",
                    "box-shadow: 0 12px 30px rgba(0, 0, 0, 0.58)",
                    "z-index: 999998",
                    "display: flex",
                    "align-items: center",
                    "justify-content: center",
                    "cursor: pointer",
                    "overflow: hidden",
                    "transition: transform 0.18s ease"
                ].join(";");

                const img = parentDoc.createElement("img");
                img.src = "{gif_data_uri}";
                img.style.cssText = [
                    "width: 80px",
                    "height: 80px",
                    "object-fit: contain",
                    "mix-blend-mode: multiply",
                    "pointer-events: none"
                ].join(";");
                badge.appendChild(img);

                badge.addEventListener("mouseenter", function() {{
                    badge.style.transform = "scale(1.07)";
                }});
                badge.addEventListener("mouseleave", function() {{
                    badge.style.transform = "scale(1.0)";
                }});

                badge.addEventListener("click", function() {{
                    const popBtn = parentDoc.querySelector('div[data-testid="stPopover"] > button');
                    if (popBtn) {{
                        popBtn.scrollIntoView({{ behavior: "smooth", block: "center" }});
                        setTimeout(function() {{ popBtn.click(); }}, 250);
                    }}
                }});

                parentDoc.body.appendChild(badge);
            }}
        }})();
        </script>
        """
        components.html(top_pikachu_js, height=0)

        popover_css = """
        div[data-testid="stPopover"] {
            position: fixed !important;
            bottom: 112px !important;
            right: 20px !important;
            top: auto !important;
            left: auto !important;
            width: 92px !important;
            height: 92px !important;
            z-index: 999999 !important;
            opacity: 0.01 !important;
        }
        div[data-testid="stPopover"] > button {
            width: 92px !important;
            height: 92px !important;
            border-radius: 50% !important;
        }
        """
        popover_label = "AI"
    else:
        popover_css = """
        div[data-testid="stPopover"] {
            position: fixed !important;
            bottom: 112px !important;
            right: 20px !important;
            top: auto !important;
            left: auto !important;
            width: auto !important;
            z-index: 999999 !important;
        }
        div[data-testid="stPopover"] > button {
            width: 84px !important;
            height: 84px !important;
            border-radius: 50% !important;
            background: linear-gradient(135deg, #0284c7, #1d4ed8) !important;
            border: 3px solid #facc15 !important;
            box-shadow: 0 8px 24px rgba(2, 132, 199, 0.55) !important;
        }
        div[data-testid="stPopover"] > button p {
            font-size: 40px !important;
            margin: 0 !important;
        }
        div[data-testid="stPopover"] > button svg {
            display: none !important;
        }
        """
        popover_label = "🤖"

    st.markdown(
        f"""
        <style>
        {popover_css}
        div[data-testid="stPopoverBody"] {{
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
            border: 1.5px solid #38bdf8 !important;
            border-radius: 16px !important;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.72) !important;
            max-width: 430px !important;
            width: 92vw !important;
            padding: 12px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "acc_ai_messages" not in st.session_state:
        st.session_state.acc_ai_messages = [
            {
                "role": "assistant",
                "content": (
                    f"Сайн байна уу! Би **{period_label}**-ийн ослын статистик болон **{sim_area}** уулзварын симуляцтай холбогдсон мэргэжлийн AI туслах байна. "
                    "Та текстээр эсвэл дуу хоолойгоор асууж, хариултыг сонсоорой."
                ),
            }
        ]
    if "last_voice_dash_sig" not in st.session_state:
        st.session_state.last_voice_dash_sig = ""

    compact_ctx = _build_dashboard_context(reg_df, summary_rows, categories, period_label, compact=True)
    risk_meta = _compute_rule_risk_score(reg_df, summary_rows, categories)

    with st.popover(popover_label, use_container_width=False):
        hdr_c1, hdr_c2 = st.columns([1, 3.6])
        with hdr_c1:
            if gif_data_uri:
                st.image(gif_data_uri, width=60)
            else:
                st.markdown("### 🤖")
        with hdr_c2:
            st.markdown("#### 🛡️ Замын Хөдөлгөөний AI Шинжээч")
            st.caption(f"Бүс: **{sim_area}** • Эрсдэл: **{risk_meta['score']}/100** • **{period_label}**")

        q1, q2 = st.columns(2)
        quick_p = None
        with q1:
            if st.button("🚦 Уулзварын шинжилгээ", use_container_width=True, key="pop_sim_btn"):
                quick_p = f"'{sim_area}' уулзварын түгжрэл, осол ба гацалтын эрсдэлийг бууруулах 3 мэргэжлийн шийдэл санал болгоно уу."
        with q2:
            if st.button("📊 Эрсдэлийн тойм", use_container_width=True, key="pop_stat_btn"):
                quick_p = "Энэ хугацааны ослын статистик болон эрсдэлийн оноонд тулгуурлан хамгийн чухал 3 дүгнэлтийг товч бичнэ үү."

        voice_in = st.audio_input("🎤 Дуу хоолойгоор асуух", key="pop_voice_in")
        voice_p = None
        if voice_in is not None:
            raw_b = voice_in.getvalue()
            sig = f"{len(raw_b)}_{hash(raw_b[:200])}"
            if sig != st.session_state.last_voice_dash_sig:
                try:
                    spoken = _transcribe_voice_to_text(voice_in, "temp_voice_pop.wav")
                    st.session_state.last_voice_dash_sig = sig
                    voice_p = spoken
                except Exception:
                    st.warning("⚠️ Дуу танихад алдаа гарлаа.")

        chat_box = st.container(height=250)
        with chat_box:
            for idx, m in enumerate(st.session_state.acc_ai_messages[-8:]):
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    if m["role"] == "assistant":
                        _render_female_tts_button(m["content"], btn_key=f"pop_msg_{idx}")

        typed_p = st.chat_input("Асуултаа бичнэ үү...", key="pop_chat_in")
        final_p = typed_p or voice_p or quick_p

        if final_p:
            st.session_state.acc_ai_messages.append({"role": "user", "content": final_p})
            sys_inst = (
                "Та бол Монгол Улсын Тээврийн цагдаагийн албаны замын хөдөлгөөний инженерчлэл ба эрсдэлийн шинжилгээний AI зөвлөх. "
                "Өгөгдсөн тоон мэдээлэл болон симуляцын төлөвт тулгуурлан монгол хэлээр мэргэжлийн, товч, бодит тоо баримттай хариул."
            )
            full_prompt = f"Өгөгдөл: {compact_ctx}\nАсуулт: {final_p}"
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(final_p)
                with st.chat_message("assistant"):
                    with st.spinner("Шинжилж байна..."):
                        ans = _call_gemini(full_prompt, sys_inst, fast_mode=True)
                    st.markdown(ans)
                    _render_female_tts_button(ans, btn_key="pop_msg_latest")
            st.session_state.acc_ai_messages.append({"role": "assistant", "content": ans})


def _render_ai_assistant_section(reg_df: pd.DataFrame, summary_rows: dict, categories: dict, period_label: str):
    st.subheader("📊 Автомат Эрсдэлийн Үнэлгээ & Хийх Ажлын Чиглэл")

    context_json = _build_dashboard_context(reg_df, summary_rows, categories, period_label, compact=False)
    risk_meta = _compute_rule_risk_score(reg_df, summary_rows, categories)

    m1, m2, m3 = st.columns(3)
    m1.metric("Эрсдэлийн оноо", f"{risk_meta['score']} / 100", f"{risk_meta['badge_color']} {risk_meta['level']}")
    m2.metric("100 осолд ногдох нас баралт", f"{risk_meta['fatality_rate']}%", "Нас баралт / Осол")
    m3.metric("Орон нутгийн нас баралтын хувь", f"{risk_meta['loc_death_share']}%", f"УБ ослын хувь: {risk_meta['ub_acc_share']}%")

    focus_scope = st.selectbox(
        "Ажлын чиглэл боловсруулах хамрах хүрээ:",
        ["Улсын хэмжээнд (Нийслэл + 21 аймаг)", "Улаанбаатар хот", "Орон нутаг (21 аймаг)"],
        key="risk_plan_scope",
    )

    if st.button("🚀 Автоматаар эрсдэлийн үнэлгээ хийж, хийх ажлын чиглэл гаргах", type="primary", use_container_width=True, key="gen_risk_plan_btn"):
        sys_inst_risk = (
            "Та бол замын хөдөлгөөний аюулгүй байдал, эрсдэлийн удирдлага, цагдаагийн албаны төлөвлөлтийн шинжээч. "
            "Өгөгдсөн тоон статистик болон симуляцын мэдээлэлд үндэслэн албан хэрэгцээний, цэгцтэй, хэрэгжихүйц тайлан бич. "
            "Хариултыг дараах бүтэцтэй гарга:\n"
            "1. **Эрсдэлийн ерөнхий үнэлгээ** (түвшин, гол эрсдэлийн шалтгаан, онцлог)\n"
            "2. **Тэргүүлэх эрсдэлт бүс, шалтгаан, цаг/хэлбэр** (тоон баримттай)\n"
            "3. **Хийх ажлын чиглэл, арга хэмжээ** (урьдчилан сэргийлэх, хяналт шалгалт, эргүүл/хүч хэрэгслийн хуваарилалт, олон нийтэд чиглэсэн ажил — хариуцах чиглэл ба зорилтот үр дүнтэйгээр)."
        )
        risk_prompt = (
            f"Хамрах хүрээ: {focus_scope}\n"
            f"Урьдчилсан эрсдэлийн индекс: {risk_meta}\n"
            f"Статистик өгөгдөл:\n```json\n{context_json}\n```\n\n"
            "Дээрх мэдээлэлд тулгуурлан эрсдэлийн үнэлгээ хийж, хийх ажлын чиглэлийг дэлгэрэнгүй боловсруулж өгнө үү."
        )
        with st.spinner("Эрсдэлийн үнэлгээ хийж, хийх ажлын чиглэл боловсруулж байна..."):
            report_text = _call_gemini(risk_prompt, sys_inst_risk, fast_mode=False)
        st.session_state["acc_risk_report_text"] = report_text
        st.session_state["acc_risk_report_scope"] = focus_scope

    if "acc_risk_report_text" in st.session_state and st.session_state["acc_risk_report_text"]:
        st.markdown("---")
        st.markdown(st.session_state["acc_risk_report_text"])

        dl_col1, dl_col2 = st.columns(2)
        report_str = st.session_state["acc_risk_report_text"]
        scope_str = st.session_state.get("acc_risk_report_scope", focus_scope)

        with dl_col1:
            st.download_button(
                label="📥 Текст (.txt) хэлбэрээр татах",
                data=f"{period_label} | {scope_str}\n\n{report_str}".encode("utf-8"),
                file_name="ersdeliin_unelgee_ajliin_chiglel.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with dl_col2:
            docx_bytes = _build_docx_bytes(
                "Зам тээврийн ослын эрсдэлийн үнэлгээ ба хийх ажлын чиглэл",
                f"{period_label} ({scope_str})",
                report_str,
            )
            if docx_bytes:
                st.download_button(
                    label="📄 Word (.docx) хэлбэрээр татах",
                    data=docx_bytes,
                    file_name="ersdeliin_unelgee_ajliin_chiglel.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )


@st.cache_data(show_spinner=False)
def load_accident_data():
    shaltgaan_path = _find_file([
        "shaltgaan.xlsx",
        "data/shaltgaan.xlsx",
        "shaltgaan_64ef2fa2-0aa7-48a2-9bf1-1c30948725c4.xlsx",
        "data/shaltgaan_64ef2fa2-0aa7-48a2-9bf1-1c30948725c4.xlsx",
    ])
    nas_path = _find_file([
        "10_sar_nas_baralt.xlsx",
        "data/10_sar_nas_baralt.xlsx",
        "10 sar nas baralt_0c06871d-33d4-4a70-a1ce-9e1a52a9d942.xlsx",
        "data/10 sar nas baralt_0c06871d-33d4-4a70-a1ce-9e1a52a9d942.xlsx",
    ])

    if not shaltgaan_path and not nas_path:
        return None, None, None, None

    target_path = shaltgaan_path or nas_path
    try:
        xls = pd.ExcelFile(target_path)
        sheet_name = "эхний 10 сар " if "эхний 10 сар " in xls.sheet_names else (
            "эхний 10 сар" if "эхний 10 сар" in xls.sheet_names else xls.sheet_names[0]
        )
        raw = pd.read_excel(xls, sheet_name=sheet_name)
    except Exception:
        return None, None, None, None

    regions_list = []
    for r in range(6, min(37, len(raw))):
        reg_name = str(raw.iloc[r, 1]).strip() if pd.notna(raw.iloc[r, 1]) else ""
        if not reg_name:
            continue
        area_type = "Аймаг" if r <= 26 else "Нийслэлийн дүүрэг"
        acc = pd.to_numeric(raw.iloc[r, 2], errors="coerce") or 0
        d_tot = pd.to_numeric(raw.iloc[r, 3], errors="coerce") or 0
        d_ped = pd.to_numeric(raw.iloc[r, 4], errors="coerce") or 0
        d_pas = pd.to_numeric(raw.iloc[r, 5], errors="coerce") or 0
        d_drv = pd.to_numeric(raw.iloc[r, 6], errors="coerce") or 0
        d_cyc = pd.to_numeric(raw.iloc[r, 7], errors="coerce") or 0
        i_tot = pd.to_numeric(raw.iloc[r, 8], errors="coerce") or 0
        i_ped = pd.to_numeric(raw.iloc[r, 9], errors="coerce") or 0
        i_pas = pd.to_numeric(raw.iloc[r, 10], errors="coerce") or 0
        i_drv = pd.to_numeric(raw.iloc[r, 11], errors="coerce") or 0
        i_cyc = pd.to_numeric(raw.iloc[r, 12], errors="coerce") or 0

        regions_list.append({
            "Бүс нутаг": reg_name,
            "Төрөл": area_type,
            "Осолд бүртгэгдсэн": int(acc),
            "Нас барсан": int(d_tot),
            "Нас_явган": int(d_ped),
            "Нас_зорчигч": int(d_pas),
            "Нас_жолооч": int(d_drv),
            "Нас_дугуй": int(d_cyc),
            "Гэмтсэн": int(i_tot),
            "Гэмт_явган": int(i_ped),
            "Гэмт_зорчигч": int(i_pas),
            "Гэмт_жолооч": int(i_drv),
            "Гэмт_дугуй": int(i_cyc),
        })

    reg_df = pd.DataFrame(regions_list)

    summary_rows = {}
    for r in range(36, len(raw)):
        label = str(raw.iloc[r, 0]).strip() if pd.notna(raw.iloc[r, 0]) else ""
        if label in ["Улаанбаатар", "Орон нутаг", "Улс"]:
            summary_rows[label] = {
                "accidents": int(pd.to_numeric(raw.iloc[r, 2], errors="coerce") or 0),
                "deaths": int(pd.to_numeric(raw.iloc[r, 3], errors="coerce") or 0),
                "deaths_ped": int(pd.to_numeric(raw.iloc[r, 4], errors="coerce") or 0),
                "deaths_pas": int(pd.to_numeric(raw.iloc[r, 5], errors="coerce") or 0),
                "deaths_drv": int(pd.to_numeric(raw.iloc[r, 6], errors="coerce") or 0),
                "deaths_cyc": int(pd.to_numeric(raw.iloc[r, 7], errors="coerce") or 0),
                "injured": int(pd.to_numeric(raw.iloc[r, 8], errors="coerce") or 0),
                "injured_ped": int(pd.to_numeric(raw.iloc[r, 9], errors="coerce") or 0),
                "injured_pas": int(pd.to_numeric(raw.iloc[r, 10], errors="coerce") or 0),
                "injured_drv": int(pd.to_numeric(raw.iloc[r, 11], errors="coerce") or 0),
                "injured_cyc": int(pd.to_numeric(raw.iloc[r, 12], errors="coerce") or 0),
            }

    categories = {}

    def extract_range(col_start: int, col_end: int, section_name: str):
        items = []
        for c in range(col_start, min(col_end + 1, raw.shape[1])):
            r3 = str(raw.iloc[3, c]).strip() if pd.notna(raw.iloc[3, c]) else ""
            r4 = str(raw.iloc[4, c]).strip() if pd.notna(raw.iloc[4, c]) else ""
            r5 = str(raw.iloc[5, c]).strip() if pd.notna(raw.iloc[5, c]) else ""
            name = r4 or r5 or r3
            if not name or name.lower() == "nan":
                continue
            ub_v = pd.to_numeric(raw.iloc[37, c], errors="coerce") if len(raw) > 37 else 0
            loc_v = pd.to_numeric(raw.iloc[39, c], errors="coerce") if len(raw) > 39 else 0
            nat_v = pd.to_numeric(raw.iloc[41, c], errors="coerce") if len(raw) > 41 else 0
            items.append({
                "Ангилал": name,
                "Улаанбаатар": int(0 if pd.isna(ub_v) else ub_v),
                "Орон нутаг": int(0 if pd.isna(loc_v) else loc_v),
                "Улсын дүн": int(0 if pd.isna(nat_v) else nat_v),
                "Хэсэг": section_name,
            })
        return pd.DataFrame(items)

    cause_driver = extract_range(13, 36, "Жолоочийн буруутай үйлдэл")
    cause_road = extract_range(38, 43, "Замын нөхцөл байдлаас")
    cause_ped = extract_range(45, 51, "Явган ба дугуйтай хүний буруу")
    categories["Шалтгаан"] = pd.concat([cause_driver, cause_road, cause_ped], ignore_index=True)

    categories["Хэлбэр"] = extract_range(54, 61, "Ослын хэлбэр")
    categories["ТХ төрөл"] = extract_range(63, 73, "Тээврийн хэрэгслийн төрөл")
    categories["Гараг"] = extract_range(75, 81, "Долоо хоногийн гараг")

    hour_items = []
    for c in range(83, min(107, raw.shape[1])):
        hr_label = raw.iloc[4, c]
        if pd.isna(hr_label):
            hr_label = c - 82
        ub_v = pd.to_numeric(raw.iloc[37, c], errors="coerce") if len(raw) > 37 else 0
        loc_v = pd.to_numeric(raw.iloc[39, c], errors="coerce") if len(raw) > 39 else 0
        nat_v = pd.to_numeric(raw.iloc[41, c], errors="coerce") if len(raw) > 41 else 0
        hour_items.append({
            "Цаг": str(int(hr_label)) if isinstance(hr_label, (int, float)) and not pd.isna(hr_label) else str(hr_label).strip(),
            "Цаг_тоо": int(c - 82),
            "Улаанбаатар": int(0 if pd.isna(ub_v) else ub_v),
            "Орон нутаг": int(0 if pd.isna(loc_v) else loc_v),
            "Улсын дүн": int(0 if pd.isna(nat_v) else nat_v),
        })
    categories["Цаг"] = pd.DataFrame(hour_items)

    return reg_df, summary_rows, categories, sheet_name.strip()


def _build_map_dataframe(reg_df: pd.DataFrame, summary_rows: dict) -> pd.DataFrame:
    map_rows = []

    aimags = reg_df[reg_df["Төрөл"] == "Аймаг"]
    for _, row in aimags.iterrows():
        name = row["Бүс нутаг"]
        if name in REGION_COORDS:
            lat, lon, kind = REGION_COORDS[name]
            map_rows.append({
                "Бүс нутаг": name,
                "Төрөл": kind,
                "lat": lat,
                "lon": lon,
                "Осолд бүртгэгдсэн": row["Осолд бүртгэгдсэн"],
                "Нас барсан": row["Нас барсан"],
                "Гэмтсэн": row["Гэмтсэн"],
            })

    ub_acc = summary_rows.get("Улаанбаатар", {}).get(
        "accidents", int(reg_df[reg_df["Төрөл"] == "Нийслэлийн дүүрэг"]["Осолд бүртгэгдсэн"].sum())
    )
    ub_death = summary_rows.get("Улаанбаатар", {}).get(
        "deaths", int(reg_df[reg_df["Төрөл"] == "Нийслэлийн дүүрэг"]["Нас барсан"].sum())
    )
    ub_inj = summary_rows.get("Улаанбаатар", {}).get(
        "injured", int(reg_df[reg_df["Төрөл"] == "Нийслэлийн дүүрэг"]["Гэмтсэн"].sum())
    )
    lat_ub, lon_ub, _ = REGION_COORDS["Улаанбаатар"]
    map_rows.append({
        "Бүс нутаг": "Улаанбаатар",
        "Төрөл": "Нийслэл",
        "lat": lat_ub,
        "lon": lon_ub,
        "Осолд бүртгэгдсэн": int(ub_acc),
        "Нас барсан": int(ub_death),
        "Гэмтсэн": int(ub_inj),
    })

    return pd.DataFrame(map_rows)


def render_accident_dashboard():
    st.header("🚦 Зам тээврийн осол, нас баралт, гэмтлийн дашбоурд")

    reg_df, summary_rows, categories, period_label = load_accident_data()
    if reg_df is None:
        st.info("ℹ️ Excel дата файл (`shaltgaan.xlsx` эсвэл `10_sar_nas_baralt.xlsx`) олдсонгүй ч цаг агаар, симуляц болон `khuukhed_11` хэсэг бэлэн ажиллаж байна.")
        _render_weather_and_live_traffic(ub_acc_count=0, reg_df=None, summary_rows=None, categories=None)
        return

    st.caption(f"Шинжилгээний хамрах хугацаа: **{period_label}**")

    nat = summary_rows.get("Улс", {
        "accidents": int(reg_df["Осолд бүртгэгдсэн"].sum()),
        "deaths": int(reg_df["Нас барсан"].sum()),
        "injured": int(reg_df["Гэмтсэн"].sum()),
    })
    ub = summary_rows.get("Улаанбаатар", {"accidents": 0, "deaths": 0, "injured": 0})
    loc = summary_rows.get("Орон нутаг", {"accidents": 0, "deaths": 0, "injured": 0})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Бүртгэгдсэн осол", f"{nat['accidents']:,}", f"УБ: {ub['accidents']:,} | Орон нутаг: {loc['accidents']:,}")
    k2.metric("Нас барсан хүн", f"{nat['deaths']:,}", f"Орон нутаг: {loc['deaths']:,} | УБ: {ub['deaths']:,}")
    k3.metric("Гэмтсэн хүн", f"{nat['injured']:,}", f"УБ: {ub['injured']:,} | Орон нутаг: {loc['injured']:,}")
    ub_share = (ub["accidents"] / nat["accidents"] * 100) if nat["accidents"] else 0.0
    k4.metric("Нийслэлийн ослын эзлэх хувь", f"{ub_share:.1f}%", f"Нас баралтын орон нутгийн хувь: {(loc['deaths']/nat['deaths']*100 if nat['deaths'] else 0):.1f}%")

    _render_weather_and_live_traffic(
        ub_acc_count=int(ub.get("accidents", 0)),
        reg_df=reg_df,
        summary_rows=summary_rows,
        categories=categories,
    )

    st.divider()

    st.subheader("🗺️ Монгол Улсын газрын зураг (21 аймаг ба Улаанбаатар)")
    map_col1, map_col2 = st.columns([1, 3])
    with map_col1:
        map_metric = st.radio(
            "Газрын зурагт харах үзүүлэлт:",
            ["Нас барсан", "Осолд бүртгэгдсэн", "Гэмтсэн"],
            index=0,
            key="acc_map_metric",
        )
        area_filter = st.selectbox(
            "Хүснэгт/харьцуулалтын бүс:",
            ["Бүгд (21 аймаг + 9 дүүрэг)", "Зөвхөн 21 аймаг", "Зөвхөн Нийслэлийн 9 дүүрэг"],
            key="acc_area_filter",
        )

    map_df = _build_map_dataframe(reg_df, summary_rows)
    fig_map = go.Figure()

    fig_map.add_trace(go.Scattergeo(
        lat=map_df["lat"],
        lon=map_df["lon"],
        text=map_df.apply(
            lambda r: f"<b>{r['Бүс нутаг']}</b> ({r['Төрөл']})<br>"
                      f"Осолд бүртгэгдсэн: {r['Осолд бүртгэгдсэн']:,}<br>"
                      f"Нас барсан: {r['Нас барсан']:,}<br>"
                      f"Гэмтсэн: {r['Гэмтсэн']:,}",
            axis=1,
        ),
        hoverinfo="text",
        mode="markers+text",
        textposition="top center",
        textfont=dict(size=10),
        marker=dict(
            size=np.clip(map_df[map_metric] / (map_df[map_metric].max() or 1) * 38 + 8, 8, 42),
            color=map_df[map_metric],
            colorscale="Reds" if map_metric == "Нас барсан" else "Blues",
            showscale=True,
            colorbar=dict(title=map_metric),
            line=dict(width=1, color="#222222"),
            opacity=0.88,
        ),
        name=map_metric,
    ))

    fig_map.update_geos(
        scope="asia",
        center=dict(lat=46.8, lon=103.5),
        projection_scale=4.3,
        showcountries=True,
        countrycolor="#666666",
        showland=True,
        landcolor="#F4F6F9",
        showlakes=True,
        lakecolor="#D6EAF8",
    )
    fig_map.update_layout(
        height=460,
        margin=dict(l=0, r=0, t=10, b=0),
    )

    with map_col2:
        st.plotly_chart(fig_map, use_container_width=True)

    filtered_reg = reg_df.copy()
    if area_filter == "Зөвхөн 21 аймаг":
        filtered_reg = filtered_reg[filtered_reg["Төрөл"] == "Аймаг"]
    elif area_filter == "Зөвхөн Нийслэлийн 9 дүүрэг":
        filtered_reg = filtered_reg[filtered_reg["Төрөл"] == "Нийслэлийн дүүрэг"]

    sort_col = "Нас барсан" if map_metric == "Нас барсан" else ("Осолд бүртгэгдсэн" if map_metric == "Осолд бүртгэгдсэн" else "Гэмтсэн")
    sorted_reg = filtered_reg.sort_values(sort_col, ascending=False).reset_index(drop=True)

    c_bar, c_tbl = st.columns([1.2, 1])
    with c_bar:
        fig_reg_bar = px.bar(
            sorted_reg.head(12),
            x=sort_col,
            y="Бүс нутаг",
            orientation="h",
            color="Төрөл",
            title=f"Хамгийн өндөр үзүүлэлттэй бүс нутгууд ({sort_col})",
            text=sort_col,
        )
        fig_reg_bar.update_layout(yaxis=dict(autorange="reversed"), height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_reg_bar, use_container_width=True)

    with c_tbl:
        st.markdown("**Бүс нутгийн статистик хүснэгт**")
        st.dataframe(
            sorted_reg[["Бүс нутаг", "Төрөл", "Осолд бүртгэгдсэн", "Нас барсан", "Гэмтсэн"]],
            use_container_width=True,
            height=340,
        )

    st.divider()

    st.subheader("📌 Ослын шалтгаан ба хэлбэрийн ангилал")
    t1, t2, t3, t4 = st.tabs([
        "🔍 Ослын шалтгаан",
        "💥 Ослын хэлбэр",
        "🚗 Тээврийн хэрэгслийн төрөл",
        "🗓️ Гараг ба Цаг",
    ])

    with t1:
        cause_df = categories.get("Шалтгаан", pd.DataFrame())
        if not cause_df.empty:
            sec_opts = ["Бүх шалтгаан"] + sorted(cause_df["Хэсэг"].unique().tolist())
            sel_sec = st.selectbox("Шалтгааны бүлэг:", sec_opts, key="acc_cause_sec")
            sub_cause = cause_df if sel_sec == "Бүх шалтгаан" else cause_df[cause_df["Хэсэг"] == sel_sec]
            top_cause = sub_cause[sub_cause["Улсын дүн"] > 0].sort_values("Улсын дүн", ascending=False).head(15)

            fig_cause = px.bar(
                top_cause,
                x="Улсын дүн",
                y="Ангилал",
                orientation="h",
                color="Хэсэг",
                text="Улсын дүн",
                title="Гол шалтгаанууд (Улсын дүн)",
            )
            fig_cause.update_layout(yaxis=dict(autorange="reversed"), height=440, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_cause, use_container_width=True)
            st.dataframe(sub_cause.sort_values("Улсын дүн", ascending=False), use_container_width=True, height=280)

    with t2:
        shape_df = categories.get("Хэлбэр", pd.DataFrame())
        if not shape_df.empty:
            s_sorted = shape_df.sort_values("Улсын дүн", ascending=False)
            c_s1, c_s2 = st.columns([1.3, 1])
            with c_s1:
                fig_shape = px.bar(
                    s_sorted,
                    x="Ангилал",
                    y=["Улаанбаатар", "Орон нутаг"],
                    barmode="group",
                    title="Ослын хэлбэр (Улаанбаатар vs Орон нутаг)",
                )
                fig_shape.update_layout(height=390, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_shape, use_container_width=True)
            with c_s2:
                st.dataframe(s_sorted[["Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]], use_container_width=True, height=390)

    with t3:
        veh_df = categories.get("ТХ төрөл", pd.DataFrame())
        if not veh_df.empty:
            v_sorted = veh_df.sort_values("Улсын дүн", ascending=False)
            c_v1, c_v2 = st.columns([1.3, 1])
            with c_v1:
                fig_veh = px.bar(
                    v_sorted,
                    x="Улсын дүн",
                    y="Ангилал",
                    orientation="h",
                    text="Улсын дүн",
                    title="Тээврийн хэрэгслийн төрлөөр (Улсын дүн)",
                )
                fig_veh.update_layout(yaxis=dict(autorange="reversed"), height=400, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_veh, use_container_width=True)
            with c_v2:
                st.dataframe(v_sorted[["Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]], use_container_width=True, height=400)

    with t4:
        dow_df = categories.get("Гараг", pd.DataFrame())
        hr_df = categories.get("Цаг", pd.DataFrame())

        if not dow_df.empty:
            fig_dow = px.bar(
                dow_df,
                x="Ангилал",
                y=["Улаанбаатар", "Орон нутаг"],
                barmode="group",
                title="Долоо хоногийн гарагаар",
            )
            fig_dow.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_dow, use_container_width=True)

        if not hr_df.empty:
            hr_plot = hr_df.sort_values("Цаг_тоо")
            fig_hr = px.line(
                hr_plot,
                x="Цаг",
                y=["Улаанбаатар", "Орон нутаг", "Улсын дүн"],
                markers=True,
                title="Өдрийн цагаар (1–24 цаг)",
            )
            fig_hr.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_hr, use_container_width=True)

    st.divider()

    _render_ai_assistant_section(reg_df, summary_rows, categories, period_label)
    _render_floating_pikachu_popover(reg_df, summary_rows, categories, period_label)


if __name__ == "__main__":
    st.set_page_config(page_title="Зам тээврийн осол & Симуляц", layout="wide")
    render_accident_dashboard()
