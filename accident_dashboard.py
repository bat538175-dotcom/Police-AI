import io
import json
import os
import urllib.parse
import urllib.request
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
    "Баруун 4 зам (Уулзвар & Төв)": (47.9173, 106.8825, 15),
    "Улаанбаатар (Төв хэсэг)": (47.9182, 106.9176, 14),
    "Зүүн 4 зам (Уулзвар)": (47.9176, 106.9565, 15),
    "Сүхбаатар дүүрэг": (47.9215, 106.9180, 14),
    "Чингэлтэй дүүрэг": (47.9220, 106.9050, 14),
    "Баянзүрх дүүрэг": (47.9165, 106.9550, 14),
    "Баянгол дүүрэг": (47.9145, 106.8780, 14),
    "Хан-Уул дүүрэг": (47.8990, 106.9150, 14),
    "Сонгинохайрхан дүүрэг": (47.9165, 106.8350, 14),
    "Налайх дүүрэг": (47.7450, 107.2600, 14),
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


def _get_gemini_api_key() -> str | None:
    try:
        if "GEMINI_API_KEY" in st.secrets and str(st.secrets["GEMINI_API_KEY"]).strip():
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_key if env_key else None


def _call_gemini(prompt: str, system_instruction: str) -> str:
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
                    "temperature": 0.35,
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


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_all_regions_weather() -> dict:
    names = list(REGION_COORDS.keys())
    lats = ",".join(str(REGION_COORDS[n][0]) for n in names)
    lons = ",".join(str(REGION_COORDS[n][1]) for n in names)
    params = urllib.parse.urlencode({
        "latitude": lats,
        "longitude": lons,
        "current": "temperature_2m,apparent_temperature,precipitation,snowfall,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum,wind_speed_10m_max",
        "timezone": "Asia/Ulaanbaatar",
        "forecast_days": 5,
    })
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Police-AI-Dashboard/1.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        if isinstance(raw, list):
            return {names[i]: raw[i] for i in range(min(len(names), len(raw)))}
        if isinstance(raw, dict):
            return {names[0]: raw}
    except Exception:
        pass
    return {}


def _render_ub_micro_traffic_sim(ub_area: str, ub_acc_count: int = 0):
    """
    Бүтэн өргөнөөр харагдах:
    1) 3D Уулзвар & Гарцын симуляц (Баруун 4 зам гэх мэт Vissim загварын 3D харагдац)
    2) 2D Олон чиглэлийн газрын зураг дээрх туршилт
    + Зэрэгцээ 2 харьцуулах цонх (Өмнөх суурь vs Туршилтын дараах өөрчлөлт)
    """
    c_lat, c_lon, c_zoom = UB_DISTRICTS_COORDS.get(ub_area, (47.9173, 106.8825, 15))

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
                padding: 10px;
            }
            .mode-switcher {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 8px;
                margin-bottom: 8px;
                padding-bottom: 8px;
                border-bottom: 1px solid #334155;
            }
            .view-tabs { display: flex; gap: 6px; }
            .tab-btn {
                background: #1e293b;
                color: #cbd5e1;
                border: 1px solid #475569;
                border-radius: 7px;
                padding: 6px 12px;
                font-size: 12px;
                font-weight: 700;
                cursor: pointer;
            }
            .tab-btn.active {
                background: #0284c7;
                color: #ffffff;
                border-color: #38bdf8;
            }

            .cmd-panel {
                background: #1e293b;
                border: 1px solid #475569;
                border-radius: 8px;
                padding: 8px;
                margin-bottom: 8px;
            }
            .ctrl-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
                gap: 6px;
                margin-bottom: 7px;
            }
            .ctrl-box {
                background: #0f172a;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 6px 8px;
            }
            .ctrl-box label {
                display: block;
                font-size: 10px;
                color: #94a3b8;
                margin-bottom: 3px;
                font-weight: 700;
            }
            select, input[type="range"] {
                width: 100%;
                background: #1e293b;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 4px 6px;
                font-size: 11px;
            }
            .cmd-actions {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 6px;
            }
            .btn-group { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
            button.act {
                background: #0284c7;
                color: #fff;
                border: none;
                border-radius: 6px;
                padding: 5px 10px;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
            }
            button.add-route { background: #7c3aed; }
            button.start-test { background: #16a34a; }
            button.sec { background: #334155; }
            button.danger-btn { background: #b91c1c; }
            button.sig-on { background: #059669; }
            button.sig-off { background: #475569; }

            .clean-pin-num {
                background: #ea580c;
                color: #ffffff;
                border: 1.5px solid #ffffff;
                border-radius: 50%;
                width: 18px !important;
                height: 18px !important;
                line-height: 15px;
                text-align: center;
                font-size: 10px;
                font-weight: 800;
                box-shadow: 0 1px 4px rgba(0,0,0,0.65);
            }

            #viewportFrame {
                position: relative;
                width: 100%;
                height: 440px;
                border-radius: 8px;
                overflow: hidden;
                border: 2px solid #38bdf8;
                background: #111827;
            }
            #osmMapDiv { width: 100%; height: 100%; z-index: 1; }
            #overlay2dCanvas {
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 100%;
                pointer-events: none;
                z-index: 500;
            }
            #sim3dCanvas {
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 100%;
                z-index: 600;
                display: none;
            }
            .top-badge {
                position: absolute;
                top: 8px; right: 8px;
                z-index: 700;
                background: rgba(15, 23, 42, 0.92);
                border: 1px solid #38bdf8;
                border-radius: 6px;
                padding: 5px 9px;
                font-size: 11px;
                font-weight: 700;
                pointer-events: none;
            }
            .pin-tip {
                position: absolute;
                top: 8px; left: 48px;
                z-index: 700;
                background: rgba(15, 23, 42, 0.90);
                border: 1px solid rgba(251, 146, 60, 0.7);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #fed7aa;
                pointer-events: none;
            }

            .compare-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 8px;
                margin-top: 8px;
            }
            .cmp-card {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 8px 10px;
            }
            .cmp-card.after {
                border-color: rgba(56, 189, 248, 0.65);
                background: #162238;
            }
            .cmp-header {
                font-size: 11px;
                font-weight: 800;
                padding-bottom: 5px;
                margin-bottom: 6px;
                border-bottom: 1px solid #334155;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .cmp-list {
                list-style: none;
                display: flex;
                flex-direction: column;
                gap: 5px;
                font-size: 11px;
            }
            .cmp-list li {
                display: flex;
                justify-content: space-between;
                align-items: center;
                background: rgba(15, 23, 42, 0.55);
                padding: 4px 7px;
                border-radius: 5px;
            }
            .lbl { color: #94a3b8; }
            .val { font-weight: 700; color: #f8fafc; }
            .good { color: #34d399; font-weight: 800; }
            .bad { color: #f87171; font-weight: 800; }
            .neu { color: #38bdf8; font-weight: 700; }
        </style>
    </head>
    <body>
    <div class="sim-wrap">
        <div class="mode-switcher">
            <div class="view-tabs">
                <button id="btnView3D" class="tab-btn active">🏙️ 3D Уулзвар & Гарцын симуляц (Vissim загвар)</button>
                <button id="btnView2D" class="tab-btn">🗺️ 2D Олон чиглэлийн зураглал</button>
            </div>
            <div style="color:#38bdf8; font-size:11px;">
                Бүс: <b>__AREA__</b> | УБ осол: <b>__ACC_COUNT__</b>
            </div>
        </div>

        <div class="cmd-panel">
            <div class="ctrl-grid">
                <div class="ctrl-box">
                    <label>1️⃣ Уулзвар / Идэвхтэй чиглэл</label>
                    <select id="activeRouteSelect"></select>
                </div>
                <div class="ctrl-box">
                    <label>2️⃣ Урсгал чиглэл & эгнээний горим</label>
                    <select id="laneFlowSelect">
                        <option value="two_way_4lanes">Эсрэг чиглэл (4 эгнээ: 2+2)</option>
                        <option value="oneway_4lanes">1 чиг (4 эгнээ өргөн урсгал)</option>
                        <option value="no_left_turn">Зүүн эргэлт хориглох</option>
                        <option value="oneway_2lanes">1 чиг (2 эгнээ)</option>
                        <option value="two_way_2lanes">Эсрэг чиглэл (2 эгнээ: 1+1)</option>
                    </select>
                </div>
                <div class="ctrl-box">
                    <label>🚗 Туршилтын машин нэмэх: <span id="testCarLbl">36</span></label>
                    <input id="testCarSlider" type="range" min="8" max="120" step="2" value="36" />
                </div>
                <div class="ctrl-box">
                    <label>🚦 Гэрлэн дохио & гарцын горим</label>
                    <select id="signalWaitSelect">
                        <option value="normal">ЗХУТ: Хэвийн ээлжлэх фаз</option>
                        <option value="heavy_crosswalk">Явган гарц + зүүн эргэлт урт</option>
                        <option value="clear_corridor">Ногоон долгион (хурдан нэвтрэлт)</option>
                    </select>
                </div>
            </div>

            <div class="cmd-actions">
                <div class="btn-group">
                    <button id="btnAddNewRoute" class="act add-route">➕ Шинэ чиглэл нэмэх</button>
                    <button id="btnUndoPin" class="act sec">↩️ Сүүлийн цэг</button>
                    <button id="btnMinus10" class="act sec">➖ 10</button>
                    <button id="btnPlus10" class="act sec">➕ 10</button>
                    <button id="btnStartTest" class="act start-test">▶️ Эхлүүлэх</button>
                    <button id="btnClearAll" class="act danger-btn">🗑️ Бүгдийг цэвэрлэх</button>
                    <button id="btnSound" class="act sig-off">🔇 Сигнаал</button>
                </div>
                <div style="font-size:10px; color:#94a3b8;">
                    3D горимд: Баруун 4 зам маягийн 4 талын уулзвар, гарц, улаан/ногоон шугам & 3D тэрэг
                </div>
            </div>
        </div>

        <div id="viewportFrame">
            <div id="osmMapDiv"></div>
            <canvas id="overlay2dCanvas"></canvas>
            <canvas id="sim3dCanvas"></canvas>
            <div id="pinTipBox" class="pin-tip">🏙️ 3D уулзварын загвар: Улаан/Ногоон зогсох шугам, явган хүний гарц болон 4 талын урсгал</div>
            <div id="topStatusBadge" class="top-badge">🟢 3D Уулзвар идэвхтэй</div>
        </div>

        <div class="compare-grid">
            <div class="cmp-card">
                <div class="cmp-header">
                    <span>📋 Өмнөх нөхцөл (Оргил ачааллын суурь)</span>
                    <span style="color:#94a3b8; font-size:10px;">Өөрчлөлтөөс өмнө</span>
                </div>
                <ul class="cmp-list">
                    <li><span class="lbl">Оргил цагийн эрчим:</span><span id="baseVolume" class="val">1,450 т/ц</span></li>
                    <li><span class="lbl">Дундаж хурд (өмнө нь):</span><span id="baseSpeed" class="val">21.5 км/ц</span></li>
                    <li><span class="lbl">Дохио/гарц хүлээлт:</span><span id="baseWait" class="val">24.0 сек</span></li>
                    <li><span class="lbl">Осол гарах эрсдэл:</span><span id="baseRisk" class="val" style="color:#fbbf24;">64 / 100 (Өндөр)</span></li>
                </ul>
            </div>

            <div class="cmp-card after">
                <div class="cmp-header">
                    <span>🚀 Туршилтын дараах өөрчлөлт</span>
                    <span id="activeRoutesCountBadge" style="color:#38bdf8; font-size:10px;">1 чиглэл</span>
                </div>
                <ul class="cmp-list">
                    <li><span class="lbl">Шинэ нэвтрүүлэх эрчим:</span><span id="newVolume" class="neu">1,450 т/ц (0%)</span></li>
                    <li><span class="lbl">Дундаж хурд (одоо):</span><span id="newSpeed" class="neu">21.5 км/ц (0.0)</span></li>
                    <li><span class="lbl">Дохио/гарц хүлээлт:</span><span id="newWait" class="neu">24.0 сек (0.0с)</span></li>
                    <li><span class="lbl">Осол гарах эрсдэл:</span><span id="newRisk" class="neu">64 / 100 (Өөрчлөлтгүй)</span></li>
                </ul>
            </div>
        </div>
    </div>

    <script>
    (function() {
        const INIT_LAT = __LAT__;
        const INIT_LON = __LON__;
        const INIT_ZOOM = __ZOOM__;

        const map = L.map("osmMapDiv", {
            center: [INIT_LAT, INIT_LON],
            zoom: INIT_ZOOM,
            maxZoom: 19,
            minZoom: 12,
            zoomControl: true
        });

        L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
            attribution: "&copy; OpenStreetMap",
            maxZoom: 19
        }).addTo(map);

        const frame = document.getElementById("viewportFrame");
        const c2d = document.getElementById("overlay2dCanvas");
        const ctx2 = c2d.getContext("2d");
        const c3d = document.getElementById("sim3dCanvas");
        const ctx3 = c3d.getContext("2d");

        function resizeAll() {
            const r = frame.getBoundingClientRect();
            c2d.width = c3d.width = Math.max(320, r.width);
            c2d.height = c3d.height = Math.max(280, r.height);
        }
        resizeAll();
        window.addEventListener("resize", resizeAll);

        const btnView3D = document.getElementById("btnView3D");
        const btnView2D = document.getElementById("btnView2D");
        const routeSel = document.getElementById("activeRouteSelect");
        const laneFlowSel = document.getElementById("laneFlowSelect");
        const carSlider = document.getElementById("testCarSlider");
        const carLbl = document.getElementById("testCarLbl");
        const signalSel = document.getElementById("signalWaitSelect");
        const pinTipBox = document.getElementById("pinTipBox");
        const statusBadge = document.getElementById("topStatusBadge");
        const soundBtn = document.getElementById("btnSound");

        let viewMode = "3D"; // "3D" (Vissim загварын уулзвар) эсвэл "2D" (Олон чиглэлийн газрын зураг)
        const ROUTE_PALETTE = ["#f97316", "#10b981", "#a855f7", "#06b6d4", "#eab308", "#ec4899"];

        let corridors = [
            {
                id: 1,
                name: "Баруун 4 зам — Төв чиглэл #1",
                color: ROUTE_PALETTE[0],
                mode: "two_way_4lanes",
                points: [
                    { lat: 47.9168, lng: 106.8580 },
                    { lat: 47.9173, lng: 106.8825 },
                    { lat: 47.9182, lng: 106.9035 },
                    { lat: 47.9188, lng: 106.9176 }
                ]
            }
        ];
        let activeCorridorIdx = 0;
        let pinMarkers = [];
        let cars2D = [];
        let cars3D = [];
        let running = true;
        let soundOn = false;
        let audioCtx = null;
        let lastBeep = 0;
        let tick = 0;

        function setViewMode(m) {
            viewMode = m;
            if (m === "3D") {
                btnView3D.classList.add("active");
                btnView2D.classList.remove("active");
                c3d.style.display = "block";
                pinTipBox.textContent = "🏙️ 3D уулзвар (Баруун 4 зам загвар): Улаан/Ногоон зогсох шугам, явган гарц, 4 талын 3D урсгал";
            } else {
                btnView2D.classList.add("active");
                btnView3D.classList.remove("active");
                c3d.style.display = "none";
                pinTipBox.textContent = "💡 Газрын зураг дээр товшиж цэг нэмнэ • Өөр чиглэл нэмэх бол '➕ Шинэ чиглэл нэмэх' дарна уу";
                setTimeout(() => map.invalidateSize(), 60);
            }
        }

        btnView3D.addEventListener("click", () => setViewMode("3D"));
        btnView2D.addEventListener("click", () => setViewMode("2D"));

        function refreshRouteDropdown() {
            routeSel.innerHTML = "";
            corridors.forEach((c, idx) => {
                const opt = document.createElement("option");
                opt.value = String(idx);
                opt.textContent = c.name + " (" + c.points.length + " цэг)";
                routeSel.appendChild(opt);
            });
            routeSel.value = String(activeCorridorIdx);
            const cur = corridors[activeCorridorIdx];
            if (cur) laneFlowSel.value = cur.mode;
            document.getElementById("activeRoutesCountBadge").textContent = corridors.length + " чиглэл";
        }

        function renderCleanPinMarkers() {
            pinMarkers.forEach(m => map.removeLayer(m));
            pinMarkers = [];
            corridors.forEach((cor, cIdx) => {
                const isSelected = (cIdx === activeCorridorIdx);
                cor.points.forEach((pt, pIdx) => {
                    const icon = L.divIcon({
                        className: "clean-pin-num",
                        html: String(pIdx + 1),
                        iconSize: [18, 18],
                        iconAnchor: [9, 9]
                    });
                    const mk = L.marker([pt.lat, pt.lng], {
                        icon: icon,
                        opacity: isSelected ? 1.0 : 0.72
                    }).addTo(map);
                    pinMarkers.push(mk);
                });
            });
        }

        function playBeep() {
            if (!soundOn) return;
            const now = Date.now();
            if (now - lastBeep < 2800) return;
            lastBeep = now;
            try {
                if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                if (audioCtx.state === "suspended") audioCtx.resume();
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.type = "sine";
                osc.frequency.setValueAtTime(780, audioCtx.currentTime);
                gain.gain.setValueAtTime(0.09, audioCtx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.22);
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.start();
                osc.stop(audioCtx.currentTime + 0.22);
            } catch (e) {}
        }

        function getModeParams(mode) {
            if (mode === "oneway_4lanes") return { lanes: 4, oneWay: true, speedMult: 1.28, capMult: 1.35, riskDelta: -15 };
            if (mode === "oneway_2lanes") return { lanes: 2, oneWay: true, speedMult: 1.12, capMult: 1.10, riskDelta: -11 };
            if (mode === "no_left_turn")  return { lanes: 4, oneWay: false, speedMult: 1.16, capMult: 1.18, riskDelta: -12 };
            if (mode === "two_way_2lanes") return { lanes: 2, oneWay: false, speedMult: 0.85, capMult: 0.75, riskDelta: +11 };
            return { lanes: 4, oneWay: false, speedMult: 1.0, capMult: 1.0, riskDelta: 0 };
        }

        // 3D Уулзварын (Баруун 4 зам загвар) машинуудыг үүсгэх
        const CAR_COLORS_3D = ["#ffffff", "#ef4444", "#3b82f6", "#eab308", "#10b981", "#e2e8f0", "#f97316"];
        function rebuild3DCars() {
            const total = Number(carSlider.value);
            cars3D = [];
            const mode = laneFlowSel.value;
            const lanesPerSide = (mode === "oneway_2lanes" || mode === "two_way_2lanes") ? 2 : 3;

            for (let i = 0; i < total; i++) {
                // 0: Баруунаас-Зүүн, 1: Зүүнээс-Баруун, 2: Хойноос-Урд, 3: Урдаас-Хойд
                let arm = i % 4;
                if (mode.startsWith("oneway") && arm === 1) arm = 0; // Энхтайван 1 чиг болсон үед

                const lane = i % lanesPerSide;
                const isBus = (i % 9 === 0);
                cars3D.push({
                    arm: arm,
                    lane: lane,
                    lanesPerSide: lanesPerSide,
                    pos: (i / total) * 2.0 - 1.0, // -1.0 .. +1.0
                    speed: isBus ? 0.0032 : (0.0042 + lane * 0.0004 + Math.random() * 0.0008),
                    baseSpeed: isBus ? 0.0032 : (0.0042 + lane * 0.0004),
                    color: isBus ? "#facc15" : CAR_COLORS_3D[i % CAR_COLORS_3D.length],
                    isBus: isBus,
                    stopped: false,
                    waitSec: 0
                });
            }
        }

        // 2D Олон чиглэлийн машинуудыг үүсгэх
        function rebuild2DCars() {
            const totalCars = Number(carSlider.value);
            carLbl.textContent = totalCars;
            cars2D = [];
            const validCorridors = corridors.filter(c => c.points.length >= 2);
            if (!validCorridors.length) return;

            for (let i = 0; i < totalCars; i++) {
                const cor = validCorridors[i % validCorridors.length];
                const cfg = getModeParams(cor.mode);
                const dir = cfg.oneWay ? 1 : (i % 2 === 0 ? 1 : -1);
                const laneSlot = i % cfg.lanes;
                const isBus = (i % 8 === 0);

                cars2D.push({
                    corridor: cor,
                    segIdx: i % (cor.points.length - 1),
                    t: Math.random(),
                    dir: dir,
                    laneSlot: laneSlot,
                    lanesTotal: cfg.lanes,
                    oneWay: cfg.oneWay,
                    isBus: isBus,
                    speed: 0.0021 + (laneSlot * 0.00025),
                    baseSpeed: 0.0021 + (laneSlot * 0.00025),
                    stopped: false,
                    waitSec: 0
                });
            }
        }

        function rebuildAll() {
            carLbl.textContent = carSlider.value;
            rebuild3DCars();
            rebuild2DCars();
        }

        // 3D Изометрик проекц (2-р зурагтай адил налуу камерын өнцөг)
        function project3D(wx, wy, W, H) {
            const cx = W * 0.50;
            const cy = H * 0.52;
            const scale = Math.min(W, H) * 0.44;
            // Налуу 3D эргэлт
            const rx = wx * 0.86 - wy * 0.52;
            const ry = (wx * 0.34 + wy * 0.58) * 0.62;
            const persp = 1 / (1 + ry * 0.25);
            return {
                x: cx + rx * scale * persp,
                y: cy + ry * scale * persp,
                s: persp
            };
        }

        // 3D Хайрцаг хэлбэрийн машин зурах (дээвэр, хажуу, сүүдэр, гэрэлтэй)
        function draw3DBoxCar(x, y, ang, len, wid, height, color, stopped) {
            ctx3.save();
            ctx3.translate(x, y);
            ctx3.rotate(ang);

            // Сүүдэр
            ctx3.fillStyle = "rgba(0,0,0,0.45)";
            ctx3.fillRect(-len / 2 + 2, -wid / 2 + 3, len, wid);

            // Доод их бие
            ctx3.fillStyle = color;
            ctx3.strokeStyle = "#0f172a";
            ctx3.lineWidth = 1;
            ctx3.beginPath();
            ctx3.rect(-len / 2, -wid / 2 - height * 0.4, len, wid);
            ctx3.fill();
            ctx3.stroke();

            // Дээвэр ба шил
            ctx3.fillStyle = "rgba(15, 23, 42, 0.72)";
            ctx3.fillRect(-len * 0.22, -wid * 0.36 - height * 0.5, len * 0.46, wid * 0.72);

            // Зогсож байвал тоормосны улаан гэрэл
            if (stopped) {
                ctx3.fillStyle = "#ff1e1e";
                ctx3.fillRect(-len / 2 - 1.5, -wid * 0.38 - height * 0.4, 2, wid * 0.76);
            }
            ctx3.restore();
        }

        function render3DIntersection() {
            const W = c3d.width;
            const H = c3d.height;
            ctx3.clearRect(0, 0, W, H);

            // 1. Орчны дэвсгэр (Барилга, ногоон байгууламж, хиймэл дагуулын өнгө)
            const bgGrad = ctx3.createLinearGradient(0, 0, 0, H);
            bgGrad.addColorStop(0, "#2d3748");
            bgGrad.addColorStop(1, "#1e293b");
            ctx3.fillStyle = bgGrad;
            ctx3.fillRect(0, 0, W, H);

            // Орчны барилгуудын дүрслэл (2-р зураг шиг)
            const blocks = [
                { x1: -0.95, y1: -0.95, x2: -0.26, y2: -0.26, col: "#475569" },
                { x1:  0.26, y1: -0.95, x2:  0.95, y2: -0.26, col: "#334155" },
                { x1: -0.95, y1:  0.26, x2: -0.26, y2:  0.95, col: "#3f4c5e" },
                { x1:  0.26, y1:  0.26, x2:  0.95, y2:  0.95, col: "#475569" }
            ];
            blocks.forEach(b => {
                const p1 = project3D(b.x1, b.y1, W, H);
                const p2 = project3D(b.x2, b.y1, W, H);
                const p3 = project3D(b.x2, b.y2, W, H);
                const p4 = project3D(b.x1, b.y2, W, H);
                ctx3.fillStyle = b.col;
                ctx3.beginPath();
                ctx3.moveTo(p1.x, p1.y); ctx3.lineTo(p2.x, p2.y);
                ctx3.lineTo(p3.x, p3.y); ctx3.lineTo(p4.x, p4.y);
                ctx3.closePath(); ctx3.fill();
            });

            // 2. Асфальтан 4 замын уулзвар (Баруун 4 зам загвар)
            const rw = 0.21;
            function fillPoly3D(pts, color) {
                ctx3.fillStyle = color;
                ctx3.beginPath();
                pts.forEach((pt, idx) => {
                    const s = project3D(pt[0], pt[1], W, H);
                    if (idx === 0) ctx3.moveTo(s.x, s.y);
                    else ctx3.lineTo(s.x, s.y);
                });
                ctx3.closePath();
                ctx3.fill();
            }

            // Хэвтээ зам (Энхтайваны өргөн чөлөө) & Босоо зам (Баруун 4 зам хөндлөн)
            fillPoly3D([[-1.1, -rw], [1.1, -rw], [1.1, rw], [-1.1, rw]], "#1f242d");
            fillPoly3D([[-rw, -1.1], [rw, -1.1], [rw, 1.1], [-rw, 1.1]], "#1f242d");

            // Төв шар тусгаарлах шугамууд
            ctx3.strokeStyle = "#f59e0b";
            ctx3.lineWidth = 2;
            [
                [[-1.1, 0], [-rw - 0.05, 0]],
                [[rw + 0.05, 0], [1.1, 0]],
                [[0, -1.1], [0, -rw - 0.05]],
                [[0, rw + 0.05], [0, 1.1]]
            ].forEach(seg => {
                const a = project3D(seg[0][0], seg[0][1], W, H);
                const b = project3D(seg[1][0], seg[1][1], W, H);
                ctx3.beginPath(); ctx3.moveTo(a.x, a.y); ctx3.lineTo(b.x, b.y); ctx3.stroke();
            });

            // Эгнээний цагаан тасархай зураасууд
            ctx3.strokeStyle = "rgba(255,255,255,0.65)";
            ctx3.lineWidth = 1.2;
            ctx3.setLineDash([6, 6]);
            [-0.105, 0.105].forEach(off => {
                let a = project3D(-1.1, off, W, H), b = project3D(-rw - 0.05, off, W, H);
                ctx3.beginPath(); ctx3.moveTo(a.x, a.y); ctx3.lineTo(b.x, b.y); ctx3.stroke();

                a = project3D(rw + 0.05, off, W, H); b = project3D(1.1, off, W, H);
                ctx3.beginPath(); ctx3.moveTo(a.x, a.y); ctx3.lineTo(b.x, b.y); ctx3.stroke();

                a = project3D(off, -1.1, W, H); b = project3D(off, -rw - 0.05, W, H);
                ctx3.beginPath(); ctx3.moveTo(a.x, a.y); ctx3.lineTo(b.x, b.y); ctx3.stroke();

                a = project3D(off, rw + 0.05, W, H); b = project3D(off, 1.1, W, H);
                ctx3.beginPath(); ctx3.moveTo(a.x, a.y); ctx3.lineTo(b.x, b.y); ctx3.stroke();
            });
            ctx3.setLineDash([]);

            // 3. Явган хүний цагаан гарцууд (4 талд)
            ctx3.strokeStyle = "#f8fafc";
            ctx3.lineWidth = 2.5;
            for (let s = -rw + 0.025; s <= rw - 0.025; s += 0.032) {
                // Баруун ба Зүүн гарц
                let p1 = project3D(-rw - 0.04, s, W, H), p2 = project3D(-rw - 0.005, s, W, H);
                ctx3.beginPath(); ctx3.moveTo(p1.x, p1.y); ctx3.lineTo(p2.x, p2.y); ctx3.stroke();

                p1 = project3D(rw + 0.005, s, W, H); p2 = project3D(rw + 0.04, s, W, H);
                ctx3.beginPath(); ctx3.moveTo(p1.x, p1.y); ctx3.lineTo(p2.x, p2.y); ctx3.stroke();

                // Хойд ба Урд гарц
                p1 = project3D(s, -rw - 0.04, W, H); p2 = project3D(s, -rw - 0.005, W, H);
                ctx3.beginPath(); ctx3.moveTo(p1.x, p1.y); ctx3.lineTo(p2.x, p2.y); ctx3.stroke();

                p1 = project3D(s, rw + 0.005, W, H); p2 = project3D(s, rw + 0.04, W, H);
                ctx3.beginPath(); ctx3.moveTo(p1.x, p1.y); ctx3.lineTo(p2.x, p2.y); ctx3.stroke();
            }

            // 4. Гэрлэн дохионы УЛААН / НОГООН зогсох шугам (2-р зураг дээрх шиг яг гарцын өмнө)
            const sigMode = signalSel.value;
            const ewGreen = sigMode === "clear_corridor"
                ? (Math.sin(tick * 0.025) > -0.75)
                : (sigMode === "heavy_crosswalk" ? (Math.sin(tick * 0.03) > 0.25) : (Math.sin(tick * 0.03) > 0));

            function drawStopBar(x1, y1, x2, y2, isGreen) {
                const a = project3D(x1, y1, W, H);
                const b = project3D(x2, y2, W, H);
                ctx3.strokeStyle = isGreen ? "#22c55e" : "#ef4444";
                ctx3.lineWidth = 4.5;
                ctx3.beginPath(); ctx3.moveTo(a.x, a.y); ctx3.lineTo(b.x, b.y); ctx3.stroke();
            }

            // Хэвтээ чиглэлийн зогсох шугам (баруун гар талын урсгал)
            drawStopBar(-rw - 0.05, 0.01, -rw - 0.05, rw - 0.01, ewGreen);
            drawStopBar(rw + 0.05, -rw + 0.01, rw + 0.05, -0.01, ewGreen);
            // Босоо чиглэлийн зогсох шугам
            drawStopBar(-rw + 0.01, -rw - 0.05, -0.01, -rw - 0.05, !ewGreen);
            drawStopBar(0.01, rw + 0.05, rw - 0.01, rw + 0.05, !ewGreen);

            // 5. 3D Машинуудыг хөдөлгөх ба зурах
            const cfg = getModeParams(laneFlowSel.value);
            let speedSum = 0, stoppedCnt = 0, waitSum = 0;

            for (let i = 0; i < cars3D.length; i++) {
                const c = cars3D[i];
                const laneOffset = 0.04 + (c.lane * 0.055);
                let wx = 0, wy = 0, wxNext = 0, wyNext = 0;

                if (c.arm === 0) { // Баруун -> Зүүн
                    wx = c.pos; wy = laneOffset; wxNext = c.pos + 0.02; wyNext = laneOffset;
                } else if (c.arm === 1) { // Зүүн -> Баруун
                    wx = -c.pos; wy = -laneOffset; wxNext = -c.pos - 0.02; wyNext = -laneOffset;
                } else if (c.arm === 2) { // Хойд -> Урд
                    wx = -laneOffset; wy = c.pos; wxNext = -laneOffset; wyNext = c.pos + 0.02;
                } else { // Урд -> Хойд
                    wx = laneOffset; wy = -c.pos; wxNext = laneOffset; wyNext = -c.pos - 0.02;
                }

                // Улаан гэрэл болон урд талын машинтай зай барих
                let blocked = false;
                const isEW = (c.arm === 0 || c.arm === 1);
                if (((isEW && !ewGreen) || (!isEW && ewGreen)) && c.pos > -0.46 && c.pos < -0.27) {
                    blocked = true;
                }

                // Урд яваа машинтай зай барих
                for (let j = 0; j < cars3D.length; j++) {
                    if (i === j) continue;
                    const o = cars3D[j];
                    if (c.arm === o.arm && c.lane === o.lane) {
                        const diff = o.pos - c.pos;
                        if (diff > 0 && diff < (c.isBus ? 0.14 : 0.105)) {
                            blocked = true;
                            break;
                        }
                    }
                }

                if (blocked) {
                    c.speed = Math.max(0, c.speed - 0.0007);
                    c.stopped = true;
                    c.waitSec += 0.05;
                    stoppedCnt++;
                } else {
                    const target = c.baseSpeed * cfg.speedMult;
                    c.speed = Math.min(target, c.speed + 0.00025);
                    c.stopped = false;
                }

                waitSum += c.waitSec;
                c.pos += c.speed;
                if (c.pos > 1.05) c.pos = -1.05;
                speedSum += c.speed;

                const pNow = project3D(wx, wy, W, H);
                const pNxt = project3D(wxNext, wyNext, W, H);
                const ang = Math.atan2(pNxt.y - pNow.y, pNxt.x - pNow.x);
                const len = (c.isBus ? 22 : 14) * pNow.s;
                const wid = (c.isBus ? 9.5 : 7.2) * pNow.s;
                const hgt = (c.isBus ? 6.5 : 4.2) * pNow.s;

                draw3DBoxCar(pNow.x, pNow.y, ang, len, wid, hgt, c.color, c.stopped);
            }

            updateComparisonDashboard(speedSum, stoppedCnt, waitSum, cars3D.length);
        }

        function getCarScreenState2D(c) {
            const zScale = Math.max(0.85, Math.min(1.85, Math.pow(1.18, map.getZoom() - 14)));
            const pts = c.corridor.points;
            const i = Math.max(0, Math.min(pts.length - 2, c.segIdx));
            const a = map.latLngToContainerPoint([pts[i].lat, pts[i].lng]);
            const b = map.latLngToContainerPoint([pts[i + 1].lat, pts[i + 1].lng]);

            const dx = b.x - a.x, dy = b.y - a.y;
            let ang = Math.atan2(dy, dx);
            if (c.dir < 0) ang += Math.PI;

            const perp = ang + Math.PI / 2;
            const gap = 3.5 * zScale;
            let shift = gap;
            if (c.oneWay) {
                shift = (c.laneSlot - (c.lanesTotal - 1) / 2) * gap;
            } else {
                const half = Math.max(1, Math.floor(c.lanesTotal / 2));
                shift = ((c.laneSlot % half) + 0.5) * gap;
            }

            return {
                x: a.x + dx * c.t + Math.cos(perp) * shift,
                y: a.y + dy * c.t + Math.sin(perp) * shift,
                ang: ang,
                zScale: zScale
            };
        }

        function render2DCorridors() {
            ctx2.clearRect(0, 0, c2d.width, c2d.height);
            const zScale = Math.max(0.85, Math.min(1.85, Math.pow(1.18, map.getZoom() - 14)));

            corridors.forEach((cor, idx) => {
                if (cor.points.length < 2) return;
                const cfg = getModeParams(cor.mode);
                const isSel = (idx === activeCorridorIdx);

                ctx2.save();
                ctx2.strokeStyle = cor.color;
                ctx2.globalAlpha = isSel ? 0.90 : 0.68;
                ctx2.lineWidth = (cfg.lanes >= 4 ? 10 : 6.5) * zScale;
                ctx2.lineCap = "round";
                ctx2.lineJoin = "round";
                ctx2.beginPath();
                cor.points.forEach((pt, pIdx) => {
                    const sp = map.latLngToContainerPoint([pt.lat, pt.lng]);
                    if (pIdx === 0) ctx2.moveTo(sp.x, sp.y);
                    else ctx2.lineTo(sp.x, sp.y);
                });
                ctx2.stroke();

                if (!cfg.oneWay) {
                    ctx2.strokeStyle = "#fef08a";
                    ctx2.lineWidth = 1.3;
                    ctx2.setLineDash([5, 5]);
                    ctx2.beginPath();
                    cor.points.forEach((pt, pIdx) => {
                        const sp = map.latLngToContainerPoint([pt.lat, pt.lng]);
                        if (pIdx === 0) ctx2.moveTo(sp.x, sp.y);
                        else ctx2.lineTo(sp.x, sp.y);
                    });
                    ctx2.stroke();
                    ctx2.setLineDash([]);
                }
                ctx2.restore();
            });

            const sigMode = signalSel.value;
            const redPhase = sigMode === "clear_corridor"
                ? (Math.sin(tick * 0.025) < -0.85)
                : (sigMode === "heavy_crosswalk" ? (Math.sin(tick * 0.03) < 0.35) : (Math.sin(tick * 0.03) < -0.15));

            let speedSum = 0, stoppedCnt = 0, waitSum = 0;

            for (let i = 0; i < cars2D.length; i++) {
                const c = cars2D[i];
                const cfg = getModeParams(c.corridor.mode);
                const pos = getCarScreenState2D(c);

                const nearStop = redPhase && (c.t > 0.84 && c.t < 0.96) && (i % 2 === 0);
                if (nearStop) {
                    c.speed = Math.max(0, c.speed - 0.0004);
                    c.stopped = true;
                    c.waitSec += 0.05;
                    stoppedCnt++;
                } else {
                    const target = c.baseSpeed * cfg.speedMult;
                    c.speed = Math.min(target, c.speed + 0.00015);
                    c.stopped = false;
                }

                waitSum += c.waitSec;
                c.t += c.speed * c.dir;

                const ptsLen = c.corridor.points.length;
                if (c.t >= 1) {
                    c.t = 0;
                    c.segIdx++;
                    if (c.segIdx >= ptsLen - 1) {
                        if (cfg.oneWay) { c.segIdx = 0; c.t = 0.01; }
                        else { c.dir = -1; c.segIdx = ptsLen - 2; c.t = 0.98; }
                    }
                } else if (c.t <= 0) {
                    c.t = 1;
                    c.segIdx--;
                    if (c.segIdx < 0) { c.dir = 1; c.segIdx = 0; c.t = 0.02; }
                }

                speedSum += c.speed;

                ctx2.save();
                ctx2.translate(pos.x, pos.y);
                ctx2.rotate(pos.ang);
                const L = (c.isBus ? 10.5 : 7.8) * zScale;
                const W = (c.isBus ? 4.2 : 3.6) * zScale;
                ctx2.fillStyle = c.isBus ? "#facc15" : (c.dir > 0 ? "#ffffff" : "#38bdf8");
                ctx2.strokeStyle = "#0f172a";
                ctx2.lineWidth = 1.2;
                ctx2.beginPath();
                ctx2.rect(-L / 2, -W / 2, L, W);
                ctx2.fill();
                ctx2.stroke();
                if (c.stopped) {
                    ctx2.fillStyle = "#ef4444";
                    ctx2.fillRect(-L / 2 - 1, -W / 2, 1.5, W);
                }
                ctx2.restore();
            }

            updateComparisonDashboard(speedSum, stoppedCnt, waitSum, cars2D.length);
        }

        function updateComparisonDashboard(speedSum, stoppedCnt, waitSum, count) {
            const sigMode = signalSel.value;
            const validCount = Math.max(1, corridors.filter(c => c.points.length >= 2).length);
            const baseVol = 1450 * validCount;
            const baseSpd = 21.5;
            const baseWt = 24.0;
            const baseRk = 64;

            document.getElementById("baseVolume").textContent = baseVol.toLocaleString() + " т/ц";
            document.getElementById("baseSpeed").textContent = baseSpd.toFixed(1) + " км/ц";
            document.getElementById("baseWait").textContent = baseWt.toFixed(1) + " сек";
            document.getElementById("baseRisk").textContent = baseRk + " / 100 (Өндөр)";

            const normFactor = viewMode === "3D" ? 0.0042 : 0.0022;
            const avgKmh = Math.max(7.5, Math.min(52.0, ((speedSum / Math.max(1, count)) / normFactor) * 23.5));
            const speedDiff = avgKmh - baseSpd;

            const congestPct = Math.min(95, Math.round((stoppedCnt / Math.max(1, count)) * 100));
            const newWt = Math.max(3.0, Math.min(85.0, (waitSum / Math.max(1, count)) * (sigMode === "heavy_crosswalk" ? 1.45 : (sigMode === "clear_corridor" ? 0.65 : 0.95))));
            const waitDiff = newWt - baseWt;

            let capSum = 0, riskAdjSum = 0;
            corridors.forEach(c => {
                const p = getModeParams(c.mode);
                capSum += p.capMult;
                riskAdjSum += p.riskDelta;
            });
            const avgCap = capSum / corridors.length;
            const avgRiskAdj = riskAdjSum / corridors.length;

            const newVol = Math.round(baseVol * avgCap * (avgKmh / baseSpd));
            const volPct = Math.round(((newVol - baseVol) / baseVol) * 100);

            const loadPenalty = (count - 36) * 0.14 + (congestPct - 25) * 0.25;
            const newRk = Math.max(15, Math.min(98, Math.round(baseRk + avgRiskAdj + loadPenalty)));
            const rkDiff = newRk - baseRk;

            const vEl = document.getElementById("newVolume");
            vEl.textContent = newVol.toLocaleString() + " т/ц (" + (volPct >= 0 ? "+" : "") + volPct + "%)";
            vEl.className = volPct > 2 ? "good" : (volPct < -2 ? "bad" : "neu");

            const sEl = document.getElementById("newSpeed");
            sEl.textContent = avgKmh.toFixed(1) + " км/ц (" + (speedDiff >= 0 ? "+" : "") + speedDiff.toFixed(1) + ")";
            sEl.className = speedDiff > 0.5 ? "good" : (speedDiff < -0.5 ? "bad" : "neu");

            const wEl = document.getElementById("newWait");
            wEl.textContent = newWt.toFixed(1) + " сек (" + (waitDiff >= 0 ? "+" : "") + waitDiff.toFixed(1) + "с)";
            wEl.className = waitDiff < -1.5 ? "good" : (waitDiff > 1.5 ? "bad" : "neu");

            const rEl = document.getElementById("newRisk");
            const rTag = newRk >= 68 ? "Өндөр" : (newRk <= 45 ? "Бага" : "Дунд");
            rEl.textContent = newRk + " / 100 (" + rTag + " " + (rkDiff >= 0 ? "+" : "") + rkDiff + ")";
            rEl.className = rkDiff < -3 ? "good" : (rkDiff > 3 ? "bad" : "neu");

            if (congestPct >= 55 || newRk >= 72) {
                statusBadge.textContent = "🚨 Түгжрэл/эрсдэл өндөр (" + congestPct + "%)";
                playBeep();
            } else {
                statusBadge.textContent = (viewMode === "3D" ? "🏙️ 3D Уулзвар" : "🗺️ " + corridors.length + " чиглэл") + " | " + count + " тэрэг";
            }
        }

        map.on("click", function(e) {
            if (viewMode !== "2D") return;
            const cur = corridors[activeCorridorIdx];
            if (!cur) return;
            cur.points.push({ lat: e.latlng.lat, lng: e.latlng.lng });
            refreshRouteDropdown();
            renderCleanPinMarkers();
            rebuildAll();
        });

        document.getElementById("btnAddNewRoute").addEventListener("click", function() {
            setViewMode("2D");
            const nextNum = corridors.length + 1;
            const color = ROUTE_PALETTE[(nextNum - 1) % ROUTE_PALETTE.length];
            corridors.push({
                id: nextNum,
                name: "Чиглэл #" + nextNum,
                color: color,
                mode: "oneway_4lanes",
                points: []
            });
            activeCorridorIdx = corridors.length - 1;
            refreshRouteDropdown();
            renderCleanPinMarkers();
            pinTipBox.textContent = "🆕 Чиглэл #" + nextNum + " үүслээ! Газрын зураг дээр цэгүүдээ товшино уу.";
        });

        document.getElementById("btnUndoPin").addEventListener("click", function() {
            const cur = corridors[activeCorridorIdx];
            if (cur && cur.points.length > 0) {
                cur.points.pop();
                refreshRouteDropdown();
                renderCleanPinMarkers();
                rebuildAll();
            }
        });

        document.getElementById("btnClearAll").addEventListener("click", function() {
            corridors = [{
                id: 1,
                name: "Чиглэл #1",
                color: ROUTE_PALETTE[0],
                mode: "two_way_4lanes",
                points: []
            }];
            activeCorridorIdx = 0;
            refreshRouteDropdown();
            renderCleanPinMarkers();
            rebuildAll();
        });

        routeSel.addEventListener("change", function() {
            activeCorridorIdx = Number(this.value) || 0;
            const cur = corridors[activeCorridorIdx];
            if (cur) laneFlowSel.value = cur.mode;
            renderCleanPinMarkers();
        });

        laneFlowSel.addEventListener("change", function() {
            const cur = corridors[activeCorridorIdx];
            if (cur) cur.mode = this.value;
            rebuildAll();
        });

        function updateCarTotal(v) {
            const n = Math.max(8, Math.min(120, Number(v)));
            carSlider.value = n;
            carLbl.textContent = n;
            rebuildAll();
        }

        document.getElementById("btnMinus10").addEventListener("click", () => updateCarTotal(Number(carSlider.value) - 10));
        document.getElementById("btnPlus10").addEventListener("click", () => updateCarTotal(Number(carSlider.value) + 10));
        carSlider.addEventListener("input", () => updateCarTotal(carSlider.value));
        signalSel.addEventListener("change", rebuildAll);

        document.getElementById("btnStartTest").addEventListener("click", function() {
            running = true;
            rebuildAll();
        });

        soundBtn.addEventListener("click", function() {
            soundOn = !soundOn;
            this.textContent = soundOn ? "🔊 Сигнаал: Асаалттай" : "🔇 Сигнаал";
            this.className = soundOn ? "act sig-on" : "act sig-off";
            if (soundOn) playBeep();
        });

        function loop() {
            tick++;
            if (running) {
                if (viewMode === "3D") render3DIntersection();
                else render2DCorridors();
            }
            requestAnimationFrame(loop);
        }

        refreshRouteDropdown();
        renderCleanPinMarkers();
        rebuildAll();
        setViewMode("3D");
        loop();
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
        .replace("__AREA__", str(ub_area))
        .replace("__ACC_COUNT__", f"{ub_acc_count:,}")
    )
    components.html(final_html, height=715)


def _render_weather_and_live_traffic(ub_acc_count: int = 0):
    # 1. Дээд хэсэгт: Зүүн талд Цаг агаарын хүснэгт, Баруун талд Ногоон/Шар суурьтай сэрэмжлүүлэг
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
            elif c_code in RAIN_CODES:
                now_danger.append(f"**{reg_name}** ({WMO_CODE_MN.get(c_code, '🌧️ Бороо')}, {c_temp:.0f}°C)")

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
            else:
                st.info("Цаг агаарын мэдээлэл ачаалж байна...")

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

    # 2. Доод хэсэгт: Бүтэн дэлгэцийн өргөнөөр (илүү том зайд) 3D/2D Замын хөдөлгөөний симуляц
    with st.expander("🚦 Улаанбаатар хотын замын хөдөлгөөний 3D / 2D симуляц & Харьцуулалт", expanded=True):
        ub_area = st.selectbox("Туршилтын бүс / уулзвар сонгох:", list(UB_DISTRICTS_COORDS.keys()), key="ub_traffic_zone")
        _render_ub_micro_traffic_sim(ub_area, ub_acc_count=ub_acc_count)


def _build_dashboard_context(reg_df: pd.DataFrame, summary_rows: dict, categories: dict, period_label: str) -> str:
    nat = summary_rows.get("Улс", {
        "accidents": int(reg_df["Осолд бүртгэгдсэн"].sum()),
        "deaths": int(reg_df["Нас барсан"].sum()),
        "injured": int(reg_df["Гэмтсэн"].sum()),
    })
    ub = summary_rows.get("Улаанбаатар", {"accidents": 0, "deaths": 0, "injured": 0})
    loc = summary_rows.get("Орон нутаг", {"accidents": 0, "deaths": 0, "injured": 0})

    top_regions_death = reg_df.sort_values("Нас барсан", ascending=False)[
        ["Бүс нутаг", "Төрөл", "Осолд бүртгэгдсэн", "Нас барсан", "Гэмтсэн"]
    ].head(8).to_dict(orient="records")

    top_regions_acc = reg_df.sort_values("Осолд бүртгэгдсэн", ascending=False)[
        ["Бүс нутаг", "Төрөл", "Осолд бүртгэгдсэн", "Нас барсан", "Гэмтсэн"]
    ].head(8).to_dict(orient="records")

    cause_df = categories.get("Шалтгаан", pd.DataFrame())
    top_causes = (
        cause_df.sort_values("Улсын дүн", ascending=False)[["Хэсэг", "Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]]
        .head(10)
        .to_dict(orient="records")
        if not cause_df.empty else []
    )

    shape_df = categories.get("Хэлбэр", pd.DataFrame())
    top_shapes = (
        shape_df.sort_values("Улсын дүн", ascending=False)[["Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]]
        .head(8)
        .to_dict(orient="records")
        if not shape_df.empty else []
    )

    veh_df = categories.get("ТХ төрөл", pd.DataFrame())
    top_veh = (
        veh_df.sort_values("Улсын дүн", ascending=False)[["Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]]
        .head(7)
        .to_dict(orient="records")
        if not veh_df.empty else []
    )

    dow_df = categories.get("Гараг", pd.DataFrame())
    dow_records = dow_df[["Ангилал", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]].to_dict(orient="records") if not dow_df.empty else []

    hr_df = categories.get("Цаг", pd.DataFrame())
    peak_hours = (
        hr_df.sort_values("Улсын дүн", ascending=False)[["Цаг", "Улаанбаатар", "Орон нутаг", "Улсын дүн"]]
        .head(5)
        .to_dict(orient="records")
        if not hr_df.empty else []
    )

    payload = {
        "period": period_label,
        "summary": {
            "Улс": nat,
            "Улаанбаатар": ub,
            "Орон нутаг": loc,
        },
        "top_regions_by_deaths": top_regions_death,
        "top_regions_by_accidents": top_regions_acc,
        "top_causes": top_causes,
        "top_shapes": top_shapes,
        "top_vehicle_types": top_veh,
        "by_day_of_week": dow_records,
        "peak_hours": peak_hours,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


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


def _render_ai_assistant_section(reg_df: pd.DataFrame, summary_rows: dict, categories: dict, period_label: str):
    st.subheader("🤖 Дашбоурдын AI Чатбот & Автомат Эрсдэлийн Үнэлгээ")
    st.caption("Энэхүү цэс нь дашбоурд дээр ачаалагдсан статистик тоон мэдээлэлд тулгуурлан асуултад хариулж, эрсдэлийн үнэлгээ болон ажлын чиглэл боловсруулна.")

    context_json = _build_dashboard_context(reg_df, summary_rows, categories, period_label)
    risk_meta = _compute_rule_risk_score(reg_df, summary_rows, categories)

    sub_tab1, sub_tab2 = st.tabs([
        "💬 Тоон мэдээллийн AI Чатбот",
        "📊 Эрсдэлийн үнэлгээ & Хийх ажлын чиглэл",
    ])

    with sub_tab1:
        if "acc_ai_messages" not in st.session_state:
            st.session_state.acc_ai_messages = [
                {
                    "role": "assistant",
                    "content": (
                        f"Сайн байна уу! Би **{period_label}**-ийн зам тээврийн ослын статистик өгөгдөл дээр ажиллах туслах байна. "
                        "Та бичиж эсвэл микрофоноор ярьж асуулт асуух боломжтой."
                    ),
                }
            ]
        if "last_voice_dash_sig" not in st.session_state:
            st.session_state.last_voice_dash_sig = ""

        q_col1, q_col2, q_col3 = st.columns(3)
        quick_prompt = None
        with q_col1:
            if st.button("📌 Гол дүгнэлт гаргах", use_container_width=True, key="ai_q_summary"):
                quick_prompt = "Энэ статистик мэдээлэл дээр үндэслэн гол 4 дүгнэлтийг тоо баримттайгаар товч бичнэ үү."
        with q_col2:
            if st.button("⚠️ Нас баралт өндөр бүс ба шалтгаан", use_container_width=True, key="ai_q_deaths"):
                quick_prompt = "Нас баралт хамгийн өндөр байгаа бүс нутгууд болон гол шалтгаан, хэлбэрийг шинжилж өгнө үү."
        with q_col3:
            if st.button("🕒 Оргил цаг ба гараг", use_container_width=True, key="ai_q_peak"):
                quick_prompt = "Осол хамгийн их бүртгэгдэж буй цагийн интервал болон гарагийн ялгааг Улаанбаатар ба орон нутгаар харьцуулж хэлнэ үү."

        st.markdown("##### 🎤 Дуу хоолойгоор асуулт өгөх")
        voice_audio = st.audio_input("Микрофон дээр дарж асуултаа ярина уу", key="acc_dashboard_voice_input")
        voice_prompt = None
        if voice_audio is not None:
            raw_bytes = voice_audio.getvalue()
            sig = f"{len(raw_bytes)}_{hash(raw_bytes[:200])}"
            if sig != st.session_state.last_voice_dash_sig:
                try:
                    spoken = _transcribe_voice_to_text(voice_audio, "temp_voice_dash.wav")
                    st.session_state.last_voice_dash_sig = sig
                    voice_prompt = spoken
                    st.info(f"🗣️ **Таны ярьсан асуулт:** '{spoken}'")
                except sr.UnknownValueError:
                    st.warning("⚠️ Дуу хоолой тодорхой бус байна. Дахин тодорхой ярьж үзнэ үү.")
                except sr.RequestError:
                    st.warning("⚠️ Дуу таних үйлчилгээтэй холбогдоход алдаа гарлаа.")
                except Exception as e:
                    st.warning(f"⚠️ Дуу танихад алдаа гарлаа: {e}")

        for msg in st.session_state.acc_ai_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_msg = st.chat_input("Дашбоурдын тоон өгөгдлийн талаар асуулт бичнэ үү...", key="acc_dashboard_chat_input")
        prompt_to_send = user_msg or voice_prompt or quick_prompt

        if prompt_to_send:
            st.session_state.acc_ai_messages.append({"role": "user", "content": prompt_to_send})
            with st.chat_message("user"):
                st.markdown(prompt_to_send)

            sys_inst = (
                "Та бол Монгол Улсын Тээврийн цагдаагийн албаны зам тээврийн ослын статистик шинжилгээний AI туслах. "
                "Зөвхөн өгөгдсөн статистик өгөгдөлд (JSON) тулгуурлан монгол хэлээр тодорхой, нягт, тоо баримттай хариул. "
                "Өгөгдөлд байхгүй зүйлийг зохиож бүү бич; тодорхойгүй бол өгөгдөлд тусгагдаагүй гэж хэл."
            )
            full_prompt = (
                f"Статистик өгөгдөл ({period_label}):\n```json\n{context_json}\n```\n\n"
                f"Хэрэглэгчийн асуулт: {prompt_to_send}"
            )

            with st.chat_message("assistant"):
                with st.spinner("Өгөгдөлд шинжилгээ хийж хариулт боловсруулж байна..."):
                    reply = _call_gemini(full_prompt, sys_inst)
                st.markdown(reply)

            st.session_state.acc_ai_messages.append({"role": "assistant", "content": reply})

        if len(st.session_state.acc_ai_messages) > 1:
            if st.button("🗑️ Чатын түүх цэвэрлэх", key="clear_acc_chat_btn"):
                st.session_state.acc_ai_messages = st.session_state.acc_ai_messages[:1]
                st.session_state.last_voice_dash_sig = ""
                st.rerun()

    with sub_tab2:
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
                "Өгөгдсөн тоон статистикт үндэслэн албан хэрэгцээний, цэгцтэй, хэрэгжихүйц тайлан бич. "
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
                report_text = _call_gemini(risk_prompt, sys_inst_risk)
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
        st.info("ℹ️ Excel дата файл (`shaltgaan.xlsx` эсвэл `10_sar_nas_baralt.xlsx`) олдсонгүй ч цаг агаар болон Улаанбаатар хотын 3D/2D замын симуляц бэлэн ажиллаж байна.")
        _render_weather_and_live_traffic(ub_acc_count=0)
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

    _render_weather_and_live_traffic(ub_acc_count=int(ub.get("accidents", 0)))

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


if __name__ == "__main__":
    st.set_page_config(page_title="Зам тээврийн осол & Симуляц", layout="wide")
    render_accident_dashboard()
