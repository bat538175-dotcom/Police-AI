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
    "Улаанбаатар (Бүх хот - Төв ба захын дүүргүүд)": (47.9165, 106.9150, 13),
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
    c_lat, c_lon, c_zoom = UB_DISTRICTS_COORDS.get(ub_area, (47.9165, 106.9150, 13))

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
            .ctrl-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
                gap: 6px;
                margin-bottom: 8px;
            }
            .ctrl-box {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 6px 8px;
            }
            .ctrl-box label {
                display: block;
                font-size: 10px;
                color: #94a3b8;
                margin-bottom: 3px;
                font-weight: 600;
            }
            input[type="text"], select, input[type="range"] {
                width: 100%;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 4px 6px;
                font-size: 11px;
            }
            .toolbar {
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 6px;
                margin-bottom: 8px;
                font-size: 11px;
            }
            .btn-group { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
            button {
                background: #0284c7;
                color: #fff;
                border: none;
                border-radius: 6px;
                padding: 4px 9px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
            }
            button.sec { background: #334155; }
            button.pin-active { background: #ea580c; }
            button.sig-on { background: #059669; }
            button.sig-off { background: #475569; }
            #mapFrame {
                position: relative;
                width: 100%;
                height: 410px;
                border-radius: 8px;
                overflow: hidden;
                border: 2px solid #334155;
            }
            #mapFrame.alert-state {
                border-color: #ef4444;
                box-shadow: 0 0 14px rgba(239, 68, 68, 0.55);
            }
            #osmMapDiv { width: 100%; height: 100%; z-index: 1; background: #1e293b; }
            #trafficCanvas {
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 100%;
                pointer-events: none;
                z-index: 500;
            }
            .top-badge {
                position: absolute;
                top: 8px; right: 8px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.92);
                border: 1px solid #38bdf8;
                border-radius: 6px;
                padding: 5px 9px;
                font-size: 11px;
                font-weight: 700;
                pointer-events: none;
            }
            .top-badge.warn {
                background: rgba(127, 29, 29, 0.95);
                border-color: #f87171;
                color: #fecaca;
            }
            .pin-tip {
                position: absolute;
                top: 8px; left: 48px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.88);
                border: 1px solid rgba(251, 146, 60, 0.65);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #fed7aa;
                pointer-events: none;
            }
            .legend-box {
                position: absolute;
                bottom: 8px; left: 8px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.90);
                border: 1px solid rgba(148, 163, 184, 0.35);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                pointer-events: none;
            }
            .kpi-panel {
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 6px;
                margin-top: 8px;
            }
            .kpi-box {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 7px 8px;
                text-align: center;
            }
            .k-lbl { font-size: 10px; color: #94a3b8; font-weight: 600; }
            .k-val { font-size: 15px; font-weight: 800; margin-top: 2px; }
            .k-sub { font-size: 10px; font-weight: 700; margin-top: 2px; }
            .pos { color: #34d399; }
            .neg { color: #f87171; }
            .neu { color: #94a3b8; }
        </style>
    </head>
    <body>
    <div class="sim-wrap">
        <div class="ctrl-grid">
            <div class="ctrl-box">
                <label>🔍 Гудамж зам хайх / сонгох</label>
                <input id="roadFilterInput" list="osmRoadSuggestions" type="text" placeholder="Энхтайван, Бага тойруу, Нарны..." value="Бүх харагдах авто зам" />
                <datalist id="osmRoadSuggestions"></datalist>
            </div>
            <div class="ctrl-box">
                <label>🔀 Урсгал чиглэл & эргэлтийн горим</label>
                <select id="flowPolicySelect">
                    <option value="two_way_lanes">Эсрэг урсгал + 4,5,6 эгнээ</option>
                    <option value="oneway_forward">1 чигийн урсгал (Чиглэл A → B)</option>
                    <option value="oneway_reverse">1 чигийн урсгал (Эсрэг B → A)</option>
                    <option value="no_left_turn">Зүүн эргэлт хориглох</option>
                    <option value="lane_closed">Эгнээ хаах / саатал үүсгэх</option>
                </select>
            </div>
            <div class="ctrl-box">
                <label>🚗 УБ нийт тээврийн хэрэгсэл: <span id="vehTotalLbl">450,000</span></label>
                <input id="vehTotalSlider" type="range" min="50000" max="800000" step="10000" value="450000" />
            </div>
            <div class="ctrl-box">
                <label>🚦 Монгол Улсын ЗХУТ дохионы горим</label>
                <select id="signalModeSelect">
                    <option value="ub_tmc_standard">ЗХУТ: Төвлөрсөн зохицуулалт (90с фаз)</option>
                    <option value="ub_tmc_peak">ЗХУТ: Оргил цагийн уртасгасан гол зам (120с)</option>
                    <option value="ub_tmc_greenwave">ЗХУТ: Ногоон долгион (12с зөрүүтэй)</option>
                    <option value="ub_tmc_ped">ЗХУТ: Явган гарц + эргэлт давамгай</option>
                </select>
            </div>
        </div>

        <div class="toolbar">
            <div class="btn-group">
                <button id="btnMultiPin" class="sec">📍 Олон цэг холбох (0)</button>
                <button id="btnWipePins" class="sec">✖ Цэвэрлэх</button>
                <button id="btnDec50k" class="sec">➖ 50 мянга</button>
                <button id="btnInc50k" class="sec">➕ 50 мянга</button>
                <button id="btnPause">⏸ Зогсоох</button>
                <button id="btnAlarm" class="sig-off">🔇 Сигнаал</button>
                <button id="btnFetchRoads" class="sec">🔄 Энэ хэсгийн зам татах</button>
            </div>
            <div style="color:#38bdf8;">
                Бүс: <b>__AREA__</b> | УБ осол: <b>__ACC_COUNT__</b>
            </div>
        </div>

        <div id="mapFrame">
            <div id="osmMapDiv"></div>
            <canvas id="trafficCanvas"></canvas>
            <div id="pinTipBox" class="pin-tip">💡 Зураг дээр 4–5+ цэг холбоод чиглэл өөрчлөхөд бусад замуудын ачаалал (Шар/Улаан) хэрхэн өсөхийг харна</div>
            <div id="topStatusBadge" class="top-badge">🟢 Бодит сүлжээ ачаалж байна...</div>
            <div class="legend-box">
                <span style="color:#f97316; font-weight:700;">━</span> Сонгосон маршрут &nbsp;|&nbsp;
                <span style="color:#ef4444; font-weight:700;">━</span> Ачаалал авсан зам (Өндөр) &nbsp;|&nbsp;
                <span style="color:#eab308; font-weight:700;">━</span> Дунд ачаалал &nbsp;|&nbsp;
                <span style="color:#10b981; font-weight:700;">━</span> 1 чиг / Чөлөөтэй
            </div>
        </div>

        <div class="kpi-panel">
            <div class="kpi-box">
                <div class="k-lbl">Дундаж хурд (Бодит масштаб)</div>
                <div id="outSpeed" class="k-val" style="color:#34d399;">25.0 км/ц</div>
                <div id="outSpeedDiff" class="k-sub neu">Суурь хурд: 25.0 км/ц</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">ЗХУТ дохио/гарцын зогсолт</div>
                <div id="outStopTime" class="k-val" style="color:#fbbf24;">16.0 сек</div>
                <div id="outStopDiff" class="k-sub neu">Нийт ачаалал: 450,000 т/х</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Ослын эрсдэлийн индекс</div>
                <div id="outRisk" class="k-val" style="color:#38bdf8;">ДУНД (52)</div>
                <div id="outRiskDiff" class="k-sub neu">Хэвийн түвшин</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Бусад замын ачаалал шилжилт</div>
                <div id="outSpillover" class="k-val" style="color:#c084fc;">Хэвийн</div>
                <div id="outConflict" class="k-sub neu">Нэвтрүүлэлт: -- т/ц</div>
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
            minZoom: 11,
            zoomControl: true
        });

        L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
            attribution: "&copy; OpenStreetMap contributors",
            maxZoom: 19
        }).addTo(map);

        const canvas = document.getElementById("trafficCanvas");
        const ctx = canvas.getContext("2d");
        const mapFrame = document.getElementById("mapFrame");

        function resizeCanvas() {
            const r = mapFrame.getBoundingClientRect();
            canvas.width = Math.max(320, r.width);
            canvas.height = Math.max(260, r.height);
        }
        resizeCanvas();
        window.addEventListener("resize", resizeCanvas);

        const filterInput = document.getElementById("roadFilterInput");
        const suggestionsList = document.getElementById("osmRoadSuggestions");
        const flowPolicySel = document.getElementById("flowPolicySelect");
        const vehSlider = document.getElementById("vehTotalSlider");
        const vehTotalLbl = document.getElementById("vehTotalLbl");
        const signalModeSel = document.getElementById("signalModeSelect");
        const statusBadge = document.getElementById("topStatusBadge");
        const pinBtn = document.getElementById("btnMultiPin");
        const pinTipBox = document.getElementById("pinTipBox");
        const alarmBtn = document.getElementById("btnAlarm");

        // Улаанбаатарын төв болон захын дүүргүүдийг хамарсан анхны бодит сүлжээ (OSM дата иртэл)
        const SEED_ROADS = [
            { id: 1, name: "Энхтайваны өргөн чөлөө (5 шар - Офицер)", lanes: 6, onewayOsm: false, policy: "two_way_lanes", highlighted: false, spilloverLoad: 0.35,
              coords: [[47.9162, 106.8150], [47.9168, 106.8465], [47.9173, 106.8825], [47.9182, 106.9035], [47.9188, 106.9176], [47.9185, 106.9355], [47.9176, 106.9565], [47.9162, 106.9820], [47.9145, 107.0120]] },
            { id: 2, name: "Бага тойруу", lanes: 4, onewayOsm: false, policy: "two_way_lanes", highlighted: false, spilloverLoad: 0.32,
              coords: [[47.9182, 106.9035], [47.9242, 106.9065], [47.9245, 106.9245], [47.9188, 106.9260], [47.9188, 106.9176]] },
            { id: 3, name: "Их тойруу", lanes: 6, onewayOsm: false, policy: "two_way_lanes", highlighted: false, spilloverLoad: 0.38,
              coords: [[47.9173, 106.8825], [47.9265, 106.8890], [47.9288, 106.9115], [47.9282, 106.9345], [47.9176, 106.9565]] },
            { id: 4, name: "Нарны зам", lanes: 4, onewayOsm: false, policy: "two_way_lanes", highlighted: false, spilloverLoad: 0.34,
              coords: [[47.9092, 106.8620], [47.9098, 106.8895], [47.9102, 106.9185], [47.9106, 106.9380], [47.9110, 106.9680]] },
            { id: 5, name: "Чингисийн өргөн чөлөө - Яармаг", lanes: 6, onewayOsm: false, policy: "two_way_lanes", highlighted: false, spilloverLoad: 0.36,
              coords: [[47.9188, 106.9176], [47.9102, 106.9185], [47.8985, 106.9182], [47.8895, 106.8980], [47.8780, 106.8550]] },
            { id: 6, name: "Ард Аюушийн өргөн чөлөө (Хороолол)", lanes: 4, onewayOsm: false, policy: "two_way_lanes", highlighted: false, spilloverLoad: 0.30,
              coords: [[47.9268, 106.8540], [47.9272, 106.8720], [47.9265, 106.8890]] },
            { id: 7, name: "Сүхбаатарын гудамж - 7 буудал", lanes: 4, onewayOsm: false, policy: "two_way_lanes", highlighted: false, spilloverLoad: 0.31,
              coords: [[47.9245, 106.9176], [47.9365, 106.9170], [47.9510, 106.9165]] }
        ];

        let osmRoads = JSON.parse(JSON.stringify(SEED_ROADS));
        let crosswalks = [];
        let selectedRoadQuery = "";
        let pinActive = false;
        let routePins = [];
        let pinLayerMarkers = [];
        let vehicles = [];
        let isRunning = true;
        let alarmEnabled = false;
        let audioCtx = null;
        let lastBeepTs = 0;
        let lastFrameTs = performance.now();
        let simElapsedSec = 0;
        let fetchDebounceTimer = null;

        function getZoomScale() {
            const z = map ? map.getZoom() : INIT_ZOOM;
            return Math.max(0.42, Math.min(2.6, Math.pow(1.24, z - 14)));
        }

        function refreshRoadSuggestions() {
            suggestionsList.innerHTML = "";
            const defOpt = document.createElement("option");
            defOpt.value = "Бүх харагдах авто зам";
            suggestionsList.appendChild(defOpt);
            const names = new Set();
            osmRoads.forEach(r => { if (r.name && r.name !== "Бодит авто зам") names.add(r.name); });
            Array.from(names).sort().forEach(nm => {
                const opt = document.createElement("option");
                opt.value = nm;
                suggestionsList.appendChild(opt);
            });
        }
        refreshRoadSuggestions();

        function playSignalBeep() {
            if (!alarmEnabled) return;
            const now = Date.now();
            if (now - lastBeepTs < 2800) return;
            lastBeepTs = now;
            try {
                if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                if (audioCtx.state === "suspended") audioCtx.resume();
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.type = "triangle";
                osc.frequency.setValueAtTime(820, audioCtx.currentTime);
                osc.frequency.setValueAtTime(980, audioCtx.currentTime + 0.12);
                gain.gain.setValueAtTime(0.11, audioCtx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.25);
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.start();
                osc.stop(audioCtx.currentTime + 0.25);
            } catch (e) {}
        }

        // 4, 5, 6 эгнээний тодорхойлолт
        function inferLaneCount(tags) {
            if (tags && tags.lanes) {
                const parsed = parseInt(tags.lanes, 10);
                if (!isNaN(parsed) && parsed >= 2) return Math.min(6, parsed);
            }
            const hw = (tags && tags.highway) || "secondary";
            if (hw === "trunk") return 6;
            if (hw === "primary") return 5;
            if (hw === "secondary") return 4;
            return 2;
        }

        // Дэлгэцэд харагдаж буй БҮХ хэсгийн (төв + захын хороолол) замыг татах
        async function loadRealOsmNetwork() {
            const b = map.getBounds();
            const s = b.getSouth().toFixed(5);
            const w = b.getWest().toFixed(5);
            const n = b.getNorth().toFixed(5);
            const e = b.getEast().toFixed(5);

            statusBadge.textContent = "⏳ Харагдаж буй бүх бүсийн авто зам татаж байна...";
            statusBadge.classList.remove("warn");

            const overpassQuery = `[out:json][timeout:15];
                (
                  way["highway"~"^(trunk|primary|secondary|tertiary)$"](${s},${w},${n},${e});
                  node["highway"~"^(traffic_signals|crossing)$"](${s},${w},${n},${e});
                );
                out geom;`;

            try {
                const res = await fetch("https://overpass-api.de/api/interpreter", {
                    method: "POST",
                    body: "data=" + encodeURIComponent(overpassQuery)
                });
                const json = await res.json();
                const roads = [];
                const signals = [];

                (json.elements || []).forEach(el => {
                    if (el.type === "way" && Array.isArray(el.geometry) && el.geometry.length >= 2) {
                        const rName = (el.tags && (el.tags["name:mn"] || el.tags.name))
                            ? (el.tags["name:mn"] || el.tags.name)
                            : "Бодит авто зам";
                        roads.push({
                            id: el.id,
                            name: rName,
                            lanes: inferLaneCount(el.tags || {}),
                            onewayOsm: !!(el.tags && el.tags.oneway === "yes"),
                            coords: el.geometry.map(pt => [pt.lat, pt.lon]),
                            policy: "two_way_lanes",
                            highlighted: false,
                            spilloverLoad: 0.3
                        });
                    } else if (el.type === "node" && typeof el.lat === "number" && typeof el.lon === "number") {
                        signals.push({
                            id: el.id || signals.length,
                            lat: el.lat,
                            lon: el.lon,
                            kind: (el.tags && el.tags.highway) || "traffic_signals",
                            corridorGroup: Math.abs(Math.round((el.lon - 106.85) * 100)) % 6
                        });
                    }
                });

                if (roads.length > 0) {
                    osmRoads = roads.slice(0, 380);
                    crosswalks = signals.slice(0, 180);
                    refreshRoadSuggestions();
                    applyPoliciesAndSpillover();
                    rebuildAgents();
                    statusBadge.textContent = "🟢 Бүх хэсгийн " + osmRoads.length + " зам | " + crosswalks.length + " ЗХУТ дохио";
                }
            } catch (err) {
                statusBadge.textContent = "🟢 Сүлжээ идэвхтэй (" + osmRoads.length + " зам)";
            }
        }

        function pointSegDist(px, py, x1, y1, x2, y2) {
            const dx = x2 - x1, dy = y2 - y1;
            const l2 = dx * dx + dy * dy;
            let t = l2 === 0 ? 0 : ((px - x1) * dx + (py - y1) * dy) / l2;
            t = Math.max(0, Math.min(1, t));
            return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
        }

        // Урсгал өөрчлөхөд бусад зэрэгцээ/ойролцоох замууд хэрхэн ачаалал авахыг (Spillover) тооцоолох
        function applyPoliciesAndSpillover() {
            const pol = flowPolicySel.value;
            const q = (selectedRoadQuery || "").trim().toLowerCase();
            const pinPx = routePins.map(ll => map.latLngToContainerPoint(ll));
            const totalFleet = Number(vehSlider.value);
            const baseDemandFactor = totalFleet / 450000; // 1.0 = 450,000 машин

            const selectedCenters = [];

            osmRoads.forEach(r => {
                let matched = false;
                if (pinPx.length >= 2) {
                    for (let p = 0; p < pinPx.length - 1; p++) {
                        for (let c = 0; c < r.coords.length; c++) {
                            const cp = map.latLngToContainerPoint(r.coords[c]);
                            if (pointSegDist(cp.x, cp.y, pinPx[p].x, pinPx[p].y, pinPx[p + 1].x, pinPx[p + 1].y) < 28) {
                                matched = true;
                                break;
                            }
                        }
                        if (matched) break;
                    }
                } else if (q && !q.includes("бүх харагдах")) {
                    matched = r.name.toLowerCase().includes(q);
                }

                r.highlighted = matched;
                if (matched) {
                    r.policy = pol;
                    const mid = r.coords[Math.floor(r.coords.length / 2)];
                    selectedCenters.push(map.latLngToContainerPoint(mid));
                } else if (pinPx.length < 2 && (!q || q.includes("бүх харагдах"))) {
                    r.policy = pol;
                } else {
                    r.policy = "two_way_lanes";
                }
            });

            // Бусад замуудын ачаалал авалтыг (Spillover Load: 0.0 .. 1.0) тооцоолох
            const hasRestriction = (pol === "oneway_forward" || pol === "oneway_reverse" || pol === "no_left_turn" || pol === "lane_closed");
            osmRoads.forEach(r => {
                let load = 0.28 * baseDemandFactor;
                if (!r.highlighted && selectedCenters.length > 0 && hasRestriction) {
                    const rMid = map.latLngToContainerPoint(r.coords[Math.floor(r.coords.length / 2)]);
                    let minDist = 9999;
                    selectedCenters.forEach(sc => {
                        const d = Math.hypot(rMid.x - sc.x, rMid.y - sc.y);
                        if (d < minDist) minDist = d;
                    });
                    // Сонгосон гудамжнаас 35px - 240px зайд орших зэрэгцээ/туслах замууд илүү их ачаалал авна
                    if (minDist < 240) {
                        const proximity = 1 - (minDist / 240);
                        const divertBoost = pol === "lane_closed" ? 0.52 : (pol.startsWith("oneway") ? 0.44 : 0.32);
                        load += proximity * divertBoost * baseDemandFactor;
                    }
                } else if (r.highlighted) {
                    load = pol === "lane_closed" ? Math.min(0.98, 0.78 * baseDemandFactor) : Math.max(0.18, 0.34 * baseDemandFactor);
                }
                r.spilloverLoad = Math.max(0.1, Math.min(1.0, load));
            });
        }

        // Ойролцоох залгах замыг олж машин алга болохгүй тасралтгүй шилжих
        function findConnectedNextRoad(currentRoad, endCoord) {
            const endPt = map.latLngToContainerPoint(endCoord);
            const candidates = [];
            for (let i = 0; i < osmRoads.length; i++) {
                const cand = osmRoads[i];
                if (cand.id === currentRoad.id) continue;
                const sPt = map.latLngToContainerPoint(cand.coords[0]);
                const ePt = map.latLngToContainerPoint(cand.coords[cand.coords.length - 1]);
                if (Math.hypot(sPt.x - endPt.x, sPt.y - endPt.y) < 38) {
                    candidates.push({ road: cand, dir: 1 });
                } else if (Math.hypot(ePt.x - endPt.x, ePt.y - endPt.y) < 38) {
                    candidates.push({ road: cand, dir: -1 });
                }
            }
            if (candidates.length > 0) {
                return candidates[Math.floor(Math.random() * candidates.length)];
            }
            return null;
        }

        function rebuildAgents() {
            const totalFleet = Number(vehSlider.value);
            vehTotalLbl.textContent = totalFleet.toLocaleString();
            vehicles = [];
            if (!osmRoads.length) return;

            // 50,000 - 800,000 тээврийн хэрэгслийг 60 FPS жигд ажиллах 70..260 визуал төлөөлөгч рүү буулгана
            const visualCount = Math.round(70 + ((totalFleet - 50000) / 750000) * 190);

            for (let i = 0; i < visualCount; i++) {
                // Харагдаж буй БҮХ замаар жигд тараана (зөвхөн төв хэсэгт бөөгнөрөхгүй)
                const road = osmRoads[i % osmRoads.length];

                const isOneWay = road.onewayOsm || road.policy === "oneway_forward" || road.policy === "oneway_reverse";
                let dir = 1;
                if (road.policy === "oneway_reverse") dir = -1;
                else if (!isOneWay) dir = (i % 2 === 0) ? 1 : -1;

                const lanes = road.lanes || 4;
                const laneSlot = i % lanes;
                const isBus = (i % 9 === 0) && lanes >= 4;

                // Бодит хотын хурд: метр/секундээр (22 - 44 км/ц = 6.1 - 12.2 м/с)
                const baseMps = isBus ? 6.8 : (8.2 + (laneSlot * 0.7) + Math.random() * 1.8);

                vehicles.push({
                    road: road,
                    segIdx: Math.floor(Math.random() * (road.coords.length - 1)),
                    t: Math.random(),
                    dir: dir,
                    laneSlot: laneSlot,
                    lanesTotal: lanes,
                    isBus: isBus,
                    curMps: baseMps,
                    baseMps: baseMps,
                    stopped: false,
                    stopSecAccum: 0
                });
            }
        }

        // Монгол Улсын ЗХУТ-ийн гэрлэн дохионы фазын логик
        function getTmcSignalState(cw, isEW) {
            const mode = signalModeSel.value;
            let cycleLen = 90;
            let ewGreenEnd = 52;
            let yellowLen = 3;

            if (mode === "ub_tmc_peak") {
                cycleLen = 120;
                ewGreenEnd = 78; // Оргил цагт гол замын ногоон гэрлийг уртасгана
            } else if (mode === "ub_tmc_ped") {
                cycleLen = 100;
                ewGreenEnd = 44; // Явган гарц ба зүүн эргэлтийн фаз урт
            }

            const offset = mode === "ub_tmc_greenwave" ? (cw.corridorGroup * 12) : ((cw.id % 5) * 14);
            const tInCycle = (simElapsedSec + offset) % cycleLen;

            if (isEW) {
                if (tInCycle < ewGreenEnd) return "GREEN";
                if (tInCycle < ewGreenEnd + yellowLen) return "YELLOW";
                return "RED";
            } else {
                const nsStart = ewGreenEnd + yellowLen;
                const nsEnd = cycleLen - yellowLen;
                if (tInCycle >= nsStart && tInCycle < nsEnd) return "GREEN";
                if (tInCycle >= nsEnd) return "YELLOW";
                return "RED";
            }
        }

        function drawRoadsAndSignals() {
            const zScale = getZoomScale();

            osmRoads.forEach(r => {
                const is1Way = r.onewayOsm || r.policy === "oneway_forward" || r.policy === "oneway_reverse";
                let strokeColor = "#10b981"; // Чөлөөтэй
                let baseWidth = (r.lanes >= 6 ? 5.6 : (r.lanes >= 4 ? 4.4 : 2.8)) * Math.max(0.7, Math.min(1.8, zScale));
                let alpha = 0.55;

                if (r.highlighted) {
                    strokeColor = "#f97316"; // Сонгосон маршрут (Тод улбар шар)
                    baseWidth *= 1.35;
                    alpha = 0.92;
                } else if (r.spilloverLoad >= 0.65) {
                    strokeColor = "#ef4444"; // Ачаалал их авсан бусад зам (Улаан)
                    alpha = 0.85;
                } else if (r.spilloverLoad >= 0.44) {
                    strokeColor = "#eab308"; // Дунд зэргийн ачаалал авсан зам (Шар)
                    alpha = 0.78;
                } else if (is1Way) {
                    strokeColor = "#06b6d4";
                    alpha = 0.78;
                }

                ctx.save();
                ctx.strokeStyle = strokeColor;
                ctx.globalAlpha = alpha;
                ctx.lineWidth = baseWidth;
                ctx.lineCap = "round";
                ctx.lineJoin = "round";
                ctx.beginPath();
                r.coords.forEach((pt, idx) => {
                    const sp = map.latLngToContainerPoint(pt);
                    if (idx === 0) ctx.moveTo(sp.x, sp.y);
                    else ctx.lineTo(sp.x, sp.y);
                });
                ctx.stroke();

                // 4, 5, 6 эгнээтэй зам дээр эсрэг урсгалын тусгаарлах шар шугам
                if (r.lanes >= 4 && !is1Way && r.coords.length >= 2) {
                    ctx.strokeStyle = "rgba(254, 240, 138, 0.65)";
                    ctx.lineWidth = 1.1;
                    ctx.beginPath();
                    r.coords.forEach((pt, idx) => {
                        const sp = map.latLngToContainerPoint(pt);
                        if (idx === 0) ctx.moveTo(sp.x, sp.y);
                        else ctx.lineTo(sp.x, sp.y);
                    });
                    ctx.stroke();
                }

                // Сонгосон эсвэл 1 чигийн зам дээр чиглэлийн сум
                if ((r.highlighted || is1Way) && r.coords.length >= 2) {
                    const mid = Math.floor((r.coords.length - 1) / 2);
                    const p1 = map.latLngToContainerPoint(r.coords[mid]);
                    const p2 = map.latLngToContainerPoint(r.coords[mid + 1]);
                    let ang = Math.atan2(p2.y - p1.y, p2.x - p1.x);
                    if (r.policy === "oneway_reverse") ang += Math.PI;
                    const arrowS = 5.5 * Math.max(0.7, Math.min(1.6, zScale));
                    ctx.globalAlpha = 0.95;
                    ctx.translate((p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
                    ctx.rotate(ang);
                    ctx.fillStyle = "#fef08a";
                    ctx.beginPath();
                    ctx.moveTo(arrowS, 0); ctx.lineTo(-arrowS * 0.6, -arrowS * 0.6); ctx.lineTo(-arrowS * 0.6, arrowS * 0.6);
                    ctx.closePath(); ctx.fill();
                }
                ctx.restore();
            });

            // ЗХУТ гэрлэн дохионууд
            const sigR = Math.max(2.6, Math.min(7.5, 4.0 * zScale));
            crosswalks.forEach(cw => {
                const pt = map.latLngToContainerPoint([cw.lat, cw.lon]);
                const stateEW = getTmcSignalState(cw, true);
                ctx.save();
                ctx.beginPath();
                ctx.arc(pt.x, pt.y, sigR, 0, Math.PI * 2);
                ctx.fillStyle = stateEW === "GREEN" ? "#22c55e" : (stateEW === "YELLOW" ? "#facc15" : "#ef4444");
                ctx.fill();
                ctx.lineWidth = 1;
                ctx.strokeStyle = "#ffffff";
                ctx.stroke();
                ctx.restore();
            });

            if (routePins.length >= 2) {
                ctx.save();
                ctx.strokeStyle = "#fb923c";
                ctx.lineWidth = 2.5;
                ctx.setLineDash([5, 5]);
                ctx.beginPath();
                routePins.forEach((ll, idx) => {
                    const pt = map.latLngToContainerPoint(ll);
                    if (idx === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                });
                ctx.stroke();
                ctx.restore();
            }
        }

        function computeVehiclePose(v, zScale) {
            const idx = Math.max(0, Math.min(v.road.coords.length - 2, v.segIdx));
            const ll1 = v.road.coords[idx];
            const ll2 = v.road.coords[idx + 1];
            const p1 = map.latLngToContainerPoint(ll1);
            const p2 = map.latLngToContainerPoint(ll2);
            const dx = p2.x - p1.x, dy = p2.y - p1.y;
            const segPxLen = Math.hypot(dx, dy) || 1;
            const segMeters = Math.max(8, map.distance(ll1, ll2));

            let angle = Math.atan2(dy, dx);
            if (v.dir < 0) angle += Math.PI;

            // 4, 5, 6 эгнээний эсрэг урсгалын нарийвчилсан шилжилт
            const perp = angle + Math.PI / 2;
            const isOneWay = v.road.onewayOsm || v.road.policy === "oneway_forward" || v.road.policy === "oneway_reverse";
            const laneGap = 1.95 * Math.max(0.65, Math.min(1.85, zScale));
            let lateralPx = laneGap;

            if (isOneWay) {
                const centered = v.laneSlot - (v.lanesTotal - 1) / 2;
                lateralPx = centered * laneGap;
            } else {
                const half = Math.max(1, Math.floor(v.lanesTotal / 2));
                const sub = (v.laneSlot % half) + 0.65;
                lateralPx = sub * laneGap;
            }

            return {
                x: p1.x + dx * v.t + Math.cos(perp) * lateralPx,
                y: p1.y + dy * v.t + Math.sin(perp) * lateralPx,
                angle: angle,
                segPxLen: segPxLen,
                segMeters: segMeters
            };
        }

        function drawAgent(pose, isBus, stopped, highlighted, zScale) {
            ctx.save();
            ctx.translate(pose.x, pose.y);
            ctx.rotate(pose.angle);

            const scale = Math.max(0.65, Math.min(1.9, zScale));
            const L = (isBus ? 7.6 : 5.0) * scale;
            const W = (isBus ? 2.9 : 2.3) * scale;

            ctx.fillStyle = isBus ? "#f59e0b" : (highlighted ? "#fb923c" : "#38bdf8");
            ctx.fillRect(-L / 2, -W / 2, L, W);

            ctx.fillStyle = "#f8fafc";
            ctx.fillRect(-L * 0.1, -W * 0.28, L * 0.3, W * 0.56);

            if (stopped) {
                ctx.fillStyle = "#ef4444";
                ctx.fillRect(-L / 2 - 0.8 * scale, -W * 0.35, 1.0 * scale, W * 0.7);
            }
            ctx.restore();
        }

        function tickSimulation(nowTs) {
            const dtSec = Math.min(0.05, Math.max(0.008, (nowTs - lastFrameTs) / 1000));
            lastFrameTs = nowTs;
            simElapsedSec += dtSec;

            ctx.clearRect(0, 0, canvas.width, canvas.height);
            const zScale = getZoomScale();
            drawRoadsAndSignals();
            if (!vehicles.length) return;

            const poses = vehicles.map(v => computeVehiclePose(v, zScale));
            let speedSumMps = 0;
            let stoppedCount = 0;
            let totalStopSec = 0;

            for (let i = 0; i < vehicles.length; i++) {
                const v = vehicles[i];
                const p = poses[i];
                const pol = v.road.policy;
                let blocked = false;

                // 1. Урд машинтай зай барих
                for (let j = 0; j < vehicles.length; j++) {
                    if (i === j) continue;
                    const o = vehicles[j];
                    if (v.road.id === o.road.id && v.dir === o.dir && v.laneSlot === o.laneSlot) {
                        const op = poses[j];
                        const dx = op.x - p.x, dy = op.y - p.y;
                        const dist = Math.hypot(dx, dy);
                        const fwd = dx * Math.cos(p.angle) + dy * Math.sin(p.angle);
                        const minGap = (v.isBus ? 10.5 : 8.0) * Math.max(0.7, Math.min(1.6, zScale));
                        if (fwd > 0 && dist < minGap) {
                            blocked = true;
                            break;
                        }
                    }
                }

                // 2. ЗХУТ-ийн гэрлэн дохио ба гарц шалгах
                if (!blocked) {
                    const isEW = Math.abs(Math.cos(p.angle)) > Math.abs(Math.sin(p.angle));
                    for (let k = 0; k < crosswalks.length; k++) {
                        const cw = crosswalks[k];
                        const cp = map.latLngToContainerPoint([cw.lat, cw.lon]);
                        const dist = Math.hypot(cp.x - p.x, cp.y - p.y);
                        const fwd = (cp.x - p.x) * Math.cos(p.angle) + (cp.y - p.y) * Math.sin(p.angle);
                        if (fwd > 2 && dist < 13 * Math.max(0.8, Math.min(1.5, zScale))) {
                            const sigState = getTmcSignalState(cw, isEW);
                            if (sigState === "RED" || sigState === "YELLOW") {
                                blocked = true;
                                break;
                            }
                        }
                    }
                }

                // 3. Бусад замын ачаалал (spilloverLoad) болон хаагдсан эгнээний нөлөө
                if (!blocked && pol === "lane_closed" && v.t > 0.35 && v.t < 0.65 && v.laneSlot === 0) {
                    blocked = true;
                }

                const loadSlowdown = Math.max(0.45, 1.15 - v.road.spilloverLoad * 0.65);
                const laneBonus = v.lanesTotal >= 6 ? 1.15 : (v.lanesTotal >= 4 ? 1.08 : 1.0);
                let polMult = 1.0;
                if (pol.startsWith("oneway")) polMult = 1.24;
                else if (pol === "no_left_turn") polMult = 1.14;
                else if (pol === "lane_closed") polMult = 0.65;

                if (blocked) {
                    v.curMps = Math.max(0, v.curMps - 4.5 * dtSec);
                    v.stopped = true;
                    v.stopSecAccum += dtSec;
                    stoppedCount++;
                } else {
                    const targetMps = v.baseMps * loadSlowdown * laneBonus * polMult;
                    v.curMps = Math.min(targetMps, v.curMps + 2.8 * dtSec);
                    v.stopped = false;
                }

                totalStopSec += v.stopSecAccum;

                // Бодит метр/секундээр шилжих тул хэт хурдан үсрэхгүй
                const dtProgress = (v.curMps * dtSec) / p.segMeters;
                v.t += dtProgress * v.dir;

                // Замын төгсгөлд очоод АЛГА БОЛОХГҮЙ: залгах зам руу шилжих эсвэл эсрэг урсгалаар буцаж эргэнэ
                if (v.t >= 1) {
                    const endCoord = v.road.coords[v.road.coords.length - 1];
                    const nextConn = findConnectedNextRoad(v.road, endCoord);
                    if (nextConn) {
                        v.road = nextConn.road;
                        v.dir = nextConn.dir;
                        v.segIdx = v.dir > 0 ? 0 : (v.road.coords.length - 2);
                        v.t = v.dir > 0 ? 0.01 : 0.99;
                        v.laneSlot = v.laneSlot % (v.road.lanes || 2);
                        v.lanesTotal = v.road.lanes || 2;
                    } else {
                        v.segIdx++;
                        if (v.segIdx >= v.road.coords.length - 1) {
                            // Мухар үзүүрт хүрвэл U-turn хийж эсрэг чиглэлд орно (алга болохгүй)
                            v.dir = -1;
                            v.segIdx = v.road.coords.length - 2;
                            v.t = 0.98;
                        } else {
                            v.t = 0.01;
                        }
                    }
                } else if (v.t <= 0) {
                    const startCoord = v.road.coords[0];
                    const prevConn = findConnectedNextRoad(v.road, startCoord);
                    if (prevConn) {
                        v.road = prevConn.road;
                        v.dir = prevConn.dir;
                        v.segIdx = v.dir > 0 ? 0 : (v.road.coords.length - 2);
                        v.t = v.dir > 0 ? 0.01 : 0.99;
                        v.laneSlot = v.laneSlot % (v.road.lanes || 2);
                        v.lanesTotal = v.road.lanes || 2;
                    } else {
                        v.segIdx--;
                        if (v.segIdx < 0) {
                            v.dir = 1;
                            v.segIdx = 0;
                            v.t = 0.02;
                        } else {
                            v.t = 0.99;
                        }
                    }
                }

                speedSumMps += v.curMps;
                drawAgent(p, v.isBus, v.stopped, v.road.highlighted, zScale);
            }

            // 4. Доод самбарын тооцоолол
            const BASE_SPEED = 25.0;
            const BASE_STOP_SEC = 16.0;
            const BASE_RISK = 52;

            const avgKmh = Math.max(5.5, Math.min(54.0, (speedSumMps / vehicles.length) * 3.6));
            const speedDelta = avgKmh - BASE_SPEED;

            const totalFleet = Number(vehSlider.value);
            const fleetFactor = totalFleet / 450000;
            const congestPct = Math.min(96, Math.round(((stoppedCount / vehicles.length) * 65 + fleetFactor * 28)));
            const avgStopSec = Math.max(3.0, Math.min(110.0, (totalStopSec / vehicles.length) + fleetFactor * 8.0));
            const stopDelta = avgStopSec - BASE_STOP_SEC;

            // Бусад замууд хэр ачаалал авсныг тооцоолох
            const overloadedOtherRoads = osmRoads.filter(r => !r.highlighted && r.spilloverLoad >= 0.58).length;
            const mediumOtherRoads = osmRoads.filter(r => !r.highlighted && r.spilloverLoad >= 0.42 && r.spilloverLoad < 0.58).length;

            const activePol = flowPolicySel.value;
            let riskIdx = BASE_RISK + (fleetFactor - 1.0) * 18 + (congestPct - 35) * 0.35 + overloadedOtherRoads * 0.25;
            if (activePol.startsWith("oneway")) riskIdx -= 11;
            if (activePol === "no_left_turn") riskIdx -= 8;
            if (activePol === "lane_closed") riskIdx += 16;
            if (signalModeSel.value === "ub_tmc_greenwave") riskIdx -= 6;
            riskIdx = Math.max(12, Math.min(100, Math.round(riskIdx)));
            const riskDelta = riskIdx - BASE_RISK;

            const spEl = document.getElementById("outSpeed");
            const sdEl = document.getElementById("outSpeedDiff");
            spEl.textContent = avgKmh.toFixed(1) + " км/ц";
            if (speedDelta > 0.5) {
                spEl.style.color = "#34d399";
                sdEl.textContent = "▲ +" + speedDelta.toFixed(1) + " км/ц нэмэгдсэн";
                sdEl.className = "k-sub pos";
            } else if (speedDelta < -0.5) {
                spEl.style.color = "#f87171";
                sdEl.textContent = "▼ " + speedDelta.toFixed(1) + " км/ц хасагдсан";
                sdEl.className = "k-sub neg";
            } else {
                spEl.style.color = "#38bdf8";
                sdEl.textContent = "● Суурь хурд: 25.0 км/ц";
                sdEl.className = "k-sub neu";
            }

            const stEl = document.getElementById("outStopTime");
            const stdEl = document.getElementById("outStopDiff");
            stEl.textContent = avgStopSec.toFixed(1) + " сек";
            stEl.style.color = avgStopSec > 28 ? "#f87171" : (avgStopSec < 12 ? "#34d399" : "#fbbf24");
            stdEl.textContent = (stopDelta >= 0 ? "+" : "") + stopDelta.toFixed(1) + "с | Түгжрэл: " + congestPct + "%";
            stdEl.className = "k-sub " + (stopDelta < -1.5 ? "pos" : (stopDelta > 2.5 ? "neg" : "neu"));

            const rkEl = document.getElementById("outRisk");
            const rkdEl = document.getElementById("outRiskDiff");
            const rkLbl = riskIdx >= 70 ? "ИХ ЭРСДЭЛ" : (riskIdx <= 42 ? "БАГА ЭРСДЭЛ" : "ДУНД");
            rkEl.textContent = rkLbl + " (" + riskIdx + ")";
            if (riskDelta < -3) {
                rkEl.style.color = "#34d399";
                rkdEl.textContent = "▼ Эрсдэл " + Math.abs(riskDelta) + " нэгжээр БАГАССАН";
                rkdEl.className = "k-sub pos";
            } else if (riskDelta > 3) {
                rkEl.style.color = "#f87171";
                rkdEl.textContent = "▲ Эрсдэл +" + riskDelta + " нэгжээр ИХЭССЭН";
                rkdEl.className = "k-sub neg";
            } else {
                rkEl.style.color = "#38bdf8";
                rkdEl.textContent = "● Эрсдэл хэвийн түвшинд";
                rkdEl.className = "k-sub neu";
            }

            const spillEl = document.getElementById("outSpillover");
            const confEl = document.getElementById("outConflict");
            if (overloadedOtherRoads > 0) {
                spillEl.textContent = overloadedOtherRoads + " зам улайсан";
                spillEl.style.color = "#f87171";
                confEl.textContent = "Шар ачаалал: " + mediumOtherRoads + " зам";
                confEl.className = "k-sub neg";
            } else if (mediumOtherRoads > 0) {
                spillEl.textContent = mediumOtherRoads + " зам шарласан";
                spillEl.style.color = "#fbbf24";
                confEl.textContent = "Урсгал хуваарилагдаж байна";
                confEl.className = "k-sub neu";
            } else {
                spillEl.textContent = "Жигд тархсан";
                spillEl.style.color = "#34d399";
                confEl.textContent = "Нэвтрүүлэлт: " + Math.round(avgKmh * (totalFleet / 1000)).toLocaleString() + " т/ц";
                confEl.className = "k-sub pos";
            }

            if (congestPct >= 58 || riskIdx >= 74) {
                statusBadge.textContent = "🚨 АНХААР: Түгжрэл (" + congestPct + "%) | Улайсан зам: " + overloadedOtherRoads;
                statusBadge.classList.add("warn");
                mapFrame.classList.add("alert-state");
                playSignalBeep();
            } else {
                statusBadge.textContent = "🟢 " + osmRoads.length + " зам | ЗХУТ горим идэвхтэй";
                statusBadge.classList.remove("warn");
                mapFrame.classList.remove("alert-state");
            }
        }

        // Газрын зураг чирэх/зүүм хийх үед тухайн шинэ хэсгийн (захын дүүрэг/хороолол) замыг автоматаар татна
        map.on("moveend", function() {
            clearTimeout(fetchDebounceTimer);
            fetchDebounceTimer = setTimeout(loadRealOsmNetwork, 650);
        });

        map.on("click", function(e) {
            if (!pinActive) return;
            routePins.push(e.latlng);
            const idx = routePins.length;
            const mk = L.circleMarker(e.latlng, {
                radius: 6, color: "#fff", weight: 2, fillColor: "#ea580c", fillOpacity: 1
            }).addTo(map);
            mk.bindTooltip("Цэг #" + idx, { permanent: true, direction: "top", offset: [0, -6] });
            pinLayerMarkers.push(mk);
            pinBtn.textContent = "📍 Олон цэг холбох (" + idx + ")";
            if (idx >= 2) {
                pinTipBox.textContent = "✅ " + idx + " цэг холбогдлоо! Урсгал өөрчлөхөд бусад замуудын ачаалал шинэчлэгдэнэ.";
                applyPoliciesAndSpillover();
                rebuildAgents();
            }
        });

        pinBtn.addEventListener("click", function() {
            pinActive = !pinActive;
            this.classList.toggle("pin-active", pinActive);
            pinTipBox.textContent = pinActive ? "🖱️ Зам дагуу 4–5+ цэг товшино уу..." : "💡 Цэг хатгах горим түр зогслоо.";
        });

        document.getElementById("btnWipePins").addEventListener("click", function() {
            routePins = [];
            pinLayerMarkers.forEach(m => map.removeLayer(m));
            pinLayerMarkers = [];
            pinBtn.textContent = "📍 Олон цэг холбох (0)";
            pinTipBox.textContent = "💡 Зураг дээр 4–5+ цэг холбоод чиглэл өөрчлөхөд бусад замуудын ачаалал (Шар/Улаан) хэрхэн өсөхийг харна";
            applyPoliciesAndSpillover();
            rebuildAgents();
        });

        filterInput.addEventListener("change", function() {
            selectedRoadQuery = this.value;
            applyPoliciesAndSpillover();
            const hi = osmRoads.filter(r => r.highlighted);
            if (hi.length > 0) {
                map.fitBounds(L.latLngBounds(hi.flatMap(r => r.coords)), { padding: [50, 50], maxZoom: 16 });
            }
            rebuildAgents();
        });

        flowPolicySel.addEventListener("change", () => { applyPoliciesAndSpillover(); rebuildAgents(); });
        signalModeSel.addEventListener("change", rebuildAgents);

        function updateFleetSize(val) {
            const c = Math.max(50000, Math.min(800000, Number(val)));
            vehSlider.value = c;
            vehTotalLbl.textContent = c.toLocaleString();
            applyPoliciesAndSpillover();
            rebuildAgents();
        }

        document.getElementById("btnDec50k").addEventListener("click", () => updateFleetSize(Number(vehSlider.value) - 50000));
        document.getElementById("btnInc50k").addEventListener("click", () => updateFleetSize(Number(vehSlider.value) + 50000));
        vehSlider.addEventListener("input", () => updateFleetSize(vehSlider.value));

        document.getElementById("btnPause").addEventListener("click", function() {
            isRunning = !isRunning;
            if (isRunning) lastFrameTs = performance.now();
            this.textContent = isRunning ? "⏸ Зогсоох" : "▶️ Үргэлжлүүлэх";
        });

        alarmBtn.addEventListener("click", function() {
            alarmEnabled = !alarmEnabled;
            this.textContent = alarmEnabled ? "🔊 Сигнаал: Асаалттай" : "🔇 Сигнаал";
            this.className = alarmEnabled ? "sig-on" : "sig-off";
            if (alarmEnabled) playSignalBeep();
        });

        document.getElementById("btnFetchRoads").addEventListener("click", loadRealOsmNetwork);

        function renderLoop(nowTs) {
            if (isRunning) tickSimulation(nowTs);
            requestAnimationFrame(renderLoop);
        }

        applyPoliciesAndSpillover();
        rebuildAgents();
        loadRealOsmNetwork();
        requestAnimationFrame(renderLoop);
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
    components.html(final_html, height=645)


def _render_weather_and_live_traffic(ub_acc_count: int = 0):
    with st.expander("🌤️ Цаг агаарын аюултай үзэгдлийн сэрэмжлүүлэг & 🚦 УБ замын хөдөлгөөний микро симуляц", expanded=True):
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

        a_col1, a_col2 = st.columns(2)
        with a_col1:
            if now_danger:
                st.error("🚨 **Одоо цас/хур тунадас, шуургатай аюултай бүсүүд:** " + " • ".join(now_danger[:8]))
            else:
                st.success("✅ **Одоогийн байдлаар:** Улс даяар цасан шуурга, хүчтэй хур тунадас бүртгэгдээгүй байна.")
        with a_col2:
            if future_danger:
                st.warning("⚠️ **Ойрын өдрүүдэд цас орох / халтиргаа үүсэх бүсүүд:** " + " • ".join(future_danger[:8]))
            else:
                st.info("📅 **Ойрын 5 хоногт:** Их хэмжээний цас, шуурганы аюултай үзэгдэл хүлээгдэхгүй байна.")

        w_col, t_col = st.columns([0.85, 1.45])

        with w_col:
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

        with t_col:
            ub_area = st.selectbox("УБ замын хөдөлгөөний туршилтын бүс:", list(UB_DISTRICTS_COORDS.keys()), key="ub_traffic_zone")
            _render_ub_micro_traffic_sim(ub_area, ub_acc_count=ub_acc_count)
            st.caption("🚗 4–5+ цэг холбож урсгал өөрчлөхөд бусад замууд хэрхэн улайж/шарлаж ачаалал авахыг бодитоор харна.")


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
        st.info("ℹ️ Excel дата файл (`shaltgaan.xlsx` эсвэл `10_sar_nas_baralt.xlsx`) олдсонгүй ч цаг агаар болон Улаанбаатар хотын замын микро симуляц бэлэн ажиллаж байна.")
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
