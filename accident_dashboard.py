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
    "Улаанбаатар (Төв хэсэг - Баруун/Зүүн 4 зам)": (47.9182, 106.9176, 14),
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
        return "⚠️ `GEMINI_API_KEY` тохируулаагүй байна."
    if genai is None:
        return "⚠️ `google-genai` сан суугаагүй байна."

    client = genai.Client(api_key=api_key)
    for model_name in ["gemini-3.5-flash-lite", "gemini-3.8-flash"]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"system_instruction": system_instruction, "temperature": 0.35},
            )
            if resp and getattr(resp, "text", None):
                return resp.text.strip()
        except Exception:
            continue
    return "⚠️ Gemini AI-тай холбогдоход түр саатлаа."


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
    c_lat, c_lon, c_zoom = UB_DISTRICTS_COORDS.get(ub_area, (47.9182, 106.9176, 14))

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
                height: 390px;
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
                background: rgba(15, 23, 42, 0.88);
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
                <label>🔍 Бодит гудамж зам хайх / сонгох</label>
                <input id="roadFilterInput" list="osmRoadSuggestions" type="text" placeholder="Энхтайван, Бага тойруу, Нарны..." value="Бүх харагдах авто зам" />
                <datalist id="osmRoadSuggestions"></datalist>
            </div>
            <div class="ctrl-box">
                <label>🔀 Урсгал чиглэл & эргэлтийн горим</label>
                <select id="flowPolicySelect">
                    <option value="two_way_lanes">Эсрэг чиглэл + эгнээний урсгал</option>
                    <option value="oneway_forward">1 чигийн урсгал (Чиглэл A → B)</option>
                    <option value="oneway_reverse">1 чигийн урсгал (Эсрэг B → A)</option>
                    <option value="no_left_turn">Зүүн эргэлт хориглох</option>
                    <option value="lane_closed">Гарц/эгнээ хаах / саатал</option>
                </select>
            </div>
            <div class="ctrl-box">
                <label>🚗 Машины тоо: <span id="vehTotalLbl">100</span></label>
                <input id="vehTotalSlider" type="range" min="20" max="240" step="5" value="100" />
            </div>
            <div class="ctrl-box">
                <label>🚦 Гэрлэн дохио / гарцын горим</label>
                <select id="signalModeSelect">
                    <option value="adaptive">Ухаалаг гэрлэн дохио + гарц</option>
                    <option value="ped_heavy">Явган гарц ачаалалтай (удаан зогсолт)</option>
                    <option value="green_wave">Ногоон долгион (хурдан нэвтрэлт)</option>
                </select>
            </div>
        </div>

        <div class="toolbar">
            <div class="btn-group">
                <button id="btnMultiPin" class="sec">📍 Олон цэг холбох (0)</button>
                <button id="btnWipePins" class="sec">✖ Цэг цэвэрлэх</button>
                <button id="btnDec15" class="sec">➖ 15</button>
                <button id="btnInc15" class="sec">➕ 15</button>
                <button id="btnPause">⏸ Зогсоох</button>
                <button id="btnAlarm" class="sig-off">🔇 Сигнаал</button>
                <button id="btnFetchRoads" class="sec">🔄 Зам татах</button>
            </div>
            <div style="color:#38bdf8;">
                Бүс: <b>__AREA__</b> | УБ осол: <b>__ACC_COUNT__</b>
            </div>
        </div>

        <div id="mapFrame">
            <div id="osmMapDiv"></div>
            <canvas id="trafficCanvas"></canvas>
            <div id="pinTipBox" class="pin-tip">💡 "Олон цэг холбох" товч дараад газрын зураг дээр 4–5+ цэг товшино уу</div>
            <div id="topStatusBadge" class="top-badge">⏳ Бодит авто зам татаж байна...</div>
            <div class="legend-box">
                <span style="color:#f97316; font-weight:700;">━</span> Сонгосон зам &nbsp;|&nbsp;
                <span style="color:#10b981; font-weight:700;">━</span> 1 чиг &nbsp;|&nbsp;
                <span style="color:#2563eb; font-weight:700;">━</span> 2–4+ эгнээ &nbsp;|&nbsp;
                🚦 Гэрлэн дохио & гарц
            </div>
        </div>

        <div class="kpi-panel">
            <div class="kpi-box">
                <div class="k-lbl">Дундаж хурд</div>
                <div id="outSpeed" class="k-val" style="color:#34d399;">25.0 км/ц</div>
                <div id="outSpeedDiff" class="k-sub neu">Суурь хурд: 25.0 км/ц</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Дохио/гарц дээр зогсох хугацаа</div>
                <div id="outStopTime" class="k-val" style="color:#fbbf24;">14.0 сек</div>
                <div id="outStopDiff" class="k-sub neu">Түгжрэл: 0% | Зогссон: 0</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Ослын эрсдэлийн индекс</div>
                <div id="outRisk" class="k-val" style="color:#38bdf8;">ДУНД (50)</div>
                <div id="outRiskDiff" class="k-sub neu">Хэвийн түвшин</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Эгнээний урсгал & Зөрчил</div>
                <div id="outThroughput" class="k-val" style="color:#c084fc;">-- т/ц</div>
                <div id="outConflict" class="k-sub neu">Огтлолцол хэвийн</div>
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

        let osmRoads = [];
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
        let simTick = 0;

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

        function inferLaneCount(tags) {
            if (tags && tags.lanes) {
                const parsed = parseInt(tags.lanes, 10);
                if (!isNaN(parsed) && parsed >= 2) return Math.min(6, parsed);
            }
            const hw = (tags && tags.highway) || "secondary";
            if (hw === "trunk" || hw === "primary") return 4;
            if (hw === "secondary") return 3;
            return 2;
        }

        async function loadRealOsmNetwork() {
            const b = map.getBounds();
            const s = b.getSouth().toFixed(5);
            const w = b.getWest().toFixed(5);
            const n = b.getNorth().toFixed(5);
            const e = b.getEast().toFixed(5);

            statusBadge.textContent = "⏳ Бодит авто зам & гарц татаж байна...";
            statusBadge.classList.remove("warn");

            const overpassQuery = `[out:json][timeout:14];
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
                const namesSet = new Set();

                (json.elements || []).forEach(el => {
                    if (el.type === "way" && Array.isArray(el.geometry) && el.geometry.length >= 2) {
                        const rName = (el.tags && (el.tags["name:mn"] || el.tags.name))
                            ? (el.tags["name:mn"] || el.tags.name)
                            : "Бодит авто зам";
                        if (rName !== "Бодит авто зам") namesSet.add(rName);
                        roads.push({
                            id: el.id,
                            name: rName,
                            lanes: inferLaneCount(el.tags || {}),
                            onewayOsm: !!(el.tags && el.tags.oneway === "yes"),
                            coords: el.geometry.map(pt => [pt.lat, pt.lon]),
                            policy: "two_way_lanes",
                            highlighted: false
                        });
                    } else if (el.type === "node" && typeof el.lat === "number" && typeof el.lon === "number") {
                        signals.push({
                            id: el.id || signals.length,
                            lat: el.lat,
                            lon: el.lon,
                            kind: (el.tags && el.tags.highway) || "traffic_signals",
                            phaseOffset: ((el.id || signals.length) % 10) * 0.65
                        });
                    }
                });

                if (roads.length > 0) {
                    osmRoads = roads.slice(0, 260);
                    crosswalks = signals.slice(0, 140);

                    suggestionsList.innerHTML = "";
                    const defOpt = document.createElement("option");
                    defOpt.value = "Бүх харагдах авто зам";
                    suggestionsList.appendChild(defOpt);
                    Array.from(namesSet).sort().forEach(nm => {
                        const opt = document.createElement("option");
                        opt.value = nm;
                        suggestionsList.appendChild(opt);
                    });

                    applyPolicies();
                    rebuildAgents();
                    statusBadge.textContent = "🟢 " + osmRoads.length + " бодит зам | " + crosswalks.length + " гарц/дохио";
                } else {
                    statusBadge.textContent = "⚠️ Энэ харагдах хүрээнд авто зам олдсонгүй (Зоомыг өөрчилнө үү)";
                }
            } catch (err) {
                statusBadge.textContent = "⚠️ OSM сервер түр саатлаа — 'Зам татах' товч дарна уу";
            }
        }

        function pointSegDist(px, py, x1, y1, x2, y2) {
            const dx = x2 - x1, dy = y2 - y1;
            const l2 = dx * dx + dy * dy;
            let t = l2 === 0 ? 0 : ((px - x1) * dx + (py - y1) * dy) / l2;
            t = Math.max(0, Math.min(1, t));
            return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
        }

        function applyPolicies() {
            const pol = flowPolicySel.value;
            const q = (selectedRoadQuery || "").trim().toLowerCase();
            const pinPx = routePins.map(ll => map.latLngToContainerPoint(ll));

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
                } else if (pinPx.length < 2 && (!q || q.includes("бүх харагдах"))) {
                    r.policy = pol;
                } else {
                    r.policy = "two_way_lanes";
                }
            });
        }

        function rebuildAgents() {
            const count = Number(vehSlider.value);
            vehTotalLbl.textContent = count;
            vehicles = [];
            if (!osmRoads.length) return;

            const hiRoads = osmRoads.filter(r => r.highlighted);
            const pool = hiRoads.length > 0 ? hiRoads : osmRoads;

            for (let i = 0; i < count; i++) {
                const road = (hiRoads.length > 0 && i % 2 === 0)
                    ? hiRoads[i % hiRoads.length]
                    : pool[i % pool.length];

                const isOneWay = road.onewayOsm || road.policy === "oneway_forward" || road.policy === "oneway_reverse";
                let dir = 1;
                if (road.policy === "oneway_reverse") {
                    dir = -1;
                } else if (!isOneWay) {
                    dir = (i % 2 === 0) ? 1 : -1;
                }

                const lanes = road.lanes || 2;
                const laneSlot = i % lanes;
                const isBus = (i % 9 === 0) && lanes >= 3;
                const spd = isBus ? 0.42 : (0.56 + (laneSlot * 0.06) + Math.random() * 0.14);

                vehicles.push({
                    road: road,
                    segIdx: Math.floor(Math.random() * (road.coords.length - 1)),
                    t: Math.random(),
                    dir: dir,
                    laneSlot: laneSlot,
                    lanesTotal: lanes,
                    isBus: isBus,
                    vSpeed: spd,
                    maxVSpeed: spd,
                    stopped: false,
                    stopSecAccum: 0
                });
            }
        }

        function drawRealRoadsAndSignals() {
            osmRoads.forEach(r => {
                const is1Way = r.onewayOsm || r.policy === "oneway_forward" || r.policy === "oneway_reverse";
                let strokeColor = "#2563eb";
                let baseWidth = r.lanes >= 4 ? 4.5 : (r.lanes === 3 ? 3.5 : 2.6);
                let alpha = 0.45;

                if (r.highlighted) {
                    strokeColor = "#f97316";
                    baseWidth = 6.5;
                    alpha = 0.90;
                } else if (is1Way) {
                    strokeColor = "#10b981";
                    baseWidth = 4.2;
                    alpha = 0.78;
                } else if (r.policy === "lane_closed") {
                    strokeColor = "#ef4444";
                    baseWidth = 4.2;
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

                if (r.lanes >= 4 && r.coords.length >= 2) {
                    ctx.strokeStyle = "rgba(254, 240, 138, 0.45)";
                    ctx.lineWidth = 1;
                    ctx.setLineDash([4, 5]);
                    ctx.beginPath();
                    r.coords.forEach((pt, idx) => {
                        const sp = map.latLngToContainerPoint(pt);
                        if (idx === 0) ctx.moveTo(sp.x, sp.y);
                        else ctx.lineTo(sp.x, sp.y);
                    });
                    ctx.stroke();
                    ctx.setLineDash([]);
                }

                if ((r.highlighted || is1Way) && r.coords.length >= 2) {
                    const mid = Math.floor((r.coords.length - 1) / 2);
                    const p1 = map.latLngToContainerPoint(r.coords[mid]);
                    const p2 = map.latLngToContainerPoint(r.coords[mid + 1]);
                    let ang = Math.atan2(p2.y - p1.y, p2.x - p1.x);
                    if (r.policy === "oneway_reverse") ang += Math.PI;
                    ctx.globalAlpha = 0.95;
                    ctx.translate((p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
                    ctx.rotate(ang);
                    ctx.fillStyle = "#fef08a";
                    ctx.beginPath();
                    ctx.moveTo(6, 0); ctx.lineTo(-3.5, -3.5); ctx.lineTo(-3.5, 3.5);
                    ctx.closePath(); ctx.fill();
                }
                ctx.restore();
            });

            const sigMode = signalModeSel.value;
            crosswalks.forEach(cw => {
                const pt = map.latLngToContainerPoint([cw.lat, cw.lon]);
                const cycle = Math.sin(simTick * 0.03 + cw.phaseOffset);
                const isRed = sigMode === "green_wave" ? (cycle < -0.75) : (cycle < 0.05);

                ctx.save();
                ctx.beginPath();
                ctx.arc(pt.x, pt.y, cw.kind === "traffic_signals" ? 4.5 : 3.2, 0, Math.PI * 2);
                ctx.fillStyle = isRed ? "#ef4444" : "#22c55e";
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

        function computeVehiclePose(v) {
            const idx = Math.max(0, Math.min(v.road.coords.length - 2, v.segIdx));
            const p1 = map.latLngToContainerPoint(v.road.coords[idx]);
            const p2 = map.latLngToContainerPoint(v.road.coords[idx + 1]);
            const dx = p2.x - p1.x, dy = p2.y - p1.y;
            const segLen = Math.hypot(dx, dy) || 1;
            let angle = Math.atan2(dy, dx);
            if (v.dir < 0) angle += Math.PI;

            const perp = angle + Math.PI / 2;
            const isOneWay = v.road.onewayOsm || v.road.policy === "oneway_forward" || v.road.policy === "oneway_reverse";
            let lateralPx = 2.0;
            if (isOneWay) {
                const centeredSlot = v.laneSlot - (v.lanesTotal - 1) / 2;
                lateralPx = centeredSlot * 2.3;
            } else {
                const halfLanes = Math.max(1, Math.floor(v.lanesTotal / 2));
                const subSlot = (v.laneSlot % halfLanes) + 0.5;
                lateralPx = subSlot * 2.2;
            }

            return {
                x: p1.x + dx * v.t + Math.cos(perp) * lateralPx,
                y: p1.y + dy * v.t + Math.sin(perp) * lateralPx,
                angle: angle,
                segLen: segLen
            };
        }

        function drawAgent(pose, isBus, stopped, highlighted) {
            ctx.save();
            ctx.translate(pose.x, pose.y);
            ctx.rotate(pose.angle);
            const L = isBus ? 7.8 : 5.2;
            const W = isBus ? 3.0 : 2.4;

            ctx.fillStyle = isBus ? "#f59e0b" : (highlighted ? "#fb923c" : "#0ea5e9");
            ctx.fillRect(-L / 2, -W / 2, L, W);

            ctx.fillStyle = "#f8fafc";
            ctx.fillRect(-L * 0.1, -W * 0.28, L * 0.3, W * 0.56);

            if (stopped) {
                ctx.fillStyle = "#ef4444";
                ctx.fillRect(-L / 2 - 0.8, -W * 0.35, 1.0, W * 0.7);
            }
            ctx.restore();
        }

        function tickSimulation() {
            simTick++;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            drawRealRoadsAndSignals();
            if (!vehicles.length) return;

            const sigMode = signalModeSel.value;
            const poses = vehicles.map(v => computeVehiclePose(v));
            let speedSum = 0;
            let stoppedCount = 0;
            let totalStopSec = 0;

            for (let i = 0; i < vehicles.length; i++) {
                const v = vehicles[i];
                const p = poses[i];
                const pol = v.road.policy;
                let blocked = false;

                for (let j = 0; j < vehicles.length; j++) {
                    if (i === j) continue;
                    const o = vehicles[j];
                    if (v.road.id === o.road.id && v.dir === o.dir && v.laneSlot === o.laneSlot) {
                        const op = poses[j];
                        const dx = op.x - p.x, dy = op.y - p.y;
                        const dist = Math.hypot(dx, dy);
                        const fwd = dx * Math.cos(p.angle) + dy * Math.sin(p.angle);
                        if (fwd > 0 && dist < (v.isBus ? 11.0 : 8.5)) {
                            blocked = true;
                            break;
                        }
                    }
                }

                if (!blocked) {
                    for (let k = 0; k < crosswalks.length; k++) {
                        const cw = crosswalks[k];
                        const cp = map.latLngToContainerPoint([cw.lat, cw.lon]);
                        const dist = Math.hypot(cp.x - p.x, cp.y - p.y);
                        const fwd = (cp.x - p.x) * Math.cos(p.angle) + (cp.y - p.y) * Math.sin(p.angle);
                        if (fwd > 2 && dist < 13) {
                            const wave = Math.sin(simTick * 0.03 + cw.phaseOffset);
                            const redLight = sigMode === "green_wave"
                                ? (wave < -0.82)
                                : (sigMode === "ped_heavy" ? (wave < 0.35) : (wave < 0.05));
                            if (redLight && ((cw.id + i) % 2 === 0)) {
                                blocked = true;
                                break;
                            }
                        }
                    }
                }

                if (!blocked && pol === "lane_closed" && v.t > 0.35 && v.t < 0.65 && v.laneSlot === 0) {
                    blocked = (simTick % 3 !== 0);
                }

                const laneBonus = v.lanesTotal >= 4 ? 1.12 : (v.lanesTotal === 3 ? 1.05 : 1.0);
                let polMult = 1.0;
                if (pol.startsWith("oneway")) polMult = 1.24;
                else if (pol === "no_left_turn") polMult = 1.15;
                else if (pol === "lane_closed") polMult = 0.68;

                if (blocked) {
                    v.vSpeed = Math.max(0, v.vSpeed - 0.08);
                    v.stopped = true;
                    v.stopSecAccum += 0.06;
                    stoppedCount++;
                } else {
                    const targetSpd = v.maxVSpeed * laneBonus * polMult;
                    v.vSpeed = Math.min(targetSpd, v.vSpeed + 0.03);
                    v.stopped = false;
                }

                totalStopSec += v.stopSecAccum;
                v.t += (v.vSpeed / Math.max(12, p.segLen)) * v.dir;

                if (v.t >= 1) {
                    v.t = 0;
                    v.segIdx++;
                    if (v.segIdx >= v.road.coords.length - 1) v.segIdx = 0;
                } else if (v.t <= 0) {
                    v.t = 1;
                    v.segIdx--;
                    if (v.segIdx < 0) v.segIdx = v.road.coords.length - 2;
                }

                speedSum += v.vSpeed;
                drawAgent(p, v.isBus, v.stopped, v.road.highlighted);
            }

            const BASE_SPEED = 25.0;
            const BASE_STOP_SEC = 14.0;
            const BASE_RISK = 52;

            const avgSpeedKmh = Math.max(6.0, Math.min(55.0, ((speedSum / vehicles.length) / 0.58) * BASE_SPEED));
            const speedDelta = avgSpeedKmh - BASE_SPEED;

            const congestPct = Math.min(95, Math.round((stoppedCount / vehicles.length) * 100));
            const avgStopSec = Math.max(2.0, Math.min(95.0, (totalStopSec / vehicles.length) * (sigMode === "ped_heavy" ? 1.45 : (sigMode === "green_wave" ? 0.65 : 1.0))));
            const stopDelta = avgStopSec - BASE_STOP_SEC;

            const activePol = flowPolicySelect.value;
            let riskIdx = BASE_RISK + (vehicles.length - 100) * 0.12 + (congestPct - 25) * 0.40;
            if (activePol.startsWith("oneway")) riskIdx -= 14;
            if (activePol === "no_left_turn") riskIdx -= 10;
            if (activePol === "lane_closed") riskIdx += 18;
            if (sigMode === "ped_heavy") riskIdx += 8;
            if (sigMode === "green_wave") riskIdx -= 6;
            riskIdx = Math.max(12, Math.min(100, Math.round(riskIdx)));
            const riskDelta = riskIdx - BASE_RISK;

            const spEl = document.getElementById("outSpeed");
            const sdEl = document.getElementById("outSpeedDiff");
            spEl.textContent = avgSpeedKmh.toFixed(1) + " км/ц";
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
            stEl.style.color = avgStopSec > 25 ? "#f87171" : (avgStopSec < 10 ? "#34d399" : "#fbbf24");
            stdEl.textContent = (stopDelta >= 0 ? "+" : "") + stopDelta.toFixed(1) + "с | Түгжрэл: " + congestPct + "%";
            stdEl.className = "k-sub " + (stopDelta < -1.5 ? "pos" : (stopDelta > 2.0 ? "neg" : "neu"));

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

            document.getElementById("outThroughput").textContent = Math.round(avgSpeedKmh * vehicles.length * 1.1).toLocaleString() + " т/ц";
            const confEl = document.getElementById("outConflict");
            if (congestPct >= 50 || riskIdx >= 72) {
                confEl.textContent = "⚠️ Огтлолцол аюултай";
                confEl.className = "k-sub neg";
                statusBadge.textContent = "🚨 АНХААР: Гарц/уулзварын саатал өндөр (" + congestPct + "%)";
                statusBadge.classList.add("warn");
                mapFrame.classList.add("alert-state");
                playSignalBeep();
            } else if (congestPct <= 20 && riskIdx <= 44) {
                confEl.textContent = "✅ Сийрэг, аюулгүй";
                confEl.className = "k-sub pos";
                statusBadge.textContent = "✅ Урсгал жигдэрч, зогсох хугацаа буурлаа";
                statusBadge.classList.remove("warn");
                mapFrame.classList.remove("alert-state");
            } else {
                confEl.textContent = "Огтлолцол хэвийн";
                confEl.className = "k-sub neu";
                statusBadge.textContent = "🟢 " + osmRoads.length + " бодит зам | " + crosswalks.length + " гарц/дохио";
                statusBadge.classList.remove("warn");
                mapFrame.classList.remove("alert-state");
            }
        }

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
                pinTipBox.textContent = "✅ " + idx + " цэг холбогдлоо! Урсгал чиглэл/эргэлтийн горимоо сонгоно уу.";
                applyPolicies();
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
            pinTipBox.textContent = "💡 'Олон цэг холбох' товч дараад газрын зураг дээр 4–5+ цэг товшино уу";
            applyPolicies();
            rebuildAgents();
        });

        filterInput.addEventListener("change", function() {
            selectedRoadQuery = this.value;
            applyPolicies();
            const hi = osmRoads.filter(r => r.highlighted);
            if (hi.length > 0) {
                map.fitBounds(L.latLngBounds(hi.flatMap(r => r.coords)), { padding: [50, 50], maxZoom: 16 });
            }
            rebuildAgents();
        });

        flowPolicySel.addEventListener("change", () => { applyPolicies(); rebuildAgents(); });
        signalModeSel.addEventListener("change", rebuildAgents);

        function updateVehCount(val) {
            const c = Math.max(20, Math.min(240, Number(val)));
            vehSlider.value = c;
            vehTotalLbl.textContent = c;
            rebuildAgents();
        }

        document.getElementById("btnDec15").addEventListener("click", () => updateVehCount(Number(vehSlider.value) - 15));
        document.getElementById("btnInc15").addEventListener("click", () => updateVehCount(Number(vehSlider.value) + 15));
        vehSlider.addEventListener("input", () => updateVehCount(vehSlider.value));

        document.getElementById("btnPause").addEventListener("click", function() {
            isRunning = !isRunning;
            this.textContent = isRunning ? "⏸ Зогсоох" : "▶️ Үргэлжлүүлэх";
        });

        alarmBtn.addEventListener("click", function() {
            alarmEnabled = !alarmEnabled;
            this.textContent = alarmEnabled ? "🔊 Сигнаал: Асаалттай" : "🔇 Сигнаал";
            this.className = alarmEnabled ? "sig-on" : "sig-off";
            if (alarmEnabled) playSignalBeep();
        });

        document.getElementById("btnFetchRoads").addEventListener("click", loadRealOsmNetwork);

        function renderLoop() {
            if (isRunning) tickSimulation();
            requestAnimationFrame(renderLoop);
        }

        loadRealOsmNetwork();
        renderLoop();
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
    components.html(final_html, height=630)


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
            st.caption("🚗 Гудамж сонгох эсвэл 4–5+ цэг холбож урсгал чиглэл, машины тоог өөрчлөхөд хурд, түгжрэл болон эрсдэл хэрхэн өөрчлөгдөхийг туршина.")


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
        "summary": {"Улс": nat, "Улаанбаатар": ub, "Орон нутаг": loc},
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
    score = min(100, 40 + (25 if fatality_rate >= 3.0 else 15) + (20 if loc_death_share >= 65.0 else 10) + (15 if ub_acc_share >= 60.0 else 8))
    level = "ӨНДӨР ЭРСДЭЛТЭЙ" if score >= 75 else ("ДУНД ЭРСДЭЛТЭЙ" if score >= 50 else "БАГА ЭРСДЭЛТЭЙ")
    badge = "🔴" if score >= 75 else ("🟡" if score >= 50 else "🟢")
    return {
        "score": score, "level": level, "badge_color": badge,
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
    for line in content_text.splitlines():
        s = line.strip()
        if s:
            doc.add_paragraph(s)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


def _render_ai_assistant_section(reg_df: pd.DataFrame, summary_rows: dict, categories: dict, period_label: str):
    st.subheader("🤖 Дашбоурдын AI Чатбот & Автомат Эрсдэлийн Үнэлгээ")
    context_json = _build_dashboard_context(reg_df, summary_rows, categories, period_label)
    risk_meta = _compute_rule_risk_score(reg_df, summary_rows, categories)
    m1, m2, m3 = st.columns(3)
    m1.metric("Эрсдэлийн оноо", f"{risk_meta['score']} / 100", f"{risk_meta['badge_color']} {risk_meta['level']}")
    m2.metric("100 осолд ногдох нас баралт", f"{risk_meta['fatality_rate']}%")
    m3.metric("Орон нутгийн нас баралтын хувь", f"{risk_meta['loc_death_share']}%")

    if "acc_ai_messages" not in st.session_state:
        st.session_state.acc_ai_messages = [
            {"role": "assistant", "content": f"Сайн байна уу! **{period_label}**-ийн ослын статистик өгөгдөл дээр ажиллах AI туслах бэлэн."}
        ]
    for msg in st.session_state.acc_ai_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    u_msg = st.chat_input("Өгөгдлийн талаар асуулт бичнэ үү...", key="acc_chat_in")
    if u_msg:
        st.session_state.acc_ai_messages.append({"role": "user", "content": u_msg})
        with st.chat_message("user"):
            st.markdown(u_msg)
        reply = _call_gemini(
            f"Статистик ({period_label}):\n{context_json}\n\nАсуулт: {u_msg}",
            "Зөвхөн өгөгдсөн тоон статистикт тулгуурлан монгол хэлээр товч, тодорхой хариул."
        )
        with st.chat_message("assistant"):
            st.markdown(reply)
        st.session_state.acc_ai_messages.append({"role": "assistant", "content": reply})


@st.cache_data(show_spinner=False)
def load_accident_data():
    shaltgaan_path = _find_file(["shaltgaan.xlsx", "data/shaltgaan.xlsx"])
    nas_path = _find_file(["10_sar_nas_baralt.xlsx", "data/10_sar_nas_baralt.xlsx"])
    target_path = shaltgaan_path or nas_path
    if not target_path:
        return None, None, None, None

    try:
        xls = pd.ExcelFile(target_path)
        sheet_name = next((s for s in xls.sheet_names if "10 сар" in s), xls.sheet_names[0])
        raw = pd.read_excel(xls, sheet_name=sheet_name)
    except Exception:
        return None, None, None, None

    regions_list = []
    for r in range(6, min(37, len(raw))):
        reg_name = str(raw.iloc[r, 1]).strip() if pd.notna(raw.iloc[r, 1]) else ""
        if not reg_name:
            continue
        regions_list.append({
            "Бүс нутаг": reg_name,
            "Төрөл": "Аймаг" if r <= 26 else "Нийслэлийн дүүрэг",
            "Осолд бүртгэгдсэн": int(pd.to_numeric(raw.iloc[r, 2], errors="coerce") or 0),
            "Нас барсан": int(pd.to_numeric(raw.iloc[r, 3], errors="coerce") or 0),
            "Гэмтсэн": int(pd.to_numeric(raw.iloc[r, 8], errors="coerce") or 0),
        })
    reg_df = pd.DataFrame(regions_list)

    summary_rows = {}
    for r in range(36, len(raw)):
        label = str(raw.iloc[r, 0]).strip() if pd.notna(raw.iloc[r, 0]) else ""
        if label in ["Улаанбаатар", "Орон нутаг", "Улс"]:
            summary_rows[label] = {
                "accidents": int(pd.to_numeric(raw.iloc[r, 2], errors="coerce") or 0),
                "deaths": int(pd.to_numeric(raw.iloc[r, 3], errors="coerce") or 0),
                "injured": int(pd.to_numeric(raw.iloc[r, 8], errors="coerce") or 0),
            }

    return reg_df, summary_rows, {}, str(sheet_name).strip()


def _build_map_dataframe(reg_df: pd.DataFrame, summary_rows: dict) -> pd.DataFrame:
    rows = []
    for _, row in reg_df[reg_df["Төрөл"] == "Аймаг"].iterrows():
        if row["Бүс нутаг"] in REGION_COORDS:
            lat, lon, kind = REGION_COORDS[row["Бүс нутаг"]]
            rows.append({
                "Бүс нутаг": row["Бүс нутаг"], "Төрөл": kind, "lat": lat, "lon": lon,
                "Осолд бүртгэгдсэн": row["Осолд бүртгэгдсэн"],
                "Нас барсан": row["Нас барсан"], "Гэмтсэн": row["Гэмтсэн"],
            })
    lat_ub, lon_ub, _ = REGION_COORDS["Улаанбаатар"]
    ub_s = summary_rows.get("Улаанбаатар", {})
    rows.append({
        "Бүс нутаг": "Улаанбаатар", "Төрөл": "Нийслэл", "lat": lat_ub, "lon": lon_ub,
        "Осолд бүртгэгдсэн": int(ub_s.get("accidents", reg_df[reg_df["Төрөл"] == "Нийслэлийн дүүрэг"]["Осолд бүртгэгдсэн"].sum())),
        "Нас барсан": int(ub_s.get("deaths", reg_df[reg_df["Төрөл"] == "Нийслэлийн дүүрэг"]["Нас барсан"].sum())),
        "Гэмтсэн": int(ub_s.get("injured", reg_df[reg_df["Төрөл"] == "Нийслэлийн дүүрэг"]["Гэмтсэн"].sum())),
    })
    return pd.DataFrame(rows)


def render_accident_dashboard():
    st.header("🚦 Зам тээврийн осол, нас баралт, гэмтлийн дашбоурд")
    reg_df, summary_rows, categories, period_label = load_accident_data()

    if reg_df is None or reg_df.empty:
        st.info("ℹ️ Excel дата файл олдсонгүй ч цаг агаар болон Улаанбаатар хотын замын микро симуляц хэсэг бэлэн ажиллаж байна.")
        _render_weather_and_live_traffic(ub_acc_count=0)
        return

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
    k4.metric("Нийслэлийн ослын хувь", f"{ub_share:.1f}%", f"Хугацаа: {period_label}")

    _render_weather_and_live_traffic(ub_acc_count=int(ub.get("accidents", 0)))

    st.divider()
    map_df = _build_map_dataframe(reg_df, summary_rows)
    fig_map = go.Figure(go.Scattergeo(
        lat=map_df["lat"], lon=map_df["lon"],
        text=map_df["Бүс нутаг"] + ": " + map_df["Осолд бүртгэгдсэн"].astype(str),
        mode="markers+text", textposition="top center",
        marker=dict(
            size=np.clip(map_df["Осолд бүртгэгдсэн"] / (map_df["Осолд бүртгэгдсэн"].max() or 1) * 35 + 8, 8, 40),
            color=map_df["Осолд бүртгэгдсэн"], colorscale="Blues", showscale=True,
        ),
    ))
    fig_map.update_geos(scope="asia", center=dict(lat=46.8, lon=103.5), projection_scale=4.3, showcountries=True, showland=True)
    fig_map.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

    st.divider()
    _render_ai_assistant_section(reg_df, summary_rows, categories, period_label)


if __name__ == "__main__":
    st.set_page_config(page_title="Зам тээврийн осол & Симуляц", layout="wide")
    render_accident_dashboard()
