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
    # Дэд хавтаснуудаас .xlsx файл хайх нөөц шалгалт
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

    sim_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }}
            body {{ background: #0f172a; color: #f1f5f9; }}
            .sim-container {{
                background: #0f172a;
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-radius: 10px;
                padding: 10px;
            }}
            .controls-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
                gap: 6px;
                margin-bottom: 8px;
            }}
            .ctrl-item {{
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 6px 8px;
            }}
            .ctrl-item label {{
                display: block;
                font-size: 10px;
                color: #94a3b8;
                margin-bottom: 3px;
                font-weight: 600;
            }}
            input[type="text"], select, input[type="range"] {{
                width: 100%;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 4px 6px;
                font-size: 11px;
            }}
            .toolbar {{
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 6px;
                margin-bottom: 8px;
                font-size: 11px;
            }}
            .btn-row {{ display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }}
            button {{
                background: #0284c7;
                color: #fff;
                border: none;
                border-radius: 6px;
                padding: 4px 9px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
            }}
            button.sec {{ background: #334155; }}
            button.active-pin {{ background: #ea580c; }}
            button.sound-on {{ background: #059669; }}
            button.sound-off {{ background: #475569; }}
            #mapBox {{
                position: relative;
                width: 100%;
                height: 390px;
                border-radius: 8px;
                overflow: hidden;
                border: 2px solid #334155;
            }}
            #mapBox.danger-border {{
                border-color: #ef4444;
                box-shadow: 0 0 14px rgba(239, 68, 68, 0.55);
            }}
            #realUbMap {{ width: 100%; height: 100%; z-index: 1; background: #111827; }}
            #microCarCanvas {{
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 100%;
                pointer-events: none;
                z-index: 500;
            }}
            .status-pill {{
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
            }}
            .status-pill.danger {{
                background: rgba(127, 29, 29, 0.95);
                border-color: #f87171;
                color: #fecaca;
            }}
            .pin-hint {{
                position: absolute;
                top: 8px; left: 50px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.88);
                border: 1px solid rgba(251, 146, 60, 0.6);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #fed7aa;
                pointer-events: none;
            }}
            .legend-strip {{
                position: absolute;
                bottom: 8px; left: 8px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.88);
                border: 1px solid rgba(148, 163, 184, 0.35);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                pointer-events: none;
            }}
            .metrics-bottom {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 6px;
                margin-top: 8px;
            }}
            .metric-card {{
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 7px 8px;
                text-align: center;
            }}
            .m-title {{ font-size: 10px; color: #94a3b8; font-weight: 600; }}
            .m-val {{ font-size: 15px; font-weight: 800; margin-top: 2px; }}
            .m-diff {{ font-size: 10px; font-weight: 700; margin-top: 2px; }}
            .good {{ color: #34d399; }}
            .bad {{ color: #f87171; }}
            .flat {{ color: #94a3b8; }}
        </style>
    </head>
    <body>
    <div class="sim-container">
        <div class="controls-grid">
            <div class="ctrl-item">
                <label>🔍 Гудамж зам хайх / сонгох</label>
                <input id="roadSearchBox" list="realRoadNames" type="text" placeholder="Энхтайван, Бага тойруу, Нарны..." value="Бүх харагдах замын сүлжээ" />
                <datalist id="realRoadNames"></datalist>
            </div>
            <div class="ctrl-item">
                <label>🔀 Урсгал чиглэл & эргэлтийн горим</label>
                <select id="corridorRule">
                    <option value="two_way">Хэвийн (2 чигийн урсгал)</option>
                    <option value="oneway_dir1">1 чиг (Чиглэл A → B)</option>
                    <option value="oneway_dir2">1 чиг (Эсрэг чиглэл B → A)</option>
                    <option value="no_left_turn">Зүүн эргэлт хориглох</option>
                    <option value="lane_blocked">1 эгнээ хаах / саатал</option>
                </select>
            </div>
            <div class="ctrl-item">
                <label>🚗 Машины тоо: <span id="carCountLbl">90</span></label>
                <input id="carCountSlider" type="range" min="20" max="220" step="5" value="90" />
            </div>
            <div class="ctrl-item">
                <label>🌦️ Замын нөхцөл / ачаалал</label>
                <select id="envCond">
                    <option value="normal">Хуурай, хэвийн</option>
                    <option value="slippery">Цас, халтиргаа (-25%)</option>
                    <option value="rush_hour">Оргил цагийн ачаалал</option>
                </select>
            </div>
        </div>

        <div class="toolbar">
            <div class="btn-row">
                <button id="btnPinRoute" class="sec">📍 Олон цэг холбох (0)</button>
                <button id="btnClearPins" class="sec">✖ Цэвэрлэх</button>
                <button id="btnMinusCars" class="sec">➖ 15</button>
                <button id="btnPlusCars" class="sec">➕ 15</button>
                <button id="btnPauseSim">⏸ Зогсоох</button>
                <button id="btnSoundAlert" class="sound-off">🔇 Сигнаал</button>
                <button id="btnReloadOsm" class="sec">🔄 Зам шинэчлэх</button>
            </div>
            <div style="color:#38bdf8;">
                Бүс: <b>{ub_area}</b> | УБ осол: <b>{ub_acc_count:,}</b>
            </div>
        </div>

        <div id="mapBox">
            <div id="realUbMap"></div>
            <canvas id="microCarCanvas"></canvas>
            <div id="pinInstruction" class="pin-hint">💡 "Олон цэг холбох" товч дараад зураг дээр 4–5+ цэг товшино уу</div>
            <div id="liveAlertPill" class="status-pill">🟢 Замын сүлжээ бэлэн</div>
            <div class="legend-strip">
                <span style="color:#f97316; font-weight:700;">━</span> Сонгосон/холбосон зам &nbsp;|&nbsp;
                <span style="color:#10b981; font-weight:700;">━</span> 1 чиг &nbsp;|&nbsp;
                <span style="color:#38bdf8; font-weight:700;">━</span> Авто зам &nbsp;|&nbsp;
                ▪ Тэрэг / автобус
            </div>
        </div>

        <div class="metrics-bottom">
            <div class="metric-card">
                <div class="m-title">Дундаж хурд</div>
                <div id="kpiAvgSpeed" class="m-val" style="color:#34d399;">25.0 км/ц</div>
                <div id="kpiSpeedDelta" class="m-diff flat">Суурь хурд: 25.0 км/ц</div>
            </div>
            <div class="metric-card">
                <div class="m-title">Түгжрэл / Сийрэгжилт</div>
                <div id="kpiCongest" class="m-val" style="color:#fbbf24;">24%</div>
                <div id="kpiCongestDelta" class="m-diff flat">Зогссон: 0 т/х</div>
            </div>
            <div class="metric-card">
                <div class="m-title">Ослын эрсдэлийн индекс</div>
                <div id="kpiAccRisk" class="m-val" style="color:#38bdf8;">ДУНД (50)</div>
                <div id="kpiRiskDelta" class="m-diff flat">Хэвийн түвшин</div>
            </div>
            <div class="metric-card">
                <div class="m-title">Нэвтрүүлэлт & Зөрчил</div>
                <div id="kpiFlowRate" class="m-val" style="color:#c084fc;">-- т/ц</div>
                <div id="kpiConflictInfo" class="m-diff flat">Огтлолцол хэвийн</div>
            </div>
        </div>
    </div>

    <script>
    (function() {{
        let map = null;
        let tileOk = false;
        try {{
            map = L.map("realUbMap", {{ center: [{c_lat}, {c_lon}], zoom: {c_zoom}, zoomControl: true }});
            const tileLayer = L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
                attribution: "&copy; OpenStreetMap",
                maxZoom: 19
            }});
            tileLayer.on("tileload", () => {{ tileOk = true; }});
            tileLayer.addTo(map);
        }} catch (e) {{
            map = null;
        }}

        const canvas = document.getElementById("microCarCanvas");
        const ctx = canvas.getContext("2d");
        const mapBox = document.getElementById("mapBox");

        function resizeCanvas() {{
            const rect = mapBox.getBoundingClientRect();
            canvas.width = Math.max(300, rect.width);
            canvas.height = Math.max(250, rect.height);
        }}
        resizeCanvas();
        window.addEventListener("resize", resizeCanvas);

        const searchBox = document.getElementById("roadSearchBox");
        const roadDataList = document.getElementById("realRoadNames");
        const ruleSel = document.getElementById("corridorRule");
        const carSlider = document.getElementById("carCountSlider");
        const carLbl = document.getElementById("carCountLbl");
        const envSel = document.getElementById("envCond");
        const alertPill = document.getElementById("liveAlertPill");
        const pinBtn = document.getElementById("btnPinRoute");
        const pinHint = document.getElementById("pinInstruction");
        const soundBtn = document.getElementById("btnSoundAlert");

        // Улаанбаатарын гол замуудын нөөц геометр (OSM Overpass хариу ирэх хүртэл болон офлайн үед шууд ажиллана)
        const FALLBACK_WAYS = [
            {{ id: 101, name: "Энхтайваны өргөн чөлөө (Баруун 4 - Талбай - Зүүн 4)", highway: "primary", rule: "two_way", selected: false,
               coords: [[47.9173, 106.8825], [47.9182, 106.9035], [47.9188, 106.9176], [47.9185, 106.9355], [47.9176, 106.9565]] }},
            {{ id: 102, name: "Бага тойруу (УИД - Тэнгис - МУИС - Багшийн дээд)", highway: "secondary", rule: "two_way", selected: false,
               coords: [[47.9182, 106.9035], [47.9242, 106.9065], [47.9245, 106.9245], [47.9188, 106.9260], [47.9188, 106.9176]] }},
            {{ id: 103, name: "Их тойруу (Баруун 4 - Гэсэр - Баянбүрд - 100 айл - Зүүн 4)", highway: "primary", rule: "two_way", selected: false,
               coords: [[47.9173, 106.8825], [47.9265, 106.8890], [47.9288, 106.9115], [47.9282, 106.9345], [47.9176, 106.9565]] }},
            {{ id: 104, name: "Нарны зам (Нарны гүүр - Энхтайваны гүүр - Нарантуул)", highway: "primary", rule: "two_way", selected: false,
               coords: [[47.9092, 106.8620], [47.9098, 106.8895], [47.9102, 106.9185], [47.9106, 106.9380], [47.9110, 106.9680]] }},
            {{ id: 105, name: "Чингисийн өргөн чөлөө (Талбай - 120 мянгат - Яармаг)", highway: "primary", rule: "two_way", selected: false,
               coords: [[47.9188, 106.9176], [47.9102, 106.9185], [47.8985, 106.9182], [47.8895, 106.8980]] }},
            {{ id: 106, name: "Олимпын гудамж - Зайсан чиглэл", highway: "secondary", rule: "two_way", selected: false,
               coords: [[47.9188, 106.9260], [47.9105, 106.9265], [47.8985, 106.9270], [47.8840, 106.9165]] }}
        ];

        let realWays = JSON.parse(JSON.stringify(FALLBACK_WAYS));
        let selectedRoadName = "";
        let pinMode = false;
        let pinnedPoints = [];
        let pinMarkers = [];
        let vehicles = [];
        let running = true;
        let soundOn = false;
        let audioCtx = null;
        let lastBeep = 0;
        let tick = 0;

        function populateRoadNames() {{
            roadDataList.innerHTML = "";
            const allOpt = document.createElement("option");
            allOpt.value = "Бүх харагдах замын сүлжээ";
            roadDataList.appendChild(allOpt);
            const names = new Set();
            realWays.forEach(w => {{
                if (w.name && w.name !== "Нэргүй туслах зам") names.add(w.name);
            }});
            Array.from(names).sort().forEach(n => {{
                const opt = document.createElement("option");
                opt.value = n;
                roadDataList.appendChild(opt);
            }});
        }}
        populateRoadNames();

        function toScreen(lat, lon) {{
            if (map && tileOk) {{
                const pt = map.latLngToContainerPoint([lat, lon]);
                return {{ x: pt.x, y: pt.y }};
            }}
            const x = ((lon - 106.83) / 0.16) * canvas.width;
            const y = ((47.945 - lat) / 0.075) * canvas.height;
            return {{ x, y }};
        }}

        function triggerBeep() {{
            if (!soundOn) return;
            const now = Date.now();
            if (now - lastBeep < 2800) return;
            lastBeep = now;
            try {{
                if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                if (audioCtx.state === "suspended") audioCtx.resume();
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.type = "sine";
                osc.frequency.setValueAtTime(760, audioCtx.currentTime);
                osc.frequency.setValueAtTime(940, audioCtx.currentTime + 0.12);
                gain.gain.setValueAtTime(0.10, audioCtx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.25);
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.start();
                osc.stop(audioCtx.currentTime + 0.25);
            }} catch (e) {{}}
        }}

        async function fetchOsmRoads() {{
            if (!map) return;
            const b = map.getBounds();
            const q = `[out:json][timeout:10];way["highway"~"^(trunk|primary|secondary|tertiary)$"](${{b.getSouth().toFixed(5)}},${{b.getWest().toFixed(5)}},${{b.getNorth().toFixed(5)}},${{b.getEast().toFixed(5)}});out geom;`;
            try {{
                const resp = await fetch("https://overpass-api.de/api/interpreter", {{
                    method: "POST",
                    body: "data=" + encodeURIComponent(q)
                }});
                const data = await resp.json();
                const parsed = [];
                (data.elements || []).forEach(el => {{
                    if (el.type === "way" && Array.isArray(el.geometry) && el.geometry.length >= 2) {{
                        const rName = (el.tags && (el.tags["name:mn"] || el.tags.name)) ? (el.tags["name:mn"] || el.tags.name) : "Нэргүй туслах зам";
                        parsed.push({{
                            id: el.id,
                            name: rName,
                            highway: (el.tags && el.tags.highway) || "secondary",
                            coords: el.geometry.map(g => [g.lat, g.lon]),
                            rule: "two_way",
                            selected: false
                        }});
                    }}
                }});
                if (parsed.length > 0) {{
                    realWays = parsed.slice(0, 220);
                    populateRoadNames();
                    applyRules();
                    spawnVehicles();
                    alertPill.textContent = "🟢 Бодит " + realWays.length + " зам татагдлаа";
                }}
            }} catch (e) {{
                // Fallback сүлжээ хэвээр ажиллана
                alertPill.textContent = "🟢 Сүлжээ идэвхтэй (" + realWays.length + " зам)";
            }}
        }}

        function distPtSeg(px, py, x1, y1, x2, y2) {{
            const dx = x2 - x1, dy = y2 - y1;
            const l2 = dx * dx + dy * dy;
            let t = l2 === 0 ? 0 : ((px - x1) * dx + (py - y1) * dy) / l2;
            t = Math.max(0, Math.min(1, t));
            return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
        }}

        function applyRules() {{
            const rule = ruleSel.value;
            const q = (selectedRoadName || "").trim().toLowerCase();
            const pinScr = pinnedPoints.map(ll => toScreen(ll.lat, ll.lng));

            realWays.forEach(w => {{
                let match = false;
                if (pinScr.length >= 2) {{
                    for (let p = 0; p < pinScr.length - 1; p++) {{
                        for (let c = 0; c < w.coords.length; c++) {{
                            const wp = toScreen(w.coords[c][0], w.coords[c][1]);
                            if (distPtSeg(wp.x, wp.y, pinScr[p].x, pinScr[p].y, pinScr[p + 1].x, pinScr[p + 1].y) < 28) {{
                                match = true;
                                break;
                            }}
                        }}
                        if (match) break;
                    }}
                }} else if (q && !q.includes("бүх харагдах")) {{
                    match = w.name.toLowerCase().includes(q);
                }}

                w.selected = match;
                if (match) {{
                    w.rule = rule;
                }} else if (pinScr.length < 2 && (!q || q.includes("бүх харагдах"))) {{
                    w.rule = rule;
                }} else {{
                    w.rule = "two_way";
                }}
            }});
        }}

        function spawnVehicles() {{
            const total = Number(carSlider.value);
            carLbl.textContent = total;
            vehicles = [];
            if (realWays.length === 0) return;

            const selPool = realWays.filter(w => w.selected);
            const mainPool = realWays.filter(w => ["trunk", "primary", "secondary"].includes(w.highway));
            const basePool = mainPool.length ? mainPool : realWays;

            for (let i = 0; i < total; i++) {{
                const way = (selPool.length && i % 2 === 0) ? selPool[i % selPool.length] : basePool[i % basePool.length];
                let dir = (i % 2 === 0) ? 1 : -1;
                if (way.rule === "oneway_dir1") dir = 1;
                else if (way.rule === "oneway_dir2") dir = -1;

                const isBus = (i % 9 === 0);
                const spd = isBus ? 0.42 : (0.55 + Math.random() * 0.25);
                vehicles.push({{
                    way: way,
                    segIdx: Math.floor(Math.random() * (way.coords.length - 1)),
                    t: Math.random(),
                    dir: dir,
                    isBus: isBus,
                    curSpeed: spd,
                    baseSpeed: spd,
                    stopped: false
                }});
            }}
        }}

        function drawRoads() {{
            realWays.forEach(w => {{
                const isOneWay = w.rule.startsWith("oneway");
                let col = "#38bdf8";
                let lw = (w.highway === "trunk" || w.highway === "primary") ? 3.5 : 2.2;
                let op = 0.42;

                if (w.selected) {{
                    col = "#f97316";
                    lw = 6.2;
                    op = 0.88;
                }} else if (isOneWay) {{
                    col = "#10b981";
                    lw = 4.5;
                    op = 0.75;
                }} else if (w.rule === "lane_blocked") {{
                    col = "#ef4444";
                    lw = 4.5;
                    op = 0.75;
                }}

                ctx.save();
                ctx.strokeStyle = col;
                ctx.globalAlpha = op;
                ctx.lineWidth = lw;
                ctx.lineCap = "round";
                ctx.lineJoin = "round";
                ctx.beginPath();
                w.coords.forEach((c, idx) => {{
                    const pt = toScreen(c[0], c[1]);
                    if (idx === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }});
                ctx.stroke();

                if ((w.selected || isOneWay) && w.coords.length >= 2) {{
                    const mid = Math.floor((w.coords.length - 1) / 2);
                    const p1 = toScreen(w.coords[mid][0], w.coords[mid][1]);
                    const p2 = toScreen(w.coords[mid + 1][0], w.coords[mid + 1][1]);
                    let ang = Math.atan2(p2.y - p1.y, p2.x - p1.x);
                    if (w.rule === "oneway_dir2") ang += Math.PI;
                    ctx.globalAlpha = 0.95;
                    ctx.translate((p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
                    ctx.rotate(ang);
                    ctx.fillStyle = "#fef08a";
                    ctx.beginPath();
                    ctx.moveTo(6, 0); ctx.lineTo(-3.5, -3.5); ctx.lineTo(-3.5, 3.5);
                    ctx.closePath(); ctx.fill();
                }}
                ctx.restore();
            }});

            if (pinnedPoints.length >= 2) {{
                ctx.save();
                ctx.strokeStyle = "#fb923c";
                ctx.lineWidth = 2.5;
                ctx.setLineDash([5, 5]);
                ctx.beginPath();
                pinnedPoints.forEach((ll, idx) => {{
                    const pt = toScreen(ll.lat, ll.lng);
                    if (idx === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }});
                ctx.stroke();
                ctx.restore();
            }}
        }}

        function getCarPose(v) {{
            const i = Math.max(0, Math.min(v.way.coords.length - 2, v.segIdx));
            const p1 = toScreen(v.way.coords[i][0], v.way.coords[i][1]);
            const p2 = toScreen(v.way.coords[i + 1][0], v.way.coords[i + 1][1]);
            const dx = p2.x - p1.x, dy = p2.y - p1.y;
            const segLen = Math.hypot(dx, dy) || 1;
            let angle = Math.atan2(dy, dx);
            if (v.dir < 0) angle += Math.PI;
            const perp = angle + Math.PI / 2;
            return {{
                x: p1.x + dx * v.t + Math.cos(perp) * 2.4,
                y: p1.y + dy * v.t + Math.sin(perp) * 2.4,
                angle: angle,
                segLen: segLen
            }};
        }}

        function drawCar(pose, isBus, stopped, selWay) {{
            ctx.save();
            ctx.translate(pose.x, pose.y);
            ctx.rotate(pose.angle);
            const L = isBus ? 8.2 : 5.4;
            const W = isBus ? 3.2 : 2.6;
            ctx.fillStyle = isBus ? "#f59e0b" : (selWay ? "#fb923c" : "#1d4ed8");
            ctx.fillRect(-L / 2, -W / 2, L, W);
            ctx.fillStyle = "#e2e8f0";
            ctx.fillRect(-L * 0.1, -W * 0.3, L * 0.32, W * 0.6);
            if (stopped) {{
                ctx.fillStyle = "#ef4444";
                ctx.fillRect(-L / 2 - 0.8, -W * 0.35, 1.0, W * 0.7);
            }}
            ctx.restore();
        }}

        function stepSim() {{
            tick++;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            drawRoads();
            if (!vehicles.length) return;

            const env = envSel.value;
            const envFactor = env === "slippery" ? 0.72 : (env === "rush_hour" ? 0.82 : 1.0);
            const greenPhase = Math.sin(tick * 0.025) > 0;

            const poses = vehicles.map(v => getCarPose(v));
            let speedSum = 0, stoppedCount = 0;

            for (let i = 0; i < vehicles.length; i++) {{
                const v = vehicles[i], p = poses[i], rule = v.way.rule;
                let blocked = false;

                for (let j = 0; j < vehicles.length; j++) {{
                    if (i === j) continue;
                    const o = vehicles[j];
                    if (v.way.id === o.way.id && v.dir === o.dir) {{
                        const op = poses[j];
                        const dx = op.x - p.x, dy = op.y - p.y;
                        const dist = Math.hypot(dx, dy);
                        const dot = dx * Math.cos(p.angle) + dy * Math.sin(p.angle);
                        if (dot > 0 && dist < (v.isBus ? 11.5 : 8.8)) {{
                            blocked = true;
                            break;
                        }}
                    }}
                }}

                if (!blocked && ((v.dir > 0 && v.t > 0.86) || (v.dir < 0 && v.t < 0.14))) {{
                    const isEW = Math.abs(Math.cos(p.angle)) > Math.abs(Math.sin(p.angle));
                    if (((isEW && !greenPhase) || (!isEW && greenPhase)) && ((v.way.id + i) % 3 === 0)) {{
                        blocked = true;
                    }}
                }}

                if (!blocked && rule === "lane_blocked" && v.t > 0.4 && v.t < 0.65) {{
                    blocked = (tick % 3 !== 0);
                }}

                let ruleFactor = 1.0;
                if (rule.startsWith("oneway")) ruleFactor = 1.26;
                else if (rule === "no_left_turn") ruleFactor = 1.16;
                else if (rule === "lane_blocked") ruleFactor = 0.62;

                if (blocked) {{
                    v.curSpeed = Math.max(0, v.curSpeed - 0.08);
                    v.stopped = true;
                    stoppedCount++;
                }} else {{
                    v.curSpeed = Math.min(v.baseSpeed * envFactor * ruleFactor, v.curSpeed + 0.03);
                    v.stopped = false;
                }}

                v.t += (v.curSpeed / Math.max(12, p.segLen)) * v.dir;
                if (v.t >= 1) {{
                    v.t = 0;
                    v.segIdx++;
                    if (v.segIdx >= v.way.coords.length - 1) v.segIdx = 0;
                }} else if (v.t <= 0) {{
                    v.t = 1;
                    v.segIdx--;
                    if (v.segIdx < 0) v.segIdx = v.way.coords.length - 2;
                }}

                speedSum += v.curSpeed;
                drawCar(p, v.isBus, v.stopped, v.way.selected);
            }}

            const BASE_SPEED = 25.0, BASE_CONGEST = 26, BASE_RISK = 52;
            const curSpeed = Math.max(6.5, Math.min(54.0, ((speedSum / vehicles.length) / 0.56) * BASE_SPEED));
            const speedDelta = curSpeed - BASE_SPEED;
            const congestPct = Math.min(95, Math.round((stoppedCount / vehicles.length) * 100));
            const congestDelta = congestPct - BASE_CONGEST;

            const activeRule = ruleSel.value;
            let riskScore = BASE_RISK + (vehicles.length - 90) * 0.14 + (congestPct - BASE_CONGEST) * 0.42;
            if (activeRule.startsWith("oneway")) riskScore -= 14;
            if (activeRule === "no_left_turn") riskScore -= 11;
            if (activeRule === "lane_blocked") riskScore += 18;
            if (env === "slippery") riskScore += 16;
            riskScore = Math.max(12, Math.min(100, Math.round(riskScore)));
            const riskDelta = riskScore - BASE_RISK;

            const sEl = document.getElementById("kpiAvgSpeed");
            const sdEl = document.getElementById("kpiSpeedDelta");
            sEl.textContent = curSpeed.toFixed(1) + " км/ц";
            if (speedDelta > 0.5) {{
                sEl.style.color = "#34d399";
                sdEl.textContent = "▲ +" + speedDelta.toFixed(1) + " км/ц нэмэгдсэн";
                sdEl.className = "m-diff good";
            }} else if (speedDelta < -0.5) {{
                sEl.style.color = "#f87171";
                sdEl.textContent = "▼ " + speedDelta.toFixed(1) + " км/ц хасагдсан";
                sdEl.className = "m-diff bad";
            }} else {{
                sEl.style.color = "#38bdf8";
                sdEl.textContent = "● Суурь хурд: 25.0 км/ц";
                sdEl.className = "m-diff flat";
            }}

            const cEl = document.getElementById("kpiCongest");
            const cdEl = document.getElementById("kpiCongestDelta");
            cEl.textContent = congestPct + "%";
            if (congestDelta < -3) {{
                cEl.style.color = "#34d399";
                cdEl.textContent = "▼ " + Math.abs(congestDelta) + "% сийрэгжсэн";
                cdEl.className = "m-diff good";
            }} else if (congestDelta > 3) {{
                cEl.style.color = "#f87171";
                cdEl.textContent = "▲ +" + congestDelta + "% түгжрэл ихэссэн";
                cdEl.className = "m-diff bad";
            }} else {{
                cEl.style.color = "#fbbf24";
                cdEl.textContent = "● Зогссон: " + stoppedCount + " т/х";
                cdEl.className = "m-diff flat";
            }}

            const rEl = document.getElementById("kpiAccRisk");
            const rdEl = document.getElementById("kpiRiskDelta");
            const rLbl = riskScore >= 70 ? "ИХ ЭРСДЭЛ" : (riskScore <= 42 ? "БАГА ЭРСДЭЛ" : "ДУНД");
            rEl.textContent = rLbl + " (" + riskScore + ")";
            if (riskDelta < -3) {{
                rEl.style.color = "#34d399";
                rdEl.textContent = "▼ Эрсдэл " + Math.abs(riskDelta) + " нэгжээр БАГА";
                rdEl.className = "m-diff good";
            }} else if (riskDelta > 3) {{
                rEl.style.color = "#f87171";
                rdEl.textContent = "▲ Эрсдэл +" + riskDelta + " нэгжээр ИХ";
                rdEl.className = "m-diff bad";
            }} else {{
                rEl.style.color = "#38bdf8";
                rdEl.textContent = "● Эрсдэл хэвийн";
                rdEl.className = "m-diff flat";
            }}

            document.getElementById("kpiFlowRate").textContent = Math.round(curSpeed * vehicles.length * 1.15).toLocaleString() + " т/ц";
            const confEl = document.getElementById("kpiConflictInfo");
            if (congestPct >= 50 || riskScore >= 72) {{
                confEl.textContent = "⚠️ Огтлолцол аюултай";
                confEl.className = "m-diff bad";
                alertPill.textContent = "🚨 АНХААР: Түгжрэл/эрсдэл өндөр (" + congestPct + "%)";
                alertPill.classList.add("danger");
                mapBox.classList.add("danger-border");
                triggerBeep();
            }} else if (congestPct <= 20 && riskScore <= 44) {{
                confEl.textContent = "✅ Сийрэг, аюулгүй";
                confEl.className = "m-diff good";
                alertPill.textContent = "✅ Урсгал сийрэгжиж, эрсдэл буурлаа";
                alertPill.classList.remove("danger");
                mapBox.classList.remove("danger-border");
            }} else {{
                confEl.textContent = "Огтлолцол хэвийн";
                confEl.className = "m-diff flat";
                alertPill.textContent = "🟢 " + realWays.length + " зам хянагдаж байна";
                alertPill.classList.remove("danger");
                mapBox.classList.remove("danger-border");
            }}
        }}

        if (map) {{
            map.on("click", function(e) {{
                if (!pinMode) return;
                pinnedPoints.push(e.latlng);
                const idx = pinnedPoints.length;
                const mk = L.circleMarker(e.latlng, {{
                    radius: 6, color: "#fff", weight: 2, fillColor: "#ea580c", fillOpacity: 1
                }}).addTo(map);
                mk.bindTooltip("Цэг #" + idx, {{ permanent: true, direction: "top", offset: [0, -6] }});
                pinMarkers.push(mk);
                pinBtn.textContent = "📍 Олон цэг холбох (" + idx + ")";
                if (idx >= 2) {{
                    pinHint.textContent = "✅ " + idx + " цэг холбогдлоо! Дүрс/урсгал горимоо сонгоно уу.";
                    applyRules();
                    spawnVehicles();
                }}
            }});
        }}

        pinBtn.addEventListener("click", function() {{
            pinMode = !pinMode;
            this.classList.toggle("active-pin", pinMode);
            pinHint.textContent = pinMode ? "🖱️ Зам дагуу 4–5+ цэг товшино уу..." : "💡 Цэг хатгах горим түр зогслоо.";
        }});

        document.getElementById("btnClearPins").addEventListener("click", function() {{
            pinnedPoints = [];
            if (map) pinMarkers.forEach(m => map.removeLayer(m));
            pinMarkers = [];
            pinBtn.textContent = "📍 Олон цэг холбох (0)";
            pinHint.textContent = "💡 'Олон цэг холбох' товч дараад зураг дээр 4–5+ цэг товшино уу";
            applyRules();
            spawnVehicles();
        }});

        searchBox.addEventListener("change", function() {{
            selectedRoadName = this.value;
            applyRules();
            if (map) {{
                const matched = realWays.filter(w => w.selected);
                if (matched.length) map.fitBounds(L.latLngBounds(matched.flatMap(w => w.coords)), {{ padding: [50, 50], maxZoom: 16 }});
            }}
            spawnVehicles();
        }});

        ruleSel.addEventListener("change", () => {{ applyRules(); spawnVehicles(); }});

        function updateCars(v) {{
            const c = Math.max(20, Math.min(220, Number(v)));
            carSlider.value = c;
            carLbl.textContent = c;
            spawnVehicles();
        }}

        document.getElementById("btnMinusCars").addEventListener("click", () => updateCars(Number(carSlider.value) - 15));
        document.getElementById("btnPlusCars").addEventListener("click", () => updateCars(Number(carSlider.value) + 15));
        carSlider.addEventListener("input", () => updateCars(carSlider.value));
        envSel.addEventListener("change", spawnVehicles);

        document.getElementById("btnPauseSim").addEventListener("click", function() {{
            running = !running;
            this.textContent = running ? "⏸ Зогсоох" : "▶️ Үргэлжлүүлэх";
        }});

        soundBtn.addEventListener("click", function() {{
            soundOn = !soundOn;
            this.textContent = soundOn ? "🔊 Сигнаал: Асаалттай" : "🔇 Сигнаал";
            this.className = soundOn ? "sound-on" : "sound-off";
            if (soundOn) triggerBeep();
        }});

        document.getElementById("btnReloadOsm").addEventListener("click", fetchOsmRoads);

        function animate() {{
            if (running) stepSim();
            requestAnimationFrame(animate);
        }}

        applyRules();
        spawnVehicles();
        fetchOsmRoads();
        animate();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(sim_html, height=625)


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

    payload = {
        "period": period_label,
        "summary": {"Улс": nat, "Улаанбаатар": ub, "Орон нутаг": loc},
        "top_regions_by_deaths": reg_df.sort_values("Нас барсан", ascending=False)[["Бүс нутаг", "Төрөл", "Осолд бүртгэгдсэн", "Нас барсан", "Гэмтсэн"]].head(8).to_dict(orient="records"),
        "top_regions_by_accidents": reg_df.sort_values("Осолд бүртгэгдсэн", ascending=False)[["Бүс нутаг", "Төрөл", "Осолд бүртгэгдсэн", "Нас барсан", "Гэмтсэн"]].head(8).to_dict(orient="records"),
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
