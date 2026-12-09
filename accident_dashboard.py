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
    Улаанбаатар хотын яг бодит OpenStreetMap газрын зураг болон бодит замын геометр дээр
    жижиг нарийвчлалтай машинууд хөдөлдөг, 4-5+ цэг холбож урсгал/эргэлт өөрчилдөг микро симулятор.
    """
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
            button.active-pin {{ background: #ea580c; box-shadow: 0 0 8px rgba(234, 88, 12, 0.7); }}
            button.sound-on {{ background: #059669; }}
            button.sound-off {{ background: #475569; }}
            button:hover {{ opacity: 0.92; }}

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
            #realUbMap {{
                width: 100%;
                height: 100%;
                z-index: 1;
            }}
            #microCarCanvas {{
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                pointer-events: none;
                z-index: 500;
            }}
            .status-pill {{
                position: absolute;
                top: 8px;
                right: 8px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.92);
                border: 1px solid #38bdf8;
                border-radius: 6px;
                padding: 5px 9px;
                font-size: 11px;
                font-weight: 700;
                color: #f8fafc;
                pointer-events: none;
            }}
            .status-pill.danger {{
                background: rgba(127, 29, 29, 0.95);
                border-color: #f87171;
                color: #fecaca;
            }}
            .pin-hint {{
                position: absolute;
                top: 8px;
                left: 50px;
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
                bottom: 8px;
                left: 8px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.88);
                border: 1px solid rgba(148, 163, 184, 0.35);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #e2e8f0;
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
                <label>🔍 Бодит гудамж зам хайх / сонгох</label>
                <input id="roadSearchBox" list="realRoadNames" type="text" placeholder="Жишээ: Энхтайван, Бага тойруу, Нарны..." value="Бүх харагдах замын сүлжээ" />
                <datalist id="realRoadNames"></datalist>
            </div>
            <div class="ctrl-item">
                <label>🔀 Урсгал чиглэл & эргэлтийн горим</label>
                <select id="corridorRule">
                    <option value="two_way">Хэвийн (2 чигийн урсгал)</option>
                    <option value="oneway_dir1">1 чигийн урсгал (Чиглэл A → B)</option>
                    <option value="oneway_dir2">1 чигийн урсгал (Эсрэг чиглэл B → A)</option>
                    <option value="no_left_turn">Зүүн эргэхийг хориглох</option>
                    <option value="lane_blocked">1 эгнээ хаах / саатал үүсгэх</option>
                </select>
            </div>
            <div class="ctrl-item">
                <label>🚗 Тээврийн хэрэгслийн тоо: <span id="carCountLbl">90</span></label>
                <input id="carCountSlider" type="range" min="20" max="220" step="5" value="90" />
            </div>
            <div class="ctrl-item">
                <label>🌦️ Замын нөхцөл / ачаалал</label>
                <select id="envCond">
                    <option value="normal">Хуурай, хэвийн</option>
                    <option value="slippery">Цас, халтиргаатай (-25% хурд)</option>
                    <option value="rush_hour">Оргил цагийн ачаалал</option>
                </select>
            </div>
        </div>

        <div class="toolbar">
            <div class="btn-row">
                <button id="btnPinRoute" class="sec">📍 Олон цэг холбох (0 цэг)</button>
                <button id="btnClearPins" class="sec">✖ Цэг цэвэрлэх</button>
                <button id="btnMinusCars" class="sec">➖ 15</button>
                <button id="btnPlusCars" class="sec">➕ 15</button>
                <button id="btnPauseSim">⏸ Зогсоох</button>
                <button id="btnSoundAlert" class="sound-off">🔇 Сигнаал</button>
                <button id="btnReloadOsm" class="sec">🔄 Энэ хэсгийн зам татах</button>
            </div>
            <div style="color:#38bdf8;">
                Бүс: <b>{ub_area}</b> | УБ осол: <b>{ub_acc_count:,}</b>
            </div>
        </div>

        <div id="mapBox">
            <div id="realUbMap"></div>
            <canvas id="microCarCanvas"></canvas>
            <div id="pinInstruction" class="pin-hint">💡 "Олон цэг холбох" товч дараад газрын зураг дээр 4–5+ цэг товшиж маршрут үүсгэнэ үү</div>
            <div id="liveAlertPill" class="status-pill">🟢 Бодит замын сүлжээ ачаалж байна...</div>
            <div class="legend-strip">
                <span style="color:#f97316; font-weight:700;">━</span> Сонгосон/холбосон зам &nbsp;|&nbsp;
                <span style="color:#10b981; font-weight:700;">━</span> 1 чиг &nbsp;|&nbsp;
                <span style="color:#0284c7; font-weight:700;">━</span> Авто зам &nbsp;|&nbsp;
                ▪ Жижиг тэрэг / автобус
            </div>
        </div>

        <div class="metrics-bottom">
            <div class="metric-card">
                <div class="m-title">Дундаж хурд</div>
                <div id="kpiAvgSpeed" class="m-val" style="color:#34d399;">25.0 км/ц</div>
                <div id="kpiSpeedDelta" class="m-diff flat">Суурь хурд: 25.0 км/ц</div>
            </div>
            <div class="metric-card">
                <div class="m-title">Түгжрэл / Саатал</div>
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
        // 1. Яг бодит OpenStreetMap стандарт газрын зураг (Улаанбаатарын бүх гудамж, барилга, нэрс бодитоор харагдана)
        const map = L.map("realUbMap", {{
            center: [{c_lat}, {c_lon}],
            zoom: {c_zoom},
            zoomControl: true
        }});

        L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
            attribution: "&copy; OpenStreetMap contributors",
            maxZoom: 19
        }}).addTo(map);

        const canvas = document.getElementById("microCarCanvas");
        const ctx = canvas.getContext("2d");
        const mapBox = document.getElementById("mapBox");

        function resizeCanvas() {{
            const rect = mapBox.getBoundingClientRect();
            canvas.width = rect.width;
            canvas.height = rect.height;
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

        // Бодит OSM авто замын өгөгдөл хадгалах бүтэц
        let realWays = [];          // {{ id, name, highway, coords: [[lat,lon],...], rule: "two_way", selected: false }}
        let selectedRoadName = "";  // Хайлтаар сонгосон гудамжны нэр
        let pinMode = false;
        let pinnedPoints = [];      // Хэрэглэгчийн газрын зураг дээр товшсон 4-5+ цэгүүд
        let pinMarkers = [];
        let vehicles = [];
        let running = true;
        let soundOn = false;
        let audioCtx = null;
        let lastBeep = 0;
        let tick = 0;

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

        // 2. OpenStreetMap Overpass API-аас одоо харагдаж буй газрын зургийн яг бодит авто замуудыг татах
        async function fetchRealOsmRoads() {{
            const b = map.getBounds();
            const south = b.getSouth().toFixed(5);
            const west  = b.getWest().toFixed(5);
            const north = b.getNorth().toFixed(5);
            const east  = b.getEast().toFixed(5);

            alertPill.textContent = "⏳ Бодит авто замын сүлжээг татаж байна...";
            alertPill.classList.remove("danger");

            const query = `[out:json][timeout:12];
                way["highway"~"^(trunk|primary|secondary|tertiary|unclassified|residential)$"](${{south}},${{west}},${{north}},${{east}});
                out geom;`;

            try {{
                const resp = await fetch("https://overpass-api.de/api/interpreter", {{
                    method: "POST",
                    body: "data=" + encodeURIComponent(query)
                }});
                const data = await resp.json();
                const ways = [];
                const uniqueNames = new Set();

                (data.elements || []).forEach(el => {{
                    if (el.type === "way" && Array.isArray(el.geometry) && el.geometry.length >= 2) {{
                        const coords = el.geometry.map(g => [g.lat, g.lon]);
                        const rName = (el.tags && (el.tags["name:mn"] || el.tags.name)) ? (el.tags["name:mn"] || el.tags.name) : "Нэргүй туслах зам";
                        if (rName !== "Нэргүй туслах зам") uniqueNames.add(rName);
                        ways.push({{
                            id: el.id,
                            name: rName,
                            highway: (el.tags && el.tags.highway) || "secondary",
                            coords: coords,
                            rule: "two_way",
                            selected: false
                        }});
                    }}
                }});

                if (ways.length > 0) {{
                    realWays = ways.slice(0, 260); // Хурдан ажиллах хязгаар
                    roadDataList.innerHTML = "";
                    const allOpt = document.createElement("option");
                    allOpt.value = "Бүх харагдах замын сүлжээ";
                    roadDataList.appendChild(allOpt);
                    Array.from(uniqueNames).sort().forEach(n => {{
                        const opt = document.createElement("option");
                        opt.value = n;
                        roadDataList.appendChild(opt);
                    }});
                    applySelectionAndRules();
                    spawnMicroVehicles();
                    alertPill.textContent = "🟢 Бодит " + realWays.length + " замын сегмент холбогдлоо";
                }}
            }} catch (err) {{
                alertPill.textContent = "⚠️ Замын дата татахад түр саатлаа (Дахин оролдоно уу)";
            }}
        }}

        // Цэгээс хэрчим хүртэлх хамгийн ойр зайг тооцоолох (олон цэг холбох коридорт ашиглана)
        function distPointToSegment(px, py, x1, y1, x2, y2) {{
            const dx = x2 - x1;
            const dy = y2 - y1;
            const lenSq = dx * dx + dy * dy;
            let t = lenSq === 0 ? 0 : ((px - x1) * dx + (py - y1) * dy) / lenSq;
            t = Math.max(0, Math.min(1, t));
            const projX = x1 + t * dx;
            const projY = y1 + t * dy;
            return Math.hypot(px - projX, py - projY);
        }}

        // Сонгосон гудамж эсвэл 4-5+ цэгээр холбосон коридорт дүрэм оноох
        function applySelectionAndRules() {{
            const rule = ruleSel.value;
            const q = (selectedRoadName || "").trim().toLowerCase();

            // Хэрэв 2 ба түүнээс олон цэг газрын зураг дээр хатгаж холбосон бол тэдгээрийн дагуух бодит замуудыг сонгоно
            const pinPtsScreen = pinnedPoints.map(ll => map.latLngToContainerPoint(ll));

            realWays.forEach(w => {{
                let isMatch = false;

                if (pinPtsScreen.length >= 2) {{
                    for (let p = 0; p < pinPtsScreen.length - 1; p++) {{
                        const a = pinPtsScreen[p];
                        const b = pinPtsScreen[p + 1];
                        for (let c = 0; c < w.coords.length; c++) {{
                            const wp = map.latLngToContainerPoint(w.coords[c]);
                            if (distPointToSegment(wp.x, wp.y, a.x, a.y, b.x, b.y) < 26) {{
                                isMatch = true;
                                break;
                            }}
                        }}
                        if (isMatch) break;
                    }}
                }} else if (q && !q.includes("бүх харагдах")) {{
                    isMatch = w.name.toLowerCase().includes(q);
                }}

                w.selected = isMatch;
                if (isMatch) {{
                    w.rule = rule;
                }} else if (pinPtsScreen.length < 2 && (!q || q.includes("бүх харагдах"))) {{
                    w.rule = rule;
                }} else {{
                    w.rule = "two_way";
                }}
            }});
        }}

        // 3. Бодит замын геометр дээр ЖИЖИГ, НАРИЙВЧИЛСАН машинууд үүсгэх
        function spawnMicroVehicles() {{
            const total = Number(carSlider.value);
            carLbl.textContent = total;
            vehicles = [];
            if (realWays.length === 0) return;

            const selectedWays = realWays.filter(w => w.selected);
            const mainWays = realWays.filter(w => ["trunk", "primary", "secondary"].includes(w.highway));
            const fallbackPool = mainWays.length > 0 ? mainWays : realWays;

            for (let i = 0; i < total; i++) {{
                let way;
                if (selectedWays.length > 0 && i % 2 === 0) {{
                    way = selectedWays[i % selectedWays.length];
                }} else {{
                    way = fallbackPool[i % fallbackPool.length];
                }}

                let dir = (i % 2 === 0) ? 1 : -1;
                if (way.rule === "oneway_dir1") dir = 1;
                else if (way.rule === "oneway_dir2") dir = -1;

                const isBus = (i % 9 === 0) && ["trunk", "primary", "secondary"].includes(way.highway);
                // Бодит масштабтай аажуу, жигд хурд
                const baseSpeed = isBus ? 0.42 : (0.55 + Math.random() * 0.25); // pixels per frame

                vehicles.push({{
                    way: way,
                    segIdx: Math.floor(Math.random() * (way.coords.length - 1)),
                    t: Math.random(),
                    dir: dir,
                    isBus: isBus,
                    curSpeed: baseSpeed,
                    baseSpeed: baseSpeed,
                    stopped: false
                }});
            }}
        }}

        function drawRoadsOverlay() {{
            realWays.forEach(w => {{
                const isOneWay = w.rule.startsWith("oneway");
                let color = "#0284c7";
                let width = (w.highway === "trunk" || w.highway === "primary") ? 3.5 : 2.2;
                let alpha = 0.36;

                if (w.selected) {{
                    color = "#f97316"; // Сонгосон гудамж / олон цэгээр холбосон коридор тод улбар шар
                    width = 6.0;
                    alpha = 0.85;
                }} else if (isOneWay) {{
                    color = "#10b981";
                    width = 4.5;
                    alpha = 0.72;
                }} else if (w.rule === "lane_blocked") {{
                    color = "#ef4444";
                    width = 4.5;
                    alpha = 0.72;
                }}

                ctx.save();
                ctx.strokeStyle = color;
                ctx.globalAlpha = alpha;
                ctx.lineWidth = width;
                ctx.lineCap = "round";
                ctx.lineJoin = "round";
                ctx.beginPath();
                w.coords.forEach((c, idx) => {{
                    const pt = map.latLngToContainerPoint(c);
                    if (idx === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }});
                ctx.stroke();

                // 1 чиг эсвэл сонгосон зам дээр чиглэлийн жижиг сум зурах
                if ((w.selected || isOneWay) && w.coords.length >= 2) {{
                    const mid = Math.floor((w.coords.length - 1) / 2);
                    const p1 = map.latLngToContainerPoint(w.coords[mid]);
                    const p2 = map.latLngToContainerPoint(w.coords[mid + 1]);
                    let ang = Math.atan2(p2.y - p1.y, p2.x - p1.x);
                    if (w.rule === "oneway_dir2") ang += Math.PI;
                    const mx = (p1.x + p2.x) / 2;
                    const my = (p1.y + p2.y) / 2;

                    ctx.globalAlpha = 0.95;
                    ctx.translate(mx, my);
                    ctx.rotate(ang);
                    ctx.fillStyle = "#fef08a";
                    ctx.beginPath();
                    ctx.moveTo(6, 0);
                    ctx.lineTo(-3.5, -3.5);
                    ctx.lineTo(-3.5, 3.5);
                    ctx.closePath();
                    ctx.fill();
                }}
                ctx.restore();
            }});

            // Хэрэглэгчийн хатгасан 4-5+ цэгүүдийг холбосон шугам зурах
            if (pinnedPoints.length >= 2) {{
                ctx.save();
                ctx.strokeStyle = "#fb923c";
                ctx.lineWidth = 2.5;
                ctx.setLineDash([5, 5]);
                ctx.beginPath();
                pinnedPoints.forEach((ll, idx) => {{
                    const pt = map.latLngToContainerPoint(ll);
                    if (idx === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }});
                ctx.stroke();
                ctx.restore();
            }}
        }}

        function getCarScreenState(v) {{
            const coords = v.way.coords;
            const i = Math.max(0, Math.min(coords.length - 2, v.segIdx));
            const p1 = map.latLngToContainerPoint(coords[i]);
            const p2 = map.latLngToContainerPoint(coords[i + 1]);

            const dx = p2.x - p1.x;
            const dy = p2.y - p1.y;
            const segLen = Math.hypot(dx, dy) || 1;
            let angle = Math.atan2(dy, dx);
            if (v.dir < 0) angle += Math.PI;

            // Нарийхан бодит эгнээний шилжилт (2.4px)
            const perp = angle + Math.PI / 2;
            const laneOffset = 2.4;
            const x = p1.x + dx * v.t + Math.cos(perp) * laneOffset;
            const y = p1.y + dy * v.t + Math.sin(perp) * laneOffset;

            return {{ x, y, angle, segLen }};
        }}

        // Жижиг нарийвчлалтай тээврийн хэрэгсэл зурах
        function drawMicroVehicle(st, isBus, stopped, isSelectedWay) {{
            ctx.save();
            ctx.translate(st.x, st.y);
            ctx.rotate(st.angle);

            const L = isBus ? 8.2 : 5.4;
            const W = isBus ? 3.2 : 2.6;

            // Их бие
            ctx.fillStyle = isBus ? "#f59e0b" : (isSelectedWay ? "#fb923c" : "#1d4ed8");
            ctx.fillRect(-L / 2, -W / 2, L, W);

            // Дээвэр/шил
            ctx.fillStyle = "#e2e8f0";
            ctx.fillRect(-L * 0.1, -W * 0.3, L * 0.32, W * 0.6);

            // Тоормосны улаан цэг
            if (stopped) {{
                ctx.fillStyle = "#ef4444";
                ctx.fillRect(-L / 2 - 0.8, -W * 0.35, 1.0, W * 0.7);
            }}

            ctx.restore();
        }}

        function stepSim() {{
            tick++;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            drawRoadsOverlay();

            if (vehicles.length === 0) return;

            const env = envSel.value;
            const envFactor = env === "slippery" ? 0.72 : (env === "rush_hour" ? 0.82 : 1.0);
            const greenPhase = Math.sin(tick * 0.025) > 0;

            const states = vehicles.map(v => getCarScreenState(v));
            let speedSum = 0;
            let stoppedCount = 0;

            for (let i = 0; i < vehicles.length; i++) {{
                const v = vehicles[i];
                const s = states[i];
                const rule = v.way.rule;
                let blocked = false;

                // 1. Урд яваа машинтай зай барих (жижиг масштаб: 9px)
                for (let j = 0; j < vehicles.length; j++) {{
                    if (i === j) continue;
                    const o = vehicles[j];
                    if (v.way.id === o.way.id && v.dir === o.dir) {{
                        const os = states[j];
                        const dx = os.x - s.x;
                        const dy = os.y - s.y;
                        const dist = Math.hypot(dx, dy);
                        const dot = dx * Math.cos(s.angle) + dy * Math.sin(s.angle);
                        if (dot > 0 && dist < (v.isBus ? 11.5 : 8.8)) {{
                            blocked = true;
                            break;
                        }}
                    }}
                }}

                // 2. Уулзварын төгсгөл дээрх гэрлэн дохионы саатал
                if (!blocked && ((v.dir > 0 && v.t > 0.86) || (v.dir < 0 && v.t < 0.14))) {{
                    const isEW = Math.abs(Math.cos(s.angle)) > Math.abs(Math.sin(s.angle));
                    if ((isEW && !greenPhase) || (!isEW && greenPhase)) {{
                        if ((v.way.id + i) % 3 === 0) blocked = true;
                    }}
                }}

                // 3. 1 эгнээ хаагдсан үеийн саатал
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
                    const target = v.baseSpeed * envFactor * ruleFactor;
                    v.curSpeed = Math.min(target, v.curSpeed + 0.03);
                    v.stopped = false;
                }}

                // Пикселийн хурдыг сегментийн уртад хувааж бодитоор шилжүүлнэ (хэт хурдан үсрэхгүй)
                const dt = v.curSpeed / Math.max(12, s.segLen);
                v.t += dt * v.dir;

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
                drawMicroVehicle(s, v.isBus, v.stopped, v.way.selected);
            }}

            // 4. Доод хэсгийн Дундаж хурд, Түгжрэл, Ослын эрсдэлийн тооцоолуур
            const BASE_SPEED = 25.0;
            const BASE_CONGEST = 26;
            const BASE_RISK = 52;

            const meanPxSpeed = speedSum / Math.max(1, vehicles.length);
            const kmh = Math.max(6.5, Math.min(54.0, (meanPxSpeed / 0.56) * BASE_SPEED));
            const speedDelta = kmh - BASE_SPEED;

            const congestPct = Math.min(95, Math.round((stoppedCount / Math.max(1, vehicles.length)) * 100));
            const congestDelta = congestPct - BASE_CONGEST;

            const activeRule = ruleSel.value;
            let riskScore = BASE_RISK + (vehicles.length - 90) * 0.14 + (congestPct - BASE_CONGEST) * 0.42;
            if (activeRule.startsWith("oneway")) riskScore -= 14;
            if (activeRule === "no_left_turn") riskScore -= 11;
            if (activeRule === "lane_blocked") riskScore += 18;
            if (env === "slippery") riskScore += 16;
            riskScore = Math.max(12, Math.min(100, Math.round(riskScore)));
            const riskDelta = riskScore - BASE_RISK;

            // UI шинэчлэх
            const speedEl = document.getElementById("kpiAvgSpeed");
            const speedDiffEl = document.getElementById("kpiSpeedDelta");
            speedEl.textContent = kmh.toFixed(1) + " км/ц";
            if (speedDelta > 0.5) {{
                speedEl.style.color = "#34d399";
                speedDiffEl.textContent = "▲ +" + speedDelta.toFixed(1) + " км/ц нэмэгдсэн";
                speedDiffEl.className = "m-diff good";
            }} else if (speedDelta < -0.5) {{
                speedEl.style.color = "#f87171";
                speedDiffEl.textContent = "▼ " + speedDelta.toFixed(1) + " км/ц хасагдсан";
                speedDiffEl.className = "m-diff bad";
            }} else {{
                speedEl.style.color = "#38bdf8";
                speedDiffEl.textContent = "● Суурь хурдтай ойролцоо (25.0 км/ц)";
                speedDiffEl.className = "m-diff flat";
            }}

            const congEl = document.getElementById("kpiCongest");
            const congDiffEl = document.getElementById("kpiCongestDelta");
            congEl.textContent = congestPct + "%";
            if (congestDelta < -3) {{
                congEl.style.color = "#34d399";
                congDiffEl.textContent = "▼ " + Math.abs(congestDelta) + "% сийрэгжсэн (Зогссон: " + stoppedCount + ")";
                congDiffEl.className = "m-diff good";
            }} else if (congestDelta > 3) {{
                congEl.style.color = "#f87171";
                congDiffEl.textContent = "▲ +" + congestDelta + "% түгжрэл нэмэгдсэн (Зогссон: " + stoppedCount + ")";
                congDiffEl.className = "m-diff bad";
            }} else {{
                congEl.style.color = "#fbbf24";
                congDiffEl.textContent = "● Хэвийн (Зогссон: " + stoppedCount + " т/х)";
                congDiffEl.className = "m-diff flat";
            }}

            const riskEl = document.getElementById("kpiAccRisk");
            const riskDiffEl = document.getElementById("kpiRiskDelta");
            const rLabel = riskScore >= 70 ? "ИХ ЭРСДЭЛ" : (riskScore <= 42 ? "БАГА ЭРСДЭЛ" : "ДУНД");
            riskEl.textContent = rLabel + " (" + riskScore + ")";
            if (riskDelta < -3) {{
                riskEl.style.color = "#34d399";
                riskDiffEl.textContent = "▼ Ослын эрсдэл " + Math.abs(riskDelta) + " нэгжээр БАГА";
                riskDiffEl.className = "m-diff good";
            }} else if (riskDelta > 3) {{
                riskEl.style.color = "#f87171";
                riskDiffEl.textContent = "▲ Ослын эрсдэл +" + riskDelta + " нэгжээр ИХ";
                riskDiffEl.className = "m-diff bad";
            }} else {{
                riskEl.style.color = "#38bdf8";
                riskDiffEl.textContent = "● Эрсдэл хэвийн түвшинд";
                riskDiffEl.className = "m-diff flat";
            }}

            const throughput = Math.round(kmh * vehicles.length * 1.15);
            document.getElementById("kpiFlowRate").textContent = throughput.toLocaleString() + " т/ц";
            const confEl = document.getElementById("kpiConflictInfo");

            if (congestPct >= 50 || riskScore >= 72) {{
                confEl.textContent = "⚠️ Зөрчилт огтлолцол ихэссэн";
                confEl.className = "m-diff bad";
                alertPill.textContent = "🚨 АНХААР: Түгжрэл/огтлолцлын эрсдэл өндөр (" + congestPct + "%)";
                alertPill.classList.add("danger");
                mapBox.classList.add("danger-border");
                triggerBeep();
            }} else if (congestPct <= 20 && riskScore <= 44) {{
                confEl.textContent = "✅ Сийрэг, аюулгүй урсгал";
                confEl.className = "m-diff good";
                alertPill.textContent = "✅ Урсгал сийрэгжиж, ослын эрсдэл буурлаа";
                alertPill.classList.remove("danger");
                mapBox.classList.remove("danger-border");
            }} else {{
                confEl.textContent = "Огтлолцол хэвийн";
                confEl.className = "m-diff flat";
                alertPill.textContent = "🟢 Бодит " + realWays.length + " замын сүлжээ хянагдаж байна";
                alertPill.classList.remove("danger");
                mapBox.classList.remove("danger-border");
            }}
        }}

        // 5. Газрын зураг дээр 4-5+ цэг товшиж холбох интерактив үйлдэл
        map.on("click", function(e) {{
            if (!pinMode) return;
            pinnedPoints.push(e.latlng);
            const idx = pinnedPoints.length;
            const marker = L.circleMarker(e.latlng, {{
                radius: 6,
                color: "#ffffff",
                weight: 2,
                fillColor: "#ea580c",
                fillOpacity: 1
            }}).addTo(map);
            marker.bindTooltip("Цэг #" + idx, {{ permanent: true, direction: "top", offset: [0, -6] }});
            pinMarkers.push(marker);

            pinBtn.textContent = "📍 Олон цэг холбох (" + idx + " цэг)";
            if (idx >= 2) {{
                pinHint.textContent = "✅ " + idx + " цэг холбогдлоо! Дээд цэснээс урсгал чиглэл/эргэлтийн горимоо сонгоно уу.";
                applySelectionAndRules();
                spawnMicroVehicles();
            }} else {{
                pinHint.textContent = "📍 1-р цэг тавигдлаа. Дараагийн 2, 3, 4, 5 дахь цэгүүдийг зам дагуу товшино уу.";
            }}
        }});

        pinBtn.addEventListener("click", function() {{
            pinMode = !pinMode;
            if (pinMode) {{
                this.classList.add("active-pin");
                pinHint.textContent = "🖱️ Газрын зураг дээрх авто зам дагуу 4–5 цэг дараалан товшино уу...";
            }} else {{
                this.classList.remove("active-pin");
                pinHint.textContent = "💡 Цэг хатгах горим түр зогслоо (" + pinnedPoints.length + " цэг идэвхтэй).";
            }}
        }});

        document.getElementById("btnClearPins").addEventListener("click", function() {{
            pinnedPoints = [];
            pinMarkers.forEach(m => map.removeLayer(m));
            pinMarkers = [];
            pinBtn.textContent = "📍 Олон цэг холбох (0 цэг)";
            pinHint.textContent = "💡 'Олон цэг холбох' товч дараад газрын зураг дээр 4–5+ цэг товшиж маршрут үүсгэнэ үү";
            applySelectionAndRules();
            spawnMicroVehicles();
        }});

        searchBox.addEventListener("change", function() {{
            selectedRoadName = this.value;
            applySelectionAndRules();
            const matched = realWays.filter(w => w.selected);
            if (matched.length > 0) {{
                const allPts = matched.flatMap(w => w.coords);
                map.fitBounds(L.latLngBounds(allPts), {{ padding: [50, 50], maxZoom: 16 }});
            }}
            spawnMicroVehicles();
        }});

        ruleSel.addEventListener("change", function() {{
            applySelectionAndRules();
            spawnMicroVehicles();
        }});

        function updateCarSlider(val) {{
            const c = Math.max(20, Math.min(220, Number(val)));
            carSlider.value = c;
            carLbl.textContent = c;
            spawnMicroVehicles();
        }}

        document.getElementById("btnMinusCars").addEventListener("click", () => updateCarSlider(Number(carSlider.value) - 15));
        document.getElementById("btnPlusCars").addEventListener("click", () => updateCarSlider(Number(carSlider.value) + 15));
        carSlider.addEventListener("input", () => updateCarSlider(carSlider.value));
        envSel.addEventListener("change", spawnMicroVehicles);

        document.getElementById("btnPauseSim").addEventListener("click", function() {{
            running = !running;
            this.textContent = running ? "⏸ Зогсоох" : "▶️ Үргэлжлүүлэх";
        }});

        soundBtn.addEventListener("click", function() {{
            soundOn = !soundOn;
            if (soundOn) {{
                this.textContent = "🔊 Сигнаал: Асаалттай";
                this.className = "sound-on";
                triggerBeep();
            }} else {{
                this.textContent = "🔇 Сигнаал";
                this.className = "sound-off";
            }}
        }});

        document.getElementById("btnReloadOsm").addEventListener("click", fetchRealOsmRoads);

        function animate() {{
            if (running) stepSim();
            requestAnimationFrame(animate);
        }}

        fetchRealOsmRoads();
        animate();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(sim_html, height=625)
