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
    "Улаанбаатар (Төв хэсэг)": (47.9182, 106.9176, 14),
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
    Гаднын Overpass серверээс байнга татаж гацахгүй, зөвхөн газрын зураг дээрх
    сонгосон/холбосон маршрут дээр 2 эгнээ, 4 эгнээ, 1 чиг, эсрэг чигийн туршилт хийдэг горим.
    """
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
            .cmd-panel {
                background: #1e293b;
                border: 1px solid #475569;
                border-radius: 8px;
                padding: 8px;
                margin-bottom: 8px;
            }
            .ctrl-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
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
            button {
                background: #0284c7;
                color: #fff;
                border: none;
                border-radius: 6px;
                padding: 5px 10px;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
            }
            button.start-test { background: #16a34a; padding: 6px 12px; font-size: 12px; }
            button.sec { background: #334155; }
            button.pin-on { background: #ea580c; }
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
            .pin-tip {
                position: absolute;
                top: 8px; left: 48px;
                z-index: 650;
                background: rgba(15, 23, 42, 0.90);
                border: 1px solid rgba(251, 146, 60, 0.7);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #fed7aa;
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
        <div class="cmd-panel">
            <div class="ctrl-grid">
                <div class="ctrl-box">
                    <label>1️⃣ Туршилтын маршрут сонгох (эсвэл 4–5+ цэг зур)</label>
                    <select id="presetRouteSelect">
                        <option value="custom_pins">Зураг дээр товшиж холбосон цэгүүд</option>
                        <option value="peace_ave">Энхтайваны өргөн чөлөө (Баруун 4 → Талбай → Зүүн 4)</option>
                        <option value="baga_toiruu">Бага тойруу (УИД → Тэнгис → МУИС → Багшийн дээд)</option>
                        <option value="ikh_toiruu">Их тойруу (Баруун 4 → Баянбүрд → 100 айл → Зүүн 4)</option>
                        <option value="narny_zam">Нарны зам (Нарны гүүр → Энхтайваны гүүр → Нарантуул)</option>
                    </select>
                </div>
                <div class="ctrl-box">
                    <label>2️⃣ Урсгал & эгнээний горим</label>
                    <select id="laneFlowSelect">
                        <option value="two_way_4lanes">Эсрэг чиглэл (4 эгнээ: 2+2)</option>
                        <option value="oneway_4lanes">1 чиг (4 эгнээ өргөн урсгал)</option>
                        <option value="oneway_2lanes">1 чиг (2 эгнээ)</option>
                        <option value="two_way_2lanes">Эсрэг чиглэл (2 эгнээ: 1+1)</option>
                    </select>
                </div>
                <div class="ctrl-box">
                    <label>🚗 Туршилтын машин (хэсэгт): <span id="testCarLbl">16</span></label>
                    <input id="testCarSlider" type="range" min="4" max="36" step="2" value="16" />
                </div>
                <div class="ctrl-box">
                    <label>🚦 Гарц / дохионы хүлээлт</label>
                    <select id="signalWaitSelect">
                        <option value="normal">Хэвийн дохио / гарц</option>
                        <option value="heavy_crosswalk">Явган гарц ачаалалтай</option>
                        <option value="clear_corridor">Чөлөөт урсгал (саатал бага)</option>
                    </select>
                </div>
            </div>

            <div class="cmd-actions">
                <div class="btn-group">
                    <button id="btnStartTest" class="start-test">▶️ Туршилт эхлүүлэх</button>
                    <button id="btnDrawPins" class="pin-on">📍 Цэг товших (4)</button>
                    <button id="btnClearPins" class="sec">✖ Цэг цэвэрлэх</button>
                    <button id="btnToggleRun">⏸ Зогсоох</button>
                    <button id="btnSound" class="sig-off">🔇 Сигнаал</button>
                </div>
                <div style="color:#38bdf8; font-size:11px;">
                    Бүс: <b>__AREA__</b> | УБ осол: <b>__ACC_COUNT__</b>
                </div>
            </div>
        </div>

        <div id="mapFrame">
            <div id="osmMapDiv"></div>
            <canvas id="trafficCanvas"></canvas>
            <div id="pinTipBox" class="pin-tip">💡 Зураг дээр 4–5+ цэг товшоод "▶️ Туршилт эхлүүлэх" дарна уу (Гаднын сервер татахгүй, гацахгүй)</div>
            <div id="topStatusBadge" class="top-badge">🟢 Туршилтын горим бэлэн</div>
        </div>

        <div class="kpi-panel">
            <div class="kpi-box">
                <div class="k-lbl">Дундаж хурд</div>
                <div id="kSpeed" class="k-val" style="color:#34d399;">25.0 км/ц</div>
                <div id="kSpeedSub" class="k-sub neu">Суурь: 25.0 км/ц</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Гарц/дохионд зогсох цаг</div>
                <div id="kWait" class="k-val" style="color:#fbbf24;">12.0 сек</div>
                <div id="kWaitSub" class="k-sub neu">Түгжрэл: 0%</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Ослын эрсдэлийн индекс</div>
                <div id="kRisk" class="k-val" style="color:#38bdf8;">ДУНД (50)</div>
                <div id="kRiskSub" class="k-sub neu">Хэвийн түвшин</div>
            </div>
            <div class="kpi-box">
                <div class="k-lbl">Эгнээний нэвтрүүлэлт</div>
                <div id="kFlow" class="k-val" style="color:#c084fc;">-- т/ц</div>
                <div id="kFlowSub" class="k-sub neu">Туршилтын зурвас</div>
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

        const PRESETS = {
            peace_ave: [
                { lat: 47.9173, lng: 106.8825 },
                { lat: 47.9182, lng: 106.9035 },
                { lat: 47.9188, lng: 106.9176 },
                { lat: 47.9185, lng: 106.9355 },
                { lat: 47.9176, lng: 106.9565 }
            ],
            baga_toiruu: [
                { lat: 47.9182, lng: 106.9035 },
                { lat: 47.9242, lng: 106.9065 },
                { lat: 47.9245, lng: 106.9245 },
                { lat: 47.9188, lng: 106.9260 }
            ],
            ikh_toiruu: [
                { lat: 47.9173, lng: 106.8825 },
                { lat: 47.9265, lng: 106.8890 },
                { lat: 47.9288, lng: 106.9115 },
                { lat: 47.9282, lng: 106.9345 },
                { lat: 47.9176, lng: 106.9565 }
            ],
            narny_zam: [
                { lat: 47.9098, lng: 106.8895 },
                { lat: 47.9102, lng: 106.9185 },
                { lat: 47.9106, lng: 106.9380 },
                { lat: 47.9110, lng: 106.9680 }
            ]
        };

        const presetSel = document.getElementById("presetRouteSelect");
        const laneFlowSel = document.getElementById("laneFlowSelect");
        const carSlider = document.getElementById("testCarSlider");
        const carLbl = document.getElementById("testCarLbl");
        const signalSel = document.getElementById("signalWaitSelect");
        const drawPinBtn = document.getElementById("btnDrawPins");
        const pinTipBox = document.getElementById("pinTipBox");
        const statusBadge = document.getElementById("topStatusBadge");
        const soundBtn = document.getElementById("btnSound");

        // Эхний туршилтын маршрут (4 цэг)
        let testPoints = [
            { lat: 47.9173, lng: 106.8825 },
            { lat: 47.9182, lng: 106.9035 },
            { lat: 47.9188, lng: 106.9176 },
            { lat: 47.9176, lng: 106.9565 }
        ];
        let pinMarkers = [];
        let pinClickMode = true;
        let running = true;
        let soundOn = false;
        let audioCtx = null;
        let lastBeep = 0;
        let cars = [];
        let tick = 0;

        function syncPinMarkers() {
            pinMarkers.forEach(m => map.removeLayer(m));
            pinMarkers = [];
            testPoints.forEach((pt, idx) => {
                const mk = L.circleMarker([pt.lat, pt.lng], {
                    radius: 6, color: "#ffffff", weight: 2, fillColor: "#ea580c", fillOpacity: 1
                }).addTo(map);
                mk.bindTooltip("Цэг #" + (idx + 1), { permanent: true, direction: "top", offset: [0, -6] });
                pinMarkers.push(mk);
            });
            drawPinBtn.textContent = "📍 Цэг товших (" + testPoints.length + ")";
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

        function getModeConfig() {
            const m = laneFlowSel.value;
            if (m === "oneway_4lanes") return { lanes: 4, oneWay: true, dirMode: "fwd", speedMult: 1.24, riskAdj: -14 };
            if (m === "oneway_2lanes") return { lanes: 2, oneWay: true, dirMode: "fwd", speedMult: 1.08, riskAdj: -10 };
            if (m === "two_way_2lanes") return { lanes: 2, oneWay: false, dirMode: "both", speedMult: 0.86, riskAdj: +12 };
            return { lanes: 4, oneWay: false, dirMode: "both", speedMult: 1.0, riskAdj: 0 }; // two_way_4lanes
        }

        function buildTestCars() {
            const count = Number(carSlider.value);
            carLbl.textContent = count;
            cars = [];
            if (testPoints.length < 2) return;

            const cfg = getModeConfig();
            for (let i = 0; i < count; i++) {
                const dir = cfg.oneWay ? 1 : (i % 2 === 0 ? 1 : -1);
                const laneSlot = i % cfg.lanes;
                cars.push({
                    segIdx: i % (testPoints.length - 1),
                    t: (i / count),
                    dir: dir,
                    laneSlot: laneSlot,
                    lanesTotal: cfg.lanes,
                    oneWay: cfg.oneWay,
                    speed: 0.0022 + (laneSlot * 0.00025),
                    baseSpeed: 0.0022 + (laneSlot * 0.00025),
                    stopped: false,
                    waitSec: 0
                });
            }
        }

        function getCarScreenPos(c) {
            const zScale = Math.max(0.85, Math.min(1.8, Math.pow(1.18, map.getZoom() - 14)));
            const i = Math.max(0, Math.min(testPoints.length - 2, c.segIdx));
            const a = map.latLngToContainerPoint([testPoints[i].lat, testPoints[i].lng]);
            const b = map.latLngToContainerPoint([testPoints[i + 1].lat, testPoints[i + 1].lng]);

            const dx = b.x - a.x;
            const dy = b.y - a.y;
            let ang = Math.atan2(dy, dx);
            if (c.dir < 0) ang += Math.PI;

            const perp = ang + Math.PI / 2;
            const gap = 3.6 * zScale;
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

        function drawCorridorAndCars() {
            const zScale = Math.max(0.85, Math.min(1.8, Math.pow(1.18, map.getZoom() - 14)));
            const cfg = getModeConfig();

            if (testPoints.length >= 2) {
                // Зурсан маршрутын зурвас
                ctx.save();
                ctx.strokeStyle = cfg.oneWay ? "#10b981" : "#f97316";
                ctx.globalAlpha = 0.85;
                ctx.lineWidth = (cfg.lanes >= 4 ? 10 : 6) * zScale;
                ctx.lineCap = "round";
                ctx.lineJoin = "round";
                ctx.beginPath();
                testPoints.forEach((pt, idx) => {
                    const sp = map.latLngToContainerPoint([pt.lat, pt.lng]);
                    if (idx === 0) ctx.moveTo(sp.x, sp.y);
                    else ctx.lineTo(sp.x, sp.y);
                });
                ctx.stroke();

                // Эсрэг чиглэлийн горим үед төв тусгаарлах шугам
                if (!cfg.oneWay) {
                    ctx.strokeStyle = "#fef08a";
                    ctx.lineWidth = 1.4;
                    ctx.setLineDash([5, 5]);
                    ctx.beginPath();
                    testPoints.forEach((pt, idx) => {
                        const sp = map.latLngToContainerPoint([pt.lat, pt.lng]);
                        if (idx === 0) ctx.moveTo(sp.x, sp.y);
                        else ctx.lineTo(sp.x, sp.y);
                    });
                    ctx.stroke();
                    ctx.setLineDash([]);
                }
                ctx.restore();
            }

            tick++;
            const sigMode = signalSel.value;
            const redPhase = sigMode === "clear_corridor"
                ? (Math.sin(tick * 0.025) < -0.85)
                : (sigMode === "heavy_crosswalk" ? (Math.sin(tick * 0.03) < 0.35) : (Math.sin(tick * 0.03) < -0.15));

            let speedSum = 0, stoppedCnt = 0, waitSum = 0;

            for (let i = 0; i < cars.length; i++) {
                const c = cars[i];
                const pos = getCarScreenPos(c);

                // Гарц/дохионы орчим зогсох (сегментийн төгсгөлд)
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

                // Маршрутын төгсгөлд хүрэхэд эсрэг чиг эсвэл эхлэл рүү эргэж зорчино (алга болохгүй)
                if (c.t >= 1) {
                    c.t = 0;
                    c.segIdx++;
                    if (c.segIdx >= testPoints.length - 1) {
                        if (cfg.oneWay) {
                            c.segIdx = 0;
                            c.t = 0.01;
                        } else {
                            c.dir = -1;
                            c.segIdx = testPoints.length - 2;
                            c.t = 0.98;
                        }
                    }
                } else if (c.t <= 0) {
                    c.t = 1;
                    c.segIdx--;
                    if (c.segIdx < 0) {
                        c.dir = 1;
                        c.segIdx = 0;
                        c.t = 0.02;
                    }
                }

                speedSum += c.speed;

                // Тод машин зурах
                ctx.save();
                ctx.translate(pos.x, pos.y);
                ctx.rotate(pos.ang);
                const L = 8.5 * zScale;
                const W = 4.0 * zScale;
                ctx.fillStyle = c.dir > 0 ? "#ffffff" : "#38bdf8";
                ctx.strokeStyle = "#0f172a";
                ctx.lineWidth = 1.2;
                ctx.beginPath();
                ctx.rect(-L / 2, -W / 2, L, W);
                ctx.fill();
                ctx.stroke();
                if (c.stopped) {
                    ctx.fillStyle = "#ef4444";
                    ctx.fillRect(-L / 2 - 1, -W / 2, 1.5, W);
                }
                ctx.restore();
            }

            // Тооцооллын үзүүлэлтүүд
            const avgKmh = Math.max(8.0, Math.min(52.0, ((speedSum / Math.max(1, cars.length)) / 0.0023) * 25.0));
            const speedDiff = avgKmh - 25.0;
            const congestPct = Math.min(95, Math.round((stoppedCnt / Math.max(1, cars.length)) * 100));
            const avgWait = Math.max(2.0, Math.min(80.0, (waitSum / Math.max(1, cars.length)) * (sigMode === "heavy_crosswalk" ? 1.4 : 0.8)));

            let risk = 50 + cfg.riskAdj + (cars.length - 16) * 0.4 + (congestPct - 20) * 0.35;
            risk = Math.max(15, Math.min(98, Math.round(risk)));
            const riskDiff = risk - 50;

            const spEl = document.getElementById("kSpeed");
            const spSub = document.getElementById("kSpeedSub");
            spEl.textContent = avgKmh.toFixed(1) + " км/ц";
            spSub.textContent = (speedDiff >= 0 ? "▲ +" : "▼ ") + speedDiff.toFixed(1) + " км/ц (суурь 25.0)";
            spSub.className = "k-sub " + (speedDiff > 0.4 ? "pos" : (speedDiff < -0.4 ? "neg" : "neu"));

            document.getElementById("kWait").textContent = avgWait.toFixed(1) + " сек";
            document.getElementById("kWaitSub").textContent = "Түгжрэл: " + congestPct + "% | Зогссон: " + stoppedCnt;

            const rkEl = document.getElementById("kRisk");
            const rkSub = document.getElementById("kRiskSub");
            rkEl.textContent = (risk >= 68 ? "ИХ " : (risk <= 40 ? "БАГА " : "ДУНД ")) + "(" + risk + ")";
            rkSub.textContent = riskDiff < -2 ? "▼ Эрсдэл БАГАССАН" : (riskDiff > 2 ? "▲ Эрсдэл ИХЭССЭН" : "● Хэвийн түвшин");
            rkSub.className = "k-sub " + (riskDiff < -2 ? "pos" : (riskDiff > 2 ? "neg" : "neu"));

            document.getElementById("kFlow").textContent = Math.round(avgKmh * cfg.lanes * 18).toLocaleString() + " т/ц";
            document.getElementById("kFlowSub").textContent = cfg.lanes + " эгнээ | " + (cfg.oneWay ? "1 чиг" : "Эсрэг чиг");

            if (congestPct >= 55 || risk >= 72) {
                statusBadge.textContent = "🚨 Анхаар: Зогсолт/эрсдэл нэмэгдлээ (" + congestPct + "%)";
                playBeep();
            } else {
                statusBadge.textContent = "🟢 " + cfg.lanes + " эгнээ | " + testPoints.length + " цэгтэй маршрут";
            }
        }

        map.on("click", function(e) {
            if (!pinClickMode) return;
            presetSel.value = "custom_pins";
            testPoints.push({ lat: e.latlng.lat, lng: e.latlng.lng });
            syncPinMarkers();
            buildTestCars();
            pinTipBox.textContent = "✅ " + testPoints.length + " цэг холбогдлоо! Горимоо сонгоод '▶️ Туршилт эхлүүлэх' дарна уу.";
        });

        drawPinBtn.addEventListener("click", function() {
            pinClickMode = !pinClickMode;
            this.classList.toggle("pin-on", pinClickMode);
            pinTipBox.textContent = pinClickMode ? "🖱️ Зураг дээр 4–5+ цэг товшино уу..." : "Цэг нэмэх горим түр зогслоо.";
        });

        document.getElementById("btnClearPins").addEventListener("click", function() {
            testPoints = [];
            syncPinMarkers();
            buildTestCars();
            pinTipBox.textContent = "💡 Цэгүүд цэвэрлэгдлээ. Газрын зураг дээр шинэ цэгүүд товшино уу.";
        });

        presetSel.addEventListener("change", function() {
            if (PRESETS[this.value]) {
                testPoints = JSON.parse(JSON.stringify(PRESETS[this.value]));
                syncPinMarkers();
                buildTestCars();
            }
        });

        document.getElementById("btnStartTest").addEventListener("click", function() {
            running = true;
            document.getElementById("btnToggleRun").textContent = "⏸ Зогсоох";
            buildTestCars();
            statusBadge.textContent = "▶️ Туршилт эхэллээ (" + laneFlowSel.options[laneFlowSel.selectedIndex].text + ")";
        });

        laneFlowSel.addEventListener("change", buildTestCars);
        signalSel.addEventListener("change", buildTestCars);
        carSlider.addEventListener("input", buildTestCars);

        document.getElementById("btnToggleRun").addEventListener("click", function() {
            running = !running;
            this.textContent = running ? "⏸ Зогсоох" : "▶️ Үргэлжлүүлэх";
        });

        soundBtn.addEventListener("click", function() {
            soundOn = !soundOn;
            this.textContent = soundOn ? "🔊 Сигнаал: Асаалттай" : "🔇 Сигнаал";
            this.className = soundOn ? "sig-on" : "sig-off";
            if (soundOn) playBeep();
        });

        function loop() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (running) drawCorridorAndCars();
            requestAnimationFrame(loop);
        }

        syncPinMarkers();
        buildTestCars();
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
    components.html(final_html, height=620)


def _render_weather_and_live_traffic(ub_acc_count: int = 0):
    with st.expander("🌤️ Цаг агаарын аюултай үзэгдлийн сэрэмжлүүлэг & 🚦 УБ замын хөдөлгөөний туршилт", expanded=True):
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
            ub_area = st.selectbox("УБ замын хөдөлгөөний бүс:", list(UB_DISTRICTS_COORDS.keys()), key="ub_traffic_zone")
            _render_ub_micro_traffic_sim(ub_area, ub_acc_count=ub_acc_count)
            st.caption("🚗 Зураг дээр 4–5+ цэг холбоод 4 эгнээ/2 эгнээ, 1 чиг/эсрэг чигийн горимоор хурд ба эрсдэлийн туршилт хийнэ.")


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
        st.info("ℹ️ Excel дата файл (`shaltgaan.xlsx` эсвэл `10_sar_nas_baralt.xlsx`) олдсонгүй ч цаг агаар болон Улаанбаатар хотын замын туршилт бэлэн ажиллаж байна.")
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
