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
    "Баруун 4 зам (Уулзвар)": (47.9173, 106.8825, 16),
    "Зүүн 4 зам (Уулзвар)": (47.9176, 106.9565, 16),
    "Төв шуудан / Сүхбаатарын талбай": (47.9188, 106.9176, 16),
    "Багшийн дээд (5 салаа/Уулзвар)": (47.9188, 106.9260, 16),
    "Энхтайваны гүүр - Нарны зам": (47.9102, 106.9185, 16),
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
    Бодит 2D гудамж замын газрын зураг дээрх уулзварын хэлбэр хийцэд тулгуурлан 3D загварчлал хийх,
    4 эсвэл 5 салаа чиглэлээс аль нэгийг сонгож 1 чигээр бүх тийш урсгал оруулах туршилт,
    эгнээний тоо & явган гарцын эрчим тооцоолуур болон зэрэгцээ 2 харьцуулах цонх.
    """
    c_lat, c_lon, c_zoom = UB_DISTRICTS_COORDS.get(ub_area, (47.9173, 106.8825, 16))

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
            button.start-test { background: #16a34a; }
            button.sec { background: #334155; }
            button.sig-on { background: #059669; }
            button.sig-off { background: #475569; }

            #mapAnd3DFrame {
                position: relative;
                width: 100%;
                height: 440px;
                border-radius: 8px;
                overflow: hidden;
                border: 2px solid #38bdf8;
                background: #1e293b;
            }
            /* Бодит 2D гудамж замын газрын зураг суурь дээр цагаан/өнгөт хэлбэртэй харагдана */
            #base2DMap {
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 100%;
                z-index: 1;
            }
            /* Бодит газрын зургийн уулзварын геометрийн дээр 3D загварыг налуугаар давхарлан зурна */
            #junc3DCanvas {
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 100%;
                z-index: 500;
                pointer-events: none;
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
            .info-strip {
                position: absolute;
                top: 8px; left: 48px;
                z-index: 700;
                background: rgba(15, 23, 42, 0.90);
                border: 1px solid rgba(56, 189, 248, 0.65);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #e0f2fe;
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
        <div class="cmd-panel">
            <div class="ctrl-grid">
                <div class="ctrl-box">
                    <label>1️⃣ Уулзварын салааны тоо (4 эсвэл 5 зам)</label>
                    <select id="armCountSelect">
                        <option value="4">4 салаа уулзвар (Хойд, Зүүн, Урд, Баруун)</option>
                        <option value="5">5 салаа уулзвар (+ Зүүн-Хойд нэмэлт салаа)</option>
                    </select>
                </div>
                <div class="ctrl-box">
                    <label>2️⃣ Салаа сонгох & 1 чигийн урсгал</label>
                    <select id="oneWayArmSelect">
                        <option value="balanced">Энгийн эсрэг урсгал (Бүх салаа 2 чиг)</option>
                        <option value="from_north_1way">Хойд талаас → 1 чиг (Бүх чигт урсана)</option>
                        <option value="from_west_1way">Баруун талаас → 1 чиг (Бүх чигт урсана)</option>
                        <option value="from_east_1way">Зүүн талаас → 1 чиг (Бүх чигт урсана)</option>
                        <option value="from_south_1way">Урд талаас → 1 чиг (Бүх чигт урсана)</option>
                        <option value="from_ne_1way">5-р салаа (Зүүн-Хойд) → 1 чиг урсгал</option>
                    </select>
                </div>
                <div class="ctrl-box">
                    <label>3️⃣ Эгнээний тоо & явган гарц</label>
                    <select id="laneAndCrossSelect">
                        <option value="lanes4_norm">4 эгнээ + хэвийн явган гарц</option>
                        <option value="lanes6_norm">6 эгнээ өргөн + хэвийн гарц</option>
                        <option value="lanes4_ped_busy">4 эгнээ + явган гарц ачаалалтай</option>
                        <option value="lanes2_norm">2 эгнээ нарийн + хэвийн гарц</option>
                    </select>
                </div>
                <div class="ctrl-box">
                    <label>🚗 Машины тоо: <span id="carNumLbl">40</span></label>
                    <input id="carNumSlider" type="range" min="10" max="120" step="2" value="40" />
                </div>
            </div>

            <div class="cmd-actions">
                <div class="btn-group">
                    <button id="btnRunSim" class="act start-test">▶️ Симуляц ажиллуулах</button>
                    <button id="btnMinus10" class="act sec">➖ 10</button>
                    <button id="btnPlus10" class="act sec">➕ 10</button>
                    <button id="btnPauseSim" class="act sec">⏸ Зогсоох</button>
                    <button id="btnSoundAlert" class="act sig-off">🔇 Сигнаал</button>
                </div>
                <div style="color:#38bdf8; font-size:11px;">
                    Уулзвар: <b>__AREA__</b> | УБ осол: <b>__ACC_COUNT__</b>
                </div>
            </div>
        </div>

        <div id="mapAnd3DFrame">
            <div id="base2DMap"></div>
            <canvas id="junc3DCanvas"></canvas>
            <div id="infoStrip" class="info-strip">🗺️ Бодит 2D гудамж замын зураг дээрх 3D уулзвар, гарц ба эгнээний урсгал</div>
            <div id="topStatusBadge" class="top-badge">🟢 3D Сүлжээ идэвхтэй</div>
        </div>

        <div class="compare-grid">
            <div class="cmp-card">
                <div class="cmp-header">
                    <span>📋 Өмнөх нөхцөл (Оргил ачааллын суурь)</span>
                    <span style="color:#94a3b8; font-size:10px;">Өөрчлөлтөөс өмнө</span>
                </div>
                <ul class="cmp-list">
                    <li><span class="lbl">Уулзварын эрчим:</span><span class="val">1,680 т/ц</span></li>
                    <li><span class="lbl">Дундаж хурд (өмнө нь):</span><span class="val">20.0 км/ц</span></li>
                    <li><span class="lbl">Гарц/дохио хүлээлт:</span><span class="val">26.0 сек</span></li>
                    <li><span class="lbl">Осол гарах эрсдэл:</span><span class="val" style="color:#fbbf24;">66 / 100 (Өндөр)</span></li>
                </ul>
            </div>

            <div class="cmp-card after">
                <div class="cmp-header">
                    <span>🚀 Туршилтын дараах өөрчлөлт</span>
                    <span id="juncConfigBadge" style="color:#38bdf8; font-size:10px;">4 салаа | 4 эгнээ</span>
                </div>
                <ul class="cmp-list">
                    <li><span class="lbl">Шинэ нэвтрүүлэх эрчим:</span><span id="outVol" class="neu">1,680 т/ц (0%)</span></li>
                    <li><span class="lbl">Дундаж хурд (одоо):</span><span id="outSpd" class="neu">20.0 км/ц (0.0)</span></li>
                    <li><span class="lbl">Гарц/дохио хүлээлт:</span><span id="outWait" class="neu">26.0 сек (0.0с)</span></li>
                    <li><span class="lbl">Осол гарах эрсдэл:</span><span id="outRisk" class="neu">66 / 100 (Өөрчлөлтгүй)</span></li>
                </ul>
            </div>
        </div>
    </div>

    <script>
    (function() {
        const LAT = __LAT__;
        const LON = __LON__;
        const ZOOM = __ZOOM__;

        // 1. Бодит 2D гудамж замын газрын зураг (Цагаан/гэгээлэг гудамж замын зураглалтай хосолсон)
        const map = L.map("base2DMap", {
            center: [LAT, LON],
            zoom: ZOOM,
            maxZoom: 19,
            minZoom: 13,
            zoomControl: true
        });

        L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
            attribution: "&copy; OpenStreetMap",
            maxZoom: 19
        }).addTo(map);

        const frame = document.getElementById("mapAnd3DFrame");
        const canvas = document.getElementById("junc3DCanvas");
        const ctx = canvas.getContext("2d");

        function resizeCanvas() {
            const r = frame.getBoundingClientRect();
            canvas.width = Math.max(320, r.width);
            canvas.height = Math.max(280, r.height);
        }
        resizeCanvas();
        window.addEventListener("resize", resizeCanvas);

        const armCountSel = document.getElementById("armCountSelect");
        const oneWayArmSel = document.getElementById("oneWayArmSelect");
        const laneCrossSel = document.getElementById("laneAndCrossSelect");
        const carSlider = document.getElementById("carNumSlider");
        const carNumLbl = document.getElementById("carNumLbl");
        const statusBadge = document.getElementById("topStatusBadge");
        const infoStrip = document.getElementById("infoStrip");
        const soundBtn = document.getElementById("btnSoundAlert");

        // Салааны өнцгүүд (радиагаар): 0=Зүүн, PI/2=Урд, PI=Баруун, -PI/2=Хойд, -PI*0.25=5-р салаа (Зүүн-Хойд)
        const ARM_DEFS_4 = [
            { idx: 0, label: "Зүүн", angle: 0 },
            { idx: 1, label: "Урд",  angle: Math.PI * 0.5 },
            { idx: 2, label: "Баруун", angle: Math.PI },
            { idx: 3, label: "Хойд", angle: -Math.PI * 0.5 }
        ];
        const ARM_DEFS_5 = [
            { idx: 0, label: "Зүүн", angle: 0 },
            { idx: 1, label: "Урд",  angle: Math.PI * 0.5 },
            { idx: 2, label: "Баруун", angle: Math.PI },
            { idx: 3, label: "Хойд", angle: -Math.PI * 0.5 },
            { idx: 4, label: "Зүүн-Хойд (5-р)", angle: -Math.PI * 0.22 }
        ];

        const COLORS = ["#ffffff", "#ef4444", "#3b82f6", "#facc15", "#10b981", "#f97316", "#e2e8f0"];
        let vehicles = [];
        let running = true;
        let soundOn = false;
        let audioCtx = null;
        let lastBeep = 0;
        let tick = 0;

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

        function getActiveArms() {
            return Number(armCountSelect.value) === 5 ? ARM_DEFS_5 : ARM_DEFS_4;
        }

        function getLaneCount() {
            const v = laneCrossSel.value;
            if (v === "lanes6_norm") return 6;
            if (v === "lanes2_norm") return 2;
            return 4;
        }

        function getOneWaySourceArm() {
            const m = oneWayArmSel.value;
            if (m === "from_north_1way") return 3; // Хойд
            if (m === "from_west_1way")  return 2; // Баруун
            if (m === "from_east_1way")  return 0; // Зүүн
            if (m === "from_south_1way") return 1; // Урд
            if (m === "from_ne_1way")    return 4; // 5-р салаа
            return -1; // Бүх чиг 2 урсгалтай
        }

        // Бодит 2D газрын зургийн төв дээр налуу 3D координат руу хувиргах
        function to3DScreen(dx, dy, W, H) {
            const centerPt = map.latLngToContainerPoint(map.getCenter());
            // Налуу 3D харагдац (y-г 0.68 дахин шахаж гүн/өндрийн мэдрэмж өгнө)
            return {
                x: centerPt.x + dx,
                y: centerPt.y + dy * 0.68
            };
        }

        function rebuildVehicles() {
            const total = Number(carSlider.value);
            carNumLbl.textContent = total;
            vehicles = [];

            const arms = getActiveArms();
            const lanes = getLaneCount();
            const oneWaySrc = getOneWaySourceArm();

            for (let i = 0; i < total; i++) {
                let fromArmObj;
                let toArmObj;

                if (oneWaySrc !== -1) {
                    // Сонгосон салаанаас (жишээ нь Хойд талаас) 1 чигээр орж бүх бусад чигт тарж урсана
                    fromArmObj = arms.find(a => a.idx === oneWaySrc) || arms[0];
                    const targets = arms.filter(a => a.idx !== fromArmObj.idx);
                    toArmObj = targets[i % targets.length];
                } else {
                    fromArmObj = arms[i % arms.length];
                    const targets = arms.filter(a => a.idx !== fromArmObj.idx);
                    toArmObj = targets[(i + 1) % targets.length];
                }

                const isBus = (i % 9 === 0);
                vehicles.push({
                    fromIdx: fromArmObj.idx,
                    toIdx: toArmObj.idx,
                    fromAngle: fromArmObj.angle,
                    toAngle: toArmObj.angle,
                    lane: i % lanes,
                    lanesTotal: lanes,
                    oneWayActive: (oneWaySrc !== -1 && fromArmObj.idx === oneWaySrc),
                    progress: Math.random(), // 0.0 (салааны эхлэл) -> 0.5 (уулзварын төв) -> 1.0 (гарах салаа)
                    speed: isBus ? 0.0038 : (0.0048 + (i % lanes) * 0.0004),
                    baseSpeed: isBus ? 0.0038 : (0.0048 + (i % lanes) * 0.0004),
                    isBus: isBus,
                    color: isBus ? "#facc15" : COLORS[i % COLORS.length],
                    stopped: false,
                    waitSec: 0
                });
            }
        }

        // 3D Машин (дээвэр, хажуугийн 3D хана, сүүдэр, тоормосны гэрэлтэй)
        function draw3DVehicle(sx, sy, ang, len, wid, h3d, color, stopped) {
            ctx.save();
            ctx.translate(sx, sy);

            // Сүүдэр
            ctx.fillStyle = "rgba(15, 23, 42, 0.35)";
            ctx.beginPath();
            ctx.ellipse(3, 4, len * 0.55, wid * 0.45, ang, 0, Math.PI * 2);
            ctx.fill();

            ctx.rotate(ang);

            // 3D босоо өндрийн шилжилт (дээвэр дээш өргөгдөж харагдана)
            const roofShiftY = -h3d;

            // Хажуугийн 3D хана
            ctx.fillStyle = color;
            ctx.globalAlpha = 0.78;
            ctx.fillRect(-len / 2, -wid / 2 + roofShiftY, len, wid);

            // Дээд дээвэр
            ctx.globalAlpha = 1.0;
            ctx.fillStyle = color;
            ctx.strokeStyle = "#0f172a";
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.rect(-len / 2, -wid / 2 + roofShiftY - 1.5, len, wid * 0.85);
            ctx.fill();
            ctx.stroke();

            // Шилэн хэсэг
            ctx.fillStyle = "#1e293b";
            ctx.fillRect(-len * 0.16, -wid * 0.28 + roofShiftY - 1.5, len * 0.36, wid * 0.52);

            // Зогсож байвал тоормосны улаан гэрэл
            if (stopped) {
                ctx.fillStyle = "#ff1e1e";
                ctx.fillRect(-len / 2 - 1.5, -wid * 0.35 + roofShiftY, 2.0, wid * 0.7);
            }

            ctx.restore();
        }

        function render3DJunctionOnRealMap() {
            const W = canvas.width;
            const H = canvas.height;
            ctx.clearRect(0, 0, W, H);

            const arms = getActiveArms();
            const lanes = getLaneCount();
            const oneWaySrc = getOneWaySourceArm();
            const roadHalfPx = Math.max(18, lanes * 5.2);
            const armLen = Math.min(W, H) * 0.38;

            // Бодит 2D газрын зураг дээрх уулзварын 3D салаа замууд ба явган гарцууд
            arms.forEach(arm => {
                const isSrcOneWay = (oneWaySrc === arm.idx);
                const cosA = Math.cos(arm.angle);
                const sinA = Math.sin(arm.angle);
                const perpX = -sinA;
                const perpY = cosA;

                const pStart = to3DScreen(cosA * armLen, sinA * armLen, W, H);
                const pEnd   = to3DScreen(cosA * (roadHalfPx * 0.85), sinA * (roadHalfPx * 0.85), W, H);

                // 3D асфальтан салааны зурвас (сонгосон 1 чигийн салаа тод ногоон/улбар шар хүрээтэй)
                ctx.save();
                ctx.strokeStyle = isSrcOneWay ? "#16a34a" : "#1e293b";
                ctx.globalAlpha = isSrcOneWay ? 0.88 : 0.72;
                ctx.lineWidth = roadHalfPx * 1.65;
                ctx.lineCap = "butt";
                ctx.beginPath();
                ctx.moveTo(pStart.x, pStart.y);
                ctx.lineTo(pEnd.x, pEnd.y);
                ctx.stroke();

                // Салааны нэр (Хойд, Зүүн, Урд, Баруун, 5-р салаа)
                ctx.globalAlpha = 1.0;
                ctx.fillStyle = isSrcOneWay ? "#bbf7d0" : "#ffffff";
                ctx.strokeStyle = "#0f172a";
                ctx.lineWidth = 3;
                ctx.font = "bold 11px sans-serif";
                ctx.strokeText(arm.label + (isSrcOneWay ? " [1 ЧИГ]" : ""), pStart.x - 24, pStart.y - 8);
                ctx.fillText(arm.label + (isSrcOneWay ? " [1 ЧИГ]" : ""), pStart.x - 24, pStart.y - 8);

                // Явган хүний 3D гарц (салааны ам дээрх цагаан зурааснууд)
                const crossDist = roadHalfPx * 1.18;
                const cCenter = to3DScreen(cosA * crossDist, sinA * crossDist, W, H);
                ctx.strokeStyle = "#ffffff";
                ctx.lineWidth = 2.2;
                for (let s = -roadHalfPx * 0.65; s <= roadHalfPx * 0.65; s += 7) {
                    const g1 = to3DScreen(cosA * (crossDist - 4) + perpX * s, sinA * (crossDist - 4) + perpY * s, W, H);
                    const g2 = to3DScreen(cosA * (crossDist + 4) + perpX * s, sinA * (crossDist + 4) + perpY * s, W, H);
                    ctx.beginPath(); ctx.moveTo(g1.x, g1.y); ctx.lineTo(g2.x, g2.y); ctx.stroke();
                }

                // Гэрлэн дохионы улаан / ногоон зурвас
                const redLight = (Math.sin(tick * 0.03 + arm.idx * 1.5) < 0) && !isSrcOneWay;
                const l1 = to3DScreen(cosA * (crossDist + 6) - perpX * roadHalfPx * 0.6, sinA * (crossDist + 6) - perpY * roadHalfPx * 0.6, W, H);
                const l2 = to3DScreen(cosA * (crossDist + 6) + perpX * roadHalfPx * 0.6, sinA * (crossDist + 6) + perpY * roadHalfPx * 0.6, W, H);
                ctx.strokeStyle = redLight ? "#ef4444" : "#22c55e";
                ctx.lineWidth = 3.5;
                ctx.beginPath(); ctx.moveTo(l1.x, l1.y); ctx.lineTo(l2.x, l2.y); ctx.stroke();

                ctx.restore();
            });

            // 3D Машинуудыг хөдөлгөх (салаанаас орж -> уулзвараар эргэж -> гарах салаа руу орно)
            const crossMode = laneCrossSel.value;
            const speedMult = (oneWaySrc !== -1) ? 1.24 : (lanes >= 6 ? 1.15 : (lanes <= 2 ? 0.85 : 1.0));
            let speedSum = 0, stoppedCnt = 0, waitSum = 0;

            for (let i = 0; i < vehicles.length; i++) {
                const v = vehicles[i];
                const isApproach = v.progress < 0.5;
                const curAng = isApproach ? v.fromAngle : v.toAngle;
                const distFromCenter = isApproach
                    ? (1.0 - v.progress * 2.0) * armLen
                    : ((v.progress - 0.5) * 2.0) * armLen;

                // Эгнээний зөрүү
                const laneShift = ((v.lane - (v.lanesTotal - 1) / 2) * 5.2);
                const perpX = -Math.sin(curAng);
                const perpY = Math.cos(curAng);

                const wx = Math.cos(curAng) * distFromCenter + perpX * laneShift;
                const wy = Math.sin(curAng) * distFromCenter + perpY * laneShift;
                const sp = to3DScreen(wx, wy, W, H);

                // Гарц/дохионы өмнө зогсох логик
                const nearCrosswalk = isApproach && (distFromCenter > roadHalfPx * 1.15) && (distFromCenter < roadHalfPx * 1.55);
                const redPhase = (Math.sin(tick * 0.03 + v.fromIdx * 1.5) < 0) && !v.oneWayActive;
                const pedDelay = (crossMode === "lanes4_ped_busy") && nearCrosswalk && (i % 2 === 0);

                let blocked = (nearCrosswalk && redPhase) || pedDelay;

                if (blocked) {
                    v.speed = Math.max(0, v.speed - 0.0005);
                    v.stopped = true;
                    v.waitSec += 0.05;
                    stoppedCnt++;
                } else {
                    const targetSpd = v.baseSpeed * speedMult * (crossMode === "lanes4_ped_busy" ? 0.88 : 1.0);
                    v.speed = Math.min(targetSpd, v.speed + 0.0002);
                    v.stopped = false;
                }

                waitSum += v.waitSec;
                v.progress += v.speed;
                if (v.progress >= 1.0) {
                    v.progress = 0.0;
                    // Дараагийн мөчлөгт салааг шинэчилж тасралтгүй хөдөлгөнө
                    const armsList = getActiveArms();
                    if (oneWaySrc === -1) {
                        const nextFrom = armsList[(v.fromIdx + 1) % armsList.length];
                        const nextTo = armsList[(v.toIdx + 1) % armsList.length];
                        v.fromIdx = nextFrom.idx; v.fromAngle = nextFrom.angle;
                        v.toIdx = nextTo.idx;   v.toAngle = nextTo.angle;
                    }
                }

                speedSum += v.speed;

                const moveAng = isApproach ? (curAng + Math.PI) : curAng;
                const screenMoveAng = Math.atan2(Math.sin(moveAng) * 0.68, Math.cos(moveAng));
                const len = v.isBus ? 18 : 12;
                const wid = v.isBus ? 8 : 6;
                const h3d = v.isBus ? 6 : 4;

                draw3DVehicle(sp.x, sp.y, screenMoveAng, len, wid, h3d, v.color, v.stopped);
            }

            // Харьцуулах самбаруудыг шинэчлэх
            const baseVol = 1680;
            const baseSpd = 20.0;
            const baseWt = 26.0;
            const baseRk = 66;

            const curSpd = Math.max(7.0, Math.min(48.0, ((speedSum / Math.max(1, vehicles.length)) / 0.0048) * 21.0));
            const spdDiff = curSpd - baseSpd;

            const congestPct = Math.min(95, Math.round((stoppedCnt / Math.max(1, vehicles.length)) * 100));
            const newWt = Math.max(4.0, Math.min(80.0, (waitSum / Math.max(1, vehicles.length)) * (crossMode === "lanes4_ped_busy" ? 1.45 : 0.9)));
            const wtDiff = newWt - baseWt;

            const laneCap = lanes >= 6 ? 1.32 : (lanes <= 2 ? 0.72 : 1.0);
            const oneWayCap = oneWaySrc !== -1 ? 1.22 : 1.0;
            const newVol = Math.round(baseVol * laneCap * oneWayCap * (curSpd / baseSpd));
            const volPct = Math.round(((newVol - baseVol) / baseVol) * 100);

            let riskAdj = 0;
            if (oneWaySrc !== -1) riskAdj -= 14;
            if (crossMode === "lanes4_ped_busy") riskAdj += 9;
            if (lanes <= 2) riskAdj += 8;
            const newRk = Math.max(16, Math.min(98, Math.round(baseRk + riskAdj + (vehicles.length - 40) * 0.14 + (congestPct - 25) * 0.22)));
            const rkDiff = newRk - baseRk;

            document.getElementById("juncConfigBadge").textContent = arms.length + " салаа | " + lanes + " эгнээ";

            const vEl = document.getElementById("outVol");
            vEl.textContent = newVol.toLocaleString() + " т/ц (" + (volPct >= 0 ? "+" : "") + volPct + "%)";
            vEl.className = volPct > 2 ? "good" : (volPct < -2 ? "bad" : "neu");

            const sEl = document.getElementById("outSpd");
            sEl.textContent = curSpd.toFixed(1) + " км/ц (" + (spdDiff >= 0 ? "+" : "") + spdDiff.toFixed(1) + ")";
            sEl.className = spdDiff > 0.5 ? "good" : (spdDiff < -0.5 ? "bad" : "neu");

            const wEl = document.getElementById("outWait");
            wEl.textContent = newWt.toFixed(1) + " сек (" + (wtDiff >= 0 ? "+" : "") + wtDiff.toFixed(1) + "с)";
            wEl.className = wtDiff < -1.5 ? "good" : (wtDiff > 1.5 ? "bad" : "neu");

            const rEl = document.getElementById("outRisk");
            const rTag = newRk >= 68 ? "Өндөр" : (newRk <= 45 ? "Бага" : "Дунд");
            rEl.textContent = newRk + " / 100 (" + rTag + " " + (rkDiff >= 0 ? "+" : "") + rkDiff + ")";
            rEl.className = rkDiff < -3 ? "good" : (rkDiff > 3 ? "bad" : "neu");

            if (congestPct >= 55 || newRk >= 72) {
                statusBadge.textContent = "🚨 Саатал/эрсдэл өндөр (" + congestPct + "%)";
                playBeep();
            } else {
                statusBadge.textContent = "🟢 " + arms.length + " салаа 3D | " + vehicles.length + " тэрэг";
            }
        }

        [armCountSel, oneWayArmSel, laneCrossSel].forEach(el => {
            el.addEventListener("change", rebuildVehicles);
        });

        function setCars(v) {
            const c = Math.max(10, Math.min(120, Number(v)));
            carSlider.value = c;
            carNumLbl.textContent = c;
            rebuildVehicles();
        }

        document.getElementById("btnMinus10").addEventListener("click", () => setCars(Number(carSlider.value) - 10));
        document.getElementById("btnPlus10").addEventListener("click", () => setCars(Number(carSlider.value) + 10));
        carSlider.addEventListener("input", () => setCars(carSlider.value));

        document.getElementById("btnRunSim").addEventListener("click", function() {
            running = true;
            rebuildVehicles();
            infoStrip.textContent = "✅ Сонгосон салаа, эгнээний горимоор 3D уулзварын симуляц ажиллаж байна";
        });

        document.getElementById("btnPauseSim").addEventListener("click", function() {
            running = !running;
            this.textContent = running ? "⏸ Зогсоох" : "▶️ Үргэлжлүүлэх";
        });

        soundBtn.addEventListener("click", function() {
            soundOn = !soundOn;
            this.textContent = soundOn ? "🔊 Сигнаал: Асаалттай" : "🔇 Сигнаал";
            this.className = soundOn ? "act sig-on" : "act sig-off";
            if (soundOn) playBeep();
        });

        function loop() {
            tick++;
            if (running) render3DJunctionOnRealMap();
            requestAnimationFrame(loop);
        }

        rebuildVehicles();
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
    components.html(final_html, height=705)


def _render_weather_and_live_traffic(ub_acc_count: int = 0):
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

    with st.expander("🚦 Улаанбаатар хотын уулзварын 3D хөдөлгөөний симуляц & Харьцуулалт", expanded=True):
        ub_area = st.selectbox("Уулзвар / бүс сонгох:", list(UB_DISTRICTS_COORDS.keys()), key="ub_traffic_zone")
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
        st.info("ℹ️ Excel дата файл (`shaltgaan.xlsx` эсвэл `10_sar_nas_baralt.xlsx`) олдсонгүй ч цаг агаар болон Улаанбаатар хотын 3D уулзварын симуляц бэлэн ажиллаж байна.")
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
