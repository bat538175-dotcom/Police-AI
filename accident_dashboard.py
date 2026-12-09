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
    "Улаанбаатар (Төв хэсэг)": (47.9188, 106.9176, 14),
    "Сүхбаатар дүүрэг": (47.9215, 106.9180, 14),
    "Чингэлтэй дүүрэг": (47.9220, 106.9050, 14),
    "Баянзүрх дүүрэг": (47.9165, 106.9550, 14),
    "Баянгол дүүрэг": (47.9135, 106.8780, 14),
    "Хан-Уул дүүрэг": (47.9010, 106.9150, 14),
    "Сонгинохайрхан дүүрэг": (47.9170, 106.8350, 14),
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
    Улаанбаатар хотын гол гудамж, тойруу, уулзваруудын Микро симулятор.
    Гадаад газрын зураг татагдахгүй байсан ч эвдрэлгүй ажиллах Hybrid Vector + Map Engine.
    """
    c_lat, c_lon, _ = UB_DISTRICTS_COORDS.get(ub_area, (47.9188, 106.9176, 14))

    sim_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <style>
            * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }}
            body {{ background: #0f172a; color: #f1f5f9; }}
            .sim-box {{
                background: #0f172a;
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-radius: 10px;
                padding: 10px;
            }}
            .grid-ctrl {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
                gap: 6px;
                margin-bottom: 8px;
            }}
            .ctrl {{
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 6px 8px;
            }}
            .ctrl label {{
                display: block;
                font-size: 10px;
                color: #94a3b8;
                margin-bottom: 3px;
                font-weight: 600;
            }}
            select, input[type="range"] {{
                width: 100%;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 3px 6px;
                font-size: 11px;
                cursor: pointer;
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
            button.warn {{ background: #b45309; }}
            button:hover {{ opacity: 0.92; }}
            .canvas-wrap {{
                position: relative;
                width: 100%;
                height: 350px;
                border-radius: 8px;
                overflow: hidden;
                border: 1px solid #334155;
                background: #0b1120;
            }}
            canvas {{ width: 100%; height: 100%; display: block; }}
            .badge-overlay {{
                position: absolute;
                top: 8px;
                left: 8px;
                background: rgba(15, 23, 42, 0.85);
                border: 1px solid rgba(56, 189, 248, 0.35);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #e2e8f0;
                pointer-events: none;
            }}
            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 6px;
                margin-top: 8px;
            }}
            .kpi {{
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 6px 8px;
                text-align: center;
            }}
            .kpi-l {{ font-size: 10px; color: #94a3b8; }}
            .kpi-v {{ font-size: 14px; font-weight: 700; margin-top: 2px; }}
            .kpi-s {{ font-size: 9px; color: #94a3b8; margin-top: 1px; }}
        </style>
    </head>
    <body>
    <div class="sim-box">
        <div class="grid-ctrl">
            <div class="ctrl">
                <label>📍 Турших гудамж / хэсэг</label>
                <select id="targetScope">
                    <option value="all">Бүх гол сүлжээ (УБ төв)</option>
                    <option value="peace_w2e">Баруун 4 зам ↔ Зүүн 4 зам</option>
                    <option value="baga_toiruu">Бага тойруу (Нэг чиг / 2 чиг)</option>
                    <option value="ikh_toiruu">Их тойруу (Нэг чиг / 2 чиг)</option>
                    <option value="narny_zam">Нарны зам (Баруун-Зүүн)</option>
                </select>
            </div>
            <div class="ctrl">
                <label>🔀 Урсгал чиглэл & Дүрмийн горим</label>
                <select id="flowMode">
                    <option value="normal">Хэвийн (2 чиг, бүх эргэлт)</option>
                    <option value="w2e_no_left">Баруун 4 → Зүүн 4: Зүүн эргэлт хориглох</option>
                    <option value="baga_oneway_cw">Бага тойруу: 1 чиг (Нар зөв)</option>
                    <option value="ikh_oneway_cw">Их тойруу: 1 чиг (Нар зөв)</option>
                    <option value="peace_oneway_e">Энхтайван: 1 чиг (Баруун → Зүүн)</option>
                </select>
            </div>
            <div class="ctrl">
                <label>🚗 Тээврийн хэрэгслийн тоо: <span id="vehCountLbl">54</span></label>
                <input id="vehSlider" type="range" min="16" max="130" step="2" value="54" />
            </div>
            <div class="ctrl">
                <label>⚠️ Замын нөхцөл / Зөрчил</label>
                <select id="roadCondition">
                    <option value="clear">Хуурай, хэвийн зам</option>
                    <option value="snow_slip">Цас / халтиргаа (-25% хурд)</option>
                    <option value="accident_block">Саатал / 1 эгнээ хаагдсан</option>
                </select>
            </div>
        </div>

        <div class="toolbar">
            <div class="btn-row">
                <button id="btnMinus10" class="sec">➖ 10 машин</button>
                <button id="btnPlus10" class="sec">➕ 10 машин</button>
                <button id="btnPause">⏸ Түр зогсоох</button>
                <button id="btnReset" class="warn">🔄 Шинэчлэх</button>
            </div>
            <div style="color:#38bdf8;">
                Бүс: <b>{ub_area}</b> ({c_lat:.3f}, {c_lon:.3f}) | УБ осол: <b>{ub_acc_count:,}</b>
            </div>
        </div>

        <div class="canvas-wrap">
            <canvas id="simCanvas" width="820" height="350"></canvas>
            <div id="overlayInfo" class="badge-overlay">Улаанбаатар хотын замын сүлжээний микро симуляц</div>
        </div>

        <div class="kpi-grid">
            <div class="kpi">
                <div class="kpi-l">Дундаж хурд</div>
                <div id="mSpeed" class="kpi-v" style="color:#34d399;">-- км/ц</div>
                <div id="mSpeedSub" class="kpi-s">Суурь: 24.0 км/ц</div>
            </div>
            <div class="kpi">
                <div class="kpi-l">Түгжрэл / Саатал</div>
                <div id="mDelay" class="kpi-v" style="color:#fbbf24;">--%</div>
                <div id="mDelaySub" class="kpi-s">Зогссон: 0</div>
            </div>
            <div class="kpi">
                <div class="kpi-l">Нэвтрүүлэх урсгал</div>
                <div id="mFlow" class="kpi-v" style="color:#38bdf8;">-- т/ц</div>
                <div id="mFlowSub" class="kpi-s">Сүлжээний даац</div>
            </div>
            <div class="kpi">
                <div class="kpi-l">Зөрчилт / Эрсдэл</div>
                <div id="mRisk" class="kpi-v" style="color:#f87171;">--</div>
                <div id="mRiskSub" class="kpi-s">Мөргөлдөх индекс</div>
            </div>
        </div>
    </div>

    <script>
    (function() {{
        const canvas = document.getElementById("simCanvas");
        const ctx = canvas.getContext("2d");

        const scopeSel = document.getElementById("targetScope");
        const flowSel = document.getElementById("flowMode");
        const slider = document.getElementById("vehSlider");
        const countLbl = document.getElementById("vehCountLbl");
        const condSel = document.getElementById("roadCondition");
        const overlayInfo = document.getElementById("overlayInfo");

        // Сүлжээний зангилаа цэгүүд (normalized canvas coords: W=820, H=350)
        // Баруун 4 зам (x=150, y=185) -> Цэцэг төв (x=310, y=185) -> Төв шуудан/Талбай (x=455, y=185) -> Бөхийн өргөө (x=565, y=185) -> Зүүн 4 зам (x=690, y=185)
        const NODES = {{
            w4:   {{ x: 150, y: 185, name: "Баруун 4 зам" }},
            tset: {{ x: 310, y: 185, name: "Цэцэг төв / УИД" }},
            sq:   {{ x: 455, y: 185, name: "Төв шуудан / Талбай" }},
            pal:  {{ x: 565, y: 185, name: "Бөхийн өргөө" }},
            e4:   {{ x: 690, y: 185, name: "Зүүн 4 зам" }},

            // Бага тойруу
            bt_nw: {{ x: 310, y: 105, name: "Тэнгис / Бага тойруу" }},
            bt_ne: {{ x: 485, y: 105, name: "МУИС / Бага тойруу" }},
            bt_se: {{ x: 485, y: 185, name: "Багшийн дээд" }},

            // Их тойруу
            it_nw: {{ x: 150, y: 65,  name: "Гэсэр сүм" }},
            it_n:  {{ x: 420, y: 55,  name: "Баянбүрд" }},
            it_ne: {{ x: 690, y: 65,  name: "100 айл / Сансар" }},

            // Нарны зам ба урд хэсэг
            nz_w:  {{ x: 150, y: 275, name: "Нарны гүүр" }},
            nz_c:  {{ x: 455, y: 275, name: "Энхтайваны гүүр" }},
            nz_e:  {{ x: 690, y: 275, name: "Нарантуул / Зүүн урд" }},
            ch_s:  {{ x: 455, y: 325, name: "120 мянгат" }}
        }};

        // Замын сегментүүд (Хоёр чиглэлтэй зам бүр хоёр урсгалтай: a->b ба b->a)
        const EDGES = [
            // Энхтайваны өргөн чөлөө (Баруун 4 зам <-> Зүүн 4 зам)
            {{ id: "p1", a: "w4",   b: "tset", road: "Энхтайван", group: "peace", twoWay: true }},
            {{ id: "p2", a: "tset", b: "sq",   road: "Энхтайван", group: "peace", twoWay: true }},
            {{ id: "p3", a: "sq",   b: "pal",  road: "Энхтайван", group: "peace", twoWay: true }},
            {{ id: "p4", a: "pal",  b: "e4",   road: "Энхтайван", group: "peace", twoWay: true }},

            // Бага тойруу
            {{ id: "b1", a: "tset",  b: "bt_nw", road: "Бага тойруу", group: "baga", twoWay: true }},
            {{ id: "b2", a: "bt_nw", b: "bt_ne", road: "Бага тойруу", group: "baga", twoWay: true }},
            {{ id: "b3", a: "bt_ne", b: "bt_se", road: "Бага тойруу", group: "baga", twoWay: true }},
            {{ id: "b4", a: "bt_se", b: "sq",    road: "Бага тойруу", group: "baga", twoWay: true }},

            // Их тойруу
            {{ id: "i1", a: "w4",    b: "it_nw", road: "Их тойруу", group: "ikh", twoWay: true }},
            {{ id: "i2", a: "it_nw", b: "it_n",  road: "Их тойруу", group: "ikh", twoWay: true }},
            {{ id: "i3", a: "it_n",  b: "it_ne", road: "Их тойруу", group: "ikh", twoWay: true }},
            {{ id: "i4", a: "it_ne", b: "e4",    road: "Их тойруу", group: "ikh", twoWay: true }},

            // Нарны зам ба Чингисийн өргөн чөлөө
            {{ id: "n1", a: "nz_w", b: "nz_c", road: "Нарны зам", group: "narny", twoWay: true }},
            {{ id: "n2", a: "nz_c", b: "nz_e", road: "Нарны зам", group: "narny", twoWay: true }},
            {{ id: "v1", a: "w4",   b: "nz_w", road: "Баруун холбоос", group: "vertical", twoWay: true }},
            {{ id: "v2", a: "sq",   b: "nz_c", road: "Чингисийн өргөн чөлөө", group: "vertical", twoWay: true }},
            {{ id: "v3", a: "e4",   b: "nz_e", road: "Зүүн холбоос", group: "vertical", twoWay: true }},
            {{ id: "v4", a: "nz_c", b: "ch_s", road: "120 мянгат чиглэл", group: "vertical", twoWay: true }}
        ];

        const SIGNAL_NODES = ["w4", "tset", "sq", "e4", "nz_c"];

        let running = true;
        let tick = 0;
        let vehicles = [];

        function isEdgeActiveForScope(edge) {{
            const sc = scopeSel.value;
            if (sc === "all") return true;
            if (sc === "peace_w2e") return edge.group === "peace";
            if (sc === "baga_toiruu") return edge.group === "baga" || edge.id === "p2";
            if (sc === "ikh_toiruu") return edge.group === "ikh" || edge.id === "p1" || edge.id === "p4";
            if (sc === "narny_zam") return edge.group === "narny" || edge.group === "vertical";
            return true;
        }}

        function getAllowedDirections(edge) {{
            const mode = flowSel.value;
            if (edge.group === "peace" && mode === "peace_oneway_e") {{
                return [1]; // Зөвхөн баруунаас зүүн (a -> b)
            }}
            if (edge.group === "baga" && mode === "baga_oneway_cw") {{
                return [1]; // Нар зөв тойрох
            }}
            if (edge.group === "ikh" && mode === "ikh_oneway_cw") {{
                return [1]; // Нар зөв тойрох
            }}
            return [1, -1];
        }}

        function spawnVehicles(targetCount) {{
            const activeEdges = EDGES.filter(isEdgeActiveForScope);
            const pool = activeEdges.length ? activeEdges : EDGES;
            vehicles = [];

            for (let i = 0; i < targetCount; i++) {{
                const edge = pool[i % pool.length];
                const dirs = getAllowedDirections(edge);
                const dir = dirs[i % dirs.length];
                const isBus = (i % 6 === 0);
                vehicles.push({{
                    edge: edge,
                    dir: dir,
                    t: Math.random(),
                    isBus: isBus,
                    speed: 0.006 + Math.random() * 0.004,
                    baseMax: isBus ? 0.0095 : (0.013 + Math.random() * 0.004),
                    stopped: false
                }});
            }}
        }}

        function getCarPose(v) {{
            const pA = NODES[v.edge.a];
            const pB = NODES[v.edge.b];
            const start = v.dir > 0 ? pA : pB;
            const end   = v.dir > 0 ? pB : pA;

            const dx = end.x - start.x;
            const dy = end.y - start.y;
            const len = Math.hypot(dx, dy) || 1;
            const ux = dx / len;
            const uy = dy / len;

            // Баруун гарын эгнээний шилжилт
            const nx = -uy;
            const ny = ux;
            const laneShift = 5.5;

            const x = start.x + dx * v.t + nx * laneShift;
            const y = start.y + dy * v.t + ny * laneShift;
            const angle = Math.atan2(dy, dx);

            return {{ x, y, angle, ux, uy, len }};
        }}

        function drawNetwork() {{
            // Сүлжээний дэвсгэр торон зураас
            ctx.strokeStyle = "rgba(30, 41, 59, 0.55)";
            ctx.lineWidth = 1;
            for (let gx = 40; gx < canvas.width; gx += 60) {{
                ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, canvas.height); ctx.stroke();
            }}
            for (let gy = 35; gy < canvas.height; gy += 50) {{
                ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
            }}

            EDGES.forEach(edge => {{
                const a = NODES[edge.a];
                const b = NODES[edge.b];
                const active = isEdgeActiveForScope(edge);
                const dirs = getAllowedDirections(edge);
                const isOneWay = dirs.length === 1;

                // Замын зурвас
                ctx.strokeStyle = active ? (isOneWay ? "#10b981" : "#334155") : "#1e293b";
                ctx.lineWidth = active ? 14 : 8;
                ctx.lineCap = "round";
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.stroke();

                // Төв тасархай зураас
                if (active && !isOneWay) {{
                    ctx.strokeStyle = "rgba(250, 204, 21, 0.55)";
                    ctx.lineWidth = 1.2;
                    ctx.setLineDash([6, 6]);
                    ctx.beginPath();
                    ctx.moveTo(a.x, a.y);
                    ctx.lineTo(b.x, b.y);
                    ctx.stroke();
                    ctx.setLineDash([]);
                }}

                // Нэг чигийн сумын чиглүүлэгч
                if (active && isOneWay) {{
                    const mx = (a.x + b.x) / 2;
                    const my = (a.y + b.y) / 2;
                    const ang = Math.atan2(b.y - a.y, b.x - a.x);
                    ctx.save();
                    ctx.translate(mx, my);
                    ctx.rotate(ang);
                    ctx.fillStyle = "#34d399";
                    ctx.beginPath();
                    ctx.moveTo(7, 0);
                    ctx.lineTo(-4, -4);
                    ctx.lineTo(-4, 4);
                    ctx.closePath();
                    ctx.fill();
                    ctx.restore();
                }}
            }});

            // Зангилаа / Уулзварууд ба гэрлэн дохио
            const greenEW = Math.sin(tick * 0.035) > 0;
            Object.keys(NODES).forEach(key => {{
                const n = NODES[key];
                const isSig = SIGNAL_NODES.includes(key);
                ctx.fillStyle = isSig ? (greenEW ? "#22c55e" : "#ef4444") : "#64748b";
                ctx.beginPath();
                ctx.arc(n.x, n.y, isSig ? 6 : 3.5, 0, Math.PI * 2);
                ctx.fill();

                ctx.fillStyle = "#cbd5e1";
                ctx.font = "10px sans-serif";
                ctx.fillText(n.name, n.x + 7, n.y - 6);
            }});

            // Саатал / Ослын тэмдэг (хэрэв сонгосон бол Цэцэг төв - Талбай хэсэгт)
            if (condSel.value === "accident_block") {{
                const ax = 382, ay = 185;
                ctx.fillStyle = "rgba(239, 68, 68, 0.28)";
                ctx.beginPath();
                ctx.arc(ax, ay, 13 + Math.sin(tick * 0.14) * 3, 0, Math.PI * 2);
                ctx.fill();
                ctx.fillStyle = "#f87171";
                ctx.font = "bold 11px sans-serif";
                ctx.fillText("⚠️ Саатал / Эгнээ хаалттай", ax - 48, ay - 16);
            }}
        }}

        function drawCar(pose, isBus, stopped) {{
            ctx.save();
            ctx.translate(pose.x, pose.y);
            ctx.rotate(pose.angle);

            const L = isBus ? 18 : 12;
            const W = isBus ? 7 : 5.5;

            // Их бие
            ctx.fillStyle = isBus ? "#f59e0b" : "#38bdf8";
            ctx.beginPath();
            ctx.roundRect(-L / 2, -W / 2, L, W, 2);
            ctx.fill();

            // Шил
            ctx.fillStyle = "#0f172a";
            ctx.fillRect(-L * 0.12, -W * 0.32, L * 0.36, W * 0.64);

            // Их гэрэл
            ctx.fillStyle = "#fef08a";
            ctx.fillRect(L / 2 - 1, -W * 0.36, 1.5, 1.5);
            ctx.fillRect(L / 2 - 1, W * 0.36 - 1.5, 1.5, 1.5);

            // Тоормосны гэрэл
            ctx.fillStyle = stopped ? "#ff1e1e" : "#7f1d1d";
            ctx.fillRect(-L / 2 - 0.5, -W * 0.36, 1.6, 1.6);
            ctx.fillRect(-L / 2 - 0.5, W * 0.36 - 1.6, 1.6, 1.6);

            ctx.restore();
        }}

        function step() {{
            tick++;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            drawNetwork();

            const greenEW = Math.sin(tick * 0.035) > 0;
            const condFactor = condSel.value === "snow_slip" ? 0.72 : (condSel.value === "accident_block" ? 0.78 : 1.0);
            const flowBoost = flowSel.value === "w2e_no_left" ? 1.18 : (flowSel.value.includes("oneway") ? 1.24 : 1.0);

            const poses = vehicles.map(v => getCarPose(v));
            let speedSum = 0;
            let stoppedCount = 0;

            for (let i = 0; i < vehicles.length; i++) {{
                const v = vehicles[i];
                const p = poses[i];
                let blocked = false;

                // 1. Урд яваа машинтай зай барих
                for (let j = 0; j < vehicles.length; j++) {{
                    if (i === j) continue;
                    const o = vehicles[j];
                    if (v.edge.id === o.edge.id && v.dir === o.dir) {{
                        const op = poses[j];
                        const dx = op.x - p.x;
                        const dy = op.y - p.y;
                        const dist = Math.hypot(dx, dy);
                        const ahead = dx * p.ux + dy * p.uy;
                        if (ahead > 0 && dist < (v.isBus ? 25 : 20)) {{
                            blocked = true;
                            break;
                        }}
                    }}
                }}

                // 2. Уулзварын гэрлэн дохио (төгсгөл рүү дөхөх үед)
                if (!blocked && v.t > 0.78 && v.t < 0.94) {{
                    const endNodeKey = v.dir > 0 ? v.edge.b : v.edge.a;
                    if (SIGNAL_NODES.includes(endNodeKey)) {{
                        const isHoriz = Math.abs(p.ux) > Math.abs(p.uy);
                        if ((isHoriz && !greenEW) || (!isHoriz && greenEW)) {{
                            blocked = true;
                        }}
                    }}
                }}

                // 3. Саатал / эгнээ хаагдсан хэсэг
                if (!blocked && condSel.value === "accident_block" && v.edge.id === "p2" && v.t > 0.35 && v.t < 0.65) {{
                    blocked = (tick % 3 !== 0);
                }}

                if (blocked) {{
                    v.speed = Math.max(0, v.speed - 0.0025);
                    v.stopped = true;
                    stoppedCount++;
                }} else {{
                    const targetSpd = v.baseMax * condFactor * flowBoost;
                    v.speed = Math.min(targetSpd, v.speed + 0.001);
                    v.stopped = false;
                }}

                const stepDelta = (v.speed * 180) / Math.max(40, p.len);
                v.t += stepDelta;
                if (v.t >= 1) {{
                    v.t = 0;
                    // Зүүн эргэх дүрэм шалгах
                    const noLeft = (flowSel.value === "w2e_no_left" && v.edge.group === "peace");
                    if (noLeft && Math.random() < 0.35) {{
                        v.t = 0.02; // зүүн эргэлт хориглосон тул шулуун үргэлжилнэ
                    }}
                }}

                speedSum += v.speed;
                drawCar(p, v.isBus, v.stopped);
            }}

            const meanSpd = speedSum / Math.max(1, vehicles.length);
            const kmh = Math.max(6.5, Math.min(52.0, (meanSpd / 0.013) * 24.0));
            const delayPct = Math.min(95, Math.round((stoppedCount / Math.max(1, vehicles.length)) * 100));
            const flowPerHr = Math.round(kmh * (vehicles.length * 1.35));

            let riskIdx = 50 + (vehicles.length * 0.35) + (delayPct * 0.45);
            if (flowSel.value === "w2e_no_left") riskIdx -= 14;
            if (flowSel.value.includes("oneway")) riskIdx -= 16;
            if (condSel.value === "snow_slip") riskIdx += 22;
            if (condSel.value === "accident_block") riskIdx += 28;
            riskIdx = Math.max(10, Math.min(100, Math.round(riskIdx)));

            const riskTxt = riskIdx >= 72 ? "ӨНДӨР (" + riskIdx + ")" : (riskIdx <= 42 ? "БАГА (" + riskIdx + ")" : "ДУНД (" + riskIdx + ")");
            const riskCol = riskIdx >= 72 ? "#f87171" : (riskIdx <= 42 ? "#34d399" : "#fbbf24");

            document.getElementById("mSpeed").textContent = kmh.toFixed(1) + " км/ц";
            const diff = kmh - 24.0;
            document.getElementById("mSpeedSub").textContent = (diff >= 0 ? "+" : "") + diff.toFixed(1) + " км/ц (суурь 24.0)";
            document.getElementById("mDelay").textContent = delayPct + "%";
            document.getElementById("mDelaySub").textContent = "Зогссон: " + stoppedCount + " / " + vehicles.length;
            document.getElementById("mFlow").textContent = flowPerHr.toLocaleString() + " т/ц";
            const rEl = document.getElementById("mRisk");
            rEl.textContent = riskTxt;
            rEl.style.color = riskCol;

            overlayInfo.textContent = "Хэсэг: " + scopeSel.options[scopeSel.selectedIndex].text + " | Горим: " + flowSel.options[flowSel.selectedIndex].text;
        }}

        function syncCount(newVal) {{
            const clamped = Math.max(16, Math.min(130, Number(newVal)));
            slider.value = clamped;
            countLbl.textContent = clamped;
            spawnVehicles(clamped);
        }}

        document.getElementById("btnMinus10").addEventListener("click", () => syncCount(Number(slider.value) - 10));
        document.getElementById("btnPlus10").addEventListener("click", () => syncCount(Number(slider.value) + 10));
        slider.addEventListener("input", () => syncCount(slider.value));

        [scopeSel, flowSel, condSel].forEach(el => {{
            el.addEventListener("change", () => spawnVehicles(Number(slider.value)));
        }});

        document.getElementById("btnPause").addEventListener("click", function() {{
            running = !running;
            this.textContent = running ? "⏸ Түр зогсоох" : "▶️ Үргэлжлүүлэх";
        }});
        document.getElementById("btnReset").addEventListener("click", () => spawnVehicles(Number(slider.value)));

        function loop() {{
            if (running) step();
            requestAnimationFrame(loop);
        }}

        spawnVehicles(Number(slider.value));
        loop();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(sim_html, height=530)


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

        w_col, t_col = st.columns([0.9, 1.4])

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
            st.caption("🚗 Гудамж, чиглэлийн горим болон машины тоог өөрчилж дундаж хурд, түгжрэл, зөрчилт эрсдэлийг харьцуулан туршина.")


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
    xls = pd.ExcelFile(target_path)
    sheet_name = "эхний 10 сар " if "эхний 10 сар " in xls.sheet_names else (
        "эхний 10 сар" if "эхний 10 сар" in xls.sheet_names else xls.sheet_names[0]
    )
    raw = pd.read_excel(xls, sheet_name=sheet_name)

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
        st.info("ℹ️ Одоогоор Excel дата файл (`shaltgaan.xlsx` эсвэл `10_sar_nas_baralt.xlsx`) олдсонгүй тул цаг агаар болон Улаанбаатар хотын замын микро симуляц хэсгийг шууд ажиллуулж байна.")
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
