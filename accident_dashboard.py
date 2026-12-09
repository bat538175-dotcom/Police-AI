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
    "Улаанбаатар (Бүх сүлжээ)": (47.9165, 106.9150, 13),
    "Сүхбаатар дүүрэг": (47.9215, 106.9180, 14),
    "Чингэлтэй дүүрэг": (47.9220, 106.9050, 14),
    "Баянзүрх дүүрэг": (47.9165, 106.9550, 14),
    "Баянгол дүүрэг": (47.9135, 106.8780, 14),
    "Хан-Уул дүүрэг": (47.8990, 106.9150, 14),
    "Сонгинохайрхан дүүрэг": (47.9170, 106.8350, 13),
    "Налайх дүүрэг": (47.7450, 107.2600, 13),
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
    Улаанбаатар хотын бодит газрын зураг (Leaflet GIS) дээрх зам + гудамжны нэрээр хайх,
    урсгал чиглэл өөрчлөх, анхааруулах гэрэл & дуут дохиотой Микро симуляц.
    """
    c_lat, c_lon, c_zoom = UB_DISTRICTS_COORDS.get(ub_area, (47.9165, 106.9150, 13))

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
            .sim-box {{
                background: #0f172a;
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-radius: 10px;
                padding: 10px;
            }}
            .ctrl-grid {{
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
            input[type="text"], select, input[type="range"] {{
                width: 100%;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 4px 6px;
                font-size: 11px;
            }}
            input[type="text"]:focus, select:focus {{
                outline: none;
                border-color: #38bdf8;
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
            button.sound-on {{ background: #059669; }}
            button.sound-off {{ background: #475569; }}
            button:hover {{ opacity: 0.92; }}

            #mapWrap {{
                position: relative;
                width: 100%;
                height: 360px;
                border-radius: 8px;
                overflow: hidden;
                border: 2px solid #334155;
                transition: border-color 0.25s ease;
            }}
            #mapWrap.alert-border {{
                border-color: #ef4444;
                box-shadow: 0 0 14px rgba(239, 68, 68, 0.55);
            }}
            #ubMap {{
                width: 100%;
                height: 100%;
                background: #0b1120;
                z-index: 1;
            }}
            #simOverlayCanvas {{
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                pointer-events: none;
                z-index: 500;
            }}
            .alert-banner {{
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
                color: #e2e8f0;
                pointer-events: none;
            }}
            .alert-banner.danger {{
                background: rgba(127, 29, 29, 0.95);
                border-color: #f87171;
                color: #fecaca;
                animation: pulseAlert 0.9s infinite alternate;
            }}
            @keyframes pulseAlert {{
                from {{ transform: scale(1); }}
                to {{ transform: scale(1.03); }}
            }}
            .legend-bar {{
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
                padding: 7px 8px;
                text-align: center;
            }}
            .kpi-title {{ font-size: 10px; color: #94a3b8; font-weight: 600; }}
            .kpi-val {{ font-size: 15px; font-weight: 800; margin-top: 2px; }}
            .kpi-delta {{ font-size: 10px; font-weight: 700; margin-top: 2px; }}
            .delta-good {{ color: #34d399; }}
            .delta-bad {{ color: #f87171; }}
            .delta-neutral {{ color: #94a3b8; }}
        </style>
    </head>
    <body>
    <div class="sim-box">
        <div class="ctrl-grid">
            <div class="ctrl">
                <label>🔍 Гудамж / замын нэр бичиж сонгох</label>
                <input id="streetSearchInput" list="ubStreetsList" type="text" placeholder="Жишээ: Энхтайван, Бага тойруу, Нарны..." value="Бүх гол гудамж зам" />
                <datalist id="ubStreetsList"></datalist>
            </div>
            <div class="ctrl">
                <label>🔀 Сонгосон замын урсгал & дүрэм</label>
                <select id="streetRuleSelect">
                    <option value="two_way">Хэвийн (2 чигийн урсгал)</option>
                    <option value="oneway_forward">1 чигийн урсгал (Баруун → Зүүн / Хойд → Урд)</option>
                    <option value="oneway_reverse">1 чигийн урсгал (Эсрэг чиг)</option>
                    <option value="no_left_turn">Зүүн эргэхийг хориглох</option>
                    <option value="lane_closed">Осол / засвар (1 эгнээ хаагдсан)</option>
                </select>
            </div>
            <div class="ctrl">
                <label>🚗 Тээврийн хэрэгслийн тоо: <span id="vehCountText">64</span></label>
                <input id="vehCountRange" type="range" min="16" max="150" step="2" value="64" />
            </div>
            <div class="ctrl">
                <label>🌦️ Замын нөхцөл / орчин</label>
                <select id="weatherCondSelect">
                    <option value="normal">Хуурай, хэвийн</option>
                    <option value="slippery">Цас, халтиргаатай (-25% хурд)</option>
                    <option value="peak_rush">Оргил цагийн ачаалал</option>
                </select>
            </div>
        </div>

        <div class="toolbar">
            <div class="btn-row">
                <button id="btnSub10" class="sec">➖ 10 машин</button>
                <button id="btnAdd10" class="sec">➕ 10 машин</button>
                <button id="btnPlayPause">⏸ Түр зогсоох</button>
                <button id="btnSoundToggle" class="sound-off">🔇 Сигнаал: Унтраалттай</button>
                <button id="btnResetAll" class="sec">🔄 Анхны төлөв</button>
            </div>
            <div style="color:#38bdf8;">
                Бүс: <b>{ub_area}</b> | УБ осол (дата): <b>{ub_acc_count:,}</b>
            </div>
        </div>

        <div id="mapWrap">
            <div id="ubMap"></div>
            <canvas id="simOverlayCanvas"></canvas>
            <div id="alertStatusBanner" class="alert-banner">🟢 Урсгал хэвийн хянагдаж байна</div>
            <div class="legend-bar">
                <span style="color:#f97316; font-weight:700;">━</span> Сонгосон гудамж &nbsp;|&nbsp;
                <span style="color:#10b981; font-weight:700;">━</span> 1 чиг &nbsp;|&nbsp;
                <span style="color:#38bdf8; font-weight:700;">━</span> Энгийн зам &nbsp;|&nbsp;
                🚘 Машин &nbsp;|&nbsp; 🚌 Автобус
            </div>
        </div>

        <div class="kpi-grid">
            <div class="kpi">
                <div class="kpi-title">Дундаж хурд</div>
                <div id="valSpeed" class="kpi-val" style="color:#34d399;">24.0 км/ц</div>
                <div id="deltaSpeed" class="kpi-delta delta-neutral">Суурь утгатай ижил</div>
            </div>
            <div class="kpi">
                <div class="kpi-title">Түгжрэл / Сийрэгжилт</div>
                <div id="valCongestion" class="kpi-val" style="color:#fbbf24;">28%</div>
                <div id="deltaCongestion" class="kpi-delta delta-neutral">Зогссон: 0 машин</div>
            </div>
            <div class="kpi">
                <div class="kpi-title">Ослын эрсдэлийн түвшин</div>
                <div id="valRisk" class="kpi-val" style="color:#38bdf8;">ДУНД (52)</div>
                <div id="deltaRisk" class="kpi-delta delta-neutral">Өөрчлөлтгүй</div>
            </div>
            <div class="kpi">
                <div class="kpi-title">Зөрчилт огтлолцол</div>
                <div id="valConflict" class="kpi-val" style="color:#c084fc;">Хэвийн</div>
                <div id="deltaConflict" class="kpi-delta delta-neutral">Нэвтрүүлэлт: -- т/ц</div>
            </div>
        </div>
    </div>

    <script>
    (function() {{
        // 1. Улаанбаатарын бодит газрын зураг (OSM + CARTO Dark)
        let map = null;
        let mapReady = false;
        try {{
            if (typeof L !== "undefined") {{
                map = L.map("ubMap", {{
                    center: [{c_lat}, {c_lon}],
                    zoom: {c_zoom},
                    zoomControl: true
                }});
                L.tileLayer("https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png", {{
                    attribution: "&copy; OpenStreetMap &copy; CARTO",
                    subdomains: "abcd",
                    maxZoom: 19
                }}).addTo(map);
                mapReady = true;
            }}
        }} catch (e) {{
            mapReady = false;
        }}

        const canvas = document.getElementById("simOverlayCanvas");
        const ctx = canvas.getContext("2d");

        function resizeCanvas() {{
            const rect = document.getElementById("mapWrap").getBoundingClientRect();
            canvas.width = rect.width;
            canvas.height = rect.height;
        }}
        resizeCanvas();
        window.addEventListener("resize", resizeCanvas);

        // 2. Улаанбаатар хотын гол гудамж, өргөн чөлөө, тойруунуудын бодит координатын сүлжээ
        const UB_STREETS = [
            {{
                id: "peace_w_e",
                name: "Энхтайваны өргөн чөлөө (Баруун 4 зам - Зүүн 4 зам)",
                coords: [
                    [47.9173, 106.8825], // Баруун 4 зам
                    [47.9182, 106.9035], // Цэцэг төв / УИД
                    [47.9188, 106.9176], // Төв шуудан / Талбай
                    [47.9185, 106.9355], // Бөхийн өргөө
                    [47.9176, 106.9565]  // Зүүн 4 зам
                ]
            }},
            {{
                id: "peace_west",
                name: "Энхтайваны өргөн чөлөө баруун (5 шар - Саппоро - Баруун 4 зам)",
                coords: [
                    [47.9162, 106.8150], // 5 шар
                    [47.9168, 106.8465], // Саппоро / 10-р хороолол
                    [47.9173, 106.8825]  // Баруун 4 зам
                ]
            }},
            {{
                id: "peace_east",
                name: "Энхтайваны өргөн чөлөө зүүн (Зүүн 4 зам - Офицер - Амгалан)",
                coords: [
                    [47.9176, 106.9565], // Зүүн 4 зам
                    [47.9162, 106.9820], // Офицеруудын ордон
                    [47.9145, 107.0120]  // Амгалан
                ]
            }},
            {{
                id: "baga_toiruu",
                name: "Бага тойруу (УИД - Тэнгис - МУИС - Багшийн дээд)",
                coords: [
                    [47.9182, 106.9035],
                    [47.9242, 106.9065],
                    [47.9245, 106.9245],
                    [47.9188, 106.9260],
                    [47.9188, 106.9176]
                ]
            }},
            {{
                id: "ikh_toiruu",
                name: "Их тойруу (Баруун 4 зам - Гэсэр - Баянбүрд - 100 айл - Зүүн 4 зам)",
                coords: [
                    [47.9173, 106.8825],
                    [47.9265, 106.8890],
                    [47.9288, 106.9115],
                    [47.9282, 106.9345],
                    [47.9176, 106.9565]
                ]
            }},
            {{
                id: "narny_zam",
                name: "Нарны зам (ТЭЦ-3 - Нарны гүүр - Энхтайваны гүүр - Нарантуул)",
                coords: [
                    [47.9092, 106.8620],
                    [47.9098, 106.8895],
                    [47.9102, 106.9185],
                    [47.9106, 106.9380],
                    [47.9110, 106.9680]
                ]
            }},
            {{
                id: "chinggis_ave",
                name: "Чингисийн өргөн чөлөө (Төв шуудан - 120 мянгат - Яармагийн гүүр)",
                coords: [
                    [47.9188, 106.9176],
                    [47.9102, 106.9185],
                    [47.8985, 106.9182],
                    [47.8895, 106.8980]
                ]
            }},
            {{
                id: "olympic_zaisan",
                name: "Олимпын гудамж - Их Монгол - Зайсан чиглэл",
                coords: [
                    [47.9188, 106.9260],
                    [47.9105, 106.9265],
                    [47.8985, 106.9270],
                    [47.8840, 106.9165]
                ]
            }},
            {{
                id: "seoul_st",
                name: "Сөүлийн гудамж (Баруун 4 зам урд - Цирк - Олимп)",
                coords: [
                    [47.9145, 106.8830],
                    [47.9148, 106.9045],
                    [47.9152, 106.9265]
                ]
            }},
            {{
                id: "ard_ayush",
                name: "Ард Аюушийн өргөн чөлөө (3, 4-р хороолол - Гэсэр сүм)",
                coords: [
                    [47.9268, 106.8540],
                    [47.9272, 106.8720],
                    [47.9265, 106.8890]
                ]
            }},
            {{
                id: "sansar_dunjingarav",
                name: "Сансар - Дүнжингарав - Үндэсний цэцэрлэгт хүрээлэн",
                coords: [
                    [47.9282, 106.9345],
                    [47.9176, 106.9565],
                    [47.9045, 106.9555]
                ]
            }},
            {{
                id: "sukhbaatar_north",
                name: "Сүхбаатарын гудамж - 7 буудал чиглэл",
                coords: [
                    [47.9245, 106.9176],
                    [47.9365, 106.9170],
                    [47.9510, 106.9165]
                ]
            }}
        ];

        const INTERSECTIONS = [
            {{ name: "Баруун 4 зам", lat: 47.9173, lon: 106.8825, phase: 0.0 }},
            {{ name: "УИД / Цэцэг төв", lat: 47.9182, lon: 106.9035, phase: 1.2 }},
            {{ name: "Төв шуудан", lat: 47.9188, lon: 106.9176, phase: 2.1 }},
            {{ name: "Багшийн дээд", lat: 47.9188, lon: 106.9260, phase: 0.7 }},
            {{ name: "Зүүн 4 зам", lat: 47.9176, lon: 106.9565, phase: 1.8 }},
            {{ name: "Энхтайваны гүүр", lat: 47.9102, lon: 106.9185, phase: 2.7 }},
            {{ name: "Нарны гүүр", lat: 47.9098, lon: 106.8895, phase: 0.4 }},
            {{ name: "120 мянгат", lat: 47.8985, lon: 106.9182, phase: 1.5 }},
            {{ name: "Саппоро", lat: 47.9168, lon: 106.8465, phase: 2.3 }},
            {{ name: "Баянбүрд", lat: 47.9288, lon: 106.9115, phase: 0.9 }}
        ];

        // Datalist дүүргэх
        const dataList = document.getElementById("ubStreetsList");
        const allOpt = document.createElement("option");
        allOpt.value = "Бүх гол гудамж зам";
        dataList.appendChild(allOpt);
        UB_STREETS.forEach(st => {{
            const opt = document.createElement("option");
            opt.value = st.name;
            dataList.appendChild(opt);
        }});

        const searchInput = document.getElementById("streetSearchInput");
        const ruleSelect = document.getElementById("streetRuleSelect");
        const countRange = document.getElementById("vehCountRange");
        const countText = document.getElementById("vehCountText");
        const weatherSelect = document.getElementById("weatherCondSelect");
        const alertBanner = document.getElementById("alertStatusBanner");
        const mapWrap = document.getElementById("mapWrap");
        const soundBtn = document.getElementById("btnSoundToggle");

        // Гудамж тус бүрийн дүрмийн хадгалалт
        const streetRules = {{}};
        UB_STREETS.forEach(s => streetRules[s.id] = "two_way");

        let selectedStreetId = "ALL";
        let running = true;
        let soundEnabled = false;
        let audioCtx = null;
        let lastBeepTime = 0;
        let tick = 0;
        let vehicles = [];

        // Web Audio API ашиглан анхааруулах дуут дохио гаргах
        function playWarningBeep() {{
            if (!soundEnabled) return;
            const now = Date.now();
            if (now - lastBeepTime < 2600) return;
            lastBeepTime = now;
            try {{
                if (!audioCtx) {{
                    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                }}
                if (audioCtx.state === "suspended") audioCtx.resume();
                const osc = audioCtx.createOscillator();
                const gain = audioCtx.createGain();
                osc.type = "sine";
                osc.frequency.setValueAtTime(780, audioCtx.currentTime);
                osc.frequency.setValueAtTime(980, audioCtx.currentTime + 0.12);
                gain.gain.setValueAtTime(0.12, audioCtx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.28);
                osc.connect(gain);
                gain.connect(audioCtx.destination);
                osc.start();
                osc.stop(audioCtx.currentTime + 0.28);
            }} catch (e) {{}}
        }}

        function latLonToScreen(lat, lon) {{
            if (mapReady && map) {{
                const pt = map.latLngToContainerPoint([lat, lon]);
                return {{ x: pt.x, y: pt.y }};
            }}
            // Fallback projection (УБ төв хэсэг)
            const x = ((lon - 106.80) / 0.23) * canvas.width;
            const y = ((47.96 - lat) / 0.085) * canvas.height;
            return {{ x, y }};
        }}

        function findStreetByQuery(q) {{
            const txt = (q || "").trim().toLowerCase();
            if (!txt || txt.includes("бүх гол")) return "ALL";
            const found = UB_STREETS.find(s => s.name.toLowerCase().includes(txt));
            return found ? found.id : "ALL";
        }}

        function focusStreet(streetId) {{
            selectedStreetId = streetId;
            if (streetId === "ALL") {{
                ruleSelect.value = "two_way";
                if (mapReady && map) map.setView([{c_lat}, {c_lon}], {c_zoom});
                return;
            }}
            const stObj = UB_STREETS.find(s => s.id === streetId);
            if (!stObj) return;
            ruleSelect.value = streetRules[streetId] || "two_way";
            if (mapReady && map) {{
                const bounds = L.latLngBounds(stObj.coords);
                map.fitBounds(bounds, {{ padding: [55, 55], maxZoom: 15 }});
            }}
        }}

        function getAllowedDirs(streetId) {{
            const r = streetRules[streetId] || "two_way";
            if (r === "oneway_forward") return [1];
            if (r === "oneway_reverse") return [-1];
            return [1, -1];
        }}

        function rebuildVehicles() {{
            const total = Number(countRange.value);
            countText.textContent = total;
            vehicles = [];

            for (let i = 0; i < total; i++) {{
                // Сонгосон гудамж байвал тэр гудамжинд илүү нягтралтай хуваарилна
                let stObj;
                if (selectedStreetId !== "ALL" && i % 3 !== 0) {{
                    stObj = UB_STREETS.find(s => s.id === selectedStreetId) || UB_STREETS[i % UB_STREETS.length];
                }} else {{
                    stObj = UB_STREETS[i % UB_STREETS.length];
                }}
                const dirs = getAllowedDirs(stObj.id);
                const dir = dirs[i % dirs.length];
                const isBus = (i % 7 === 0);
                vehicles.push({{
                    street: stObj,
                    segIdx: Math.floor(Math.random() * (stObj.coords.length - 1)),
                    t: Math.random(),
                    dir: dir,
                    isBus: isBus,
                    speed: 0.008 + Math.random() * 0.005,
                    maxSpeed: isBus ? 0.011 : (0.015 + Math.random() * 0.005),
                    stopped: false
                }});
            }}
        }}

        function drawRoadsAndSignals() {{
            const greenEW = Math.sin(tick * 0.035) > 0;

            UB_STREETS.forEach(st => {{
                const isSelected = (st.id === selectedStreetId);
                const r = streetRules[st.id] || "two_way";
                const isOneWay = r.startsWith("oneway");

                let strokeCol = "#38bdf8";
                let lineW = 4.5;
                let alpha = 0.42;

                if (isSelected) {{
                    strokeCol = "#f97316"; // Сонгосон гудамж тод улбар шар өнгөөр тодорно
                    lineW = 8.5;
                    alpha = 0.92;
                }} else if (isOneWay) {{
                    strokeCol = "#10b981"; // 1 чиг болсон гудамж номин ногоон
                    lineW = 6.0;
                    alpha = 0.78;
                }} else if (r === "lane_closed") {{
                    strokeCol = "#ef4444";
                    lineW = 6.0;
                    alpha = 0.78;
                }}

                ctx.save();
                ctx.strokeStyle = strokeCol;
                ctx.globalAlpha = alpha;
                ctx.lineWidth = lineW;
                ctx.lineCap = "round";
                ctx.lineJoin = "round";
                ctx.beginPath();
                st.coords.forEach((c, idx) => {{
                    const pt = latLonToScreen(c[0], c[1]);
                    if (idx === 0) ctx.moveTo(pt.x, pt.y);
                    else ctx.lineTo(pt.x, pt.y);
                }});
                ctx.stroke();

                // 1 чигийн сум зурах
                if (isOneWay || isSelected) {{
                    const midIdx = Math.floor((st.coords.length - 1) / 2);
                    const p1 = latLonToScreen(st.coords[midIdx][0], st.coords[midIdx][1]);
                    const p2 = latLonToScreen(st.coords[midIdx + 1][0], st.coords[midIdx + 1][1]);
                    let ang = Math.atan2(p2.y - p1.y, p2.x - p1.x);
                    if (r === "oneway_reverse") ang += Math.PI;
                    const mx = (p1.x + p2.x) / 2;
                    const my = (p1.y + p2.y) / 2;

                    ctx.globalAlpha = 1.0;
                    ctx.translate(mx, my);
                    ctx.rotate(ang);
                    ctx.fillStyle = isSelected ? "#fef08a" : "#34d399";
                    ctx.beginPath();
                    ctx.moveTo(9, 0);
                    ctx.lineTo(-5, -5);
                    ctx.lineTo(-5, 5);
                    ctx.closePath();
                    ctx.fill();
                }}
                ctx.restore();
            }});

            // Уулзварын гэрлэн дохио ба нэрс
            INTERSECTIONS.forEach(node => {{
                const pt = latLonToScreen(node.lat, node.lon);
                const isGreen = Math.sin(tick * 0.035 + node.phase) > 0;

                ctx.save();
                ctx.beginPath();
                ctx.arc(pt.x, pt.y, 5.5, 0, Math.PI * 2);
                ctx.fillStyle = isGreen ? "#22c55e" : "#ef4444";
                ctx.fill();
                ctx.lineWidth = 1.4;
                ctx.strokeStyle = "#ffffff";
                ctx.stroke();

                ctx.fillStyle = "#f8fafc";
                ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
                ctx.lineWidth = 2.5;
                ctx.font = "bold 10px sans-serif";
                ctx.strokeText(node.name, pt.x + 8, pt.y - 5);
                ctx.fillText(node.name, pt.x + 8, pt.y - 5);
                ctx.restore();
            }});
        }}

        function getVehiclePose(v) {{
            const coords = v.street.coords;
            const idx = Math.max(0, Math.min(coords.length - 2, v.segIdx));
            const p1 = latLonToScreen(coords[idx][0], coords[idx][1]);
            const p2 = latLonToScreen(coords[idx + 1][0], coords[idx + 1][1]);

            const dx = p2.x - p1.x;
            const dy = p2.y - p1.y;
            const len = Math.hypot(dx, dy) || 1;
            let angle = Math.atan2(dy, dx);
            if (v.dir < 0) angle += Math.PI;

            const perp = angle + Math.PI / 2;
            const laneShift = 4.2;
            const x = p1.x + dx * v.t + Math.cos(perp) * laneShift;
            const y = p1.y + dy * v.t + Math.sin(perp) * laneShift;

            return {{ x, y, angle, len }};
        }}

        function drawVehicle(pose, isBus, stopped, highlighted) {{
            ctx.save();
            ctx.translate(pose.x, pose.y);
            ctx.rotate(pose.angle);

            const L = isBus ? 17 : 11.5;
            const W = isBus ? 6.8 : 5.2;

            ctx.fillStyle = isBus ? "#f59e0b" : (highlighted ? "#fb923c" : "#0ea5e9");
            ctx.beginPath();
            ctx.roundRect(-L / 2, -W / 2, L, W, 2);
            ctx.fill();

            ctx.fillStyle = "#0f172a";
            ctx.fillRect(-L * 0.14, -W * 0.32, L * 0.36, W * 0.64);

            // Их гэрэл
            ctx.fillStyle = "#fef08a";
            ctx.fillRect(L / 2 - 1, -W * 0.36, 1.5, 1.4);
            ctx.fillRect(L / 2 - 1, W * 0.36 - 1.4, 1.5, 1.4);

            // Тоормосны улаан гэрэл
            ctx.fillStyle = stopped ? "#ff1e1e" : "#7f1d1d";
            ctx.fillRect(-L / 2 - 0.5, -W * 0.36, 1.6, 1.5);
            ctx.fillRect(-L / 2 - 0.5, W * 0.36 - 1.5, 1.6, 1.5);

            ctx.restore();
        }}

        function stepSimulation() {{
            tick++;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            drawRoadsAndSignals();

            const wCond = weatherSelect.value;
            const condMult = wCond === "slippery" ? 0.74 : (wCond === "peak_rush" ? 0.85 : 1.0);

            const poses = vehicles.map(v => getVehiclePose(v));
            let speedSum = 0;
            let stoppedCount = 0;
            let highConflictCount = 0;

            for (let i = 0; i < vehicles.length; i++) {{
                const v = vehicles[i];
                const p = poses[i];
                const rule = streetRules[v.street.id] || "two_way";
                let blocked = false;

                // 1. Урд машинтай зай барих
                for (let j = 0; j < vehicles.length; j++) {{
                    if (i === j) continue;
                    const o = vehicles[j];
                    if (v.street.id === o.street.id && v.dir === o.dir) {{
                        const op = poses[j];
                        const dx = op.x - p.x;
                        const dy = op.y - p.y;
                        const dist = Math.hypot(dx, dy);
                        const dot = dx * Math.cos(p.angle) + dy * Math.sin(p.angle);
                        if (dot > 0 && dist < (v.isBus ? 22 : 17)) {{
                            blocked = true;
                            break;
                        }}
                    }}
                }}

                // 2. Уулзварын гэрлэн дохио
                if (!blocked) {{
                    for (let k = 0; k < INTERSECTIONS.length; k++) {{
                        const node = INTERSECTIONS[k];
                        const nPt = latLonToScreen(node.lat, node.lon);
                        const dx = nPt.x - p.x;
                        const dy = nPt.y - p.y;
                        const dist = Math.hypot(dx, dy);
                        const dot = dx * Math.cos(p.angle) + dy * Math.sin(p.angle);
                        if (dist < 22 && dot > 5) {{
                            const isGreen = Math.sin(tick * 0.035 + node.phase) > 0;
                            if (!isGreen) {{
                                blocked = true;
                                break;
                            }}
                        }}
                    }}
                }}

                // 3. Эгнээ хаагдсан саатал
                if (!blocked && rule === "lane_closed" && v.t > 0.4 && v.t < 0.65) {{
                    blocked = (tick % 3 !== 0);
                }}

                let ruleBoost = 1.0;
                if (rule.startsWith("oneway")) ruleBoost = 1.28;
                else if (rule === "no_left_turn") ruleBoost = 1.18;
                else if (rule === "lane_closed") ruleBoost = 0.65;

                if (blocked) {{
                    v.speed = Math.max(0, v.speed - 0.0028);
                    v.stopped = true;
                    stoppedCount++;
                }} else {{
                    v.speed = Math.min(v.maxSpeed * condMult * ruleBoost, v.speed + 0.0012);
                    v.stopped = false;
                }}

                if (rule === "two_way" && v.stopped) highConflictCount++;

                const deltaT = (v.speed * 130) / Math.max(35, p.len);
                v.t += deltaT * v.dir;

                if (v.t >= 1) {{
                    v.t = 0;
                    v.segIdx++;
                    if (v.segIdx >= v.street.coords.length - 1) v.segIdx = 0;
                }} else if (v.t <= 0) {{
                    v.t = 1;
                    v.segIdx--;
                    if (v.segIdx < 0) v.segIdx = v.street.coords.length - 2;
                }}

                speedSum += v.speed;
                drawVehicle(p, v.isBus, v.stopped, v.street.id === selectedStreetId);
            }}

            // 4. Суурь үзүүлэлттэй харьцуулсан нарийвчилсан KPI тооцоо
            const BASE_SPEED = 24.0;
            const BASE_CONGESTION = 32;
            const BASE_RISK = 55;

            const avgRaw = speedSum / Math.max(1, vehicles.length);
            const curSpeed = Math.max(6.0, Math.min(55.0, (avgRaw / 0.0135) * 24.0));
            const speedDiff = curSpeed - BASE_SPEED;

            const curCongestion = Math.min(96, Math.round((stoppedCount / Math.max(1, vehicles.length)) * 100));
            const congDiff = curCongestion - BASE_CONGESTION;

            let curRisk = BASE_RISK + (vehicles.length - 64) * 0.28 + (curCongestion - BASE_CONGESTION) * 0.45;
            Object.values(streetRules).forEach(r => {{
                if (r.startsWith("oneway")) curRisk -= 9;
                if (r === "no_left_turn") curRisk -= 7;
                if (r === "lane_closed") curRisk += 16;
            }});
            if (wCond === "slippery") curRisk += 18;
            curRisk = Math.max(12, Math.min(100, Math.round(curRisk)));
            const riskDiff = curRisk - BASE_RISK;

            // KPI утгууд ба өөрчлөлтийн тайлбар
            const speedEl = document.getElementById("valSpeed");
            const speedDeltaEl = document.getElementById("deltaSpeed");
            speedEl.textContent = curSpeed.toFixed(1) + " км/ц";
            if (speedDiff > 0.4) {{
                speedEl.style.color = "#34d399";
                speedDeltaEl.textContent = "▲ +" + speedDiff.toFixed(1) + " км/ц нэмэгдсэн (Түгжрэл буурсан)";
                speedDeltaEl.className = "kpi-delta delta-good";
            }} else if (speedDiff < -0.4) {{
                speedEl.style.color = "#f87171";
                speedDeltaEl.textContent = "▼ " + speedDiff.toFixed(1) + " км/ц хасагдсан (Хурд саарсан)";
                speedDeltaEl.className = "kpi-delta delta-bad";
            }} else {{
                speedEl.style.color = "#38bdf8";
                speedDeltaEl.textContent = "● Суурь хурдтай ойролцоо (24.0 км/ц)";
                speedDeltaEl.className = "kpi-delta delta-neutral";
            }}

            const congEl = document.getElementById("valCongestion");
            const congDeltaEl = document.getElementById("deltaCongestion");
            congEl.textContent = curCongestion + "%";
            if (congDiff < -3) {{
                congEl.style.color = "#34d399";
                congDeltaEl.textContent = "▼ " + Math.abs(congDiff) + "% сийрэгжсэн (Зогссон: " + stoppedCount + ")";
                congDeltaEl.className = "kpi-delta delta-good";
            }} else if (congDiff > 3) {{
                congEl.style.color = "#f87171";
                congDeltaEl.textContent = "▲ +" + congDiff + "% түгжрэл нэмэгдсэн (Зогссон: " + stoppedCount + ")";
                congDeltaEl.className = "kpi-delta delta-bad";
            }} else {{
                congEl.style.color = "#fbbf24";
                congDeltaEl.textContent = "● Дунд зэрэг (Зогссон: " + stoppedCount + " машин)";
                congDeltaEl.className = "kpi-delta delta-neutral";
            }}

            const riskEl = document.getElementById("valRisk");
            const riskDeltaEl = document.getElementById("deltaRisk");
            const riskLabel = curRisk >= 70 ? "ИХ ЭРСДЭЛ" : (curRisk <= 42 ? "БАГА ЭРСДЭЛ" : "ДУНД");
            riskEl.textContent = riskLabel + " (" + curRisk + ")";
            if (riskDiff < -3) {{
                riskEl.style.color = "#34d399";
                riskDeltaEl.textContent = "▼ Эрсдэл " + Math.abs(riskDiff) + " нэгжээр БАГАССАН";
                riskDeltaEl.className = "kpi-delta delta-good";
            }} else if (riskDiff > 3) {{
                riskEl.style.color = "#f87171";
                riskDeltaEl.textContent = "▲ Ослын эрсдэл +" + riskDiff + " нэгжээр ИХЭССЭН";
                riskDeltaEl.className = "kpi-delta delta-bad";
            }} else {{
                riskEl.style.color = "#38bdf8";
                riskDeltaEl.textContent = "● Эрсдэл хэвийн түвшинд";
                riskDeltaEl.className = "kpi-delta delta-neutral";
            }}

            const throughput = Math.round(curSpeed * vehicles.length * 1.3);
            const conflictEl = document.getElementById("valConflict");
            document.getElementById("deltaConflict").textContent = "Нэвтрүүлэлт: " + throughput.toLocaleString() + " т/ц";

            // 5. Анхааруулах гэрэл ба дуут дохио (Сигнаал)
            if (curCongestion >= 52 || curRisk >= 72) {{
                conflictEl.textContent = "АЮУЛТАЙ ОГТЛОЛЦОЛ";
                conflictEl.style.color = "#f87171";
                alertBanner.textContent = "🚨 АНХААР: Түгжрэл/зөрчилт хөдөлгөөн ихэслээ! (" + curCongestion + "%)";
                alertBanner.classList.add("danger");
                mapWrap.classList.add("alert-border");
                playWarningBeep();
            }} else if (curCongestion <= 22 && curRisk <= 45) {{
                conflictEl.textContent = "СИЙРЭГ / АЮУЛГҮЙ";
                conflictEl.style.color = "#34d399";
                alertBanner.textContent = "✅ Урсгал сийрэгжиж, зөрчилт хөдөлгөөн буурсан байна";
                alertBanner.classList.remove("danger");
                mapWrap.classList.remove("alert-border");
            }} else {{
                conflictEl.textContent = "Хэвийн";
                conflictEl.style.color = "#c084fc";
                alertBanner.textContent = "🟢 Урсгал хэвийн хянагдаж байна";
                alertBanner.classList.remove("danger");
                mapWrap.classList.remove("alert-border");
            }}
        }}

        // Event Listeners
        searchInput.addEventListener("change", function() {{
            const id = findStreetByQuery(this.value);
            focusStreet(id);
            rebuildVehicles();
        }});

        ruleSelect.addEventListener("change", function() {{
            if (selectedStreetId === "ALL") {{
                UB_STREETS.forEach(s => streetRules[s.id] = this.value);
            }} else {{
                streetRules[selectedStreetId] = this.value;
            }}
            rebuildVehicles();
        }});

        function setVehicleCount(val) {{
            const clamped = Math.max(16, Math.min(150, Number(val)));
            countRange.value = clamped;
            countText.textContent = clamped;
            rebuildVehicles();
        }}

        document.getElementById("btnSub10").addEventListener("click", () => setVehicleCount(Number(countRange.value) - 10));
        document.getElementById("btnAdd10").addEventListener("click", () => setVehicleCount(Number(countRange.value) + 10));
        countRange.addEventListener("input", () => setVehicleCount(countRange.value));
        weatherSelect.addEventListener("change", rebuildVehicles);

        document.getElementById("btnPlayPause").addEventListener("click", function() {{
            running = !running;
            this.textContent = running ? "⏸ Түр зогсоох" : "▶️ Үргэлжлүүлэх";
        }});

        soundBtn.addEventListener("click", function() {{
            soundEnabled = !soundEnabled;
            if (soundEnabled) {{
                this.textContent = "🔊 Сигнаал: Асаалттай";
                this.className = "sound-on";
                playWarningBeep();
            }} else {{
                this.textContent = "🔇 Сигнаал: Унтраалттай";
                this.className = "sound-off";
            }}
        }});

        document.getElementById("btnResetAll").addEventListener("click", function() {{
            UB_STREETS.forEach(s => streetRules[s.id] = "two_way");
            searchInput.value = "Бүх гол гудамж зам";
            ruleSelect.value = "two_way";
            weatherSelect.value = "normal";
            focusStreet("ALL");
            setVehicleCount(64);
        }});

        function animate() {{
            if (running) stepSimulation();
            requestAnimationFrame(animate);
        }}

        rebuildVehicles();
        animate();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(sim_html, height=555)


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
            st.caption("🚗 Гудамжны нэр бичиж сонгоод урсгал чиглэл, машины тоог өөрчлөхөд хурд, түгжрэл болон эрсдэл хэрхэн өөрчлөгдөхийг туршина.")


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
