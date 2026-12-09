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
    """Улаанбаатар + 21 аймгийн одоогийн болон ойрын 5 хоногийн цаг агаарын мэдээллийг нэг дор татна."""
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
    """Улаанбаатар хотын бодит газрын зураг (Leaflet GIS) + бодит машины хөдөлгөөнт Микро симулятор."""
    c_lat, c_lon, c_zoom = UB_DISTRICTS_COORDS.get(ub_area, (47.9188, 106.9176, 14))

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
            .sim-wrapper {{
                background: #0f172a;
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-radius: 10px;
                padding: 10px;
            }}
            .controls-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
                gap: 6px;
                margin-bottom: 8px;
            }}
            .ctrl-box {{
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 5px 7px;
            }}
            .ctrl-box label {{
                display: block;
                font-size: 10px;
                color: #94a3b8;
                margin-bottom: 3px;
                font-weight: 600;
            }}
            select {{
                width: 100%;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 3px 5px;
                font-size: 11px;
                cursor: pointer;
            }}
            .toolbar {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 6px;
                margin-bottom: 8px;
                font-size: 11px;
            }}
            .btn-group {{ display: flex; gap: 6px; align-items: center; }}
            button {{
                background: #0284c7;
                color: #fff;
                border: none;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
            }}
            button.secondary {{ background: #334155; }}
            button:hover {{ opacity: 0.9; }}
            #mapContainer {{
                position: relative;
                width: 100%;
                height: 330px;
                border-radius: 8px;
                overflow: hidden;
                border: 1px solid #334155;
            }}
            #ubLeafletMap {{
                width: 100%;
                height: 100%;
                z-index: 1;
            }}
            #vehicleCanvas {{
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                pointer-events: none;
                z-index: 500;
            }}
            .legend-overlay {{
                position: absolute;
                bottom: 8px;
                left: 8px;
                z-index: 600;
                background: rgba(15, 23, 42, 0.86);
                border: 1px solid rgba(148, 163, 184, 0.3);
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 10px;
                color: #e2e8f0;
                pointer-events: none;
            }}
            .kpi-row {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 6px;
                margin-top: 8px;
            }}
            .kpi-card {{
                background: #1e293b;
                border-radius: 7px;
                padding: 6px 8px;
                text-align: center;
                border: 1px solid #334155;
            }}
            .kpi-title {{ font-size: 10px; color: #94a3b8; }}
            .kpi-val {{ font-size: 14px; font-weight: 700; margin-top: 2px; }}
            .kpi-sub {{ font-size: 9px; color: #64748b; }}
        </style>
    </head>
    <body>
    <div class="sim-wrapper">
        <div class="controls-grid">
            <div class="ctrl-box">
                <label>🛣️ Энхтайваны өргөн чөлөө</label>
                <select id="peaceAveMode">
                    <option value="two_way">2 чигийн хөдөлгөөн (Хэвийн)</option>
                    <option value="oneway_east">1 чиг: Баруун -> Зүүн (Офицер руу)</option>
                    <option value="oneway_west">1 чиг: Зүүн -> Баруун (Саппоро руу)</option>
                </select>
            </div>
            <div class="ctrl-box">
                <label>🔄 Бага тойруугийн урсгал</label>
                <select id="bagaToiruuMode">
                    <option value="two_way">2 чигийн хөдөлгөөн</option>
                    <option value="oneway_cw">1 чиг: Нар зөв тойрох</option>
                    <option value="oneway_ccw">1 чиг: Нар буруу тойрох</option>
                </select>
            </div>
            <div class="ctrl-box">
                <label>🚦 Гол уулзваруудын дүрэм</label>
                <select id="junctionRule">
                    <option value="all_turns">Бүх эргэлт зөвшөөрсөн</option>
                    <option value="no_left">Зүүн эргэхийг хориглох</option>
                    <option value="lane_accident">Осол гарч 1 эгнээ хаагдсан</option>
                </select>
            </div>
            <div class="ctrl-box">
                <label>🚗 Хөдөлгөөний эрчим (Ачаалал)</label>
                <select id="trafficDemand">
                    <option value="normal">Дундаж ачаалал (Өдөр)</option>
                    <option value="peak">Оргил цаг (08:00 / 18:00)</option>
                    <option value="light">Сийрэг хөдөлгөөн</option>
                </select>
            </div>
        </div>

        <div class="toolbar">
            <div class="btn-group">
                <button id="btnToggle">⏸ Түр зогсоох</button>
                <button id="btnReset" class="secondary">🔄 Шинэчлэх</button>
                <button id="btnCenterUB" class="secondary">🎯 Төв рүү</button>
            </div>
            <div style="color:#38bdf8;">
                Бүс: <b>{ub_area}</b> | УБ осол (дата): <b>{ub_acc_count:,}</b>
            </div>
        </div>

        <div id="mapContainer">
            <div id="ubLeafletMap"></div>
            <canvas id="vehicleCanvas"></canvas>
            <div class="legend-overlay">
                🚘 Суудлын тэрэг &nbsp;|&nbsp; 🚌 Автобус &nbsp;|&nbsp; 🟢/🔴 Гэрлэн дохио &nbsp;|&nbsp; <span style="color:#38bdf8;">━</span> Урсгал чиглэл
            </div>
        </div>

        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-title">Дундаж хурд</div>
                <div id="kpiSpeed" class="kpi-val" style="color:#34d399;">-- км/ц</div>
                <div id="kpiSpeedDiff" class="kpi-sub">Хэвийн: 24.5 км/ц</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Түгжрэл / Саатал</div>
                <div id="kpiCongestion" class="kpi-val" style="color:#fbbf24;">--%</div>
                <div id="kpiQueue" class="kpi-sub">Зогссон: 0 машин</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Нэвтрүүлэх чадвар</div>
                <div id="kpiThroughput" class="kpi-val" style="color:#38bdf8;">-- т/ц</div>
                <div class="kpi-sub">Уулзварын урсгал</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Мөргөлдөх эрсдэл</div>
                <div id="kpiRisk" class="kpi-val" style="color:#f87171;">--</div>
                <div id="kpiConflict" class="kpi-sub">Огтлолцлын цэг</div>
            </div>
        </div>
    </div>

    <script>
    (function() {{
        // 1. Улаанбаатарын бодит газрын зураг (Dark/Contrast Street Map)
        const map = L.map("ubLeafletMap", {{
            center: [{c_lat}, {c_lon}],
            zoom: {c_zoom},
            zoomControl: true
        }});

        L.tileLayer("https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png", {{
            attribution: "&copy; OpenStreetMap &copy; CARTO",
            subdomains: "abcd",
            maxZoom: 19
        }}).addTo(map);

        const canvas = document.getElementById("vehicleCanvas");
        const ctx = canvas.getContext("2d");

        function resizeCanvas() {{
            const rect = document.getElementById("mapContainer").getBoundingClientRect();
            canvas.width = rect.width;
            canvas.height = rect.height;
        }}
        resizeCanvas();
        window.addEventListener("resize", resizeCanvas);

        // 2. Улаанбаатар хотын бодит гол гудамж, өргөн чөлөөнүүдийн координатын сүлжээ
        const ROADS = [
            {{
                id: "peace_ave",
                name: "Энхтайваны өргөн чөлөө",
                group: "peace",
                coords: [
                    [47.9165, 106.8580], // 10-р хороолол / 25-р эмийн сан
                    [47.9173, 106.8825], // Баруун 4 зам
                    [47.9182, 106.9035], // Цэцэг төв / УИД
                    [47.9188, 106.9176], // Төв шуудан / Сүхбаатарын талбай
                    [47.9185, 106.9355], // Бөхийн өргөө
                    [47.9176, 106.9565], // Зүүн 4 зам
                    [47.9162, 106.9820]  // Офицеруудын ордон
                ]
            }},
            {{
                id: "narny_zam",
                name: "Нарны зам",
                group: "narny",
                coords: [
                    [47.9092, 106.8620], // ТЭЦ-3 / Нарны гүүр баруун
                    [47.9098, 106.8895], // Нарны гүүр уулзвар
                    [47.9102, 106.9185], // Энхтайваны гүүр доод уулзвар
                    [47.9106, 106.9380], // Нарантуул / Шинэ зам
                    [47.9110, 106.9680]  // Нарантуул зүүн уулзвар
                ]
            }},
            {{
                id: "ikh_toiruu",
                name: "Их тойруу",
                group: "toiruu",
                coords: [
                    [47.9173, 106.8825], // Баруун 4 зам
                    [47.9265, 106.8890], // Гэсэр сүм
                    [47.9288, 106.9115], // Баянбүрд
                    [47.9282, 106.9345], // 100 айл / Сансар
                    [47.9176, 106.9565]  // Зүүн 4 зам
                ]
            }},
            {{
                id: "baga_toiruu",
                name: "Бага тойруу",
                group: "baga",
                coords: [
                    [47.9182, 106.9035], // УИД уулзвар
                    [47.9242, 106.9065], // Тэнгис кино театр
                    [47.9245, 106.9245], // МУИС / ШУТИС
                    [47.9188, 106.9260]  // Багшийн дээд
                ]
            }},
            {{
                id: "chinggis_ave",
                name: "Чингисийн өргөн чөлөө - Олимпын гудамж",
                group: "vertical",
                coords: [
                    [47.9288, 106.9176], // Сүхбаатар дүүрэг хойд
                    [47.9188, 106.9176], // Төв шуудан
                    [47.9102, 106.9185], // Энхтайваны гүүр хойд
                    [47.8985, 106.9182]  // 120 мянгат
                ]
            }},
            {{
                id: "seoul_st",
                name: "Сөүлийн гудамж",
                group: "seoul",
                coords: [
                    [47.9145, 106.8830], // Баруун 4 зам урд
                    [47.9148, 106.9045], // Цирк
                    [47.9152, 106.9265]  // Олимпын гудамж огтлолцол
                ]
            }}
        ];

        // Улаанбаатарын гол уулзваруудын гэрлэн дохио
        const SIGNALS = [
            {{ name: "Баруун 4 зам", lat: 47.9173, lon: 106.8825, phaseOffset: 0 }},
            {{ name: "Төв шуудан", lat: 47.9188, lon: 106.9176, phaseOffset: 1.5 }},
            {{ name: "Зүүн 4 зам", lat: 47.9176, lon: 106.9565, phaseOffset: 0.8 }},
            {{ name: "Багшийн дээд", lat: 47.9188, lon: 106.9260, phaseOffset: 2.1 }},
            {{ name: "Энхтайваны гүүр", lat: 47.9102, lon: 106.9185, phaseOffset: 1.1 }},
            {{ name: "Нарны гүүр", lat: 47.9098, lon: 106.8895, phaseOffset: 2.6 }}
        ];

        // Замын шугамуудыг газрын зураг дээр бүдэг хүрээгээр зурах
        const roadPolylines = {{}};
        ROADS.forEach(r => {{
            const poly = L.polyline(r.coords, {{
                color: "#38bdf8",
                weight: 4,
                opacity: 0.28
            }}).addTo(map);
            poly.bindTooltip(r.name, {{ sticky: true }});
            roadPolylines[r.id] = poly;
        }});

        const peaceSel = document.getElementById("peaceAveMode");
        const bagaSel = document.getElementById("bagaToiruuMode");
        const juncSel = document.getElementById("junctionRule");
        const demandSel = document.getElementById("trafficDemand");

        let running = true;
        let tick = 0;
        let vehicles = [];

        function getRoadAllowedDirections(road) {{
            if (road.group === "peace") {{
                if (peaceSel.value === "oneway_east") return [1];
                if (peaceSel.value === "oneway_west") return [-1];
                return [1, -1];
            }}
            if (road.group === "baga") {{
                if (bagaSel.value === "oneway_cw") return [1];
                if (bagaSel.value === "oneway_ccw") return [-1];
                return [1, -1];
            }}
            return [1, -1];
        }}

        function buildVehicles() {{
            vehicles = [];
            const mult = demandSel.value === "peak" ? 1.55 : (demandSel.value === "light" ? 0.65 : 1.0);
            ROADS.forEach((road, rIdx) => {{
                const dirs = getRoadAllowedDirections(road);
                const baseCount = road.group === "peace" ? 22 : (road.group === "narny" ? 16 : 12);
                const count = Math.round(baseCount * mult);

                for (let i = 0; i < count; i++) {{
                    const dir = dirs[i % dirs.length];
                    const isBus = (i % 7 === 0) && (road.group === "peace" || road.group === "vertical" || road.group === "toiruu");
                    vehicles.push({{
                        roadIdx: rIdx,
                        segIdx: Math.floor(Math.random() * (road.coords.length - 1)),
                        t: Math.random(),
                        dir: dir,
                        isBus: isBus,
                        speed: 0.008 + Math.random() * 0.006,
                        maxSpeed: isBus ? 0.011 : (0.014 + Math.random() * 0.005),
                        stopped: false
                    }});
                }}
            }});
        }}

        function getVehicleLatLonAndAngle(v) {{
            const road = ROADS[v.roadIdx];
            const coords = road.coords;
            const i1 = Math.max(0, Math.min(coords.length - 2, v.segIdx));
            const p1 = coords[i1];
            const p2 = coords[i1 + 1];

            const lat = p1[0] + (p2[0] - p1[0]) * v.t;
            const lon = p1[1] + (p2[1] - p1[1]) * v.t;

            const pt1 = map.latLngToContainerPoint([p1[0], p1[1]]);
            const pt2 = map.latLngToContainerPoint([p2[0], p2[1]]);
            let angle = Math.atan2(pt2.y - pt1.y, pt2.x - pt1.x);
            if (v.dir < 0) angle += Math.PI;

            // Эгнээний баруун гар талын шилжилт (pixel)
            const laneOffset = 4.2;
            const perpAngle = angle + Math.PI / 2;
            const px = pt1.x + (pt2.x - pt1.x) * v.t + Math.cos(perpAngle) * laneOffset;
            const py = pt1.y + (pt2.y - pt1.y) * v.t + Math.sin(perpAngle) * laneOffset;

            return {{ lat, lon, px, py, angle }};
        }}

        // Жинхэнэ машины дүрс зурах (их бие, цонх, их гэрэл, тоормосны гэрэл)
        function drawRealisticVehicle(px, py, angle, isBus, stopped) {{
            ctx.save();
            ctx.translate(px, py);
            ctx.rotate(angle);

            const len = isBus ? 17 : 11;
            const wid = isBus ? 6.5 : 5.2;

            // Сүүдэр
            ctx.fillStyle = "rgba(0,0,0,0.45)";
            ctx.fillRect(-len / 2 + 1, -wid / 2 + 1.5, len, wid);

            // Их бие
            ctx.fillStyle = isBus ? "#f59e0b" : "#38bdf8";
            ctx.beginPath();
            ctx.roundRect(-len / 2, -wid / 2, len, wid, 2);
            ctx.fill();

            // Дээвэр / Салхины шил
            ctx.fillStyle = "#0f172a";
            ctx.fillRect(-len * 0.15, -wid * 0.34, len * 0.38, wid * 0.68);

            // Урд их гэрлийн туяа
            const grad = ctx.createLinearGradient(len / 2, 0, len / 2 + 14, 0);
            grad.addColorStop(0, "rgba(254, 249, 195, 0.55)");
            grad.addColorStop(1, "rgba(254, 249, 195, 0)");
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.moveTo(len / 2, -wid * 0.35);
            ctx.lineTo(len / 2 + 14, -wid * 0.9);
            ctx.lineTo(len / 2 + 14, wid * 0.9);
            ctx.lineTo(len / 2, wid * 0.35);
            ctx.closePath();
            ctx.fill();

            // Урд гэрэл
            ctx.fillStyle = "#fef08a";
            ctx.fillRect(len / 2 - 1, -wid * 0.38, 1.5, 1.4);
            ctx.fillRect(len / 2 - 1, wid * 0.38 - 1.4, 1.5, 1.4);

            // Тоормосны улаан гэрэл (зогссон эсвэл удааширсан үед тод асна)
            ctx.fillStyle = stopped ? "#ff1e1e" : "#991b1b";
            ctx.fillRect(-len / 2 - 0.5, -wid * 0.38, 1.5, 1.5);
            ctx.fillRect(-len / 2 - 0.5, wid * 0.38 - 1.5, 1.5, 1.5);

            ctx.restore();
        }}

        function drawSignalsAndIncident() {{
            SIGNALS.forEach(sig => {{
                const pt = map.latLngToContainerPoint([sig.lat, sig.lon]);
                const isGreenEW = Math.sin(tick * 0.035 + sig.phaseOffset) > 0;

                ctx.save();
                ctx.beginPath();
                ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
                ctx.fillStyle = isGreenEW ? "rgba(34, 197, 94, 0.9)" : "rgba(239, 68, 68, 0.9)";
                ctx.fill();
                ctx.lineWidth = 1.5;
                ctx.strokeStyle = "#ffffff";
                ctx.stroke();
                ctx.restore();
            }});

            // Хэрэв осол гарч эгнээ хаагдсан горим сонгосон бол Баруун 4 зам орчимд ослын тэмдэг харуулна
            if (juncSel.value === "lane_accident") {{
                const accPt = map.latLngToContainerPoint([47.9178, 106.8950]);
                ctx.save();
                ctx.beginPath();
                ctx.arc(accPt.x, accPt.y, 10 + Math.sin(tick * 0.15) * 3, 0, Math.PI * 2);
                ctx.fillStyle = "rgba(239, 68, 68, 0.35)";
                ctx.fill();
                ctx.fillStyle = "#ef4444";
                ctx.font = "bold 11px sans-serif";
                ctx.fillText("⚠️ Осол (1 эгнээ хаагдсан)", accPt.x + 12, accPt.y + 4);
                ctx.restore();
            }}
        }}

        function updateSimulation() {{
            tick++;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            drawSignalsAndIncident();

            // Урсгалын өнгө шинэчлэх
            Object.keys(roadPolylines).forEach(k => {{
                const isModified = (k === "peace_ave" && peaceSel.value !== "two_way") ||
                                   (k === "baga_toiruu" && bagaSel.value !== "two_way");
                roadPolylines[k].setStyle({{
                    color: isModified ? "#34d399" : "#38bdf8",
                    weight: isModified ? 5 : 4,
                    opacity: isModified ? 0.45 : 0.25
                }});
            }});

            const positions = vehicles.map(v => getVehicleLatLonAndAngle(v));
            let speedSum = 0;
            let stoppedCount = 0;

            for (let i = 0; i < vehicles.length; i++) {{
                const v = vehicles[i];
                const pos = positions[i];
                const road = ROADS[v.roadIdx];
                let blocked = false;

                // 1. Урд яваа машинтай зай барих
                for (let j = 0; j < vehicles.length; j++) {{
                    if (i === j) continue;
                    const o = vehicles[j];
                    if (v.roadIdx === o.roadIdx && v.dir === o.dir) {{
                        const oPos = positions[j];
                        const dx = oPos.px - pos.px;
                        const dy = oPos.py - pos.py;
                        const dist = Math.hypot(dx, dy);
                        if (dist > 0 && dist < (v.isBus ? 22 : 17)) {{
                            // Урд талд байгаа эсэхийг вектороор шалгах
                            const forwardDot = dx * Math.cos(pos.angle) + dy * Math.sin(pos.angle);
                            if (forwardDot > 0) {{
                                blocked = true;
                                break;
                            }}
                        }}
                    }}
                }}

                // 2. Уулзварын гэрлэн дохио шалгах
                if (!blocked) {{
                    for (let s = 0; s < SIGNALS.length; s++) {{
                        const sig = SIGNALS[s];
                        const sigPt = map.latLngToContainerPoint([sig.lat, sig.lon]);
                        const dx = sigPt.x - pos.px;
                        const dy = sigPt.y - pos.py;
                        const dist = Math.hypot(dx, dy);
                        const forwardDot = dx * Math.cos(pos.angle) + dy * Math.sin(pos.angle);

                        if (dist < 24 && forwardDot > 6) {{
                            const isGreenEW = Math.sin(tick * 0.035 + sig.phaseOffset) > 0;
                            const isHorizRoad = (road.group !== "vertical");
                            if ((isHorizRoad && !isGreenEW) || (!isHorizRoad && isGreenEW)) {{
                                blocked = true;
                                break;
                            }}
                        }}
                    }}
                }}

                // 3. Ослын улмаас эгнээ хаагдсан саатал
                if (!blocked && juncSel.value === "lane_accident" && road.group === "peace") {{
                    const accPt = map.latLngToContainerPoint([47.9178, 106.8950]);
                    if (Math.hypot(accPt.x - pos.px, accPt.y - pos.py) < 34) {{
                        blocked = (tick % 3 !== 0);
                    }}
                }}

                // Хурдны тооцоолол (1 чигийн хөдөлгөөн ба зүүн эргэлт хориглох үед нэвтрэх хурд өснө)
                let flowBonus = 1.0;
                if (road.group === "peace" && peaceSel.value !== "two_way") flowBonus += 0.28;
                if (road.group === "baga" && bagaSel.value !== "two_way") flowBonus += 0.22;
                if (juncSel.value === "no_left") flowBonus += 0.14;

                if (blocked) {{
                    v.speed = Math.max(0, v.speed - 0.003);
                    v.stopped = true;
                    stoppedCount++;
                }} else {{
                    v.speed = Math.min(v.maxSpeed * flowBonus, v.speed + 0.0012);
                    v.stopped = false;
                }}

                // Замын дагуу шилжүүлэх
                v.t += v.speed * v.dir;
                if (v.t >= 1) {{
                    v.t = 0;
                    v.segIdx++;
                    if (v.segIdx >= road.coords.length - 1) {{
                        v.segIdx = 0;
                    }}
                }} else if (v.t <= 0) {{
                    v.t = 1;
                    v.segIdx--;
                    if (v.segIdx < 0) {{
                        v.segIdx = road.coords.length - 2;
                    }}
                }}

                speedSum += v.speed;
                drawRealisticVehicle(pos.px, pos.py, pos.angle, v.isBus, v.stopped);
            }}

            // 4. KPI тооцоолол шинэчлэх
            const avgRaw = speedSum / Math.max(1, vehicles.length);
            const kmh = Math.max(7.5, Math.min(54.0, (avgRaw / 0.013) * 26.5));
            const congestionPct = Math.min(96, Math.round((stoppedCount / Math.max(1, vehicles.length)) * 100));
            const throughput = Math.round(kmh * (vehicles.length * 1.4));

            let conflictScore = 100;
            if (peaceSel.value !== "two_way") conflictScore -= 24;
            if (bagaSel.value !== "two_way") conflictScore -= 16;
            if (juncSel.value === "no_left") conflictScore -= 22;
            if (juncSel.value === "lane_accident") conflictScore += 35;
            if (demandSel.value === "peak") conflictScore += 18;

            const riskText = conflictScore >= 115 ? "ӨНДӨР (+)" : (conflictScore <= 72 ? "БУУРСАН (-)" : "ДУНД");
            const riskColor = conflictScore >= 115 ? "#f87171" : (conflictScore <= 72 ? "#34d399" : "#fbbf24");

            document.getElementById("kpiSpeed").textContent = kmh.toFixed(1) + " км/ц";
            const diff = kmh - 24.5;
            document.getElementById("kpiSpeedDiff").textContent = (diff >= 0 ? "+" : "") + diff.toFixed(1) + " км/ц өөрчлөлт";
            document.getElementById("kpiCongestion").textContent = congestionPct + "%";
            document.getElementById("kpiQueue").textContent = "Саатсан: " + stoppedCount + " т/х";
            document.getElementById("kpiThroughput").textContent = throughput.toLocaleString() + " т/ц";
            const riskEl = document.getElementById("kpiRisk");
            riskEl.textContent = riskText;
            riskEl.style.color = riskColor;
            document.getElementById("kpiConflict").textContent = "Огтлолцлын индекс: " + conflictScore;
        }}

        function animate() {{
            if (running) {{
                updateSimulation();
            }}
            requestAnimationFrame(animate);
        }}

        [peaceSel, bagaSel, juncSel, demandSel].forEach(el => {{
            el.addEventListener("change", buildVehicles);
        }});

        document.getElementById("btnToggle").addEventListener("click", function() {{
            running = !running;
            this.textContent = running ? "⏸ Түр зогсоох" : "▶️ Үргэлжлүүлэх";
        }});

        document.getElementById("btnReset").addEventListener("click", buildVehicles);
        document.getElementById("btnCenterUB").addEventListener("click", function() {{
            map.setView([{c_lat}, {c_lon}], {c_zoom});
        }});

        buildVehicles();
        animate();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(sim_html, height=495)
