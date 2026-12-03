import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# 21 аймаг ба Улаанбаатарын ойролцоо координатууд (газрын зургийн цэг/бөмбөлөгт)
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


def _find_file(candidates: list[str]) -> str | None:
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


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

    # Бүс нутгийн мөрүүд (6..36: 21 аймаг + 9 дүүрэг) болон нэгтгэл мөрүүд (Улаанбаатар, Орон нутаг, Улс)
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

    # Улаанбаатар, Орон нутаг, Улс-ийн албан ёсны нэгтгэл мөрүүд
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

    # Шалтгаан, Хэлбэр, ТХ төрөл, Гараг, Цаг-ийн хүснэгтүүдийг нэгтгэх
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

    # Шалтгааны дэд хэсгүүд (13..36 жолооч, 38..43 замын нөхцөл, 45..51 явган/дугуй)
    cause_driver = extract_range(13, 36, "Жолоочийн буруутай үйлдэл")
    cause_road = extract_range(38, 43, "Замын нөхцөл байдлаас")
    cause_ped = extract_range(45, 51, "Явган ба дугуйтай хүний буруу")
    categories["Шалтгаан"] = pd.concat([cause_driver, cause_road, cause_ped], ignore_index=True)

    categories["Хэлбэр"] = extract_range(54, 61, "Ослын хэлбэр")
    categories["ТХ төрөл"] = extract_range(63, 73, "Тээврийн хэрэгслийн төрөл")
    categories["Гараг"] = extract_range(75, 81, "Долоо хоногийн гараг")

    # Цаг (83..106 -> 1..24 цаг)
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

    # 21 аймгийн өгөгдөл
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

    # Улаанбаатар хотын нэгтгэл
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
        st.warning("Өгөгдлийн Excel файл (`shaltgaan.xlsx` эсвэл `10_sar_nas_baralt.xlsx`) олдсонгүй. GitHub репозитор дээрээ оруулсан эсэхийг шалгана уу.")
        return

    st.caption(f"Шинжилгээний хамрах хугацаа: **{period_label}**")

    nat = summary_rows.get("Улс", {
        "accidents": int(reg_df["Осолд бүртгэгдсэн"].sum()),
        "deaths": int(reg_df["Нас барсан"].sum()),
        "injured": int(reg_df["Гэмтсэн"].sum()),
    })
    ub = summary_rows.get("Улаанбаатар", {"accidents": 0, "deaths": 0, "injured": 0})
    loc = summary_rows.get("Орон нутаг", {"accidents": 0, "deaths": 0, "injured": 0})

    # 1. Дээд KPI картууд
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Бүртгэгдсэн осол", f"{nat['accidents']:,}", f"УБ: {ub['accidents']:,} | Орон нутаг: {loc['accidents']:,}")
    k2.metric("Нас барсан хүн", f"{nat['deaths']:,}", f"Орон нутаг: {loc['deaths']:,} | УБ: {ub['deaths']:,}")
    k3.metric("Гэмтсэн хүн", f"{nat['injured']:,}", f"УБ: {ub['injured']:,} | Орон нутаг: {loc['injured']:,}")
    ub_share = (ub["accidents"] / nat["accidents"] * 100) if nat["accidents"] else 0.0
    k4.metric("Нийслэлийн ослын эзлэх хувь", f"{ub_share:.1f}%", f"Нас баралтын орон нутгийн хувь: {(loc['deaths']/nat['deaths']*100 if nat['deaths'] else 0):.1f}%")

    st.divider()

    # 2. Монгол Улсын газрын зураг (Орон нутаг & Нийслэл)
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

    # Монгол Улсын ерөнхий хүрээг тодотгох арын цэгүүд (зөвхөн харагдах хүрээг тогтвортой байлгах зорилгоор)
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

    # Бүс нутгийн дэлгэрэнгүй эрэмбэлэлт ба хүснэгт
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

    # 3. Шалтгаан ба Хэлбэр ангилал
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
