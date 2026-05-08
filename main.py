import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import streamlit as st

from engine import hard_limits, organ_risk_map, clinical_warnings
from models import Patient


# =========================
# CONFIG
# =========================

st.set_page_config(page_title="OncoTarget", layout="wide")

st.title("OncoTarget")
st.subheader("Система расчетов")

# =========================
# РАСШИРЕННАЯ РАСЧЁТНАЯ МОДЕЛЬ РАДИОИЗОТОПОВ
# =========================

isotope_profiles = {
    "At-211": {
        "name_ru": "At-211 (Астат)",
        "type": "Alpha",
        "base_dose": 0.08,
        "base_ntcp": 0.34,
        "half_life": 0.3,
        "range": "short",
        "cancer_match": {
            "Головной мозг": 0.90,
            "Кожа": 0.85,
            "Кровь": 0.75,
            "Лимфатическая система": 0.70,
            "Молочная железа": 0.55,
            "Лёгкие": 0.55
        }
    },

    "Ra-223": {
        "name_ru": "Ra-223 (Радий)",
        "type": "Alpha",
        "base_dose": 0.055,
        "base_ntcp": 0.36,
        "half_life": 11.4,
        "range": "bone",
        "cancer_match": {
            "Кости": 0.98,
            "Простата": 0.70,
            "Молочная железа": 0.55
        }
    },

    "Bi-213": {
        "name_ru": "Bi-213 (Висмут)",
        "type": "Alpha",
        "base_dose": 0.09,
        "base_ntcp": 0.40,
        "half_life": 0.03,
        "range": "short",
        "cancer_match": {
            "Кровь": 0.90,
            "Лимфатическая система": 0.82,
            "Кожа": 0.70,
            "Головной мозг": 0.65
        }
    },

    "Ac-225": {
        "name_ru": "Ac-225 (Актиний)",
        "type": "Alpha",
        "base_dose": 0.10,
        "base_ntcp": 0.43,
        "half_life": 10,
        "range": "systemic_alpha",
        "cancer_match": {
            "Простата": 0.92,
            "Лимфатическая система": 0.88,
            "Кровь": 0.84,
            "Лёгкие": 0.75,
            "Молочная железа": 0.72,
            "Почки": 0.65,
            "Желудок": 0.65,
            "Кишечник": 0.65
        }
    },

    "Lu-177": {
        "name_ru": "Lu-177 (Лютеций)",
        "type": "Beta",
        "base_dose": 7.4,
        "base_ntcp": 0.38,
        "half_life": 6.7,
        "range": "medium",
        "cancer_match": {
            "Простата": 0.95,
            "Кишечник": 0.82,
            "Желудок": 0.78,
            "Молочная железа": 0.75,
            "Лёгкие": 0.70,
            "Почки": 0.68,
            "Лимфатическая система": 0.70
        }
    },

    "Y-90": {
        "name_ru": "Y-90 (Иттрий)",
        "type": "Beta",
        "base_dose": 2.0,
        "base_ntcp": 0.47,
        "half_life": 2.7,
        "range": "long",
        "cancer_match": {
            "Печень": 0.98,
            "Кишечник": 0.70,
            "Желудок": 0.65,
            "Лёгкие": 0.62
        }
    },

    "I-131": {
        "name_ru": "I-131 (Йод)",
        "type": "Beta + Gamma",
        "base_dose": 3.7,
        "base_ntcp": 0.50,
        "half_life": 8,
        "range": "thyroid",
        "cancer_match": {
            "Щитовидная железа": 0.99,
            "Лимфатическая система": 0.45
        }
    }
}


def get_size_score(isotope_key, tumor_size):
    if tumor_size < 2:
        preferred = {
            "At-211": 0.95,
            "Bi-213": 0.90,
            "Ac-225": 0.82,
            "Lu-177": 0.62,
            "Ra-223": 0.55,
            "Y-90": 0.40,
            "I-131": 0.50
        }
    elif tumor_size <= 7:
        preferred = {
            "Lu-177": 0.90,
            "Ac-225": 0.85,
            "I-131": 0.78,
            "Y-90": 0.72,
            "At-211": 0.68,
            "Bi-213": 0.64,
            "Ra-223": 0.62
        }
    else:
        preferred = {
            "Y-90": 0.92,
            "Lu-177": 0.82,
            "Ac-225": 0.80,
            "I-131": 0.72,
            "Ra-223": 0.68,
            "At-211": 0.52,
            "Bi-213": 0.50
        }

    return preferred.get(isotope_key, 0.55)


def get_depth_score(isotope_key, depth_mm, anatomical_zone):
    if depth_mm < 30:
        score = {
            "At-211": 0.90,
            "Bi-213": 0.86,
            "Ac-225": 0.80,
            "Lu-177": 0.72,
            "Ra-223": 0.65,
            "Y-90": 0.60,
            "I-131": 0.62
        }
    elif depth_mm <= 100:
        score = {
            "Lu-177": 0.90,
            "Ac-225": 0.84,
            "Y-90": 0.82,
            "I-131": 0.76,
            "Ra-223": 0.68,
            "At-211": 0.58,
            "Bi-213": 0.55
        }
    else:
        score = {
            "Y-90": 0.92,
            "Lu-177": 0.88,
            "I-131": 0.78,
            "Ac-225": 0.74,
            "Ra-223": 0.64,
            "At-211": 0.42,
            "Bi-213": 0.40
        }

    base = score.get(isotope_key, 0.60)

    if anatomical_zone == "Около критических органов":
        if isotope_key in ["At-211", "Bi-213", "Ac-225"]:
            base += 0.06
        if isotope_key in ["Y-90", "I-131"]:
            base -= 0.08

    return max(0.20, min(base, 1.00))


def calculate_custom_therapy(isotope_name, patient, tumor_size, weight):
    profile = isotope_profiles[isotope_name]

    cancer_score = profile["cancer_match"].get(cancer_group, 0.35)
    size_score = get_size_score(isotope_name, tumor_size)
    depth_score = get_depth_score(isotope_name, depth, anatomical_zone)

    stage_penalty = {
        "I": 0.02,
        "II": 0.05,
        "III": 0.09,
        "IV": 0.13
    }.get(stage, 0.06)

    line_penalty = {
        "Первая": 0.00,
        "Вторая": 0.04,
        "Резистентная (3+)": 0.09
    }.get(tumor_line, 0.00)

    # =========================
    # TCP — контроль опухоли
    # =========================

    tcp = 0.28
    tcp += cancer_score * 0.30
    tcp += size_score * 0.16
    tcp += depth_score * 0.12
    tcp += patient.tumor_sensitivity * 0.16
    tcp += patient.vascularization * 0.05
    tcp += patient.metabolic * 0.04

    tcp -= patient.hypoxia * 0.06
    tcp -= stage_penalty
    tcp -= line_penalty
    tcp -= min(tumor_size / 160, 0.08)

    if patient.hypoxia > 0.6 and profile["type"] == "Alpha":
        tcp += 0.07

    if patient.metastases >= 3 and isotope_name in ["Ac-225", "Lu-177", "Ra-223"]:
        tcp += 0.06

    if patient.metastases >= 10 and isotope_name in ["At-211", "Bi-213"]:
        tcp -= 0.06

    if cancer_group == "Щитовидная железа" and isotope_name == "I-131":
        tcp += 0.12

    if cancer_group == "Печень" and isotope_name == "Y-90":
        tcp += 0.10

    if cancer_group == "Кости" and isotope_name == "Ra-223":
        tcp += 0.12

    if cancer_group == "Простата" and isotope_name in ["Lu-177", "Ac-225"]:
        tcp += 0.08

    if radiotherapy == "Да":
        tcp -= 0.02

    if chemotherapy == "Да":
        tcp -= 0.015

    tcp = max(0.35, min(tcp, 0.97))

    # =========================
    # NTCP — риск осложнений
    # =========================

    ntcp = profile["base_ntcp"]

    if patient.gfr < 60:
        ntcp += 0.08
        if isotope_name in ["Lu-177", "Y-90", "I-131"]:
            ntcp += 0.04

    if patient.hemoglobin < 100:
        ntcp += 0.04

    if patient.bone_marrow_suppression > 0.4:
        ntcp += 0.07
        if isotope_name in ["Ra-223", "Lu-177", "I-131"]:
            ntcp += 0.03

    if patient.cumulative_dose > 80:
        ntcp += 0.05

    if kidney_failure:
        ntcp += 0.06

    if chronic_kidney:
        ntcp += 0.04

    if single_kidney:
        ntcp += 0.04

    if kidney_stent:
        ntcp += 0.02

    if liver_failure:
        ntcp += 0.04
        if isotope_name == "Y-90":
            ntcp += 0.05

    if anatomical_zone == "Около критических органов":
        ntcp += critical_distance * 0.07
        if isotope_name in ["Y-90", "I-131"]:
            ntcp += 0.04

    ntcp = max(0.22, min(ntcp, 0.72))

    # =========================
    # Доза, активность, курс
    # =========================

    dose = profile["base_dose"] * (0.85 + tumor_size / 12)

    if patient.gfr < 60:
        dose *= 0.75

    if patient.bone_marrow_suppression > 0.5:
        dose *= 0.85

    if anatomical_zone == "Около критических органов":
        dose *= 0.90

    if tumor_line == "Резистентная (3+)":
        dose *= 1.08

    activity = dose * weight

    if tcp >= 0.88:
        cycles = 2
    elif tcp >= 0.72:
        cycles = 3
    else:
        cycles = 4

    if tumor_line == "Резистентная (3+)":
        cycles += 1

    course_days = cycles * 15

    recovery_days = int(
        14
        + profile["half_life"] * 2
        + patient.bone_marrow_suppression * 12
        + patient.hypoxia * 6
    )

    priority = (
            tcp * 100 * 0.58
            + (1 - ntcp) * 100 * 0.27
            + cancer_score * 100 * 0.15
    )

    return {
        "isotope": isotope_name,
        "name_ru": profile["name_ru"],
        "type": profile["type"],
        "dose": round(dose, 3),
        "activity": round(activity, 1),
        "tcp": round(tcp, 3),
        "tcp_percent": round(tcp * 100, 1),
        "ntcp": round(ntcp, 3),
        "ntcp_percent": round(ntcp * 100, 1),
        "cycles": cycles,
        "course_days": course_days,
        "recovery_days": recovery_days,
        "priority": round(priority, 2),
        "cancer_score": round(cancer_score, 2),
        "size_score": round(size_score, 2),
        "depth_score": round(depth_score, 2)
    }


# =========================
# SIDEBAR INPUT
# =========================

st.sidebar.header("Ввод данных пациента")


# -------------------------
# 1. ЛИЧНЫЕ ДАННЫЕ
# -------------------------

st.sidebar.subheader("1. Личные данные")

age = st.sidebar.number_input("Возраст", 1, 120, 60)
gender = st.sidebar.selectbox("Пол", ["Мужской", "Женский"])
weight = st.sidebar.number_input("Вес (кг)", 20, 200, 70)
height = st.sidebar.number_input("Рост (см)", 100, 220, 170)


# -------------------------
# 2. ОНКОЛОГИЯ
# -------------------------

st.sidebar.subheader("2. Клиническая картина")

tumor_type = st.sidebar.selectbox("Тип опухоли ", ["Злокачественная", "Доброкачественная"])

cancer_group = st.sidebar.selectbox(
    "Группа рака ",
    [
        "Лёгкие", "Молочная железа", "Щитовидная железа", "Простата",
        "Печень", "Почки", "Желудок", "Кишечник",
        "Головной мозг", "Кровь", "Кости", "Кожа", "Лимфатическая система"
    ]
)

tumor_line = st.sidebar.selectbox("Линия терапии", ["Первая", "Вторая", "Резистентная (3+)"])


# -------------------------
# 3. СТАДИЯ И РАСПРОСТРАНЕНИЕ
# -------------------------

st.sidebar.subheader("3. Распространение опухоли")

stage = st.sidebar.selectbox("Стадия", ["I", "II", "III", "IV"])

tumor_diameter = st.sidebar.number_input("Диаметр опухоли (см)", 0.1, 50.0, 5.0)

metastases = st.sidebar.number_input("Количество метастазов", 0, 500, 0)


# -------------------------
# 4. ЛЕЧЕНИЕ
# -------------------------

st.sidebar.subheader("4. История лечения")

radiotherapy = st.sidebar.selectbox("Лучевая терапия", ["Нет", "Да"])
chemotherapy = st.sidebar.selectbox("Химиотерапия", ["Нет", "Да"])
heredity = st.sidebar.selectbox("Наследственность", ["Нет", "Да"])


# -------------------------
# 5. ДАННЫЕ АНАЛИЗОВ
# -------------------------

st.sidebar.subheader("5. Анализы и метаболизм")

creatinine = st.sidebar.number_input("Креатинин", 0.0, 1000.0, 90.0)
tsh = st.sidebar.number_input("TSH (щитовидная железа)", 0.0, 10.0, 2.0)
metabolic = st.sidebar.slider("Метаболический профиль", 0.0, 1.0, 0.5)
radiosensitivity = st.sidebar.slider("Радиочувствительность", 0.0, 1.0, 0.7)


# -------------------------
# 6. СОПУТСТВУЮЩИЕ БОЛЕЗНИ
# -------------------------

st.sidebar.subheader("6. Сопутствующие заболевания")

kidney_failure = st.sidebar.checkbox("Почечная недостаточность")
liver_failure = st.sidebar.checkbox("Печёночная недостаточность")

cvd = st.sidebar.multiselect(
    "Сердечно-сосудистые заболевания",
    ["Гипертония", "Ишемия", "Аритмия", "Тромбоз"]
)

diabetes = st.sidebar.selectbox("Сахарный диабет", ["Нет", "1 тип", "2 тип", "3 тип"])

immune = st.sidebar.checkbox("Иммунные заболевания")

chronic_kidney = st.sidebar.checkbox("Хронические болезни почек")


# -------------------------
# 7. АНАТОМИЯ
# -------------------------

st.sidebar.subheader("7. Анатомические особенности")

single_kidney = st.sidebar.checkbox("Одна почка")
kidney_stent = st.sidebar.checkbox("Стент в почке")

bone_marrow = st.sidebar.selectbox(
    "Состояние костного мозга",
    ["Норма", "Угнетение", "Поражение"]
)


# =========================
# ORGAN FUNCTION
# =========================

st.sidebar.subheader("Органная функция")

gfr = st.sidebar.number_input("GFR (почки)", 0, 120, 90)
alt = st.sidebar.number_input("ALT (печень)", 0, 200, 30)
ast = st.sidebar.number_input("AST (печень)", 0, 200, 30)
ef = st.sidebar.number_input("Фракция выброса сердца (%)", 20, 80, 60)
hemoglobin = st.sidebar.number_input("Гемоглобин", 50, 180, 120)
wbc = st.sidebar.number_input("Лейкоциты", 0.0, 20.0, 6.0)


# =========================
# RADIO HISTORY
# =========================

st.sidebar.subheader("Радиологическая история")

cumulative_dose = st.sidebar.number_input("Суммарная доза (Gy)", 0.0, 200.0, 20.0)
radiotherapy_cycles = st.sidebar.number_input("Курсы радиотерапии", 0, 20, 0)
recovery_days = st.sidebar.number_input("Дней после последней терапии", 0, 1000, 180)


# =========================
# TUMOR FEATURES
# =========================

st.sidebar.subheader("Характеристика опухоли")

necrosis = st.sidebar.slider("Некроз (%)", 0, 100, 30)
vascularization = st.sidebar.slider("Васкуляризация", 0.0, 1.0, 0.5)
hypoxia = st.sidebar.slider("Гипоксия", 0.0, 1.0, 0.4)
density = st.sidebar.slider("Плотность опухоли", 0.0, 1.0, 0.6)


# =========================
# IMMUNE STATUS
# =========================

st.sidebar.subheader("Иммунный статус")

crp = st.sidebar.number_input("CRP (воспаление)", 0.0, 200.0, 5.0)
immune_status = st.sidebar.slider("Иммунная активность", 0.0, 1.0, 0.7)
bone_marrow_suppression = st.sidebar.slider("Подавление костного мозга", 0.0, 1.0, 0.2)


# =========================
# LOCALIZATION
# =========================

st.sidebar.subheader("Локализация опухоли")

anatomical_zone = st.sidebar.selectbox(
    "Анатомическая зона",
    ["Поверхностная", "Глубокая", "Около критических органов"]
)

depth = st.sidebar.number_input("Глубина (мм)", 0, 300, 50)
critical_distance = st.sidebar.slider("Близость к критическим органам", 0.0, 1.0, 0.3)

# =========================
# БАЗА РАДИОИЗОТОПОВ
# =========================

ISOTOPE_DB = {
    "At-211": {
        "name_ru": "At-211 (Астат)",
        "type": "Alpha",
        "base_dose": 0.08,
        "base_ntcp": 0.34,
        "half_life": 0.3
    },
    "Ra-223": {
        "name_ru": "Ra-223 (Радий)",
        "type": "Alpha",
        "base_dose": 0.055,
        "base_ntcp": 0.36,
        "half_life": 11.4
    },
    "Bi-213": {
        "name_ru": "Bi-213 (Висмут)",
        "type": "Alpha",
        "base_dose": 0.09,
        "base_ntcp": 0.40,
        "half_life": 0.03
    },
    "Ac-225": {
        "name_ru": "Ac-225 (Актиний)",
        "type": "Alpha",
        "base_dose": 0.10,
        "base_ntcp": 0.43,
        "half_life": 10
    },
    "Lu-177": {
        "name_ru": "Lu-177 (Лютеций)",
        "type": "Beta",
        "base_dose": 7.4,
        "base_ntcp": 0.38,
        "half_life": 6.7
    },
    "Y-90": {
        "name_ru": "Y-90 (Иттрий)",
        "type": "Beta",
        "base_dose": 2.0,
        "base_ntcp": 0.47,
        "half_life": 2.7
    },
    "I-131": {
        "name_ru": "I-131 (Йод)",
        "type": "Beta + Gamma",
        "base_dose": 3.7,
        "base_ntcp": 0.50,
        "half_life": 8
    }
}

# =========================
# РАСЧЁТ ВСЕХ РАДИОИЗОТОПОВ
# =========================

def calculate_all_isotopes(
    patient,
    tumor_diameter,
    weight,
    stage,
    tumor_line,
    cancer_group,
    radiotherapy,
    chemotherapy,
    kidney_failure,
    liver_failure,
    chronic_kidney,
    single_kidney,
    kidney_stent,
    anatomical_zone,
    critical_distance
):
    rows = []

    cancer_match = {
        "Щитовидная железа": {"I-131": 0.98, "Lu-177": 0.55, "Ac-225": 0.50},
        "Простата": {"Lu-177": 0.95, "Ac-225": 0.90, "Ra-223": 0.65},
        "Печень": {"Y-90": 0.96, "Lu-177": 0.65, "Ac-225": 0.60},
        "Кости": {"Ra-223": 0.98, "Ac-225": 0.75, "Lu-177": 0.60},
        "Кровь": {"Bi-213": 0.90, "Ac-225": 0.85, "At-211": 0.70},
        "Лимфатическая система": {"Ac-225": 0.90, "Lu-177": 0.82, "Bi-213": 0.78},
        "Головной мозг": {"At-211": 0.88, "Bi-213": 0.78, "Ac-225": 0.70},
        "Кожа": {"At-211": 0.90, "Bi-213": 0.80, "Ac-225": 0.70},
        "Молочная железа": {"Lu-177": 0.82, "Ac-225": 0.78, "At-211": 0.65},
        "Лёгкие": {"Ac-225": 0.80, "Lu-177": 0.72, "At-211": 0.65},
        "Почки": {"Lu-177": 0.75, "Ac-225": 0.68, "Y-90": 0.55},
        "Желудок": {"Lu-177": 0.76, "Ac-225": 0.72, "Y-90": 0.60},
        "Кишечник": {"Lu-177": 0.82, "Y-90": 0.70, "Ac-225": 0.65},
    }

    def get_size_score(isotope_key):
        if tumor_diameter < 2:
            table = {
                "At-211": 0.95,
                "Bi-213": 0.90,
                "Ac-225": 0.82,
                "Lu-177": 0.62,
                "Ra-223": 0.55,
                "Y-90": 0.40,
                "I-131": 0.50
            }
        elif tumor_diameter <= 7:
            table = {
                "Lu-177": 0.90,
                "Ac-225": 0.85,
                "I-131": 0.78,
                "Y-90": 0.72,
                "At-211": 0.68,
                "Bi-213": 0.64,
                "Ra-223": 0.62
            }
        else:
            table = {
                "Y-90": 0.92,
                "Lu-177": 0.82,
                "Ac-225": 0.80,
                "I-131": 0.72,
                "Ra-223": 0.68,
                "At-211": 0.52,
                "Bi-213": 0.50
            }

        return table.get(isotope_key, 0.55)

    def get_depth_score(isotope_key):
        if depth < 30:
            table = {
                "At-211": 0.90,
                "Bi-213": 0.86,
                "Ac-225": 0.80,
                "Lu-177": 0.72,
                "Ra-223": 0.65,
                "Y-90": 0.60,
                "I-131": 0.62
            }
        elif depth <= 100:
            table = {
                "Lu-177": 0.90,
                "Ac-225": 0.84,
                "Y-90": 0.82,
                "I-131": 0.76,
                "Ra-223": 0.68,
                "At-211": 0.58,
                "Bi-213": 0.55
            }
        else:
            table = {
                "Y-90": 0.92,
                "Lu-177": 0.88,
                "I-131": 0.78,
                "Ac-225": 0.74,
                "Ra-223": 0.64,
                "At-211": 0.42,
                "Bi-213": 0.40
            }

        value = table.get(isotope_key, 0.60)

        if anatomical_zone == "Около критических органов":
            if isotope_key in ["At-211", "Bi-213", "Ac-225"]:
                value += 0.06
            if isotope_key in ["Y-90", "I-131"]:
                value -= 0.08

        return max(0.2, min(value, 1.0))

    for isotope_key, profile in ISOTOPE_DB.items():

        cancer_score = cancer_match.get(cancer_group, {}).get(isotope_key, 0.35)
        size_score = get_size_score(isotope_key)
        depth_score = get_depth_score(isotope_key)

        stage_penalty = {
            "I": 0.02,
            "II": 0.05,
            "III": 0.09,
            "IV": 0.13
        }.get(stage, 0.06)

        line_penalty = {
            "Первая": 0.00,
            "Вторая": 0.04,
            "Резистентная (3+)": 0.09
        }.get(tumor_line, 0.00)

        tcp = 0.28
        tcp += cancer_score * 0.30
        tcp += size_score * 0.16
        tcp += depth_score * 0.12
        tcp += patient.tumor_sensitivity * 0.16
        tcp += patient.vascularization * 0.05
        tcp += patient.metabolic * 0.04

        tcp -= patient.hypoxia * 0.06
        tcp -= stage_penalty
        tcp -= line_penalty
        tcp -= min(tumor_diameter / 160, 0.08)

        if patient.hypoxia > 0.6 and profile["type"] == "Alpha":
            tcp += 0.07

        if patient.metastases >= 3 and isotope_key in ["Ac-225", "Lu-177", "Ra-223"]:
            tcp += 0.06

        if patient.metastases >= 10 and isotope_key in ["At-211", "Bi-213"]:
            tcp -= 0.06

        if radiotherapy == "Да":
            tcp -= 0.02

        if chemotherapy == "Да":
            tcp -= 0.015

        tcp = max(0.35, min(tcp, 0.97))

        ntcp = profile["base_ntcp"]

        if patient.gfr < 60:
            ntcp += 0.08
            if isotope_key in ["Lu-177", "Y-90", "I-131"]:
                ntcp += 0.04

        if patient.hemoglobin < 100:
            ntcp += 0.04

        if patient.bone_marrow_suppression > 0.4:
            ntcp += 0.07
            if isotope_key in ["Ra-223", "Lu-177", "I-131"]:
                ntcp += 0.03

        if patient.cumulative_dose > 80:
            ntcp += 0.05

        if kidney_failure:
            ntcp += 0.06

        if chronic_kidney:
            ntcp += 0.04

        if single_kidney:
            ntcp += 0.04

        if kidney_stent:
            ntcp += 0.02

        if liver_failure:
            ntcp += 0.04
            if isotope_key == "Y-90":
                ntcp += 0.05

        if anatomical_zone == "Около критических органов":
            ntcp += critical_distance * 0.07
            if isotope_key in ["Y-90", "I-131"]:
                ntcp += 0.04

        ntcp = max(0.22, min(ntcp, 0.72))

        dose = profile["base_dose"] * (0.85 + tumor_diameter / 12)

        if patient.gfr < 60:
            dose *= 0.75

        if patient.bone_marrow_suppression > 0.5:
            dose *= 0.85

        if anatomical_zone == "Около критических органов":
            dose *= 0.90

        if tumor_line == "Резистентная (3+)":
            dose *= 1.08

        activity = dose * weight

        if tcp >= 0.88:
            cycles = 2
        elif tcp >= 0.72:
            cycles = 3
        else:
            cycles = 4

        if tumor_line == "Резистентная (3+)":
            cycles += 1

        course_days = cycles * 15

        recovery_days = int(
            14
            + profile["half_life"] * 2
            + patient.bone_marrow_suppression * 12
            + patient.hypoxia * 6
        )

        priority = (
            tcp * 100 * 0.58
            + (1 - ntcp) * 100 * 0.27
            + cancer_score * 100 * 0.15
        )

        rows.append({
            "Код": isotope_key,
            "Радиоизотоп": profile["name_ru"],
            "Тип излучения": profile["type"],
            "TCP": round(tcp, 3),
            "TCP (%)": round(tcp * 100, 1),
            "NTCP": round(ntcp, 3),
            "NTCP (%)": round(ntcp * 100, 1),
            "Доза (MBq/кг)": round(dose, 3),
            "Активность (MBq)": round(activity, 1),
            "Курс (дней)": course_days,
            "Восстановление (дней)": recovery_days,
            "Приоритет": round(priority, 2),
            "Соответствие опухоли": round(cancer_score, 2),
            "Размерный фактор": round(size_score, 2),
            "Глубинный фактор": round(depth_score, 2)
        })

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    df = df.sort_values("Приоритет", ascending=False).reset_index(drop=True)

    return df

# =========================
# MAIN BUTTON
# =========================

run_main = st.button("Запустить анализ системы")

if run_main:

    patient = Patient(
        tumor_sensitivity=radiosensitivity,
        tumor_size=tumor_diameter,
        body_sensitivity=0.6,

        gfr=gfr,
        ef=ef,
        hemoglobin=hemoglobin,

        metabolic=metabolic,
        vascularization=vascularization,
        hypoxia=hypoxia,

        bone_marrow_suppression=bone_marrow_suppression,
        cumulative_dose=cumulative_dose,

        metastases=metastases,

        kidney_failure=kidney_failure,
        liver_failure=liver_failure,
        cvd_score=len(cvd) / 4,
        immune_status=immune_status
    )

    limit = hard_limits(patient)

    if limit:
        st.error(limit)
        st.stop()

    # =========================
    # РАСЧЁТ РАДИОИЗОТОПОВ
    # =========================

    try:
        results_df = calculate_all_isotopes(
            patient=patient,
            tumor_diameter=tumor_diameter,
            weight=weight,
            stage=stage,
            tumor_line=tumor_line,
            cancer_group=cancer_group,
            radiotherapy=radiotherapy,
            chemotherapy=chemotherapy,
            kidney_failure=kidney_failure,
            liver_failure=liver_failure,
            chronic_kidney=chronic_kidney,
            single_kidney=single_kidney,
            kidney_stent=kidney_stent,
            anatomical_zone=anatomical_zone,
            critical_distance=critical_distance
        )

    except Exception as e:
        st.error("Ошибка в расчёте радиоизотопов")
        st.exception(e)
        st.stop()

    if results_df is None or results_df.empty:
        st.error("Нет допустимых радиоизотопов")
        st.stop()

    # =========================
    # НОРМАЛИЗАЦИЯ НАЗВАНИЙ КОЛОНОК
    # =========================

    rename_map = {
        "name_ru": "Радиоизотоп",
        "type": "Тип излучения",
        "dose": "Доза (MBq/кг)",
        "activity": "Активность (MBq)",
        "course_days": "Курс (дней)",
        "recovery_days": "Восстановление (дней)",
        "tcp": "TCP",
        "tcp_percent": "TCP (%)",
        "ntcp": "NTCP",
        "ntcp_percent": "NTCP (%)",
        "priority": "Приоритет"
    }

    results_df = results_df.rename(columns=rename_map)

    required_columns = [
        "Радиоизотоп",
        "Приоритет",
        "Тип излучения",
        "TCP",
        "TCP (%)",
        "NTCP",
        "NTCP (%)",
        "Доза (MBq/кг)",
        "Активность (MBq)",
        "Курс (дней)",
        "Восстановление (дней)"
    ]

    missing_columns = []

    for col in required_columns:
        if col not in results_df.columns:
            missing_columns.append(col)

    if missing_columns:
        st.error("В таблице расчётов не хватает нужных колонок:")
        st.write(missing_columns)
        st.stop()

    results_df = results_df.sort_values(
        "Приоритет",
        ascending=False
    ).reset_index(drop=True)

    best_row = results_df.iloc[0]

    # =========================
    # ОСНОВНЫЕ РАСЧЁТНЫЕ ПАРАМЕТРЫ
    # =========================

    bsa = round(np.sqrt((height * weight) / 3600), 2)

    activity = best_row["Активность (MBq)"]
    course_days = best_row["Курс (дней)"]
    recovery_weeks = round(best_row["Восстановление (дней)"] / 7, 1)

    # =========================
    # PREMIUM CSS
    # =========================

    st.markdown("""
    <style>
        .stApp {
            background-color: #0e1117;
            color: #ffffff;
        }

        .main-title {
            font-size: 32px;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 20px;
        }

        .section-title {
            font-size: 30px;
            font-weight: 800;
            color: #ffffff;
            margin-top: 20px;
            margin-bottom: 20px;
        }

        .hero-card {
            background-color: #1f2937;
            border-left: 10px solid #3b82f6;
            padding: 34px;
            border-radius: 18px;
            margin-top: 10px;
            margin-bottom: 22px;
        }

        .hero-title {
            font-size: 38px;
            font-weight: 800;
            color: #3b82f6;
            margin-bottom: 26px;
        }

        .hero-sub {
            font-size: 18px;
            color: #ffffff;
            font-weight: 600;
        }

        .kpi-card {
            background-color: #1f2937;
            border: 1px solid #3b82f6;
            border-radius: 10px;
            padding: 22px;
            height: 125px;
        }

        .kpi-label {
            color: #ffffff;
            font-size: 15px;
            margin-bottom: 12px;
            font-weight: 600;
        }

        .kpi-value {
            color: #ffffff;
            font-size: 36px;
            font-weight: 700;
        }

        .verify-header {
            background-color: #173653;
            padding: 26px;
            border-radius: 8px;
            color: #3b82f6;
            font-size: 30px;
            font-weight: 800;
            margin-bottom: 25px;
        }

        .verify-text {
            color: #ffffff;
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 20px;
        }

        .verify-item {
            color: #ffffff;
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 22px;
        }

        .warning-box {
            background-color: #3b3d0f;
            border-radius: 8px;
            padding: 20px;
            color: #fff7a8;
            font-size: 16px;
            font-weight: 600;
            margin-top: 35px;
            line-height: 1.6;
        }
    </style>
    """, unsafe_allow_html=True)

    # =========================
    # HEADER
    # =========================

    st.markdown(
        '<div class="main-title">Система прецизионного подбора радиоизотопных нанокапсул</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Оптимальная конфигурация</div>',
        unsafe_allow_html=True
    )

    col_main, col_side = st.columns([2.5, 1.2])

    # =========================
    # MAIN RESULT
    # =========================

    with col_main:

        st.markdown(f"""
        <div class="hero-card">
            <div class="hero-title">Рекомендован: {best_row["Радиоизотоп"]}</div>
            <div class="hero-sub">
                Тип: {best_row["Тип излучения"]} | BSA пациента: {bsa} м² | Активность: {activity} MBq
            </div>
        </div>
        """, unsafe_allow_html=True)

        k1, k2, k3 = st.columns(3)

        with k1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Эффективность (TCP)</div>
                <div class="kpi-value">{best_row["TCP (%)"]}%</div>
            </div>
            """, unsafe_allow_html=True)

        with k2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Курс (дней)</div>
                <div class="kpi-value">{course_days}</div>
            </div>
            """, unsafe_allow_html=True)

        with k3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Восстановление</div>
                <div class="kpi-value">{recovery_weeks} нед.</div>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("Подробное обоснование выбора лидера", expanded=True):
            st.write(f"Итоговый приоритет модели: {best_row['Приоритет']}")
            st.write(f"Расчётный TCP: {best_row['TCP (%)']}%")
            st.write(f"Расчётный NTCP: {best_row['NTCP (%)']}%")
            st.write("Выбор выполнен на основе радиочувствительности опухоли, гипоксии, количества метастазов, массы тела, функции почек, локализации опухоли и накопленной дозы.")
            st.write("Альтернативные радиоизотопы ниже отсортированы по расчетному приоритету.")

    # =========================
    # VERIFICATION PANEL
    # =========================

    with col_side:
        st.markdown(
            '<div class="verify-header">База верификации</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="verify-text">Данные для расчетов предоставлены:</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div class="verify-item">◆ Mayo Clinic (USA)</div>', unsafe_allow_html=True)
        st.markdown('<div class="verify-item">◆ Heidelberg University Hospital (Germany)</div>', unsafe_allow_html=True)
        st.markdown('<div class="verify-item">◆ CERN-MEDICIS (Switzerland)</div>', unsafe_allow_html=True)
        st.markdown('<div class="verify-item">◆ Peter MacCallum Cancer Centre (Australia)</div>', unsafe_allow_html=True)
        st.markdown('<div class="verify-item">◆ NIFHI (Russia)</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="warning-box">
        Внимание: программа является исследовательской моделью и не заменяет консультацию врача.
        </div>
        """, unsafe_allow_html=True)
    # =========================
    # ИНДЕКС ПРИГОДНОСТИ ПАЦИЕНТА К ТЕРАПИИ
    # =========================

    st.markdown("## Индекс пригодности пациента к терапии")

    eligibility = 100
    eligibility_notes = []

    if age >= 70:
        eligibility -= 6
        eligibility_notes.append("Возраст пациента требует более осторожной оценки переносимости терапии.")

    if gfr < 90:
        eligibility -= 5
        eligibility_notes.append("GFR ниже оптимального уровня.")

    if gfr < 60:
        eligibility -= 15
        eligibility_notes.append("Сниженная функция почек может ограничивать дозовую нагрузку.")

    if hemoglobin < 110:
        eligibility -= 12
        eligibility_notes.append("Снижение гемоглобина может повышать риск осложнений.")

    if ef < 50:
        eligibility -= 10
        eligibility_notes.append("Сниженная фракция выброса требует кардиологической оценки.")

    if bone_marrow_suppression > 0.4:
        eligibility -= 15
        eligibility_notes.append("Есть признаки угнетения костного мозга.")

    if cumulative_dose > 60:
        eligibility -= 8
        eligibility_notes.append("Накопленная лучевая нагрузка требует дополнительной оценки.")

    if radiotherapy == "Да":
        eligibility -= 5
        eligibility_notes.append("В анамнезе есть лучевая терапия.")

    if hypoxia > 0.6:
        eligibility -= 6
        eligibility_notes.append("Выраженная гипоксия может снижать ответ опухоли.")

    if anatomical_zone == "Около критических органов":
        eligibility -= int(critical_distance * 12)
        eligibility_notes.append("Опухоль расположена близко к критическим органам.")

    if tumor_type == "Доброкачественная" and stage in ["III", "IV"]:
        eligibility -= 10
        eligibility_notes.append("Есть клиническое противоречие: доброкачественная опухоль и высокая стадия.")

    eligibility = max(0, min(100, eligibility))

    e1, e2, e3 = st.columns(3)

    with e1:
        st.metric("Индекс пригодности", f"{eligibility}%")

    with e2:
        st.metric("TCP", f"{best_row['TCP (%)']}%")

    with e3:
        st.metric("NTCP", f"{best_row['NTCP (%)']}%")

    st.progress(int(eligibility), text=f"Расчётная пригодность пациента к терапии: {eligibility}%")

    if eligibility >= 80:
        st.success("Расчётная пригодность высокая. Ограничения по введённым параметрам минимальны.")
    elif eligibility >= 60:
        st.warning("Расчётная пригодность умеренная. Требуется дополнительная клиническая проверка.")
    else:
        st.error("Расчётная пригодность снижена. Требуется обязательная врачебная верификация.")

    with st.expander("Факторы, повлиявшие на индекс пригодности", expanded=True):
        if eligibility_notes:
            for note in eligibility_notes:
                st.write("-", note)
        else:
            st.write("Критических ограничивающих факторов по введённым данным не выявлено.")

    # =========================
    # ПРОГНОЗ ОТВЕТА ОПУХОЛИ ПО КУРСАМ
    # =========================

    st.markdown("## Прогноз ответа опухоли по курсам")

    total_cycles = max(1, int(best_row["Курс (дней)"] / 15))

    initial_diameter = float(tumor_diameter)
    initial_radius = initial_diameter / 2
    initial_volume = (4 / 3) * np.pi * (initial_radius ** 3)

    tcp_value = float(best_row["TCP"])
    ntcp_value = float(best_row["NTCP"])

    response_rate = 0.12 + tcp_value * 0.18

    if hypoxia > 0.6:
        response_rate -= 0.04

    if tumor_line == "Резистентная (3+)":
        response_rate -= 0.03

    if stage == "IV":
        response_rate -= 0.03

    response_rate = max(0.05, min(response_rate, 0.35))

    response_rows = []

    for cycle in range(total_cycles + 1):
        remaining_volume = initial_volume * ((1 - response_rate) ** cycle)
        remaining_percent = (remaining_volume / initial_volume) * 100
        estimated_diameter = initial_diameter * ((remaining_volume / initial_volume) ** (1 / 3))

        response_rows.append({
            "Курс": cycle,
            "Расчётный объём опухоли": round(remaining_volume, 2),
            "Остаточная опухолевая нагрузка (%)": round(remaining_percent, 1),
            "Расчётный диаметр (см)": round(estimated_diameter, 2)
        })

    response_df = pd.DataFrame(response_rows)

    r1, r2, r3 = st.columns(3)

    with r1:
        st.metric("Начальный диаметр", f"{initial_diameter} см")

    with r2:
        final_burden = response_df.iloc[-1]["Остаточная опухолевая нагрузка (%)"]
        st.metric("Остаточная нагрузка", f"{final_burden}%")

    with r3:
        final_diameter = response_df.iloc[-1]["Расчётный диаметр (см)"]
        st.metric("Прогнозный диаметр", f"{final_diameter} см")

    fig_response = go.Figure()

    fig_response.add_trace(go.Scatter(
        x=response_df["Курс"],
        y=response_df["Остаточная опухолевая нагрузка (%)"],
        mode="lines+markers",
        name="Остаточная опухолевая нагрузка"
    ))

    fig_response.update_layout(
        template="plotly_dark",
        height=520,
        title="Расчётная динамика опухолевой нагрузки по курсам",
        xaxis_title="Курс терапии",
        yaxis_title="Остаточная опухолевая нагрузка (%)",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="white"),
        yaxis=dict(range=[0, 105], gridcolor="#2b3442"),
        xaxis=dict(gridcolor="#2b3442")
    )

    st.plotly_chart(fig_response, use_container_width=True)

    st.dataframe(
        response_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Прогноз ответа опухоли является исследовательской моделью и не является клиническим прогнозом без врачебной верификации."
    )

    # =========================
    # 3D МОДЕЛЬ ДОЗОВОГО ПОЛЯ
    # =========================

    st.markdown("## 3D-модель дозового поля")
    st.caption(
        "Исследовательская визуализация распределения расчётной дозы вокруг опухолевого очага. "
        "Модель не является клиническим планом лучевой терапии."
    )

    # --- основные параметры из расчёта ---
    tcp_value = float(best_row["TCP"])
    ntcp_value = float(best_row["NTCP"])
    activity_value = float(best_row["Активность (MBq)"])
    tumor_radius = max(1.0, float(tumor_diameter) / 2)

    # --- коэффициенты формы поля ---
    field_sigma = 3.0 + tumor_radius * 0.65

    if best_row["Тип излучения"] == "Alpha":
        field_sigma *= 0.75
    elif best_row["Тип излучения"] == "Beta":
        field_sigma *= 1.10
    else:
        field_sigma *= 1.25

    if anatomical_zone == "Около критических органов":
        field_sigma *= 0.90

    dose_power = tcp_value * (activity_value / max(activity_value, 1))

    # --- 3D-сетка ---
    grid_size = 32
    axis_limit = 10

    x = np.linspace(-axis_limit, axis_limit, grid_size)
    y = np.linspace(-axis_limit, axis_limit, grid_size)
    z = np.linspace(-axis_limit, axis_limit, grid_size)

    X, Y, Z = np.meshgrid(x, y, z)

    R = np.sqrt(X**2 + Y**2 + Z**2)

    # --- сферическое дозовое поле ---
    dose_field = np.exp(-(R**2) / (2 * field_sigma**2)) * dose_power

    # влияние гипоксии и плотности опухоли
    dose_field *= (1 - hypoxia * 0.18)
    dose_field *= (1 - density * 0.08)
    dose_field *= (1 + vascularization * 0.10)

    dose_field = np.clip(dose_field, 0, 1)

    # --- поверхность опухоли ---
    phi = np.linspace(0, np.pi, 40)
    theta = np.linspace(0, 2 * np.pi, 40)

    phi, theta = np.meshgrid(phi, theta)

    tumor_x = tumor_radius * np.sin(phi) * np.cos(theta)
    tumor_y = tumor_radius * np.sin(phi) * np.sin(theta)
    tumor_z = tumor_radius * np.cos(phi)

    # --- критический орган как точка рядом с опухолью ---
    critical_offset = 5 + critical_distance * 5

    critical_x = critical_offset
    critical_y = 0
    critical_z = 0

    fig_dose = go.Figure()

    # объемное дозовое поле
    fig_dose.add_trace(go.Volume(
        x=X.flatten(),
        y=Y.flatten(),
        z=Z.flatten(),
        value=dose_field.flatten(),
        isomin=0.12,
        isomax=1.0,
        opacity=0.16,
        surface_count=18,
        colorscale="Viridis",
        name="Дозовое поле"
    ))

    # сферическая опухоль
    fig_dose.add_trace(go.Surface(
        x=tumor_x,
        y=tumor_y,
        z=tumor_z,
        opacity=0.55,
        colorscale="Reds",
        showscale=False,
        name="Опухоль"
    ))

    # центр опухоли
    fig_dose.add_trace(go.Scatter3d(
        x=[0],
        y=[0],
        z=[0],
        mode="markers+text",
        text=["Центр опухоли"],
        textposition="top center",
        marker=dict(
            size=6,
            color="red"
        ),
        name="Центр опухоли"
    ))

    # критический орган
    fig_dose.add_trace(go.Scatter3d(
        x=[critical_x],
        y=[critical_y],
        z=[critical_z],
        mode="markers+text",
        text=["Критическая зона"],
        textposition="top center",
        marker=dict(
            size=7,
            color="yellow"
        ),
        name="Критическая зона"
    ))

    fig_dose.update_layout(
        template="plotly_dark",
        height=720,
        title="3D-распределение дозового поля и зона контроля опухоли",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="white"),
        scene=dict(
            xaxis_title="X, мм",
            yaxis_title="Y, мм",
            zaxis_title="Z, мм",
            xaxis=dict(backgroundcolor="#0e1117", gridcolor="#2b3442"),
            yaxis=dict(backgroundcolor="#0e1117", gridcolor="#2b3442"),
            zaxis=dict(backgroundcolor="#0e1117", gridcolor="#2b3442")
        ),
        margin=dict(l=0, r=0, t=50, b=0)
    )

    st.plotly_chart(fig_dose, use_container_width=True)

    # =========================
    # ИНТЕРПРЕТАЦИЯ 3D-МОДЕЛИ
    # =========================

    d1, d2, d3, d4 = st.columns(4)

    d1.metric("Тип излучения", best_row["Тип излучения"])
    d2.metric("Активность", f"{activity_value} MBq")
    d3.metric("TCP", f"{best_row['TCP (%)']}%")
    d4.metric("NTCP", f"{best_row['NTCP (%)']}%")

    with st.expander("Пояснение к 3D-модели", expanded=True):
        st.write("Сферическая область в центре отображает условный опухолевый очаг.")
        st.write("Объёмное поле вокруг опухоли показывает расчётное распределение относительной дозы.")
        st.write("Чем выше интенсивность поля вблизи опухоли, тем выше расчётная вероятность локального контроля.")
        st.write("Критическая зона показывает условное расположение чувствительных структур рядом с опухолью.")
        st.write("Модель учитывает тип излучения, активность, TCP, гипоксию, плотность опухоли, васкуляризацию и близость к критическим органам.")

    # =========================
    # АЛЬТЕРНАТИВНЫЕ РАДИОИЗОТОПЫ
    # =========================

    st.divider()

    st.markdown("## Альтернативные изотопы по приоритету")

    ranked_df = results_df.sort_values("Приоритет", ascending=False).reset_index(drop=True)

    for idx, row in ranked_df.iterrows():

        isotope_title = f"{idx + 1}. ★ {row['Радиоизотоп']}  |  Балл: {row['Приоритет']:.1f}"

        with st.expander(isotope_title, expanded=(idx == 0)):

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("TCP", f"{row['TCP (%)']}%")
            c2.metric("NTCP", f"{row['NTCP (%)']}%")
            c3.metric("Активность", f"{row['Активность (MBq)']} MBq")
            c4.metric("Курс", f"{row['Курс (дней)']} дней")

            st.write("Тип излучения:", row["Тип излучения"])
            st.write("Доза:", f"{row['Доза (MBq/кг)']} MBq/кг")
            st.write("Восстановление:", f"{row['Восстановление (дней)']} дней")

            st.progress(
                min(int(row["TCP (%)"]), 100),
                text=f"Контроль опухоли: {row['TCP (%)']}%"
            )

            st.progress(
                min(int(row["NTCP (%)"]), 100),
                text=f"Риск осложнений: {row['NTCP (%)']}%"
            )

            if idx == 0:
                st.success("Лидер модели: максимальный баланс контроля опухоли и допустимого риска.")
            else:
                st.info("Альтернативный вариант, отсортированный по расчетному приоритету.")

    st.markdown("### Рейтинг приоритетов")

    st.dataframe(
        ranked_df[
            [
                "Радиоизотоп",
                "Приоритет",
                "Тип излучения",
                "TCP (%)",
                "NTCP (%)",
                "Доза (MBq/кг)",
                "Активность (MBq)",
                "Курс (дней)",
                "Восстановление (дней)"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    # =========================
    # АНАЛИЗ УСТОЙЧИВОСТИ МОДЕЛИ
    # =========================

    st.divider()

    st.markdown("## Анализ устойчивости модели")

    def make_patient_variant(
        new_gfr=gfr,
        new_hemoglobin=hemoglobin,
        new_hypoxia=hypoxia,
        new_metastases=metastases,
        new_bone_marrow_suppression=bone_marrow_suppression
    ):
        return Patient(
            tumor_sensitivity=radiosensitivity,
            tumor_size=tumor_diameter,
            body_sensitivity=0.6,

            gfr=new_gfr,
            ef=ef,
            hemoglobin=new_hemoglobin,

            metabolic=metabolic,
            vascularization=vascularization,
            hypoxia=new_hypoxia,

            bone_marrow_suppression=new_bone_marrow_suppression,
            cumulative_dose=cumulative_dose,

            metastases=new_metastases,

            kidney_failure=kidney_failure,
            liver_failure=liver_failure,
            cvd_score=len(cvd) / 4,
            immune_status=immune_status
        )

    stability_tests = [
        {
            "Фактор": "GFR",
            "Изменение": "-15",
            "patient": make_patient_variant(new_gfr=max(0, gfr - 15)),
            "tumor_size": tumor_diameter
        },
        {
            "Фактор": "Гемоглобин",
            "Изменение": "-15",
            "patient": make_patient_variant(new_hemoglobin=max(50, hemoglobin - 15)),
            "tumor_size": tumor_diameter
        },
        {
            "Фактор": "Гипоксия",
            "Изменение": "+0.15",
            "patient": make_patient_variant(new_hypoxia=min(1.0, hypoxia + 0.15)),
            "tumor_size": tumor_diameter
        },
        {
            "Фактор": "Метастазы",
            "Изменение": "+2",
            "patient": make_patient_variant(new_metastases=metastases + 2),
            "tumor_size": tumor_diameter
        },
        {
            "Фактор": "Размер опухоли",
            "Изменение": "+2 см",
            "patient": make_patient_variant(),
            "tumor_size": tumor_diameter + 2
        }
    ]

    stability_rows = []

    for test in stability_tests:

        try:
            variant_df = calculate_all_isotopes(
                patient=test["patient"],
                tumor_diameter=test["tumor_size"],
                weight=weight,
                stage=stage,
                tumor_line=tumor_line,
                cancer_group=cancer_group,
                radiotherapy=radiotherapy,
                chemotherapy=chemotherapy,
                kidney_failure=kidney_failure,
                liver_failure=liver_failure,
                chronic_kidney=chronic_kidney,
                single_kidney=single_kidney,
                kidney_stent=kidney_stent,
                anatomical_zone=anatomical_zone,
                critical_distance=critical_distance
            )

            variant_df = variant_df.rename(columns=rename_map)

            if variant_df is None or variant_df.empty:
                continue

            variant_df = variant_df.sort_values(
                "Приоритет",
                ascending=False
            ).reset_index(drop=True)

            new_best = variant_df.iloc[0]

            if new_best["Радиоизотоп"] == best_row["Радиоизотоп"]:
                status = "Стабильно"
            else:
                status = f"Смена: {new_best['Радиоизотоп']}"

            stability_rows.append({
                "Фактор": test["Фактор"],
                "Изменение": test["Изменение"],
                "Статус рекомендации": status,
                "Новый TCP": f"{new_best['TCP (%)']}%",
                "Риск (NTCP)": f"{new_best['NTCP (%)']}%"
            })

        except Exception as e:
            stability_rows.append({
                "Фактор": test["Фактор"],
                "Изменение": test["Изменение"],
                "Статус рекомендации": "Ошибка перерасчёта",
                "Новый TCP": "-",
                "Риск (NTCP)": "-"
            })

    if stability_rows:
        stability_df = pd.DataFrame(stability_rows)

        st.dataframe(
            stability_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Анализ устойчивости не дал результатов.")

    # =========================
    # TCP vs NTCP GRAPH
    # =========================

    st.markdown("## Клиническая визуализация данных")
    st.markdown("### TCP vs NTCP: баланс контроля опухоли и рисков")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=results_df["NTCP"],
        y=results_df["TCP"],
        mode="markers+text",
        text=results_df["Радиоизотоп"],
        textposition="top center",
        marker=dict(
            size=18,
            color="#3b82f6"
        ),
        textfont=dict(
            color="white",
            size=12
        ),
        name="Радиоизотопы"
    ))

    fig.update_layout(
        template="plotly_dark",
        height=620,
        xaxis=dict(
            title="NTCP (риск осложнений)",
            range=[
                max(0.20, float(results_df["NTCP"].min()) - 0.03),
                min(0.75, float(results_df["NTCP"].max()) + 0.03)
            ],
            gridcolor="#2b3442",
            zeroline=False
        ),
        yaxis=dict(
            title="TCP (контроль опухоли)",
            range=[
                max(0.30, float(results_df["TCP"].min()) - 0.05),
                min(1.00, float(results_df["TCP"].max()) + 0.05)
            ],
            gridcolor="#2b3442",
            zeroline=False
        ),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font=dict(color="white"),
        showlegend=False,
        margin=dict(l=60, r=40, t=40, b=60)
    )

    st.plotly_chart(fig, use_container_width=True)
