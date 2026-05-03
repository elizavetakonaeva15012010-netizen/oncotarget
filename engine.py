import numpy as np


def normalize(value, min_v, max_v):
    return (value - min_v) / (max_v - min_v + 1e-6)


def prepare_patient(p):
    return {
        "gfr": normalize(p.gfr, 0, 120),
        "ef": normalize(p.ef, 20, 80),
        "hemoglobin": normalize(p.hemoglobin, 50, 180),

        "hypoxia": p.hypoxia,
        "vascularization": p.vascularization,
        "metabolic": p.metabolic,

        "bone_marrow_suppression": p.bone_marrow_suppression,
        "cumulative_dose": normalize(p.cumulative_dose, 0, 200)
    }


def tumor_dose(energy, size, vascularization, hypoxia):
    return energy * size * vascularization * (1 - hypoxia)


def uptake(radiosensitivity, metabolic):
    return radiosensitivity * metabolic


def organ_toxicity(toxicity, kidney, liver, cvd):
    return toxicity * (1 + kidney + liver + cvd)


def marrow_risk(cumulative_dose, suppression, recovery):
    return cumulative_dose * suppression / (recovery + 1)


def depth_attenuation(dose, depth, mu=0.05):
    return dose * np.exp(-mu * depth)


def efficiency(patient):
    return (
        patient.tumor_sensitivity *
        patient.metabolic *
        patient.vascularization *
        (1 - patient.hypoxia)
    )


def toxicity(patient):
    return (
        patient.kidney_failure +
        patient.liver_failure +
        patient.cvd_score +
        patient.bone_marrow_suppression
    )


def reserve(patient):
    return (
        patient.gfr +
        patient.ef +
        patient.hemoglobin
    )


# =========================
# ИЗОТОПЫ
# =========================

ISOTOPES = [
    {"name": "I-131", "energy": 0.8, "toxicity": 0.6},
    {"name": "Lu-177", "energy": 0.7, "toxicity": 0.4},
    {"name": "Y-90", "energy": 0.9, "toxicity": 0.7},
    {"name": "Ra-223", "energy": 0.6, "toxicity": 0.5},
    {"name": "Sm-153", "energy": 0.5, "toxicity": 0.3},
]


# =========================
# FINAL SCORE (ОСТАВИЛ ПОСЛЕДНЮЮ ВЕРСИЮ)
# =========================

def final_score(patient, iso):

    p = prepare_patient(patient)

    E = p["metabolic"] * p["vascularization"] * (1 - p["hypoxia"])

    T = p["bone_marrow_suppression"] + (1 - p["gfr"]) + (1 - p["ef"])

    stability = p["hemoglobin"]

    score = (E * stability) / (1 + T)

    return score


# =========================
# SAFETY
# =========================

def safety_filter(patient, isotope):

    if patient.gfr < 30:
        return False

    if patient.bone_marrow_suppression > 0.7:
        return False

    if patient.ef < 40:
        return False

    if patient.cumulative_dose > 100:
        return False

    return True


# =========================
# EVALUATE (ОДНА ВЕРСИЯ)
# =========================

def evaluate(patient):

    results = []

    for iso in ISOTOPES:

        if not safety_filter(patient, iso):
            continue

        score = final_score(patient, iso)

        results.append({
            "isotope": iso["name"],
            "score": score,
            "energy": iso["energy"],
            "toxicity": iso["toxicity"]
        })

    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return results


# =========================
# EXPLAIN
# =========================

def explain(result):
    return {
        "choice": result["isotope"],
        "reason": "Высокий терапевтический индекс при балансе энергии и токсичности",
        "risk_level": "low" if result["toxicity"] < 0.5 else "medium/high"
    }


# =========================
# RISK MAP
# =========================

def organ_risk_map(patient, toxicity_base):

    risk = {}

    risk["kidney"] = toxicity_base * (1.5 if patient.kidney_failure else 1.0)
    risk["liver"] = toxicity_base * (1.5 if patient.liver_failure else 1.0)
    risk["heart"] = toxicity_base * (1.3 if patient.cvd_score > 0.5 else 1.0)
    risk["marrow"] = patient.bone_marrow_suppression * toxicity_base * 2
    risk["immune"] = (1 - patient.immune_status) * toxicity_base

    return risk


# =========================
# WARNINGS
# =========================

def clinical_warnings(patient):

    warnings = []

    if patient.gfr < 60:
        warnings.append("Снижена функция почек — риск токсичности")

    if patient.bone_marrow_suppression > 0.5:
        warnings.append("Угнетение костного мозга")

    if patient.hypoxia > 0.6:
        warnings.append("Высокая гипоксия снижает эффективность терапии")

    if patient.metastases > 50:
        warnings.append("Высокая метастатическая нагрузка")

    return warnings


# =========================
# HARD LIMITS
# =========================

def hard_limits(patient):

    if patient.gfr < 30:
        return "Невозможна терапия: тяжёлая почечная недостаточность"

    if patient.ef < 40:
        return "Высокий риск сердечной недостаточности"

    if patient.bone_marrow_suppression > 0.8:
        return "Риск критического угнетения костного мозга"

    return None