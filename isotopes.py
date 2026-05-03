from dataclasses import dataclass


@dataclass
class Radioisotope:
    name: str
    radiation_type: str   # alpha / beta / gamma / beta+/gamma
    energy: float
    half_life: float
    penetration: float
    toxicity: float
    tumor_affinity: float
    purpose: str          # therapy / diagnostic / hybrid


ISOTOPES = [

    # ---------------- THERAPY β ----------------
    Radioisotope("I-131", "beta", 0.70, 8.0, 0.60, 0.50, 0.75, "therapy"),
    Radioisotope("Lu-177", "beta", 0.65, 6.7, 0.55, 0.40, 0.85, "therapy"),
    Radioisotope("Y-90", "beta", 0.90, 2.7, 0.80, 0.70, 0.65, "therapy"),
    Radioisotope("P-32", "beta", 0.60, 14.3, 0.50, 0.60, 0.55, "therapy"),
    Radioisotope("Sr-89", "beta", 0.62, 50.5, 0.55, 0.65, 0.50, "therapy"),

    # ---------------- THERAPY α ----------------
    Radioisotope("Ra-223", "alpha", 0.95, 11.4, 0.30, 0.80, 0.90, "therapy"),
    Radioisotope("Ac-225", "alpha", 0.98, 10.0, 0.25, 0.85, 0.95, "therapy"),
    Radioisotope("Bi-213", "alpha", 0.92, 0.18, 0.20, 0.88, 0.92, "therapy"),

    # ---------------- DIAGNOSTIC γ ----------------
    Radioisotope("Tc-99m", "gamma", 0.30, 0.25, 0.95, 0.10, 0.20, "diagnostic"),
    Radioisotope("Ga-68", "gamma", 0.40, 0.05, 0.90, 0.15, 0.25, "diagnostic"),
    Radioisotope("I-123", "gamma", 0.35, 0.55, 0.85, 0.20, 0.30, "diagnostic"),

    # ---------------- HYBRID ----------------
    Radioisotope("I-124", "beta/gamma", 0.55, 4.2, 0.70, 0.40, 0.60, "hybrid"),
    Radioisotope("Cu-64", "beta+/gamma", 0.50, 3.0, 0.75, 0.35, 0.65, "hybrid"),
    Radioisotope("F-18", "beta+", 0.45, 0.12, 0.80, 0.20, 0.40, "diagnostic"),
    Radioisotope("Sm-153", "beta", 0.68, 1.9, 0.60, 0.55, 0.70, "therapy"),
]