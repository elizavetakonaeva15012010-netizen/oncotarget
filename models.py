class Patient:
    def __init__(
        self,
        tumor_sensitivity,
        tumor_size,
        body_sensitivity,

        # добавляем всё что используешь
        gfr=90,
        ef=60,
        hemoglobin=120,

        metabolic=0.5,
        vascularization=0.5,
        hypoxia=0.3,

        bone_marrow_suppression=0.2,
        cumulative_dose=20,

        metastases=0,

        kidney_failure=False,
        liver_failure=False,
        cvd_score=0.0,
        immune_status=0.7
    ):

        self.tumor_sensitivity = tumor_sensitivity
        self.tumor_size = tumor_size
        self.body_sensitivity = body_sensitivity

        self.gfr = gfr
        self.ef = ef
        self.hemoglobin = hemoglobin

        self.metabolic = metabolic
        self.vascularization = vascularization
        self.hypoxia = hypoxia

        self.bone_marrow_suppression = bone_marrow_suppression
        self.cumulative_dose = cumulative_dose

        self.metastases = metastases

        self.kidney_failure = kidney_failure
        self.liver_failure = liver_failure
        self.cvd_score = cvd_score
        self.immune_status = immune_status