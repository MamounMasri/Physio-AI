"""
OpenPose BODY_25 joint indices used by EC3D data_3D.pickle poses[..., 25].

EC3D poses are already hip-centered (MidHip == origin) and spine-aligned.
"""

# BODY_25
NOSE = 0
NECK = 1
R_SHOULDER = 2
R_ELBOW = 3
R_WRIST = 4
L_SHOULDER = 5
L_ELBOW = 6
L_WRIST = 7
MID_HIP = 8
R_HIP = 9
R_KNEE = 10
R_ANKLE = 11
L_HIP = 12
L_KNEE = 13
L_ANKLE = 14

SQUAT_LABELS = {
    1: "correct",
    2: "feet_too_wide",
    3: "knees_inward",
    4: "not_low_enough",
    5: "front_bent",
}

# Paper / authors' dataset.py: alphabetical subject index → name
# Subject 1–3 train, Subject 4 test
SUBJECTS_ALPHA = ["Hugues", "Isinsu", "Sena", "Vidit"]
TRAIN_SUBJECTS = SUBJECTS_ALPHA[:3]  # Hugues, Isinsu, Sena
TEST_SUBJECTS = SUBJECTS_ALPHA[3:]  # Vidit
