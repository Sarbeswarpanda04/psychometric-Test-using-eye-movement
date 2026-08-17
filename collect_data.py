import cv2
import csv
import time
from pathlib import Path

import mediapipe as mp

from features import (
    extract_eye_features,
    gaze_dispersion
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

CSV_FILE = DATASET_DIR / "eye_data.csv"

MODEL_FILE = (
    BASE_DIR
    / "models"
    / "face_landmarker.task"
)


# ============================================================
# CHECK MODEL
# ============================================================

if not MODEL_FILE.exists():

    raise FileNotFoundError(
        f"""
Face Landmarker model was not found.

Expected location:

{MODEL_FILE}

Please download:

face_landmarker.task

and place it inside:

models/
"""
    )


# ============================================================
# CSV COLUMNS
# ============================================================

FIELDS = [

    "subject_id",
    "session_id",
    "timestamp",

    "ear_left",
    "ear_right",
    "ear",

    "blink",

    "gaze_x",
    "gaze_y",

    "gaze_velocity",

    "saccade",
    "fixation",

    "gaze_dispersion",

    "condition"
]


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 65)
print("       PSYCHOMETRIC EYE MOVEMENT DATA COLLECTION")
print("=" * 65)
print()


# ============================================================
# SUBJECT INFORMATION
# ============================================================

subject_id = input(
    "Enter Subject ID (example: S01): "
).strip()


if not subject_id:

    subject_id = "S01"


# ============================================================
# SESSION
# ============================================================

session_id = input(
    "Enter Session ID (example: SESSION01): "
).strip()


if not session_id:

    session_id = "SESSION01"


# ============================================================
# CONDITION
# ============================================================

print()

print("Select experimental condition:")

print("1. Low")

print("2. Medium")

print("3. High")


choice = input(
    "Enter choice (1/2/3): "
).strip()


conditions = {

    "1": "low",

    "2": "medium",

    "3": "high"
}


condition = conditions.get(
    choice,
    "low"
)


# ============================================================
# INFORMATION
# ============================================================

print()

print("-" * 65)

print(
    f"Subject    : {subject_id}"
)

print(
    f"Session    : {session_id}"
)

print(
    f"Condition  : {condition}"
)

print(
    f"CSV file   : {CSV_FILE}"
)

print(
    f"Model      : {MODEL_FILE}"
)

print("-" * 65)

print()

print(
    "Press ENTER to start recording."
)

input()


# ============================================================
# CSV INITIALIZATION
# ============================================================

file_exists = CSV_FILE.exists()


csv_file = open(

    CSV_FILE,

    "a",

    newline="",

    encoding="utf-8"
)


writer = csv.DictWriter(

    csv_file,

    fieldnames=FIELDS
)


if not file_exists:

    writer.writeheader()


# ============================================================
# MEDIAPIPE TASK API
# ============================================================

BaseOptions = mp.tasks.BaseOptions

FaceLandmarker = (
    mp.tasks.vision.FaceLandmarker
)

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)

VisionRunningMode = (
    mp.tasks.vision.RunningMode
)


# ============================================================
# FACE LANDMARKER OPTIONS
# ============================================================

options = FaceLandmarkerOptions(

    base_options=BaseOptions(

        model_asset_path=str(
            MODEL_FILE
        )

    ),

    running_mode=(
        VisionRunningMode.VIDEO
    ),

    num_faces=1,

    min_face_detection_confidence=0.5,

    min_face_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


# ============================================================
# CREATE LANDMARKER
# ============================================================

face_landmarker = (
    FaceLandmarker.create_from_options(
        options
    )
)


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)


if not cap.isOpened():

    csv_file.close()

    face_landmarker.close()

    raise RuntimeError(
        "Could not open webcam."
    )


# ============================================================
# VARIABLES
# ============================================================

previous_gaze = None

previous_time = time.time()

gaze_history = []

start_time = time.time()

frame_count = 0

blink_count = 0

saccade_count = 0

fixation_count = 0

timestamp_ms = 0


# ============================================================
# RECORDING LOOP
# ============================================================

while True:

    ret, frame = cap.read()


    if not ret:

        print(
            "Could not read webcam frame."
        )

        break


    # --------------------------------------------------------
    # Mirror webcam
    # --------------------------------------------------------

    frame = cv2.flip(
        frame,
        1
    )


    # --------------------------------------------------------
    # BGR → RGB
    # --------------------------------------------------------

    rgb = cv2.cvtColor(

        frame,

        cv2.COLOR_BGR2RGB

    )


    # --------------------------------------------------------
    # MediaPipe Image
    # --------------------------------------------------------

    mp_image = mp.Image(

        image_format=(
            mp.ImageFormat.SRGB
        ),

        data=rgb

    )


    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    timestamp_ms = int(

        time.time() * 1000

    )


    # --------------------------------------------------------
    # Detect face landmarks
    # --------------------------------------------------------

    results = (
        face_landmarker.detect_for_video(

            mp_image,

            timestamp_ms

        )
    )


    current_time = time.time()


    delta_time = (

        current_time

        -

        previous_time

    )


    previous_time = current_time


    # ========================================================
    # FACE DETECTED
    # ========================================================

    if results.face_landmarks:

        landmarks = (
            results.face_landmarks[0]
        )


        # ----------------------------------------------------
        # Extract eye features
        # ----------------------------------------------------

        features = extract_eye_features(

            landmarks,

            previous_gaze,

            delta_time

        )


        gaze_x = features[
            "gaze_x"
        ]


        gaze_y = features[
            "gaze_y"
        ]


        current_gaze = (

            gaze_x,

            gaze_y

        )


        previous_gaze = (
            current_gaze
        )


        # ----------------------------------------------------
        # Gaze history
        # ----------------------------------------------------

        gaze_history.append(

            current_gaze

        )


        if len(gaze_history) > 100:

            gaze_history.pop(0)


        # ----------------------------------------------------
        # Dispersion
        # ----------------------------------------------------

        dispersion = gaze_dispersion(

            gaze_history

        )


        # ----------------------------------------------------
        # Counters
        # ----------------------------------------------------

        if features["blink"]:

            blink_count += 1


        if features["saccade"]:

            saccade_count += 1


        if features["fixation"]:

            fixation_count += 1


        frame_count += 1


        # ====================================================
        # SAVE CSV
        # ====================================================

        row = {

            "subject_id":
                subject_id,

            "session_id":
                session_id,

            "timestamp":
                round(

                    current_time
                    -
                    start_time,

                    3

                ),


            "ear_left":
                features[
                    "ear_left"
                ],


            "ear_right":
                features[
                    "ear_right"
                ],


            "ear":
                features[
                    "ear"
                ],


            "blink":
                features[
                    "blink"
                ],


            "gaze_x":
                features[
                    "gaze_x"
                ],


            "gaze_y":
                features[
                    "gaze_y"
                ],


            "gaze_velocity":
                features[
                    "gaze_velocity"
                ],


            "saccade":
                features[
                    "saccade"
                ],


            "fixation":
                features[
                    "fixation"
                ],


            "gaze_dispersion":
                round(

                    dispersion,

                    5

                ),


            "condition":
                condition

        }


        writer.writerow(row)

        csv_file.flush()


        # ====================================================
        # DISPLAY
        # ====================================================

        cv2.putText(

            frame,

            f"Subject: {subject_id}",

            (20, 30),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Condition: {condition}",

            (20, 60),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"EAR: {features['ear']:.3f}",

            (20, 90),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Gaze: "
            f"{gaze_x:.3f}, "
            f"{gaze_y:.3f}",

            (20, 120),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Velocity: "
            f"{features['gaze_velocity']:.3f}",

            (20, 150),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Blinks: {blink_count}",

            (20, 180),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Saccades: {saccade_count}",

            (20, 210),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Fixations: {fixation_count}",

            (20, 240),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        # ----------------------------------------------------
        # Recording indicator
        # ----------------------------------------------------

        cv2.circle(

            frame,

            (30, 275),

            8,

            (0, 0, 255),

            -1

        )


        cv2.putText(

            frame,

            "RECORDING - Press Q to stop",

            (50, 282),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 255),

            2

        )


    # ========================================================
    # NO FACE
    # ========================================================

    else:

        cv2.putText(

            frame,

            "NO FACE DETECTED",

            (20, 45),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.85,

            (0, 0, 255),

            2

        )


        cv2.putText(

            frame,

            "Please look toward the camera",

            (20, 80),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 0, 255),

            2

        )


    # ========================================================
    # SHOW WINDOW
    # ========================================================

    cv2.imshow(

        "Psychometric Eye Movement Data Collection",

        frame

    )


    # ========================================================
    # EXIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    if key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

face_landmarker.close()

csv_file.close()

cv2.destroyAllWindows()


# ============================================================
# SUMMARY
# ============================================================

duration = (

    time.time()

    -

    start_time

)


print()

print("=" * 65)

print(
    "DATA COLLECTION COMPLETE"
)

print("=" * 65)

print()

print(
    f"Subject       : {subject_id}"
)

print(
    f"Session       : {session_id}"
)

print(
    f"Condition     : {condition}"
)

print(
    f"Duration      : {duration:.2f} seconds"
)

print(
    f"Frames        : {frame_count}"
)

print(
    f"Blinks        : {blink_count}"
)

print(
    f"Saccades      : {saccade_count}"
)

print(
    f"Fixations     : {fixation_count}"
)

print()

print(
    f"Dataset saved to:"
)

print(
    CSV_FILE
)

print()