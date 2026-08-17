# predict.py

import cv2
import time
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp

from collections import deque

from features import (
    extract_eye_features,
    gaze_dispersion
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = __import__("pathlib").Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "models" / "psychometric_model.joblib"
FACE_MODEL_FILE = BASE_DIR / "models" / "face_landmarker.task"

WINDOW_SECONDS = 10
CAMERA_INDEX = 0


# ============================================================
# CHECK FILES
# ============================================================

if not MODEL_FILE.exists():

    raise FileNotFoundError(
        f"Model not found:\n{MODEL_FILE}\n\n"
        "Run train_model.py first."
    )


if not FACE_MODEL_FILE.exists():

    raise FileNotFoundError(
        f"Face Landmarker model not found:\n"
        f"{FACE_MODEL_FILE}\n\n"
        "Make sure face_landmarker.task is inside models/."
    )


# ============================================================
# HEADER
# ============================================================

print("=" * 65)
print("       REAL-TIME PSYCHOMETRIC STATE PREDICTION")
print("=" * 65)


# ============================================================
# LOAD ML MODEL
# ============================================================

model = joblib.load(
    MODEL_FILE
)

print()
print("✓ ML model loaded successfully")


# ============================================================
# MEDIAPIPE TASKS API
# ============================================================

BaseOptions = mp.tasks.BaseOptions

FaceLandmarker = (
    mp.tasks.vision.FaceLandmarker
)

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)

RunningMode = (
    mp.tasks.vision.RunningMode
)


# ============================================================
# FACE LANDMARKER CONFIGURATION
# ============================================================

options = FaceLandmarkerOptions(

    base_options=BaseOptions(

        model_asset_path=str(
            FACE_MODEL_FILE
        )
    ),

    running_mode=RunningMode.VIDEO,

    num_faces=1,

    min_face_detection_confidence=0.5,

    min_face_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


# ============================================================
# CREATE FACE LANDMARKER
# ============================================================

face_landmarker = (
    FaceLandmarker.create_from_options(
        options
    )
)

print("✓ Face Landmarker loaded successfully")


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX
)

if not cap.isOpened():

    face_landmarker.close()

    raise RuntimeError(
        "Could not open webcam."
    )


print("✓ Webcam opened")
print()
print("Look toward the camera.")
print("The system needs approximately")
print(f"{WINDOW_SECONDS} seconds of data.")
print()
print("Press Q to exit.")


# ============================================================
# FEATURE LIST
# ============================================================

FEATURES = [

    "mean_ear",
    "std_ear",
    "min_ear",

    "blink_frames",
    "blink_rate",

    "mean_gaze_x",
    "mean_gaze_y",

    "std_gaze_x",
    "std_gaze_y",

    "mean_gaze_velocity",
    "max_gaze_velocity",
    "std_gaze_velocity",

    "saccade_frames",
    "saccade_rate",

    "fixation_frames",
    "fixation_rate",

    "mean_gaze_dispersion",
    "max_gaze_dispersion",

    "ear_variability",
    "gaze_variability",

    "movement_intensity",
    "attention_stability"
]


# ============================================================
# ROLLING WINDOW
# ============================================================

measurements = deque()

gaze_history = deque(
    maxlen=100
)


# ============================================================
# STATE VARIABLES
# ============================================================

previous_gaze = None

previous_time = time.time()

prediction = "WAITING"

prediction_probability = 0.0

last_prediction_time = 0


# ============================================================
# FEATURE VECTOR
# ============================================================

def build_feature_vector(data):

    if len(data) == 0:

        return None


    df = pd.DataFrame(
        data
    )


    # --------------------------------------------------------
    # EAR
    # --------------------------------------------------------

    mean_ear = df["ear"].mean()

    std_ear = df["ear"].std()

    min_ear = df["ear"].min()


    # --------------------------------------------------------
    # BLINK
    # --------------------------------------------------------

    blink_frames = df["blink"].sum()

    blink_rate = df["blink"].mean()


    # --------------------------------------------------------
    # GAZE POSITION
    # --------------------------------------------------------

    mean_gaze_x = df["gaze_x"].mean()

    mean_gaze_y = df["gaze_y"].mean()

    std_gaze_x = df["gaze_x"].std()

    std_gaze_y = df["gaze_y"].std()


    # --------------------------------------------------------
    # GAZE VELOCITY
    # --------------------------------------------------------

    mean_gaze_velocity = (
        df["gaze_velocity"].mean()
    )

    max_gaze_velocity = (
        df["gaze_velocity"].max()
    )

    std_gaze_velocity = (
        df["gaze_velocity"].std()
    )


    # --------------------------------------------------------
    # SACCADES
    # --------------------------------------------------------

    saccade_frames = (
        df["saccade"].sum()
    )

    saccade_rate = (
        df["saccade"].mean()
    )


    # --------------------------------------------------------
    # FIXATIONS
    # --------------------------------------------------------

    fixation_frames = (
        df["fixation"].sum()
    )

    fixation_rate = (
        df["fixation"].mean()
    )


    # --------------------------------------------------------
    # GAZE DISPERSION
    # --------------------------------------------------------

    mean_gaze_dispersion = (
        df["gaze_dispersion"].mean()
    )

    max_gaze_dispersion = (
        df["gaze_dispersion"].max()
    )


    # --------------------------------------------------------
    # DERIVED FEATURES
    # --------------------------------------------------------

    ear_variability = (
        std_ear
    )


    gaze_variability = np.sqrt(

        std_gaze_x ** 2
        +
        std_gaze_y ** 2

    )


    movement_intensity = (

        mean_gaze_velocity
        *
        saccade_rate

    )


    attention_stability = (

        1 /
        (
            1
            +
            mean_gaze_dispersion
        )

    )


    feature_dict = {

        "mean_ear":
            mean_ear,

        "std_ear":
            std_ear,

        "min_ear":
            min_ear,

        "blink_frames":
            blink_frames,

        "blink_rate":
            blink_rate,

        "mean_gaze_x":
            mean_gaze_x,

        "mean_gaze_y":
            mean_gaze_y,

        "std_gaze_x":
            std_gaze_x,

        "std_gaze_y":
            std_gaze_y,

        "mean_gaze_velocity":
            mean_gaze_velocity,

        "max_gaze_velocity":
            max_gaze_velocity,

        "std_gaze_velocity":
            std_gaze_velocity,

        "saccade_frames":
            saccade_frames,

        "saccade_rate":
            saccade_rate,

        "fixation_frames":
            fixation_frames,

        "fixation_rate":
            fixation_rate,

        "mean_gaze_dispersion":
            mean_gaze_dispersion,

        "max_gaze_dispersion":
            max_gaze_dispersion,

        "ear_variability":
            ear_variability,

        "gaze_variability":
            gaze_variability,

        "movement_intensity":
            movement_intensity,

        "attention_stability":
            attention_stability
    }


    # Replace invalid values
    feature_dict = {

        key: (
            0.0
            if pd.isna(value)
            or np.isinf(value)
            else value
        )

        for key, value
        in feature_dict.items()
    }


    return pd.DataFrame(

        [feature_dict],

        columns=FEATURES

    )


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()


    if not ret:

        print(
            "Could not read webcam frame."
        )

        break


    # --------------------------------------------------------
    # Mirror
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
    # Face detection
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
    # FACE FOUND
    # ========================================================

    if results.face_landmarks:

        landmarks = (
            results.face_landmarks[0]
        )


        # ----------------------------------------------------
        # Extract features
        # ----------------------------------------------------

        current_features = (
            extract_eye_features(

                landmarks,

                previous_gaze,

                delta_time

            )
        )


        gaze_x = current_features[
            "gaze_x"
        ]

        gaze_y = current_features[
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


        dispersion = gaze_dispersion(

            list(gaze_history)

        )


        # ----------------------------------------------------
        # Store measurement
        # ----------------------------------------------------

        measurement = {

            "time":
                current_time,

            "ear":
                current_features[
                    "ear"
                ],

            "blink":
                current_features[
                    "blink"
                ],

            "gaze_x":
                gaze_x,

            "gaze_y":
                gaze_y,

            "gaze_velocity":
                current_features[
                    "gaze_velocity"
                ],

            "saccade":
                current_features[
                    "saccade"
                ],

            "fixation":
                current_features[
                    "fixation"
                ],

            "gaze_dispersion":
                dispersion

        }


        measurements.append(
            measurement
        )


        # ----------------------------------------------------
        # Remove old samples
        # ----------------------------------------------------

        while (

            measurements

            and

            current_time
            -
            measurements[0]["time"]

            >

            WINDOW_SECONDS

        ):

            measurements.popleft()


        # ====================================================
        # PREDICTION
        # ====================================================

        if (

            current_time
            -
            last_prediction_time

            >=

            1.0

            and

            len(measurements) >= 10

        ):

            feature_vector = (
                build_feature_vector(

                    list(
                        measurements
                    )

                )
            )


            if feature_vector is not None:

                prediction = (
                    model.predict(
                        feature_vector
                    )[0]
                )


                if hasattr(
                    model,
                    "predict_proba"
                ):

                    probabilities = (
                        model.predict_proba(
                            feature_vector
                        )[0]
                    )


                    prediction_probability = (
                        float(
                            np.max(
                                probabilities
                            )
                        )
                    )


                last_prediction_time = (
                    current_time
                )


        # ====================================================
        # DISPLAY
        # ====================================================

        cv2.putText(

            frame,

            f"EAR: "
            f"{current_features['ear']:.3f}",

            (20, 35),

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

            (20, 65),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Velocity: "
            f"{current_features['gaze_velocity']:.3f}",

            (20, 95),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        cv2.putText(

            frame,

            f"Samples: "
            f"{len(measurements)}",

            (20, 125),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (0, 255, 0),

            2

        )


        # ====================================================
        # PREDICTION BOX
        # ====================================================

        cv2.rectangle(

            frame,

            (15, 155),

            (500, 260),

            (25, 25, 25),

            -1

        )


        cv2.putText(

            frame,

            "ESTIMATED COGNITIVE STATE",

            (30, 185),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.60,

            (255, 255, 255),

            2

        )


        cv2.putText(

            frame,

            str(
                prediction
            ).upper(),

            (30, 225),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.95,

            (0, 255, 255),

            2

        )


        if prediction_probability > 0:

            cv2.putText(

                frame,

                f"Model probability: "
                f"{prediction_probability * 100:.1f}%",

                (30, 250),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.45,

                (255, 255, 255),

                1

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
    # SHOW
    # ========================================================

    cv2.imshow(

        "Real-Time Psychometric Eye Analysis",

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

cv2.destroyAllWindows()


print()
print("=" * 65)
print("Prediction stopped.")
print("=" * 65)