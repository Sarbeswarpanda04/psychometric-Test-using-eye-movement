# features.py

import numpy as np


# ============================================================
# MEDIAPIPE EYE LANDMARK INDICES
# ============================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Iris landmarks available when refine_landmarks=True
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]


# ============================================================
# BASIC GEOMETRY
# ============================================================

def get_point(landmarks, index):
    """
    Return normalized (x, y) coordinates of a MediaPipe landmark.
    """
    landmark = landmarks[index]

    return np.array(
        [landmark.x, landmark.y],
        dtype=np.float32
    )


def distance(point1, point2):
    """
    Calculate Euclidean distance between two points.
    """
    return float(np.linalg.norm(point1 - point2))


# ============================================================
# EYE ASPECT RATIO
# ============================================================

def eye_aspect_ratio(landmarks, eye_indices):
    """
    Calculate Eye Aspect Ratio (EAR).

    EAR increases when the eye is open
    and decreases when the eye closes.

    Formula:

             |p2-p6| + |p3-p5|
    EAR = -------------------------
                 2|p1-p4|
    """

    p1 = get_point(landmarks, eye_indices[0])
    p2 = get_point(landmarks, eye_indices[1])
    p3 = get_point(landmarks, eye_indices[2])
    p4 = get_point(landmarks, eye_indices[3])
    p5 = get_point(landmarks, eye_indices[4])
    p6 = get_point(landmarks, eye_indices[5])

    horizontal = distance(p1, p4)

    if horizontal < 1e-8:
        return 0.0

    vertical_1 = distance(p2, p6)
    vertical_2 = distance(p3, p5)

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return float(ear)


def left_eye_ear(landmarks):
    """
    EAR of the left eye.
    """
    return eye_aspect_ratio(
        landmarks,
        LEFT_EYE
    )


def right_eye_ear(landmarks):
    """
    EAR of the right eye.
    """
    return eye_aspect_ratio(
        landmarks,
        RIGHT_EYE
    )


def average_eye_ear(landmarks):
    """
    Average EAR of both eyes.
    """

    left = left_eye_ear(landmarks)
    right = right_eye_ear(landmarks)

    return (left + right) / 2.0


# ============================================================
# BLINK DETECTION
# ============================================================

def blink_event(
    ear,
    threshold=0.21
):
    """
    Determine whether the eyes are currently closed.

    threshold = 0.21 is only a starting point.
    It should be calibrated using real data.
    """

    return ear < threshold


# ============================================================
# IRIS / GAZE POSITION
# ============================================================

def iris_center(
    landmarks,
    iris_indices
):
    """
    Calculate the center of an iris.
    """

    points = np.array(
        [
            [
                landmarks[index].x,
                landmarks[index].y
            ]
            for index in iris_indices
        ],
        dtype=np.float32
    )

    return points.mean(axis=0)


def left_iris_center(landmarks):
    """
    Return normalized center of the left iris.
    """

    return iris_center(
        landmarks,
        LEFT_IRIS
    )


def right_iris_center(landmarks):
    """
    Return normalized center of the right iris.
    """

    return iris_center(
        landmarks,
        RIGHT_IRIS
    )


def gaze_features(landmarks):
    """
    Calculate approximate gaze position.

    Returns:

        gaze_x
        gaze_y

    Both values are normalized between approximately
    0 and 1 relative to the camera image.
    """

    left = left_iris_center(landmarks)
    right = right_iris_center(landmarks)

    gaze = (left + right) / 2.0

    gaze_x = float(gaze[0])
    gaze_y = float(gaze[1])

    return gaze_x, gaze_y


# ============================================================
# GAZE VELOCITY
# ============================================================

def euclidean_speed(
    previous_position,
    current_position,
    delta_time
):
    """
    Calculate gaze velocity.

    velocity = distance / time

    previous_position:
        (x, y)

    current_position:
        (x, y)

    delta_time:
        seconds
    """

    if previous_position is None:
        return 0.0

    if delta_time <= 0:
        return 0.0

    previous_position = np.asarray(
        previous_position,
        dtype=np.float32
    )

    current_position = np.asarray(
        current_position,
        dtype=np.float32
    )

    movement = np.linalg.norm(
        current_position - previous_position
    )

    velocity = movement / delta_time

    return float(velocity)


# ============================================================
# GAZE DISTANCE
# ============================================================

def gaze_distance(
    previous_position,
    current_position
):
    """
    Calculate distance between two gaze positions.
    """

    if previous_position is None:
        return 0.0

    previous_position = np.asarray(
        previous_position,
        dtype=np.float32
    )

    current_position = np.asarray(
        current_position,
        dtype=np.float32
    )

    return float(
        np.linalg.norm(
            current_position - previous_position
        )
    )


# ============================================================
# SACCADE DETECTION
# ============================================================

def detect_saccade(
    gaze_velocity,
    threshold=0.25
):
    """
    Basic saccade detector.

    If gaze velocity exceeds the threshold,
    the movement is considered a possible saccade.

    This is a simplified research prototype.
    """

    return gaze_velocity > threshold


# ============================================================
# FIXATION DETECTION
# ============================================================

def detect_fixation(
    gaze_velocity,
    threshold=0.08
):
    """
    Basic fixation detector.

    Low gaze velocity indicates that the gaze
    is relatively stable.
    """

    return gaze_velocity < threshold


# ============================================================
# GAZE DISPERSION
# ============================================================

def gaze_dispersion(gaze_positions):
    """
    Calculate dispersion of gaze positions.

    gaze_positions:
        list of (x, y) coordinates

    Example:

        [
            (0.51, 0.48),
            (0.52, 0.49),
            (0.50, 0.48)
        ]
    """

    if len(gaze_positions) < 2:
        return 0.0

    positions = np.asarray(
        gaze_positions,
        dtype=np.float32
    )

    center = np.mean(
        positions,
        axis=0
    )

    distances = np.linalg.norm(
        positions - center,
        axis=1
    )

    return float(
        np.mean(distances)
    )


# ============================================================
# FIXATION DURATION
# ============================================================

def calculate_fixation_duration(
    fixation_start,
    current_time
):
    """
    Calculate how long the current fixation has lasted.
    """

    if fixation_start is None:
        return 0.0

    return max(
        0.0,
        current_time - fixation_start
    )


# ============================================================
# COMPLETE FEATURE EXTRACTION
# ============================================================

def extract_eye_features(
    landmarks,
    previous_gaze=None,
    delta_time=0.0
):
    """
    Extract the main eye-movement features from
    one MediaPipe face-landmark frame.

    Returns a dictionary.
    """

    # EAR
    ear_left = left_eye_ear(landmarks)
    ear_right = right_eye_ear(landmarks)

    ear = (
        ear_left +
        ear_right
    ) / 2.0

    # Blink
    blink = int(
        blink_event(ear)
    )

    # Gaze
    gaze_x, gaze_y = gaze_features(
        landmarks
    )

    current_gaze = (
        gaze_x,
        gaze_y
    )

    # Gaze velocity
    velocity = euclidean_speed(
        previous_gaze,
        current_gaze,
        delta_time
    )

    # Saccade
    saccade = int(
        detect_saccade(velocity)
    )

    # Fixation
    fixation = int(
        detect_fixation(velocity)
    )

    return {
        "ear_left": round(ear_left, 5),
        "ear_right": round(ear_right, 5),
        "ear": round(ear, 5),

        "blink": blink,

        "gaze_x": round(gaze_x, 5),
        "gaze_y": round(gaze_y, 5),

        "gaze_velocity": round(
            velocity,
            5
        ),

        "saccade": saccade,
        "fixation": fixation
    }