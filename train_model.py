# train_model.py

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = Path("dataset/aggregated_data.csv")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

MODEL_FILE = MODEL_DIR / "psychometric_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.25


# ============================================================
# DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

if not DATA_FILE.exists():

    raise FileNotFoundError(
        f"""
Dataset not found:

{DATA_FILE}

First run:

python aggregate_data.py
"""
    )


df = pd.read_csv(DATA_FILE)


print("=" * 70)
print("          PSYCHOMETRIC EYE MOVEMENT ML TRAINING")
print("=" * 70)

print()
print("Dataset:", DATA_FILE)
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# BASIC DATA INFORMATION
# ============================================================

print()
print("Participants:")
print(
    df["subject_id"].nunique()
)

print()
print("Sessions:")
print(
    df["session_id"].nunique()
)

print()
print("Class distribution:")
print(
    df["condition"].value_counts()
)


# ============================================================
# FEATURES
# ============================================================

FEATURES = [

    # Eye features
    "mean_ear",
    "std_ear",
    "min_ear",

    # Blink features
    "blink_frames",
    "blink_rate",

    # Gaze position
    "mean_gaze_x",
    "mean_gaze_y",
    "std_gaze_x",
    "std_gaze_y",

    # Gaze movement
    "mean_gaze_velocity",
    "max_gaze_velocity",
    "std_gaze_velocity",

    # Saccades
    "saccade_frames",
    "saccade_rate",

    # Fixations
    "fixation_frames",
    "fixation_rate",

    # Gaze dispersion
    "mean_gaze_dispersion",
    "max_gaze_dispersion",

    # Derived features
    "ear_variability",
    "gaze_variability",
    "movement_intensity",
    "attention_stability"
]


TARGET = "condition"

GROUP = "subject_id"


# ============================================================
# CHECK FEATURES
# ============================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    print()
    print("Missing features:")

    for feature in missing_features:
        print(" -", feature)

    raise ValueError(
        "Some required features are missing."
    )


# ============================================================
# REMOVE INVALID ROWS
# ============================================================

df = df.dropna(
    subset=[TARGET, GROUP]
).copy()


# Remove infinite values
df = df.replace(
    [np.inf, -np.inf],
    np.nan
)


# ============================================================
# X / Y / GROUPS
# ============================================================

X = df[FEATURES]

y = df[TARGET]

groups = df[GROUP]


print()
print("Feature matrix:")
print(
    f"X shape: {X.shape}"
)

print(
    f"Target shape: {y.shape}"
)


# ============================================================
# TRAIN / TEST SPLIT FOR ONE PARTICIPANT
# ============================================================

print()
print("=" * 70)
print("ONE-PARTICIPANT TRAIN / TEST SPLIT")
print("=" * 70)

print()
print(
    "WARNING: Only one participant is available."
)

print(
    "This split is for pipeline testing only."
)

print(
    "It must NOT be treated as participant-independent"
)

print(
    "research performance."
)


# ------------------------------------------------------------
# Stratified row-level split
# ------------------------------------------------------------

train_indices, test_indices = train_test_split(

    np.arange(len(X)),

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE,

    stratify=y
)


X_train = X.iloc[
    train_indices
]

X_test = X.iloc[
    test_indices
]


y_train = y.iloc[
    train_indices
]

y_test = y.iloc[
    test_indices
]


print()

print(
    f"Training samples: {len(X_train)}"
)

print(
    f"Testing samples : {len(X_test)}"
)

print()

print("Training class distribution:")

print(
    y_train.value_counts()
)

print()

print("Testing class distribution:")

print(
    y_test.value_counts()
)


# ============================================================
# CHECK DATA LEAKAGE
# ============================================================

# overlap = set(
#     train_subjects
# ).intersection(
#     set(test_subjects)
# )


# if overlap:

#     raise RuntimeError(
#         "DATA LEAKAGE DETECTED: "
#         f"{overlap}"
#     )

# else:

#     print()
#     print(
#         "✓ No participant overlap between "
#         "training and testing sets."
#     )


# ============================================================
# MACHINE LEARNING PIPELINE
# ============================================================

model = Pipeline(

    steps=[

        (
            "imputer",

            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",

            StandardScaler()
        ),

        (
            "classifier",

            RandomForestClassifier(

                n_estimators=300,

                max_depth=None,

                min_samples_split=2,

                min_samples_leaf=1,

                class_weight="balanced",

                random_state=RANDOM_STATE,

                n_jobs=-1
            )
        )
    ]
)


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("TRAINING MODEL")
print("=" * 70)

model.fit(
    X_train,
    y_train
)

print()
print("✓ Training completed.")


# ============================================================
# PREDICTION
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


print()
print("=" * 70)
print("MODEL PERFORMANCE")
print("=" * 70)

print()
print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)


print()
print("Classification Report:")
print()
print(report)


# Save report
with open(
    RESULT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(
        report
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

labels = sorted(
    y.unique()
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)


print()
print("Confusion Matrix:")
print()

print(cm)


fig, ax = plt.subplots(
    figsize=(7, 6)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    values_format="d"
)

plt.title(
    "Psychometric State Classification"
)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close()


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

classifier = model.named_steps[
    "classifier"
]


importance = classifier.feature_importances_


importance_df = pd.DataFrame({

    "feature":
        FEATURES,

    "importance":
        importance

})


importance_df = (
    importance_df
    .sort_values(
        "importance",
        ascending=False
    )
)


print()
print("=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

print()

print(
    importance_df.to_string(
        index=False
    )
)


# ============================================================
# FEATURE IMPORTANCE CSV
# ============================================================

importance_df.to_csv(
    RESULT_DIR /
    "feature_importance.csv",

    index=False
)


# ============================================================
# FEATURE IMPORTANCE GRAPH
# ============================================================

plt.figure(
    figsize=(10, 8)
)

plt.barh(
    importance_df["feature"],
    importance_df["importance"]
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Eye-Movement Feature Importance"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    RESULT_DIR /
    "feature_importance.png",

    dpi=200
)

plt.close()


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)


print()
print("=" * 70)
print("MODEL SAVED")
print("=" * 70)

print()
print(
    f"Model: {MODEL_FILE}"
)

print()
print(
    f"Confusion matrix:"
    f" {RESULT_DIR / 'confusion_matrix.png'}"
)

print()
print(
    f"Feature importance:"
    f" {RESULT_DIR / 'feature_importance.png'}"
)

print()
print(
    f"Classification report:"
    f" {RESULT_DIR / 'classification_report.txt'}"
)

print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)