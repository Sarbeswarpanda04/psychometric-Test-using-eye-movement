import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path("dataset/eye_data.csv")
OUTPUT_FILE = Path("dataset/aggregated_data.csv")

# Window size in seconds
WINDOW_SIZE = 10


# ============================================================
# LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("        EYE MOVEMENT DATA AGGREGATION")
print("=" * 60)

print()
print("Input rows:", len(df))


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "subject_id",
    "session_id",
    "timestamp",
    "ear",
    "gaze_x",
    "gaze_y",
    "gaze_velocity",
    "blink",
    "saccade",
    "fixation",
    "gaze_dispersion",
    "condition"
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:

    raise ValueError(
        "Missing columns: "
        + ", ".join(missing)
    )


# ============================================================
# CLEAN DATA
# ============================================================

df = df.dropna(
    subset=required_columns
).copy()


# Sort data
df = df.sort_values(
    [
        "subject_id",
        "session_id",
        "timestamp"
    ]
)


# ============================================================
# CREATE TIME WINDOWS
# ============================================================

df["window"] = (
    df["timestamp"] //
    WINDOW_SIZE
).astype(int)


# ============================================================
# FEATURE AGGREGATION
# ============================================================

group_columns = [
    "subject_id",
    "session_id",
    "window",
    "condition"
]


aggregated = (
    df
    .groupby(group_columns)
    .agg(

        # ----------------------------------------------------
        # Eye opening
        # ----------------------------------------------------

        mean_ear=(
            "ear",
            "mean"
        ),

        std_ear=(
            "ear",
            "std"
        ),

        min_ear=(
            "ear",
            "min"
        ),


        # ----------------------------------------------------
        # Blink
        # ----------------------------------------------------

        blink_frames=(
            "blink",
            "sum"
        ),

        blink_rate=(
            "blink",
            "mean"
        ),


        # ----------------------------------------------------
        # Gaze
        # ----------------------------------------------------

        mean_gaze_x=(
            "gaze_x",
            "mean"
        ),

        mean_gaze_y=(
            "gaze_y",
            "mean"
        ),

        std_gaze_x=(
            "gaze_x",
            "std"
        ),

        std_gaze_y=(
            "gaze_y",
            "std"
        ),


        # ----------------------------------------------------
        # Gaze movement
        # ----------------------------------------------------

        mean_gaze_velocity=(
            "gaze_velocity",
            "mean"
        ),

        max_gaze_velocity=(
            "gaze_velocity",
            "max"
        ),

        std_gaze_velocity=(
            "gaze_velocity",
            "std"
        ),


        # ----------------------------------------------------
        # Saccades
        # ----------------------------------------------------

        saccade_frames=(
            "saccade",
            "sum"
        ),

        saccade_rate=(
            "saccade",
            "mean"
        ),


        # ----------------------------------------------------
        # Fixations
        # ----------------------------------------------------

        fixation_frames=(
            "fixation",
            "sum"
        ),

        fixation_rate=(
            "fixation",
            "mean"
        ),


        # ----------------------------------------------------
        # Gaze dispersion
        # ----------------------------------------------------

        mean_gaze_dispersion=(
            "gaze_dispersion",
            "mean"
        ),

        max_gaze_dispersion=(
            "gaze_dispersion",
            "max"
        )

    )
    .reset_index()
)


# ============================================================
# HANDLE NaN
# ============================================================

numeric_columns = aggregated.select_dtypes(
    include=np.number
).columns

aggregated[numeric_columns] = (
    aggregated[numeric_columns]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .fillna(0)
)


# ============================================================
# CALCULATE ADDITIONAL FEATURES
# ============================================================

# Eye variability
aggregated["ear_variability"] = (
    aggregated["std_ear"]
)


# Gaze variability
aggregated["gaze_variability"] = np.sqrt(
    aggregated["std_gaze_x"] ** 2
    +
    aggregated["std_gaze_y"] ** 2
)


# Movement intensity
aggregated["movement_intensity"] = (
    aggregated["mean_gaze_velocity"]
    *
    aggregated["saccade_rate"]
)


# Attention stability
aggregated["attention_stability"] = (
    1 /
    (
        1
        +
        aggregated["mean_gaze_dispersion"]
    )
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_FILE.parent.mkdir(
    exist_ok=True
)

aggregated.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 60)
print("AGGREGATION COMPLETE")
print("=" * 60)

print(
    f"Original rows      : {len(df)}"
)

print(
    f"Aggregated rows    : {len(aggregated)}"
)

print(
    f"Participants       : "
    f"{aggregated['subject_id'].nunique()}"
)

print(
    f"Sessions           : "
    f"{aggregated['session_id'].nunique()}"
)

print(
    f"Conditions         : "
    f"{aggregated['condition'].unique()}"
)

print()
print(
    f"Saved to: {OUTPUT_FILE}"
)

print()
print("Features:")
for column in aggregated.columns:
    print(" -", column)