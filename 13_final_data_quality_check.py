
import pandas as pd
from pathlib import Path
import sys

if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
else:
    DATA_ROOT = Path("data")

# Load original test annotations
test_csv = next(
    p for p in DATA_ROOT.rglob("_classes.csv")
    if p.parent.name == "test"
)

annotations = pd.read_csv(test_csv)
annotations.columns = annotations.columns.str.strip()

# Load final saved predictions
predictions = pd.read_csv(
    "results/final_test_predictions.csv"
)

# Match original filenames
predictions["filename"] = predictions[
    "image_path"
].apply(lambda p: Path(p).name)

# Select errors
errors = predictions[
    predictions["label"] != predictions["predicted_label"]
].copy()

# Merge with original labels
merged = errors.merge(
    annotations,
    on="filename",
    how="left",
    validate="many_to_one"
)

class_columns = [
    c for c in annotations.columns
    if c != "filename"
]

def original_labels(row):
    return ", ".join(
        col for col in class_columns
        if row[col] == 1
    )

merged["original_labels"] = merged.apply(
    original_labels, axis=1
)

merged["error_type"] = merged["label"].map({
    0: "False Alarm",
    1: "Missed Damage"
})

print(merged[
    [
        "filename",
        "error_type",
        "original_labels",
        "predicted_probability"
    ]
])
