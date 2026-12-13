
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import sys
import math

# Environment configuration
if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
else:
    DATA_ROOT = Path("data")

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Find image root
train_csv = next(
    p for p in DATA_ROOT.rglob("_classes.csv")
    if p.parent.name == "train"
)

IMAGE_ROOT = train_csv.parent.parent

# Load saved test predictions
df = pd.read_csv(
    RESULTS_DIR / "final_test_predictions.csv"
)

# Select incorrect predictions
errors = df[
    df["label"] != df["predicted_label"]
].copy()

errors["error_type"] = errors["label"].apply(
    lambda label:
        "Missed Damage" if label == 1
        else "False Alarm"
)

print("Total errors:", len(errors))
print(errors["error_type"].value_counts())

# Visualize errors by type
for error_type in ["Missed Damage", "False Alarm"]:

    samples = errors[
        errors["error_type"] == error_type
    ]

    if samples.empty:
        continue

    cols = 3
    rows = math.ceil(len(samples) / cols)

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(12, 4 * rows),
        squeeze=False
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, (_, row) in zip(
        axes.flat, samples.iterrows()
    ):
        image_path = IMAGE_ROOT / row["image_path"]

        with Image.open(image_path) as img:
            ax.imshow(img.convert("RGB"))

        ax.set_title(
            f"{error_type}\n"
            f"P(Damaged): "
            f"{row['predicted_probability']:.2f}"
        )

        ax.axis("off")

    plt.suptitle(error_type, fontsize=16)
    plt.tight_layout()

    output_name = error_type.lower().replace(" ", "_")

    plt.savefig(
        RESULTS_DIR / f"{output_name}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
