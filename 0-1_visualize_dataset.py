import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import sys

# Dataset directory
DATA_DIR = Path("data/train")

df = pd.read_csv(DATA_DIR / "_classes.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Explicit damage categories
damage_cols = [
    "Exposed nail",
    "Missing foot",
    "Missing front board",
    "White wood damage"
]

def get_condition(row):
    if any(row[col] == 1 for col in damage_cols):
        return "Damaged"
    elif row["Good"] == 1:
        return "Good"
    else:
        return "Needs Review"

df["Condition"] = df.apply(get_condition, axis=1)

# Show images for each condition
for condition in ["Good", "Damaged", "Needs Review"]:

    samples = df[
        df["Condition"] == condition
    ].sample(
        n=min(12, sum(df["Condition"] == condition)),
        random_state=100
    )

    fig, axes = plt.subplots(3, 4, figsize=(13, 10))

    for ax, (_, row) in zip(axes.flat, samples.iterrows()):

        image_path = DATA_DIR / row["filename"]

        with Image.open(image_path) as img:
            ax.imshow(img.convert("RGB"))

        labels = [
            col for col in df.columns
            if col not in ["filename", "Condition"]
            and row[col] == 1
        ]

        ax.set_title(
            ", ".join(labels),
            fontsize=8
        )
        ax.axis("off")

    for ax in axes.flat[len(samples):]:
        ax.axis("off")

    fig.suptitle(f"{condition} Pallets", fontsize=16)
    plt.tight_layout()

    filename = condition.lower().replace(" ", "_")
    plt.savefig(f"{filename}_samples.png", dpi=150)
    plt.show()


#Binary Labels Preparation

# Automatically detect environment
if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
else:
    DATA_ROOT = Path("data")

OUTPUT_DIR = Path("prepared_data")
OUTPUT_DIR.mkdir(exist_ok=True)

damage_cols = [
    "Exposed nail",
    "Missing foot",
    "Missing front board",
    "White wood damage"
]

for split in ["train", "valid", "test"]:

    csv_path = next(
        p for p in DATA_ROOT.rglob("_classes.csv")
        if p.parent.name == split
    )

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    has_damage = df[damage_cols].eq(1).any(axis=1)
    has_good = df["Good"].eq(1)

    conflicts = has_good & has_damage

    # Keep only unambiguous records
    keep = (has_good | has_damage) & ~conflicts

    clean = df.loc[keep].copy()

    clean["label"] = (
        has_damage.loc[keep].astype(int)
    )

    clean["image_path"] = clean["filename"].apply(
        lambda name: str(
            (csv_path.parent / name).resolve()
        )
    )

    clean = clean[["image_path", "label"]]

    clean.to_csv(
        OUTPUT_DIR / f"{split}.csv",
        index=False
    )

    print(f"\n{split.upper()}")
    print("Usable images:", len(clean))
    print("Excluded images:", len(df) - len(clean))
    print("Good:", (clean["label"] == 0).sum())
    print("Damaged:", (clean["label"] == 1).sum())

# Detect environment
if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
    OUTPUT_DIR = Path("/content/prepared_data")
else:
    DATA_ROOT = Path("data")
    OUTPUT_DIR = Path("prepared_data")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

damage_cols = [
    "Exposed nail",
    "Missing foot",
    "Missing front board",
    "White wood damage"
]

for split in ["train", "valid", "test"]:

    # Locate annotation CSV
    matches = [
        p for p in DATA_ROOT.rglob("_classes.csv")
        if p.parent.name == split
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one CSV for {split}, found {len(matches)}"
        )

    csv_path = matches[0]
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Validate labels
    label_cols = [c for c in df.columns if c != "filename"]

    for col in label_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if df[label_cols].isna().any().any():
        raise ValueError(f"Missing labels in {split}")

    if not df[label_cols].isin([0, 1]).all().all():
        raise ValueError(f"Unexpected label values in {split}")

    # Classification rules
    has_damage = df[damage_cols].eq(1).any(axis=1)
    has_good = df["Good"].eq(1)

    conflicts = has_good & has_damage

    keep = (has_damage | has_good) & ~conflicts

    clean = df.loc[keep].copy()

    clean["label"] = has_damage.loc[keep].astype(int)

    # Track original images and augmented copies
    clean["source_id"] = clean["filename"].str.replace(
        r"\.rf\.[^.]+(?=\.[^.]+$)",
        "",
        regex=True
    )

    # Portable path relative to dataset root
    clean["image_path"] = [
        f"{split}/{name}"
        for name in clean["filename"]
    ]

    clean = clean[
        ["image_path", "label", "source_id"]
    ]

    # Verify original images exist
    missing = [
        name for name in df.loc[keep, "filename"]
        if not (csv_path.parent / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images missing in {split}"
        )

    # Save cleaned annotation file
    clean.to_csv(
        OUTPUT_DIR / f"{split}.csv",
        index=False
    )

    print(f"\n{split.upper()}")
    print("Good:", (clean["label"] == 0).sum())
    print("Damaged:", (clean["label"] == 1).sum())
    print("Usable records:", len(clean))
    print("Distinct sources:", clean["source_id"].nunique())
    print("Excluded:", len(df) - len(clean))
    print("Conflicting:", conflicts.sum())

print("\nPrepared dataset saved to:", OUTPUT_DIR)


# Detect environment
if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
    OUTPUT_DIR = Path("/content/prepared_data")
else:
    DATA_ROOT = Path("data")
    OUTPUT_DIR = Path("prepared_data")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for split in ["train", "valid", "test"]:
    data = pd.read_csv(OUTPUT_DIR / f"{split}.csv")

    print(f"\n{split.upper()}")
    print(data.shape)
    print(data["label"].value_counts())
    print("Unique sources:", data["source_id"].nunique())