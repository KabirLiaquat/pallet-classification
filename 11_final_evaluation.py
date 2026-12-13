
import sys
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Environment paths
if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
    PREPARED_DIR = Path("/content/prepared_data")
else:
    DATA_ROOT = Path("data")
    PREPARED_DIR = Path("prepared_data")

MODEL_PATH = Path("models/mobilenetv2_160.keras")

# Load selected checkpoint
model = tf.keras.models.load_model(MODEL_PATH)

assert model.input_shape[1:3] == (160, 160)

# Locate dataset root
train_csv = next(
    p for p in DATA_ROOT.rglob("_classes.csv")
    if p.parent.name == "train"
)

IMAGE_ROOT = train_csv.parent.parent

test_df = pd.read_csv(PREPARED_DIR / "test.csv")

image_paths = [
    str((IMAGE_ROOT / p).resolve())
    for p in test_df["image_path"]
]

if not all(Path(p).is_file() for p in image_paths):
    raise FileNotFoundError("Some test images are missing")

y_true = test_df["label"].to_numpy(dtype=int)

def load_test_image(path):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(
        img, channels=3, expand_animations=False
    )
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (160, 160))
    return tf.cast(img, tf.float32) / 255.0

test_ds_final = (
    tf.data.Dataset.from_tensor_slices(image_paths)
    .map(load_test_image,
         num_parallel_calls=tf.data.AUTOTUNE)
    .batch(32)
    .prefetch(tf.data.AUTOTUNE)
)

# Fixed threshold selected before test evaluation
threshold = 0.5

y_prob = model.predict(
    test_ds_final, verbose=0
).flatten()

y_pred = (y_prob >= threshold).astype(int)

print("FINAL TEST RESULTS")
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1:", f1_score(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(classification_report(
    y_true, y_pred,
    target_names=["Good", "Damaged"],
    zero_division=0
))

print("Missed damaged pallets:", cm[1, 0])
print("False damage alerts:", cm[0, 1])

# Save predictions for error analysis
Path("results").mkdir(exist_ok=True)

test_df["predicted_probability"] = y_prob
test_df["predicted_label"] = y_pred
test_df["correct"] = y_true == y_pred

test_df.to_csv(
    "results/final_test_predictions.csv",
    index=False
)

print("\nSaved final test predictions.")
