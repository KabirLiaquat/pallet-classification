
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_160.keras"
IMAGE_DIR = BASE_DIR / "real_pallet_images"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

# Load our trained E9 model
model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
print("Model input shape:", model.input_shape)

# Same preprocessing used during training
IMG_SIZE = (160, 160)

def preprocess_image(image_path):
    image = tf.io.read_file(str(image_path))

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    # Resize to 160x160
    image = tf.image.resize(image, IMG_SIZE)

    # Convert pixels to [0,1]
    image = tf.cast(image, tf.float32) / 255.0

    return image

# Find photographs
image_paths = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

if not image_paths:
    raise ValueError("No images found in real_pallet_images")

results = []

fig, axes = plt.subplots(
    1,
    len(image_paths),
    figsize=(5 * len(image_paths), 5),
    squeeze=False
)

for i, image_path in enumerate(image_paths):

    image = preprocess_image(image_path)

    # Add batch dimension
    input_image = tf.expand_dims(image, axis=0)

    # Model prediction
    probability = float(
        model.predict(input_image, verbose=0)[0][0]
    )

    label = "Damaged" if probability >= 0.5 else "Good"

    print("\nImage:", image_path.name)
    print("Prediction:", label)
    print(f"Damage score: {probability * 100:.2f}%")

    results.append({
        "filename": image_path.name,
        "prediction": label,
        "damage_score": probability
    })

    # Display original photograph
    ax = axes[0, i]

    original = plt.imread(image_path)
    ax.imshow(original)

    ax.set_title(
        f"{image_path.name}\n"
        f"Prediction: {label}\n"
        f"Damage score: {probability * 100:.1f}%",
        fontsize=10
    )

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "real_pallet_predictions.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# Save prediction results
results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "real_pallet_predictions.csv",
    index=False
)

print("\nPrediction Summary")
print(results_df.to_string(index=False))
