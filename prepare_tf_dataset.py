
import tensorflow as tf
import pandas as pd
from pathlib import Path
import sys
import matplotlib.pyplot as plt

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 100

# Detect environment
if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
    PREPARED_DIR = Path("/content/prepared_data")
else:
    DATA_ROOT = Path("data")
    PREPARED_DIR = Path("prepared_data")

# Find the actual dataset root (handles nested ZIP folders)
train_annotations = next(
    p for p in DATA_ROOT.rglob("_classes.csv")
    if p.parent.name == "train"
)

IMAGE_ROOT = train_annotations.parent.parent.resolve()

def create_dataset(split, shuffle=False):

    df = pd.read_csv(
        PREPARED_DIR / f"{split}.csv"
    )

    image_paths = [
        str(IMAGE_ROOT / path)
        for path in df["image_path"]
    ]

    labels = df["label"].astype("float32").to_numpy()

    # Verify all image paths
    missing = [
        p for p in image_paths
        if not Path(p).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images missing in {split}"
        )

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    def load_image(path, label):
        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image, IMG_SIZE
        )

        image = tf.cast(image, tf.float32) / 255.0

        return image, label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=SEED
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset("train", shuffle=True)
val_ds = create_dataset("valid")
test_ds = create_dataset("test")

print("TensorFlow datasets created successfully!")


#verify


for images, labels in train_ds.take(1):

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    print("Minimum pixel:", tf.reduce_min(images).numpy())
    print("Maximum pixel:", tf.reduce_max(images).numpy())


for images, labels in train_ds.take(1):

    plt.figure(figsize=(10, 7))

    for i in range(8):
        plt.subplot(2, 4, i + 1)

        plt.imshow(images[i].numpy())

        condition = (
            "Damaged" if labels[i].numpy() == 1
            else "Good"
        )

        plt.title(condition)
        plt.axis("off")

    plt.tight_layout()
    plt.show()