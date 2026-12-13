
import tensorflow as tf
import pandas as pd
import numpy as np
import time
import sys
from pathlib import Path

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(100)

IMG_SIZE = (160, 160)
BATCH_SIZE = 32

if "google.colab" in sys.modules:
    DATA_ROOT = Path("/content/pallet_dataset")
    PREPARED_DIR = Path("/content/prepared_data")
else:
    DATA_ROOT = Path("data")
    PREPARED_DIR = Path("prepared_data")

train_annotations = next(
    p for p in DATA_ROOT.rglob("_classes.csv")
    if p.parent.name == "train"
)

IMAGE_ROOT = train_annotations.parent.parent

def create_dataset_e9(split, shuffle=False):

    df = pd.read_csv(
        PREPARED_DIR / f"{split}.csv"
    )

    paths = [
        str(IMAGE_ROOT / p)
        for p in df["image_path"]
    ]

    labels = df["label"].astype("float32").to_numpy()

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    def preprocess(path, label):
        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32) / 255.0

        return image, label

    ds = ds.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if shuffle:
        ds = ds.shuffle(
            len(df), seed=100
        )

    return ds.batch(BATCH_SIZE).prefetch(
        tf.data.AUTOTUNE
    )

train_ds_e9 = create_dataset_e9("train", shuffle=True)
val_ds_e9 = create_dataset_e9("valid")

for images, labels in train_ds_e9.take(1):
    print("Image shape:", images.shape)



from tensorflow.keras import layers

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(160, 160, 3))

x = layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

model_e9 = tf.keras.Model(inputs, outputs)

model_e9.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model_e9.summary()


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

history_e9 = model_e9.fit(
    train_ds_e9,
    validation_data=val_ds_e9,
    epochs=30,
    callbacks=[early_stopping],
    verbose=1
)

training_time_e9 = time.perf_counter() - start_time

print("Training Time:", round(training_time_e9, 2))
print("Epochs Trained:", len(history_e9.history["loss"]))
print(
    "Best Epoch:",
    np.argmin(history_e9.history["val_loss"]) + 1
)


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

y_true = np.concatenate([
    labels.numpy().astype(int)
    for _, labels in val_ds_e9
])

y_prob = model_e9.predict(
    val_ds_e9, verbose=0
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

print("\nExperiment 9 Results")

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1:", f1_score(y_true, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Good", "Damaged"],
    zero_division=0
))


from pathlib import Path

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

model_e9.save("models/mobilenetv2_160.keras")

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

experiment_result = pd.DataFrame([{
    "experiment": "E9",
    "model": "MobileNetV2",
    "image_size": 160,
    "dropout": 0.3,
    "learning_rate": 0.001,
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred),
    "recall": recall_score(y_true, y_pred),
    "f1": f1_score(y_true, y_pred),
    "false_positives": int(cm[0, 1]),
    "false_negatives": int(cm[1, 0]),
    "training_seconds": training_time_e9,
    "best_epoch": np.argmin(
        history_e9.history["val_loss"]
    ) + 1
}])

experiment_result.to_csv(
    "results/experiment_9.csv",
    index=False
)

print("Model and results saved.")
