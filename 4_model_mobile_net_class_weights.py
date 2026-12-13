from prepare_tf_dataset import train_ds, val_ds

import pandas as pd
from pathlib import Path
import sys

if "google.colab" in sys.modules:
    PREPARED_DIR = Path("/content/prepared_data")
else:
    PREPARED_DIR = Path("prepared_data")

train_df = pd.read_csv(PREPARED_DIR / "train.csv")

counts = train_df["label"].value_counts()
total = len(train_df)

weight_good = total / (2 * counts[0])
weight_damaged = total / (2 * counts[1])

print("Good weight:", round(weight_good, 4))
print("Damaged weight:", round(weight_damaged, 4))

import tensorflow as tf

def add_sample_weights(images, labels):
    weights = tf.where(
        tf.equal(labels, 0.0),
        tf.cast(weight_good, tf.float32),
        tf.cast(weight_damaged, tf.float32)
    )

    return images, labels, weights

weighted_train_ds = train_ds.map(
    add_sample_weights,
    num_parallel_calls=tf.data.AUTOTUNE
)

import time
import numpy as np

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(100)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(128, 128, 3))

x = tf.keras.layers.Rescaling(2.0, offset=-1.0)(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(64, activation="relu")(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

model_e4 = tf.keras.Model(inputs, outputs)

model_e4.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

history_e4 = model_e4.fit(
    weighted_train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stopping],
    verbose=1
)

training_time_e4 = time.perf_counter() - start_time

print("Training Time:", round(training_time_e4, 2))
print("Epochs Trained:", len(history_e4.history["loss"]))
print(
    "Best Epoch:",
    np.argmin(history_e4.history["val_loss"]) + 1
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
    y.numpy().astype(int)
    for _, y in val_ds
])

y_prob = model_e4.predict(
    val_ds, verbose=0
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

print("\nExperiment 4 Results")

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