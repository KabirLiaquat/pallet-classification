from prepare_tf_dataset import train_ds, val_ds

import tensorflow as tf
import numpy as np
import time

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(100)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(128, 128, 3))

x = tf.keras.layers.Rescaling(scale=2.0,offset=-1.0)(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dense(64, activation="relu")(x)
# E7: Higher dropout rate
x = tf.keras.layers.Dropout(0.5)(x)
outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

model_e7 = tf.keras.Model(inputs, outputs)

model_e7.compile(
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

model_e7.summary()


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

history_e7 = model_e7.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stopping],
    verbose=1
)

training_time_e7 = time.perf_counter() - start_time

print("Training Time:", round(training_time_e7, 2))
print("Epochs Trained:", len(history_e7.history["loss"]))
print(
    "Best Epoch:",
    np.argmin(history_e7.history["val_loss"]) + 1
)

y_true = np.concatenate([
    labels.numpy().astype(int)
    for _, labels in val_ds
])

y_prob = model_e7.predict(
    val_ds, verbose=0
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

print("\nExperiment 7 Results")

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

Path("models").mkdir(exist_ok=True)

model_e7.save(
    "models/mobilenetv2_dropout05.keras"
)