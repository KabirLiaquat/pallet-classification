from prepare_tf_dataset import train_ds, val_ds

import tensorflow as tf
import numpy as np
import time
from pathlib import Path

model_path = Path("models/mobilenetv2_dropout03.keras")

model_e5 = tf.keras.models.load_model(
    model_path,
    compile=False
)

model_e5.summary()


# Find MobileNetV2 inside the model
backbone = next(
    layer for layer in model_e5.layers
    if isinstance(layer, tf.keras.Model)
    and "mobilenetv2" in layer.name.lower()
)

# Enable fine-tuning
backbone.trainable = True

# Freeze most of the pretrained network
for layer in backbone.layers[:-20]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in backbone.layers[-20:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print(
    "Trainable backbone layers:",
    sum(layer.trainable for layer in backbone.layers)
)

model_e5.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

history_e5 = model_e5.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=[early_stopping],
    verbose=1
)

fine_tuning_time = time.perf_counter() - start_time

print("Fine-tuning time:", round(fine_tuning_time, 2))
print("Epochs trained:", len(history_e5.history["loss"]))
print(
    "Best fine-tuning epoch:",
    np.argmin(history_e5.history["val_loss"]) + 1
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

y_prob = model_e5.predict(
    val_ds, verbose=0
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

print("\nExperiment 5 Results")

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

model_e5.save("models/mobilenetv2_finetuned.keras")