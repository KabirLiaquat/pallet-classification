from prepare_tf_dataset import train_ds, val_ds


import tensorflow as tf
import numpy as np
import time
from pathlib import Path
from tensorflow.keras import layers

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(100)

# Verify we're using 128x128 images
print("Input shape:", next(iter(train_ds))[0].shape)

base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(128, 128, 3))

# Our dataset provides [0,1] pixel values.
# EfficientNetB0 expects [0,255] input.
x = layers.Rescaling(255.0)(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

model_e10 = tf.keras.Model(inputs, outputs)

model_e10.compile(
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

model_e10.summary()


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

history_e10 = model_e10.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stopping],
    verbose=1
)

training_time_e10 = time.perf_counter() - start_time

print("Training Time:", round(training_time_e10, 2))
print("Epochs Trained:", len(history_e10.history["loss"]))
print(
    "Best Epoch:",
    np.argmin(history_e10.history["val_loss"]) + 1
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

y_prob = model_e10.predict(
    val_ds, verbose=0
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

print("\nExperiment 10 Results")

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1:", f1_score(y_true, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nClassification Report")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Good", "Damaged"],
    zero_division=0
))



import pandas as pd

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

model_e10.save("models/efficientnetb0_e10.keras")

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

result = pd.DataFrame([{
    "experiment": "E10",
    "architecture": "EfficientNetB0",
    "image_size": 128,
    "dropout": 0.3,
    "learning_rate": 0.001,
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred),
    "recall": recall_score(y_true, y_pred),
    "f1": f1_score(y_true, y_pred),
    "false_positives": int(cm[0, 1]),
    "false_negatives": int(cm[1, 0]),
    "training_seconds": training_time_e10,
    "best_epoch": int(
        np.argmin(history_e10.history["val_loss"]) + 1
    )
}])

result.to_csv(
    "results/experiment_10.csv",
    index=False
)

print("Experiment 10 saved successfully!")

