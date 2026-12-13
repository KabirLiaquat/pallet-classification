from prepare_tf_dataset import train_ds, val_ds


import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import time

# Reproducibility
tf.keras.utils.set_random_seed(100)

# Build baseline model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu",padding="same"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu",padding="same"),
    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),

    layers.Dense(64, activation="relu"),

    layers.Dense(1, activation="sigmoid")
])

model.summary()

# Compile model
model.compile(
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

#train model

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stopping],
    verbose=1
)

training_time = time.perf_counter() - start_time

print(f"Training time: {training_time:.2f} seconds")
print("Epochs trained:", len(history.history["loss"]))


plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"],
         label="Training Loss")

plt.plot(history.history["val_loss"],
         label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy")
plt.title("Baseline CNN Training")
plt.legend()
plt.grid(True)
plt.show()

results = model.evaluate(
    val_ds,
    return_dict=True,
    verbose=0
)

print("\nBaseline CNN Validation Results")

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")



from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Actual validation labels
y_true = np.concatenate([
    labels.numpy().astype(int)
    for _, labels in val_ds
])

# Predicted probabilities
y_prob = model.predict(
    val_ds, verbose=0
).flatten()

# Binary predictions
y_pred = (y_prob >= 0.5).astype(int)

print(classification_report(
    y_true,
    y_pred,
    target_names=["Good", "Damaged"],
    zero_division=0
))

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Good", "Damaged"]
).plot(cmap="Blues")

plt.title("Baseline CNN — Validation Confusion Matrix")
plt.show()


from pathlib import Path

Path("models").mkdir(exist_ok=True)

model.save("models/cnn_baseline.keras")