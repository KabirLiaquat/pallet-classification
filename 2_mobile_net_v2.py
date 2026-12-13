import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import time
from prepare_tf_dataset import train_ds, val_ds

tf.keras.utils.set_random_seed(100)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

inputs = tf.keras.Input(shape=(128, 128, 3))

# Existing dataset uses pixel values in [0, 1]
# MobileNetV2 expects values in [-1, 1]
x = layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(64, activation="relu")(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

mobile_model = tf.keras.Model(inputs, outputs)

mobile_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

mobile_model.summary()


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

mobile_history = mobile_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stopping],
    verbose=1
)

mobile_training_time = time.perf_counter() - start_time

print("Training time:", round(mobile_training_time, 2))
print("Epochs:", len(mobile_history.history["loss"]))

#validation evaluation

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

results = mobile_model.evaluate(
    val_ds,
    return_dict=True,
    verbose=0
)

y_true = np.concatenate([
    y.numpy().astype(int)
    for x, y in val_ds
])

y_prob = mobile_model.predict(
    val_ds,
    verbose=0
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

print("\nValidation results:", results)

print(classification_report(
    y_true,
    y_pred,
    target_names=["Good", "Damaged"],
    zero_division=0
))

print("Confusion matrix:")
print(confusion_matrix(y_true, y_pred))

print(
    "Damaged F1:",
    round(f1_score(y_true, y_pred), 4)
)

from pathlib import Path

Path("models").mkdir(exist_ok=True)

mobile_model.save("models/mobilenetv2_frozen.keras")