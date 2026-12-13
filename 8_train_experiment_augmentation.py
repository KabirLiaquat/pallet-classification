from prepare_tf_dataset import train_ds, val_ds


import tensorflow as tf
import numpy as np
import time

from tensorflow.keras import layers

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(100)

# Additional augmentation applied during training only
augmentation = tf.keras.Sequential([
    layers.RandomRotation(
        0.02,
        fill_mode="constant",
        fill_value=0.0
    ),
    layers.RandomTranslation(
        height_factor=0.03,
        width_factor=0.03,
        fill_mode="constant",
        fill_value=0.0
    ),
    layers.RandomZoom(
        height_factor=(-0.05, 0.05),
        width_factor=(-0.05, 0.05),
        fill_mode="constant",
        fill_value=0.0
    )
], name="augmentation")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(128, 128, 3))

# Augmentation is active during training
x = augmentation(inputs)

# Convert [0,1] inputs to MobileNetV2 range [-1,1]
x = layers.Rescaling(2.0, offset=-1.0)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

model_e8 = tf.keras.Model(inputs, outputs)

model_e8.compile(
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

model_e8.summary()



early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

start_time = time.perf_counter()

history_e8 = model_e8.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=[early_stopping],
    verbose=1
)

training_time_e8 = time.perf_counter() - start_time

print("Training Time:", round(training_time_e8, 2))
print("Epochs Trained:", len(history_e8.history["loss"]))
print(
    "Best Epoch:",
    np.argmin(history_e8.history["val_loss"]) + 1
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

y_prob = model_e8.predict(
    val_ds, verbose=0
).flatten()

y_pred = (y_prob >= 0.5).astype(int)

print("\nExperiment 8 Results")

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

model_e8.save(
    "models/mobilenetv2_augmentation.keras"
)