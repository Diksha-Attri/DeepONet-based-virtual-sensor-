#!/usr/bin/env python3
"""
============================================================
DeepONet-Based Virtual Sensor for NASA C-MAPSS FD001
Author: Diksha Attri
Project: Virtual Sensor Generation (for sensor s9)
============================================================
This script reconstructs sensor s9 using other available sensors
from preprocessed data. It outputs a virtual sensor that you can
later plug into your RUL model.
============================================================
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# CONFIGURATION
# -----------------------------
DATA_PATH = "D:/virtual sensor/transformer/FD001_proc/"
OUTPUT_PATH = "deeponet_outputs/"
TARGET_SENSOR_INDEX = 8                     # 0-based index for s9
os.makedirs(OUTPUT_PATH, exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
print("📂 Loading preprocessed arrays…")
X_train = np.load(os.path.join(DATA_PATH, "X_train.npy"))
X_val   = np.load(os.path.join(DATA_PATH, "X_val.npy"))
X_test  = np.load(os.path.join(DATA_PATH, "X_test.npy"))

print(f"Loaded shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

# -----------------------------
# SELECT TARGET SENSOR (s9)
# -----------------------------
print("🎯 Selecting sensor s9 as target for reconstruction…")
y_train = X_train[:, :, TARGET_SENSOR_INDEX]
y_val   = X_val[:,   :, TARGET_SENSOR_INDEX]
y_test  = X_test[:,  :, TARGET_SENSOR_INDEX]

# Remove target sensor from branch inputs
X_train = np.delete(X_train, TARGET_SENSOR_INDEX, axis=2)
X_val   = np.delete(X_val,   TARGET_SENSOR_INDEX, axis=2)
X_test  = np.delete(X_test,   TARGET_SENSOR_INDEX, axis=2)

# Average target sensor over time window (for stability)
y_train = y_train.mean(axis=1, keepdims=True)
y_val   = y_val.mean(axis=1,   keepdims=True)
y_test  = y_test.mean(axis=1,  keepdims=True)

# Flatten remaining sensors as branch input
X_train = X_train.reshape(X_train.shape[0], -1)
X_val   = X_val.reshape(X_val.shape[0],     -1)
X_test  = X_test.reshape(X_test.shape[0],   -1)

# -----------------------------
# NORMALIZE TARGET SENSOR
# -----------------------------
y_mean = float(y_train.mean())
y_std  = float(y_train.std())
y_train_norm = (y_train - y_mean) / y_std
y_val_norm   = (y_val   - y_mean) / y_std
y_test_norm  = (y_test  - y_mean) / y_std

print(f"✅ Normalization done. y_mean={y_mean:.4f}, y_std={y_std:.4f}")

# -----------------------------
# TRUNK INPUT (TIME ENCODING)
# -----------------------------
def positional_encoding(t: np.ndarray) -> np.ndarray:
    """Generate sinusoidal positional encoding for normalized time index."""
    return np.concatenate([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)], axis=1)

def make_time_encoding(num_samples: int) -> np.ndarray:
    t = np.arange(num_samples).reshape(-1, 1) / num_samples
    return positional_encoding(t)

t_train = make_time_encoding(X_train.shape[0])
t_val   = make_time_encoding(X_val.shape[0])
t_test  = make_time_encoding(X_test.shape[0])

# -----------------------------
# BUILD DEEPONET MODEL
# -----------------------------
print("⚙️ Building DeepONet model…")

branch_input = layers.Input(shape=(X_train.shape[1],), name="Branch_Input")
b = layers.Dense(512, activation="relu", kernel_initializer="he_normal")(branch_input)
b = layers.BatchNormalization()(b)
b = layers.Dense(256, activation="relu", kernel_initializer="he_normal")(b)
b = layers.BatchNormalization()(b)
b = layers.Dense(128, activation="relu", kernel_initializer="he_normal")(b)
b = layers.Dense(64, activation="relu", name="Branch_Output")(b)

trunk_input = layers.Input(shape=(t_train.shape[1],), name="Trunk_Input")
t = layers.Dense(128, activation="relu", kernel_initializer="he_normal")(trunk_input)
t = layers.BatchNormalization()(t)
t = layers.Dense(64, activation="relu", kernel_initializer="he_normal")(t)
t = layers.Dense(64, activation="relu", name="Trunk_Output")(t)

# Fusion (Dot product + concatenation)
dot_part   = layers.Dot(axes=1)([b, t])
combined   = layers.Concatenate()([dot_part, b, t])
output     = layers.Dense(1, activation="linear", name="Virtual_Sensor_s9")(combined)

deepONet = models.Model(inputs=[branch_input, trunk_input], outputs=output)
deepONet.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                loss="mse",
                metrics=[tf.keras.metrics.RootMeanSquaredError()])

deepONet.summary()

# -----------------------------
# CALLBACKS
# -----------------------------
callbacks_list = [
    callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1)
]

# -----------------------------
# TRAINING
# -----------------------------
print("\n🚀 Training DeepONet for Virtual Sensor Reconstruction…\n")
history = deepONet.fit(
    [X_train, t_train], y_train_norm,
    validation_data=([X_val, t_val], y_val_norm),
    epochs=120,
    batch_size=128,
    callbacks=callbacks_list,
    verbose=1
)

# -----------------------------
# EVALUATION
# -----------------------------
print("\n🔍 Evaluating model on test data…")
y_pred_norm = deepONet.predict([X_test, t_test])
y_pred_denorm = y_pred_norm * y_std + y_mean
y_true_denorm = y_test  # already in original units

rmse = np.sqrt(np.mean((y_pred_denorm - y_true_denorm) ** 2))
print(f"✅ Virtual Sensor s9 Test RMSE: {rmse:.4f}")

# -----------------------------
# SAVE MODEL & OUTPUTS
# -----------------------------
np.save(os.path.join(OUTPUT_PATH, "virtual_sensor_s9.npy"), y_pred_denorm)
deepONet.save(os.path.join(OUTPUT_PATH, "DeepONet_s9.keras"))
print(f"💾 Model + reconstructed sensor saved in: {OUTPUT_PATH}")

# -----------------------------
# VISUALIZATION
# -----------------------------
# Plot original vs reconstructed sensor for first 300 samples
plt.figure(figsize=(10, 4))
plt.plot(y_true_denorm[:300], label="Original s9",    linewidth=2)
plt.plot(y_pred_denorm[:300], label="Reconstructed s9", linewidth=2, alpha=0.8)
plt.title("Virtual Sensor Reconstruction for s9 (FD001)")
plt.xlabel("Sample Index")
plt.ylabel("Sensor Reading")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "DeepONet_s9_comparison.jpg"), dpi=300)
plt.show()

# Plot training & validation loss over epochs
plt.figure(figsize=(8,6))
plt.plot(history.history['loss'],      label='Train Loss (MSE)')
plt.plot(history.history['val_loss'],  label='Val   Loss (MSE)')
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, "TrainingValLoss_curve.jpg"), dpi=300)
plt.show()

print("\n📊 Figures saved: DeepONet_s9_comparison.jpg & TrainingValLoss_curve.jpg")
print("🎯 Virtual sensor generation complete.")
