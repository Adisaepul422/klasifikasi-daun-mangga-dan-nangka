"""
train_model.py
================================================================
Penerapan Transfer Learning Xception untuk Klasifikasi Daun
Mangga (Mango) dan Nangka (Jackfruit) Berbasis Web Menggunakan Flask

Script ini melakukan:
1. Load dataset dari folder dataset/train/{mango,jackfruit}
2. Preprocessing gambar (resize 299x299, normalisasi khusus Xception)
3. Augmentasi data (karena dataset kecil, hanya 100 gambar)
4. Split data 80% train, 20% validation
5. Transfer Learning dengan Xception (imagenet, include_top=False)
6. Menambahkan custom head: GAP -> Dense(128) -> Dropout(0.5) -> Dense(2, softmax)
7. Training model, menghitung class_weight (untuk jaga-jaga jika imbalance)
8. Menyimpan model ke model_xception_mango_jackfruit.h5
9. Menampilkan & menyimpan grafik accuracy dan loss
================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

# ------------------------------------------------------------------
# 1. KONFIGURASI
# ------------------------------------------------------------------
DATASET_DIR = os.path.join("dataset", "train")   # dataset/train/mango, dataset/train/jackfruit
IMG_SIZE = (299, 299)          # ukuran wajib untuk Xception
BATCH_SIZE = 8                 # kecil karena dataset hanya 100 gambar
EPOCHS = 20
VALIDATION_SPLIT = 0.2         # 80% train, 20% validation
MODEL_SAVE_PATH = "model_xception_mango_jackfruit.h5"
HISTORY_PLOT_PATH = "training_history.png"
CLASS_NAMES = sorted(os.listdir(DATASET_DIR))  # otomatis: ['jackfruit', 'mango'] (alfabetis)

print("=" * 60)
print("Kelas terdeteksi (urutan index sesuai alfabetis Keras):")
print(CLASS_NAMES)
print("=" * 60)

# ------------------------------------------------------------------
# 2. IMAGE DATA GENERATOR (augmentasi + preprocessing + split 80/20)
# ------------------------------------------------------------------
# Augmentasi cukup agresif karena data sangat kecil (100 gambar total)
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,   # normalisasi khusus Xception (-1..1)
    rotation_range=30,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest",
    validation_split=VALIDATION_SPLIT           # 80% train, 20% validation
)

# Untuk data validasi kita TIDAK melakukan augmentasi berat,
# cukup preprocessing saja agar evaluasi lebih adil/objektif.
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=VALIDATION_SPLIT
)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=42
)

val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=42
)

print("\nMapping kelas -> index:", train_generator.class_indices)
print("Jumlah data training  :", train_generator.samples)
print("Jumlah data validation:", val_generator.samples)

# ------------------------------------------------------------------
# 3. HITUNG CLASS WEIGHT (antisipasi jika dataset tidak seimbang)
# ------------------------------------------------------------------
train_labels = train_generator.classes
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)
class_weight_dict = {i: w for i, w in enumerate(class_weights_array)}
print("\nClass weight yang digunakan (menangani imbalance):", class_weight_dict)

# ------------------------------------------------------------------
# 4. BANGUN MODEL: TRANSFER LEARNING XCEPTION
# ------------------------------------------------------------------
base_model = Xception(
    weights="imagenet",
    include_top=False,
    input_shape=(299, 299, 3)
)

# Bekukan (freeze) seluruh layer base model -> hanya melatih head baru.
# Ini penting karena dataset sangat kecil (100 gambar) sehingga rawan overfitting
# jika seluruh backbone Xception ikut dilatih (fine-tuning penuh).
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(2, activation="softmax")(x)   # 2 kelas: mango & jackfruit

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------------------------------------------
# 5. CALLBACKS
# ------------------------------------------------------------------
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# ------------------------------------------------------------------
# 6. TRAINING
# ------------------------------------------------------------------
steps_per_epoch = max(1, train_generator.samples // BATCH_SIZE)
validation_steps = max(1, val_generator.samples // BATCH_SIZE)

history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_generator,
    validation_steps=validation_steps,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)

# ------------------------------------------------------------------
# 7. SIMPAN MODEL FINAL (jaga-jaga, walau ModelCheckpoint sudah menyimpan best model)
# ------------------------------------------------------------------
model.save(MODEL_SAVE_PATH)
print(f"\nModel berhasil disimpan ke: {MODEL_SAVE_PATH}")

# ------------------------------------------------------------------
# 8. VISUALISASI ACCURACY & LOSS
# ------------------------------------------------------------------
def plot_history(hist):
    acc = hist.history.get("accuracy", [])
    val_acc = hist.history.get("val_accuracy", [])
    loss = hist.history.get("loss", [])
    val_loss = hist.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    # Grafik Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, "o-", label="Training Accuracy")
    plt.plot(epochs_range, val_acc, "o-", label="Validation Accuracy")
    plt.title("Grafik Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    # Grafik Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, "o-", label="Training Loss")
    plt.plot(epochs_range, val_loss, "o-", label="Validation Loss")
    plt.title("Grafik Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(HISTORY_PLOT_PATH, dpi=150)
    print(f"Grafik training disimpan ke: {HISTORY_PLOT_PATH}")
    plt.show()


plot_history(history)

# ------------------------------------------------------------------
# 9. EVALUASI SINGKAT DI DATA VALIDASI
# ------------------------------------------------------------------
val_loss_final, val_acc_final = model.evaluate(val_generator, verbose=0)
print("\n" + "=" * 60)
print(f"Hasil Akhir Validasi -> Loss: {val_loss_final:.4f} | Accuracy: {val_acc_final:.4f}")
print("=" * 60)

# Simpan mapping kelas agar app.py bisa menggunakan urutan label yang benar
import json
with open("class_indices.json", "w") as f:
    json.dump(train_generator.class_indices, f)
print("Mapping kelas disimpan ke class_indices.json")
