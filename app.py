"""
app.py
================================================================
Aplikasi Web Flask untuk Klasifikasi Daun Mangga vs Daun Nangka
menggunakan model Transfer Learning Xception yang sudah dilatih
(model_xception_mango_jackfruit.h5)
================================================================
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image
from werkzeug.utils import secure_filename
from PIL import Image

# ------------------------------------------------------------------
# KONFIGURASI APLIKASI
# ------------------------------------------------------------------
app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
IMG_SIZE = (299, 299)          # wajib untuk Xception
MODEL_PATH = "model_xception_mango_jackfruit.h5"
CLASS_INDICES_PATH = "class_indices.json"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # maksimal 5 MB

# ------------------------------------------------------------------
# LOAD MODEL (sekali saja saat server start)
# ------------------------------------------------------------------
print("Memuat model Xception, mohon tunggu...")
model = load_model(MODEL_PATH)
print("Model berhasil dimuat!")

# Mapping index -> nama kelas.
# Jika class_indices.json tersedia (dibuat oleh train_model.py), gunakan itu
# agar urutan label PASTI sesuai dengan urutan saat training.
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r") as f:
        class_indices = json.load(f)          # contoh: {"jackfruit": 0, "mango": 1}
    # balik menjadi index -> nama
    idx_to_class = {v: k for k, v in class_indices.items()}
else:
    # fallback default (urutan alfabetis default ImageDataGenerator)
    idx_to_class = {0: "jackfruit", 1: "mango"}

LABEL_DISPLAY = {
    "mango": "Daun Mangga (Mango)",
    "jackfruit": "Daun Nangka (Jackfruit)"
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(img_path):
    """
    Preprocessing gambar sesuai kebutuhan Xception:
    - resize ke 299x299
    - konversi ke array
    - normalisasi menggunakan preprocess_input bawaan Xception (skala -1..1)
    - tambah dimensi batch -> (1, 299, 299, 3)
    """
    img = keras_image.load_img(img_path, target_size=IMG_SIZE)
    img_array = keras_image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array


# ------------------------------------------------------------------
# ROUTES
# ------------------------------------------------------------------
@app.route("/")
def index():
    """Halaman utama: form upload gambar."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Menerima file gambar dari form upload,
    melakukan preprocessing dan prediksi menggunakan model Xception,
    lalu mengembalikan hasil dalam format JSON.
    """
    if "file" not in request.files:
        return jsonify({"success": False, "message": "Tidak ada file yang diupload."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"success": False, "message": "Nama file kosong."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "message": "Format file tidak didukung. Gunakan PNG, JPG, atau JPEG."
        }), 400

    try:
        # Simpan file yang diupload
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Validasi bahwa file benar-benar gambar yang valid
        with Image.open(filepath) as img_check:
            img_check.verify()

        # Preprocessing & prediksi
        processed_img = preprocess_image(filepath)
        predictions = model.predict(processed_img)[0]   # array probabilitas, misal [0.1, 0.9]

        predicted_idx = int(np.argmax(predictions))
        predicted_class = idx_to_class[predicted_idx]
        confidence = float(predictions[predicted_idx]) * 100

        # Susun probabilitas semua kelas untuk ditampilkan di UI (opsional)
        all_probs = {
            idx_to_class[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(predictions))
        }

        return jsonify({
            "success": True,
            "prediction": predicted_class,
            "prediction_label": LABEL_DISPLAY.get(predicted_class, predicted_class),
            "confidence": round(confidence, 2),
            "all_probabilities": all_probs,
            "image_url": "/" + filepath.replace("\\", "/")
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Terjadi kesalahan saat memproses gambar: {str(e)}"
        }), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
