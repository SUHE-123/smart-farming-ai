import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import gdown

# ===============================
# KONFIGURASI
# ===============================
IMG_SIZE = (224, 224)
MODEL_PATH = "plant_disease_cnn.keras"

# GANTI DENGAN FILE ID ANDA
GDRIVE_FILE_ID = "ISI_DENGAN_FILE_ID_ANDA"
GDRIVE_URL = f"https://drive.google.com/uc?id=1F4PseaDUVdBRRWHLt9WShzMPIEYUqmv9"

CLASS_NAMES = [
    "Potato_Late_blight",
    "Potato_healthy",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_healthy"
]

DISEASE_INFO = {
    "Potato_Late_blight": {
        "description": "Penyakit jamur serius pada kentang yang menyebabkan bercak gelap dan pembusukan daun.",
        "solution": "Gunakan fungisida, kurangi kelembaban, dan buang daun terinfeksi."
    },
    "Potato_healthy": {
        "description": "Daun kentang dalam kondisi sehat tanpa gejala penyakit.",
        "solution": "Pertahankan perawatan rutin dan pemupukan seimbang."
    },
    "Tomato_Early_blight": {
        "description": "Penyakit jamur awal pada tomat dengan bercak coklat melingkar.",
        "solution": "Gunakan fungisida dan lakukan rotasi tanaman."
    },
    "Tomato_Late_blight": {
        "description": "Penyakit serius pada tomat yang menyebabkan daun cepat menghitam.",
        "solution": "Segera semprot fungisida dan isolasi tanaman yang terinfeksi."
    },
    "Tomato_healthy": {
        "description": "Daun tomat sehat tanpa tanda penyakit.",
        "solution": "Lanjutkan perawatan normal dan monitoring rutin."
    }
}

# ===============================
# DOWNLOAD MODEL (JIKA BELUM ADA)
# ===============================
def download_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("📥 Mengunduh model AI..."):
            gdown.download(GDRIVE_URL, MODEL_PATH, quiet=False)

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    download_model()
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ===============================
# UI APLIKASI
# ===============================
st.set_page_config(
    page_title="Smart Farming AI",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Smart Farming - ANF NEURA PlantVillage")
st.write("**AI-Driven Smart Farming Platform**")
st.write("Upload foto daun tomat atau kentang untuk mengetahui kondisi tanaman.")

uploaded_file = st.file_uploader(
    "📤 Upload gambar daun (JPG / PNG)",
    type=["jpg", "jpeg", "png"]
)

# ===============================
# PREPROCESS & PREDIKSI
# ===============================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="📷 Gambar yang diupload", width=350)

    img = image.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if st.button("🔍 Prediksi"):
        with st.spinner("🧠 Model sedang menganalisis gambar..."):
            prediction = model.predict(img_array)
            predicted_index = np.argmax(prediction)
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = prediction[0][predicted_index] * 100

        st.subheader("🧠 Hasil Prediksi")
        st.write(f"**Prediksi Penyakit:** {predicted_class}")
        st.write(f"**Confidence:** {confidence:.2f}%")
        st.progress(int(confidence))

        if confidence >= 80:
            st.success("🟢 Tingkat keyakinan model: TINGGI")
        elif confidence >= 50:
            st.warning("🟡 Tingkat keyakinan model: SEDANG")
        else:
            st.error("🔴 Tingkat keyakinan model: RENDAH (perlu verifikasi manual)")
            st.caption(
                "Confidence rendah dapat terjadi karena kualitas gambar, "
                "pencahayaan, atau kondisi daun di luar data latih."
            )

        info = DISEASE_INFO[predicted_class]

        st.markdown("### 🧪 Deskripsi Penyakit")
        st.write(info["description"])

        st.markdown("### 🌱 Saran Penanganan")
        st.write(info["solution"])
