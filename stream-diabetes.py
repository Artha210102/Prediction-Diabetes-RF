import pickle
import streamlit as st
import pandas as pd

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open('diabetes_model (2).sav', 'rb'))

# =========================
# TITLE
# =========================
st.title('🩺 Prediksi Diabetes')
st.write("Masukkan data kesehatan untuk memprediksi kemungkinan diabetes")

# =========================
# SESSION STATE (UNTUK RESET)
# =========================
if "input_data" not in st.session_state:
    st.session_state.input_data = {
        "Pregnancies": 0,
        "Glucose": 100,
        "BloodPressure": 70,
        "SkinThickness": 20,
        "Insulin": 80,
        "BMI": 22.0,
        "DiabetesPedigreeFunction": 0.2,
        "Age": 25
    }

# =========================
# LAYOUT
# =========================
col_left, col_right = st.columns([1, 2])

# =========================
# SIDEBAR INFO (KIRI)
# =========================
with col_left:
    st.info("""
    📊 **Panduan Input Nilai Normal**

    **Glukosa**
    - Normal: 70 - 140
    - Tinggi: > 140

    **Tekanan Darah**
    - Normal: 60 - 80 mmHg

    **BMI**
    - Normal: 18.5 - 24.9
    - Overweight: > 25

    **Insulin**
    - Normal: 16 - 166

    **Ketebalan Kulit**
    - Normal: 10 - 50 mm

    **Riwayat Diabetes**
    - Rendah: 0.0 - 0.3
    - Sedang: 0.3 - 0.7
    - Tinggi: > 0.7

    **Usia**
    - Risiko meningkat: > 40 tahun
    """)

# =========================
# INPUT FORM (KANAN)
# =========================
with col_right:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        Pregnancies = st.number_input(
            'Kehamilan', 0, 15, value=st.session_state.input_data["Pregnancies"]
        )
    with col2:
        Glucose = st.number_input(
            'Glukosa', 50, 400, value=st.session_state.input_data["Glucose"]
        )
    with col3:
        BloodPressure = st.number_input(
            'Tekanan Darah', 40, 200, value=st.session_state.input_data["BloodPressure"]
        )
    with col4:
        Age = st.number_input(
            'Usia', 10, 100, value=st.session_state.input_data["Age"]
        )

    col5, col6, col7, col8 = st.columns(4)

    with col5:
        Insulin = st.number_input(
            'Insulin', 0, 1000, value=st.session_state.input_data["Insulin"]
        )
    with col6:
        BMI = st.number_input(
            'BMI', 10.0, 60.0, value=st.session_state.input_data["BMI"]
        )
    with col7:
        DiabetesPedigreeFunction = st.number_input(
            'Riwayat Diabetes', 0.0, 2.5,
            value=st.session_state.input_data["DiabetesPedigreeFunction"]
        )
    with col8:
        SkinThickness = st.number_input(
            'Ketebalan Kulit', 0, 100,
            value=st.session_state.input_data["SkinThickness"]
        )

    # =========================
    # BUTTON (DI BAWAH INPUT)
    # =========================
    col_btn1, col_btn2 = st.columns(2)

    with col_btn1:
        predict_btn = st.button('🔍 Prediksi Diabetes')

    with col_btn2:
        reset_btn = st.button('🔄 Reset Input')

# =========================
# RESET LOGIC
# =========================
if reset_btn:
    st.session_state.input_data = {
        "Pregnancies": 0,
        "Glucose": 100,
        "BloodPressure": 70,
        "SkinThickness": 20,
        "Insulin": 80,
        "BMI": 22.0,
        "DiabetesPedigreeFunction": 0.2,
        "Age": 25
    }
    st.rerun()

# =========================
# PREDIKSI
# =========================
if predict_btn:
    input_data = pd.DataFrame(
        [[Pregnancies, Glucose, BloodPressure, SkinThickness,
          Insulin, BMI, DiabetesPedigreeFunction, Age]],
        columns=[
            'Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age'
        ]
    )

    prediction = model.predict(input_data)

    st.write("---")

    if prediction[0] == 1:
        st.error('⚠️ Pasien berisiko Diabetes')
    else:
        st.success('✅ Pasien tidak berisiko Diabetes')

    st.info("Catatan: Ini hanya prediksi berbasis machine learning, bukan diagnosis medis.")
