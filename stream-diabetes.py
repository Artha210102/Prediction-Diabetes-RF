import pickle
import streamlit as st
import pandas as pd

# =========================
# LOAD MODEL
# =========================
model = pickle.load(open('diabetes_model (2).sav', 'rb'))

# =========================
# HEADER
# =========================
st.set_page_config(page_title="Prediksi Diabetes", layout="wide")

st.title('🩺 Prediksi Diabetes')
st.write("Masukkan data kesehatan untuk memprediksi kemungkinan diabetes")

st.markdown("---")

# =========================
# LAYOUT: INFO + FORM
# =========================
col_info, col_form = st.columns([1, 2])

# =========================
# KIRI: INFO RANGE
# =========================
with col_info:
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
# KANAN: FORM INPUT & PREDIKSI
# =========================
with col_form:

    col1, col2, col3, col4 = st.columns(4)

    # Menambahkan parameter 'key' pada setiap input agar bisa di-reset
    with col1:
        Pregnancies = st.number_input('Kehamilan', 0, 15, key='preg')
        st.caption("Jumlah kehamilan")

    with col2:
        Glucose = st.number_input('Glukosa', 50, 400, key='gluc')
        st.caption("Normal: 70 - 140")

    with col3:
        BloodPressure = st.number_input('Tekanan Darah', 40, 200, key='bp')
        st.caption("Normal: 60 - 80 mmHg")

    with col4:
        Age = st.number_input('Usia', 10, 100, key='age')
        st.caption("Risiko meningkat > 40")

    col5, col6, col7, col8 = st.columns(4)

    with col5:
        Insulin = st.number_input('Insulin', 0, 1000, key='ins')
        st.caption("Normal: 16 - 166")

    with col6:
        BMI = st.number_input('BMI', 10.0, 60.0, key='bmi')
        st.caption("Normal: 18.5 - 24.9")

    with col7:
        DiabetesPedigreeFunction = st.number_input('Riwayat Diabetes', 0.0, 2.5, key='dpf')
        st.caption("0.0 rendah | >0.7 tinggi")

    with col8:
        SkinThickness = st.number_input('Ketebalan Kulit', 0, 100, key='skin')
        st.caption("Normal: 10 - 50 mm")

    st.write("") 
    st.markdown("---") 

    # =========================
    # TOMBOL PREDIKSI & RESET BERDAMPINGAN
    # =========================
    btn_col1, btn_col2 = st.columns([1, 4]) # Rasio kolom disesuaikan agar rapi

    with btn_col1:
        predict_btn = st.button('🔍 Prediksi Diabetes')
    
    with btn_col2:
        reset_btn = st.button('🔄 Reset')

    # =========================
    # LOGIKA RESET
    # =========================
    if reset_btn:
        # Menghapus semua nilai input dari session state berdasarkan key
        for key in ['preg', 'gluc', 'bp', 'age', 'ins', 'bmi', 'dpf', 'skin']:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun() # Refresh halaman untuk menerapkan reset secara visual

    # =========================
    # LOGIKA PREDIKSI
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
        probability = model.predict_proba(input_data)

        prob_diabetes = probability[0][1] * 100

        # =========================
        # HASIL
        # =========================
        if prediction[0] == 1:
            st.error(f'⚠️ Pasien berisiko Diabetes ({prob_diabetes:.2f}%)')
        else:
            st.success(f'✅ Pasien tidak berisiko Diabetes ({100 - prob_diabetes:.2f}%)')

        # Progress bar visual
        st.progress(int(prob_diabetes))

        # =========================
        # CATATAN
        # =========================
        st.info("Catatan: Ini hanya prediksi berbasis machine learning, bukan diagnosis medis.")
