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
st.write("Masukkan data kesehatan untuk deteksi dini risiko diabetes")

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
    - Tinggi: > 0.7

    **Usia**
    - Risiko meningkat: > 40 tahun
    """)

# =========================
# KANAN: FORM INPUT & PREDIKSI
# =========================
with col_form:

    col1, col2, col3, col4 = st.columns(4)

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
    # TOMBOL PREDIKSI & RESET
    # =========================
    btn_col1, btn_col2 = st.columns([1, 4]) 

    with btn_col1:
        predict_btn = st.button('🔍 Prediksi Diabetes')
    
    with btn_col2:
        # Tombol reset sekarang akan memanggil fungsi rerun untuk membersihkan input dan hasil
        reset_btn = st.button('🔄 Reset Input & Hasil')

    # =========================
    # LOGIKA RESET
    # =========================
    if reset_btn:
        # Nilai default disesuaikan dengan batas bawah (min_value) masing-masing input
        default_values = {
            'preg': 0, 
            'gluc': 50, 
            'bp': 40, 
            'age': 10, 
            'ins': 0, 
            'bmi': 10.0, 
            'dpf': 0.0, 
            'skin': 0
        }
        
        # Mengembalikan setiap input ke nilai defaultnya
        for key, val in default_values.items():
            if key in st.session_state:
                st.session_state[key] = val
                
        st.rerun()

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

        # Mendapatkan probabilitas
        probability = model.predict_proba(input_data)
        prob_diabetes = probability[0][1] # Nilai antara 0 sampai 1

        # =========================
        # HASIL BERDASARKAN KATEGORI
        # =========================
        st.subheader("Hasil Analisis:")

        if prob_diabetes < 0.3:
            st.success('✅ **Risiko Rendah**')
            st.write("Berdasarkan data yang dimasukkan, indikasi diabetes saat ini rendah. Tetap jaga pola makan dan olahraga teratur.")
        
        elif 0.3 <= prob_diabetes <= 0.7:
            st.warning('⚠️ **Risiko Sedang**')
            st.write("Terdapat beberapa indikator yang perlu diperhatikan. Disarankan untuk mulai mengurangi konsumsi gula dan memantau kesehatan secara berkala.")
        
        else:
            st.error('🚨 **Risiko Tinggi**')
            st.write("Data menunjukkan kecenderungan risiko yang tinggi. Sangat disarankan untuk melakukan pemeriksaan medis lebih lanjut (Tes HbA1c atau GDS) ke dokter.")

        # =========================
        # CATATAN KESELAMATAN
        # =========================
        st.info("**Penting:** Ini adalah alat skrining awal berbasis kecerdasan buatan, bukan diagnosa medis resmi. Silakan berkonsultasi dengan tenaga medis profesional untuk hasil yang akurat.")
