import streamlit as st
import pandas as pd
import pickle
import datetime

st.set_page_config(page_title="Prediksi Harga AgroCare", layout="centered")

st.title("Analisis & Prediksi Harga Pangan")
st.write("Pantau tren harga asli dan estimasi harga 7 hari ke depan.")

# 1. MENU DROPDOWN UNTUK MEMILIH SAYURAN
pilihan_sayur = st.selectbox(
    "Pilih Komoditas Sayur/Pangan:",
    ("Bawang Merah", "Cabai Merah", "Telur")
)

# 2. LOAD DATASET HISTORIS
@st.cache_data
def load_historical_data():
    df = pd.read_csv('dataset_harga_pangan_harian1.csv')
    df['Tanggal'] = pd.to_datetime(df['Tanggal']) 
    return df

df_all = load_historical_data()

# 3. MAPPING KOLOM DAN MODEL
if pilihan_sayur == "Bawang Merah":
    kolom_harga = 'Harga_Bawang_Merah'
    model_file = 'model_bawang.pkl'
elif pilihan_sayur == "Cabai Merah":
    kolom_harga = 'Harga_Cabai_Merah'
    model_file = 'model_cabai.pkl'
else:
    kolom_harga = 'Harga_Telur'
    model_file = 'model_telur.pkl'

@st.cache_resource
def load_ml_model(nama_file):
    with open(nama_file, 'rb') as file:
        return pickle.load(file)

model = load_ml_model(model_file)

# 4. TETAPKAN TANGGAL ANALISIS OTOMATIS (Tanpa Input User)
# Program otomatis mencari tanggal paling baru di dalam dataset
tanggal_terakhir_dataset = df_all['Tanggal'].max().date()

# === FITUR FILTER RENTANG WAKTU ===
pilihan_rentang = st.radio(
    "Tampilkan riwayat harga:",
    ("10 Hari Grafik (Default)", "1 Bulan Terakhir", "1 Tahun Terakhir"),
    horizontal=True 
)

if pilihan_rentang == "10 Hari Grafik (Default)":
    hari_mundur = 2 
elif pilihan_rentang == "1 Bulan Terakhir":
    hari_mundur = 30
else:
    hari_mundur = 365

# --- PROSES 1: AMBIL DATA LAMPAU BERDASARKAN FILTER ---
tanggal_lampau_mulai = pd.to_datetime(tanggal_terakhir_dataset) - pd.Timedelta(days=hari_mundur)
df_lampau = df_all[(df_all['Tanggal'] >= tanggal_lampau_mulai) & (df_all['Tanggal'] <= pd.to_datetime(tanggal_terakhir_dataset))].copy()

df_lampau_filtered = df_lampau[['Tanggal', kolom_harga]].rename(columns={kolom_harga: 'Harga Asli (Rp)'})

# --- PROSES 2: GENERATE DATA PREDIKSI (Otomatis 7 Hari ke depan) ---
daftar_tanggal_pred = [tanggal_terakhir_dataset + datetime.timedelta(days=i) for i in range(1, 8)]
input_data_ml = pd.DataFrame({
    'Tahun': [t.year for t in daftar_tanggal_pred],
    'Bulan': [t.month for t in daftar_tanggal_pred],
    'Hari': [t.day for t in daftar_tanggal_pred]
})

hasil_prediksi = model.predict(input_data_ml)

df_prediksi = pd.DataFrame({
    'Tanggal': daftar_tanggal_pred,
    'Harga Prediksi (Rp)': hasil_prediksi
})
df_prediksi['Tanggal'] = pd.to_datetime(df_prediksi['Tanggal'])

# --- PROSES 3: GABUNGKAN DATA UNTUK GRAFIK ---
df_grafik_gabungan = pd.merge(df_lampau_filtered, df_prediksi, on='Tanggal', how='outer')

# Menyambungkan ujung grafik agar garisnya tidak putus
if not df_lampau_filtered.empty:
    harga_terakhir_asli = df_lampau_filtered.iloc[-1]['Harga Asli (Rp)']
    df_grafik_gabungan.loc[df_grafik_gabungan['Tanggal'] == pd.to_datetime(tanggal_terakhir_dataset), 'Harga Prediksi (Rp)'] = harga_terakhir_asli

df_grafik_gabungan.set_index('Tanggal', inplace=True)

# 5. TAMPILKAN INFORMASI DI HALAMAN WEB
st.subheader(f"Analisis Tren Pasar: {pilihan_sayur}")

if not df_lampau_filtered.empty:
    harga_hari_ini = df_lampau_filtered.iloc[-1]['Harga Asli (Rp)']
    st.metric(
        label=f"Harga Riil Terakhir ({tanggal_terakhir_dataset.strftime('%d-%m-%Y')})", 
        value=f"Rp {int(harga_hari_ini):,}"
    )

# Tampilkan Grafik Garis Gabungan (Warna selaras dengan tema AgroCare)
st.line_chart(
    df_grafik_gabungan,
    color=["#2E7D32", "#FF9800"] 
)