import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import altair as alt

pd.read_csv("student-por.csv", sep=";")

# Membaca dataset
df = pd.read_csv("student-por.csv", sep=";")

# ==================================
# 2.1 DASAR STREAMLIT
# ==================================
st.title("Aplikasi Machine Learning Student Performance")
st.write("Hello World!")
st.write("Dataset berisi", len(df), "siswa dan", df.shape[1], "kolom.")

# ==================================
# 2.2 ELEMEN TEKS
# ==================================
st.divider()
st.header("Student Performance Dataset")
st.subheader("Pengenalan Dataset")
st.markdown("Dataset berisi nilai siswa dengan kolom :blue[G1], :green[G2], dan :red[G3] ✏️")
st.markdown("Kolom *G3* adalah nilai akhir, sedangkan *G1* dan *G2* adalah nilai periode pertama dan kedua.")
st.markdown(r"Rata-rata nilai tiap siswa: $$\frac{G1 + G2 + G3}{3}$$")
st.text("Dataset ini memiliki 649 data dan 33 kolom.")
st.caption("Sumber data: UCI Machine Learning Repository")
st.code("df = pd.read_csv('student-por.csv', sep=';')", language="python")
st.latex(r"X = [x_1, x_2, x_3, ..., x_{32}]")

# ==================================
# 2.3 MENAMPILKAN DATA
# ==================================
st.divider()
st.header("Menampilkan Dataset")
st.dataframe(df.head(10))

st.subheader("Tampilan Tabel Sederhana")
st.table(df[["school", "sex", "age", "G1", "G2", "G3"]].head())

st.subheader("Informasi Jumlah Data")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Siswa", len(df))
c2.metric("Rata-rata G3", round(df["G3"].mean(), 2))
c3.metric("Rata-rata Absen", round(df["absences"].mean(), 2))

st.subheader("Distribusi Sekolah")
jumlah = df["school"].value_counts()
st.json({"GP": int(jumlah.get("GP", 0)), "MS": int(jumlah.get("MS", 0))})

# ==================================
# 2.4 GRAFIK
# ==================================
st.divider()
st.header("Visualisasi Data")
nilai = df[["G1", "G2", "G3"]].head(50)

st.subheader("1. Grafik Garis")
st.line_chart(nilai)

st.subheader("2. Grafik Area")
st.area_chart(nilai)

st.subheader("3. Grafik Batang")
st.bar_chart(jumlah)

st.subheader("4. Grafik Matplotlib")
fig, ax = plt.subplots()
ax.hist(df["G3"], bins=20)
ax.set_title("Distribusi Nilai G3")
ax.set_xlabel("Nilai G3")
ax.set_ylabel("Jumlah Siswa")
st.pyplot(fig)
plt.close(fig)

data_altair = df.groupby("school")["G3"].mean().reset_index()

st.subheader("5. Grafik Altair")
chart = alt.Chart(data_altair).mark_bar().encode(x="school", y="G3", color="school")
st.altair_chart(chart, use_container_width=True)

st.subheader("6. Grafik Vega-Lite")
st.vega_lite_chart(
    data_altair,
    {"mark": "bar",
     "encoding": {"x": {"field": "school", "type": "nominal"},
                  "y": {"field": "G3", "type": "quantitative"}}},
    use_container_width=True)

st.subheader("7. Grafik Plotly")
fig_plotly = px.scatter(df, x="G2", y="G3", color="school", title="Hubungan G2 dan G3")
st.plotly_chart(fig_plotly, use_container_width=True)

# ==================================
# 2.5 INPUT PENGGUNA
# ==================================
st.divider()
st.header("Input Pengguna")

st.subheader("1. Button")
if st.button("Tampilkan Pesan"):
    st.success("Halo! Aplikasi berhasil dijalankan.")

st.subheader("2. Data Editor")
st.data_editor(df.head(5), num_rows="dynamic", use_container_width=True)

st.subheader("3. Download Button")
csv = df.to_csv(index=False).encode("utf-8")
st.download_button("Download Dataset", csv, file_name="data.csv", mime="text/csv")

st.subheader("4. Checkbox")
if st.checkbox("Tampilkan 5 data pertama"):
    st.dataframe(df.head())

st.subheader("5. Radio dan Selectbox")
sekolah = st.radio("Pilih sekolah:", ["GP", "MS"])
st.write("Sekolah dipilih:", sekolah)
jk = st.selectbox("Pilih jenis kelamin:", ["F", "M"])
st.write("Kamu memilih:", jk)

st.subheader("6. Multiselect")
pilihan_kolom = st.multiselect("Pilih kolom dataset:", df.columns.tolist(),
                               default=["school", "sex", "G3"])
if pilihan_kolom:
    st.dataframe(df[pilihan_kolom].head(10))

st.subheader("7. Slider")
jumlah_data = st.slider("Jumlah data yang ditampilkan:", 5, 100, 10, step=5)
st.dataframe(df.head(jumlah_data))

st.subheader("8. Select Slider")
batas = st.select_slider("Pilih rentang nilai G3:", options=[0, 5, 10, 15, 20], value=(5, 15))
data_g3 = df[df["G3"].between(batas[0], batas[1])]
st.write("Jumlah data sesuai rentang:", len(data_g3))
st.dataframe(data_g3.head())

st.subheader("9. Text Input")
nama = st.text_input("Masukkan nama pengguna:")
if nama:
    st.write("Selamat datang,", nama)

st.subheader("10. Number Input")
absen = st.number_input("Masukkan jumlah absen:", min_value=0, max_value=100, value=5)
st.write("Absen yang dipilih:", absen)

st.subheader("11. Text Area")
catatan = st.text_area("Masukkan catatan:")
if catatan:
    st.write("Catatan:", catatan)

st.subheader("12. Date dan Time Input")
tanggal = st.date_input("Pilih tanggal ujian:")
st.write("Tanggal:", tanggal)
jam = st.time_input("Pilih jam ujian:")
st.write("Jam:", jam)

st.subheader("13. File Uploader")
file_upload = st.file_uploader("Unggah file CSV:", type=["csv"], key="upload_csv")
if file_upload is not None:
    st.dataframe(pd.read_csv(file_upload, sep=";").head())

st.subheader("14. Camera Input")
foto = st.camera_input("Ambil foto menggunakan kamera:")
if foto is not None:
    st.image(foto, caption="Foto berhasil diambil")

st.subheader("15. Color Picker")
warna = st.color_picker("Pilih warna:", "#00FFAA")
st.write("Warna yang dipilih:", warna)

# ==================================
# 2.6 MEDIA
# ==================================
st.divider()
st.header("2.6 Menampilkan Media")

st.subheader("1. Gambar")
gambar = st.file_uploader("Unggah gambar:", type=["png", "jpg", "jpeg"], key="gambar")
if gambar is not None:
    st.image(gambar, caption="Gambar yang diunggah")

st.subheader("2. Audio")
audio = st.file_uploader("Unggah audio:", type=["mp3", "wav"], key="audio")
if audio is not None:
    st.audio(audio)

st.subheader("3. Video")
video = st.file_uploader("Unggah video:", type=["mp4", "mov"], key="video")
if video is not None:
    st.video(video)

# ==================================
# 2.7 LAYOUT
# ==================================
st.divider()
st.header("2.7 Mengatur Layout")

st.subheader("1. Sidebar")
st.sidebar.title("Menu Student")
menu = st.sidebar.selectbox("Pilih menu:", ["Beranda", "Dataset", "Informasi"])
with st.sidebar:
    st.write("Ini juga di sidebar (notasi with)")
st.write("Menu yang dipilih:", menu)

st.subheader("2. Columns")
k1, k2, k3 = st.columns(3)
k1.metric("Total Siswa", len(df))
k2.metric("Sekolah GP", int((df["school"] == "GP").sum()))
k3.metric("Sekolah MS", int((df["school"] == "MS").sum()))

st.subheader("3. Tabs")
tab1, tab2, tab3 = st.tabs(["Dataset", "GP", "MS"])
with tab1:
    st.dataframe(df.head(10))
with tab2:
    st.dataframe(df[df["school"] == "GP"].head(10))
with tab3:
    st.dataframe(df[df["school"] == "MS"].head(10))

st.subheader("4. Expander")
with st.expander("Lihat penjelasan dataset"):
    st.write("Dataset berisi data nilai siswa beserta faktor demografi dan kebiasaan belajar.")

st.subheader("5. Container")
with st.container(border=True):
    st.write("Ringkasan Dataset")
    st.write("Jumlah baris:", df.shape[0])
    st.write("Jumlah kolom:", df.shape[1])

st.subheader("6. Empty")
pesan = st.empty()
pesan.info("Area ini menggunakan komponen st.empty().")
if st.button("Perbarui Pesan", key="tombol_empty"):
    pesan.success("Pesan berhasil diperbarui!")

# ==================================
# 2.8 FORM DAN CONTROL FLOW
# ==================================
st.divider()
st.header("2.8 Form dan Control Flow")

st.subheader("1. Form dan Form Submit Button")
with st.form("form_siswa"):
    col1, col2 = st.columns(2)
    with col1:
        nama_siswa = st.text_input("Nama siswa:")
        umur = st.number_input("Umur:", min_value=1, max_value=100, value=17)
        sekolah_f = st.selectbox("Sekolah:", ["GP", "MS"])
    with col2:
        g1 = st.number_input("G1:", min_value=0, max_value=20, value=10)
        g2 = st.number_input("G2:", min_value=0, max_value=20, value=10)
        g3 = st.number_input("G3:", min_value=0, max_value=20, value=10)
    kirim = st.form_submit_button("Kirim Data")

if kirim:
    st.success("Data berhasil dikirim!")
    st.write("Nama:", nama_siswa)
    st.write("Umur:", umur)
    st.write("Sekolah:", sekolah_f)
    st.write("Nilai Akhir:", round((g1 + g2 + g3) / 3, 2))

st.subheader("2. Rerun")
if st.button("Jalankan Ulang Aplikasi"):
    st.rerun()

st.subheader("3. Stop")
hentikan = st.checkbox("Hentikan tampilan aplikasi setelah bagian ini")
if hentikan:
    st.warning("Aplikasi dihentikan menggunakan st.stop().")
    st.stop()