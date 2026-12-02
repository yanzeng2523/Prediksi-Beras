# Prediksi Harga Beras Bulanan (Streamlit)

Dashboard dari notebook `prediksi_harga_beras.ipynb`: data PIHPS, perbandingan 4 model Exponential Smoothing, pengaruh alpha, dan prediksi ke depan. Semua angka dihitung ulang langsung dari `data/raw/*.xlsx`.

## A. Jalankan di komputer sendiri (paling mudah)
1. Pasang Python 3.10+ dari python.org (Windows: centang **Add Python to PATH**).
2. Ekstrak folder ini.
3. Windows: klik dua kali `jalankan.bat`. Mac/Linux: `./jalankan.sh`.
4. Pertama kali, tunggu pemasangan paket (1-3 menit). Browser terbuka di http://localhost:8501.

Cara manual: `pip install -r requirements.txt` lalu `streamlit run app.py`.

## B. Online gratis (Streamlit Community Cloud)
1. Buat akun GitHub, buat repository baru, unggah semua isi folder ini.
2. Buka https://share.streamlit.io, login dengan GitHub.
3. Klik **Create app**, pilih repository, branch `main`, file utama `app.py`, lalu **Deploy**.
4. Tunggu beberapa menit; kamu dapat tautan publik.

## Memperbarui data
Unduh data PIHPS baru (Tabel Harga > Pasar Tradisional > Berdasarkan Komoditas, format sama). Lalu unggah lewat sidebar aplikasi, atau simpan di `data/raw/` sebagai `pihps_TAHUN.xlsx` (file tahun berjalan boleh ditimpa).

## Isi folder
- `app.py` tampilan Streamlit · `core.py` pemrosesan data dan model
- `data/raw/` data mentah · `output/` hasil dari notebook (referensi)
