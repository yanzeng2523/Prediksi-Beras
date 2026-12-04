import glob
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = sorted(glob.glob(os.path.join(BASE, "data", "raw", "pihps_*.xlsx")))

st.set_page_config(page_title="Prediksi Harga Beras", page_icon="🌾", layout="wide")


def rp(x): return f"Rp{x:,.0f}".replace(",", ".")


@st.cache_data(show_spinner="Memuat data PIHPS...")
def get_monthly(raw_paths, uploads):
    import io
    ups = [io.BytesIO(b) for _, b in uploads]
    daily = core.load_daily(raw_paths, ups)
    y, cnt = core.to_monthly(daily)
    return daily, y, cnt


@st.cache_data(show_spinner="Melatih model...")
def run_eval(y, split):
    train, test = y[: pd.Timestamp(split) - pd.offsets.MonthBegin(1)], y[split:]
    tabel, fc, par = core.evaluate(train, test)
    return train, test, tabel, fc, par


# ---------------- Sidebar ----------------
st.sidebar.title("🌾 Pengaturan")
files = st.sidebar.file_uploader(
    "Tambah data PIHPS terbaru (.xlsx, opsional)", type="xlsx", accept_multiple_files=True,
    help="Format sama seperti file di data/raw. Data tanggal yang sama akan ditimpa.",
)
uploads = tuple((f.name, f.getvalue()) for f in files or [])
try:
    daily, y, cnt = get_monthly(tuple(RAW), uploads)
except Exception as e:
    st.error(f"Gagal membaca data: {e}")
    st.stop()

months = list(y.index.strftime("%Y-%m-01"))
default_split = "2026-01-01" if "2026-01-01" in months else months[int(len(months) * 0.8)]
split = st.sidebar.select_slider(
    "Awal data uji", options=months[24:-2], value=default_split if default_split in months[24:-2] else months[24:-2][-1],
    help="Data sebelum tanggal ini = data latih. Setelahnya = data uji.",
)
horizon = st.sidebar.slider("Prediksi ke depan (bulan)", 1, 12, 6)

train, test, tabel, fc, par = run_eval(y, split)
terbaik = tabel["MAPE (%)"].idxmin()
pilih = st.sidebar.selectbox(
    "Model untuk prediksi", ["(Otomatis: terbaik)"] + list(core.MODELS), index=0
)
model_pakai = terbaik if pilih.startswith("(Otomatis") else pilih

st.title("🌾 Prediksi Harga Beras Bulanan")
st.caption("Beras Kualitas Medium I · Pasar Tradisional · Nasional · Sumber: PIHPS Bank Indonesia · Metode: Exponential Smoothing")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Ringkasan", "Data", "Evaluasi Model", "Pengaruh Alpha", "Prediksi", "Tentang"]
)

# ---------------- Ringkasan ----------------
with tab1:
    f, lo, hi = core.forecast_future(y, model_pakai, horizon)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Harga terakhir", rp(y.iloc[-1]), f"{(y.iloc[-1]/y.iloc[-2]-1)*100:+.2f}% vs bulan lalu")
    c2.metric(f"Prediksi {f.index[0]:%b %Y}", rp(f.iloc[0]))
    c3.metric(f"Prediksi {f.index[-1]:%b %Y}", rp(f.iloc[-1]), f"{(f.iloc[-1]/y.iloc[-1]-1)*100:+.2f}% dari terakhir")
    c4.metric("Model", model_pakai, f"MAPE uji {tabel.loc[model_pakai,'MAPE (%)']:.2f}%", delta_color="off")
    fig = go.Figure()
    h = y["2024-01-01":]
    fig.add_scatter(x=h.index, y=h, name="Aktual", line=dict(color="black"))
    fig.add_scatter(x=hi.index, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=lo.index, y=lo, line=dict(width=0), fill="tonexty", fillcolor="rgba(192,57,43,.15)", name="Pita perkiraan kasar")
    fig.add_scatter(x=f.index, y=f, name="Prediksi", mode="lines+markers", line=dict(color="#C0392B"))
    fig.update_layout(yaxis_title="Rp/kg", height=420, hovermode="x unified", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

# ---------------- Data ----------------
with tab2:
    a, b, c = st.columns(3)
    a.metric("Hari kerja", len(daily))
    b.metric("Bulan", len(y))
    c.metric("Hari kosong ('-')", int(daily.harga.isna().sum()))
    st.caption(f"Rentang: {daily.index.min():%d %b %Y} – {daily.index.max():%d %b %Y}")
    fig = go.Figure(go.Scatter(x=y.index, y=y, mode="lines+markers", marker=dict(size=4)))
    fig.update_layout(title="Rata-rata harga per bulan (Rp/kg)", height=380, yaxis_title="Rp/kg")
    st.plotly_chart(fig, width="stretch")
    tb = pd.DataFrame({"Rata-rata (Rp/kg)": y.round(0), "Jumlah hari data": cnt})
    tb.index = tb.index.strftime("%Y-%m")
    st.dataframe(tb, width="stretch", height=300)
    st.download_button("⬇️ Unduh data bulanan (CSV)", y.rename("harga").to_csv().encode(), "harga_beras_bulanan.csv", "text/csv")
    with st.expander("Hari dengan data kosong"):
        st.dataframe(daily[daily.harga.isna()])

# ---------------- Evaluasi ----------------
with tab3:
    st.write(f"**Latih:** {train.index[0]:%b %Y} – {train.index[-1]:%b %Y} ({len(train)} bulan) · "
             f"**Uji:** {test.index[0]:%b %Y} – {test.index[-1]:%b %Y} ({len(test)} bulan)")
    st.dataframe(tabel.sort_values("MAPE (%)").style.highlight_min(axis=0, color="#d4efdf"), width="stretch")
    st.success(f"Model terbaik berdasarkan MAPE uji: **{terbaik}**")
    fig = go.Figure()
    t0 = train["2024-06-01":]
    fig.add_scatter(x=t0.index, y=t0, name="Latih", line=dict(color="gray"))
    fig.add_scatter(x=test.index, y=test, name="Aktual (uji)", mode="lines+markers", line=dict(color="black"))
    for n, s in fc.items():
        fig.add_scatter(x=s.index, y=s, name=n, line=dict(dash="dash"))
    fig.update_layout(height=420, yaxis_title="Rp/kg", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Parameter hasil optimasi (data latih)")
    st.dataframe(par, width="stretch")
    st.download_button("⬇️ Unduh evaluasi (CSV)", tabel.to_csv().encode(), "evaluasi_model.csv", "text/csv")

# ---------------- Alpha ----------------
with tab4:
    st.write("Pengaruh nilai **alpha** pada Simple Exponential Smoothing terhadap galat data uji.")
    at = core.alpha_table(train, test)
    st.dataframe(at, width="stretch")
    st.line_chart(at["MAPE (%)"])
    a_user = st.slider("Coba alpha sendiri", 0.05, 1.0, 0.5, 0.05)
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing
    fa = SimpleExpSmoothing(train, initialization_method="estimated").fit(smoothing_level=a_user, optimized=False).forecast(len(test))
    st.metric("MAPE uji", f"{core.mape(test, fa):.2f}%")
    fig = go.Figure()
    fig.add_scatter(x=test.index, y=test, name="Aktual", mode="lines+markers", line=dict(color="black"))
    fig.add_scatter(x=fa.index, y=fa, name=f"SES alpha={a_user}", line=dict(dash="dash"))
    fig.update_layout(height=350, yaxis_title="Rp/kg")
    st.plotly_chart(fig, width="stretch")

# ---------------- Prediksi ----------------
with tab5:
    st.write(f"Model **{model_pakai}** dilatih ulang pada seluruh data ({y.index[0]:%b %Y} – {y.index[-1]:%b %Y}).")
    out = pd.DataFrame({"Prediksi (Rp/kg)": f.round(0), "Batas bawah kasar": lo.round(0), "Batas atas kasar": hi.round(0)})
    out.index = out.index.strftime("%Y-%m")
    st.dataframe(out, width="stretch")
    st.caption("Pita bawah/atas adalah perkiraan kasar (±1,96 × simpangan baku galat × √h), bukan interval kepercayaan resmi.")
    st.download_button("⬇️ Unduh prediksi (CSV)", out[["Prediksi (Rp/kg)"]].to_csv().encode(), "prediksi.csv", "text/csv")

# ---------------- Tentang ----------------
with tab6:
    st.markdown("""
**Sumber data:** PIHPS Nasional, Bank Indonesia (bi.go.id/hargapangan) › Tabel Harga › Pasar Tradisional › Berdasarkan Komoditas, baris *Semua Provinsi*.

**Metode:** Simple, Holt (trend), Holt damped, dan Holt-Winters (musiman 12). Parameter dioptimasi otomatis pada data latih; data uji tidak dipakai untuk memilih parameter.

**Keterbatasan:** model hanya memakai pola historis harga. Cuaca, musim panen, impor, dan kebijakan pemerintah tidak dimasukkan, sehingga prediksi jangka panjang kurang andal.

**Menambah data:** unduh file PIHPS baru dengan format yang sama, lalu unggah lewat sidebar, atau taruh di `data/raw/` dengan nama `pihps_TAHUN.xlsx`.
""")
