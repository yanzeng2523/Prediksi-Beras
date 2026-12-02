"""Fungsi inti: memuat data PIHPS, model Exponential Smoothing, evaluasi.
Logika sama dengan notebook prediksi_harga_beras.ipynb."""
import glob
from datetime import datetime

import numpy as np
import openpyxl
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

MODELS = {
    "Simple (SES)": lambda d: SimpleExpSmoothing(d, initialization_method="estimated"),
    "Holt (trend)": lambda d: ExponentialSmoothing(d, trend="add", initialization_method="estimated"),
    "Holt damped": lambda d: ExponentialSmoothing(d, trend="add", damped_trend=True, initialization_method="estimated"),
    "Holt-Winters (musiman 12)": lambda d: ExponentialSmoothing(
        d, trend="add", seasonal="add", seasonal_periods=12, initialization_method="estimated"
    ),
}


def parse_pihps(source):
    """Baca satu file Excel PIHPS (path atau file-like) -> list (tanggal, harga)."""
    ws = openpyxl.load_workbook(source).active
    hdr = [c.value for c in ws[1]]
    nas = [c.value for c in ws[2]]
    if nas[1] != "Semua Provinsi":
        raise ValueError("Baris ke-2 harus 'Semua Provinsi' (format PIHPS Pasar Tradisional > Berdasarkan Komoditas).")
    rows = []
    for h, v in zip(hdr[2:], nas[2:]):
        if h is None:
            continue
        tgl = datetime.strptime(str(h).replace(" ", ""), "%d/%m/%Y")
        harga = None if v in ("-", None, "") else float(str(v).replace(",", ""))
        rows.append((tgl, harga))
    return rows


def load_daily(paths, uploaded=()):
    rows = []
    for p in paths:
        rows += parse_pihps(p)
    for u in uploaded:
        rows += parse_pihps(u)
    df = pd.DataFrame(rows, columns=["tanggal", "harga"])
    # data upload (belakangan) menimpa data lama jika tanggal sama
    df = df.drop_duplicates("tanggal", keep="last").sort_values("tanggal").set_index("tanggal")
    return df


def to_monthly(daily):
    m = daily.harga.resample("MS").agg(["mean", "count"])
    m = m[m["count"] > 0]
    y = m["mean"].rename("harga")
    y.index.freq = "MS"
    return y, m["count"]


def mape(a, f): return float(np.mean(np.abs((a - f) / a)) * 100)
def rmse(a, f): return float(np.sqrt(np.mean((a - f) ** 2)))
def mae(a, f): return float(np.mean(np.abs(a - f)))


def evaluate(train, test):
    rows, fc, par = [], {}, {}
    for nama, mk in MODELS.items():
        fit = mk(train).fit()
        f = fit.forecast(len(test))
        fc[nama] = f
        p = fit.params
        par[nama] = {
            k: (round(float(p[k]), 4) if p.get(k) is not None and not pd.isna(p[k]) else None)
            for k in ["smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend"]
        }
        rows.append({"Model": nama, "MAPE (%)": mape(test, f), "RMSE": rmse(test, f), "MAE": mae(test, f)})
    tabel = pd.DataFrame(rows).set_index("Model").round(2)
    return tabel, fc, pd.DataFrame(par).T


def alpha_table(train, test, alphas=(0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)):
    out = []
    for a in alphas:
        f = SimpleExpSmoothing(train, initialization_method="estimated").fit(
            smoothing_level=a, optimized=False
        ).forecast(len(test))
        out.append({"alpha": a, "MAPE (%)": mape(test, f), "RMSE": rmse(test, f)})
    return pd.DataFrame(out).set_index("alpha").round(2)


def forecast_future(y, model_name, horizon):
    fit = MODELS[model_name](y).fit()
    f = fit.forecast(horizon)
    sigma = float(np.std(fit.resid, ddof=1))
    h = np.arange(1, horizon + 1)
    band = 1.96 * sigma * np.sqrt(h)  # pita perkiraan kasar, bukan interval resmi
    return f, f - band, f + band
