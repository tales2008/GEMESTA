import os
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from flask import Flask, request, jsonify, render_template_string
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# ==============================================================================
# 1. DATA LOADING & PREPROCESSING (FOLDER: dataset/)
# ==============================================================================
def resolve_path(filename):
    p1 = os.path.join("dataset", filename)
    if os.path.exists(p1):
        return p1
    if os.path.exists(filename):
        return filename
    raise FileNotFoundError(f"File tidak ditemukan: {p1} maupun {filename}")

def load_and_prepare_data():
    dst_df = pd.read_csv(resolve_path("Hourly_Dst_1996_2026_clean.csv"))
    flare_df = pd.read_csv(resolve_path("NOAA_Solar_Flare_1996_2026_clean.csv"), low_memory=False)
    omni_df = pd.read_csv(resolve_path("OMNI2_Daily_1996_2026_clean.csv"))
    spot_df = pd.read_csv(resolve_path("SunSpot_1996_2026_clean.csv"))

    # Agregasi Dst per jam -> harian (nilai minimum menunjukkan puncak badai)
    dst_daily = dst_df.groupby("Date", as_index=False).agg(
        Dst_Hourly_Min=("Dst_index_nT", "min"),
        Dst_Hourly_Mean=("Dst_index_nT", "mean")
    )

    # Agregasi NOAA Solar Flare -> harian (fluks puncak & jumlah flare)
    flare_daily = flare_df.groupby("Date", as_index=False).agg(
        Max_Xray_Flux=("Fluks Puncak Sinar-X (W/m2)", "max"),
        Flare_Count=("ID Flare", "count")
    )

    # Gabungkan keempat dataset berdasarkan Date (YYYY-MM-DD)
    merged = (
        spot_df[["Date", "Tahun", "Bulan", "Tanggal", "Jumlah_Spot"]]
        .merge(
            omni_df[["Date", "Flow Speed (km/s)", "Kp Index", "Dst Index (nT)", "Bz GSM (nT)"]],
            on="Date",
            how="inner"
        )
        .merge(flare_daily, on="Date", how="left")
        .merge(dst_daily, on="Date", how="left")
    )

    # Hari tanpa catatan flare diisi latar belakang tenang A1.0 (1e-8 W/m2)
    merged["Max_Xray_Flux_Filled"] = merged["Max_Xray_Flux"].fillna(1e-8)
    merged["Flare_Count"] = merged["Flare_Count"].fillna(0)
    merged["Log10_Xray_Flux"] = np.log10(merged["Max_Xray_Flux_Filled"].clip(lower=1e-9))
    merged["Dst_Final"] = merged["Dst_Hourly_Min"].fillna(merged["Dst Index (nT)"])

    merged = merged.sort_values("Date").reset_index(drop=True)
    return merged

print("Memuat dataset GEMESTA dari folder 'dataset/'...")
DATA_DF = load_and_prepare_data()

# ==============================================================================
# 2. MACHINE LEARNING MODEL TRAINING (KP INDEX & DST ESTIMATOR)
# ==============================================================================
def build_ml_features(df_in):
    X = pd.DataFrame(index=df_in.index)
    X["Jumlah_Spot"] = df_in["Jumlah_Spot"].astype(float)
    X["Log10_Xray_Flux"] = df_in["Log10_Xray_Flux"].astype(float)
    X["Flow_Speed"] = df_in["Flow Speed (km/s)"].astype(float)
    X["Wind_Flare_Coupling"] = X["Flow_Speed"] * (X["Log10_Xray_Flux"] + 9.0)
    return X

def train_models(df):
    clean = df.dropna(subset=["Jumlah_Spot", "Log10_Xray_Flux", "Flow Speed (km/s)", "Kp Index"]).copy()
    X = build_ml_features(clean)
    y_kp = clean["Kp Index"].astype(float)
    y_dst = clean["Dst_Final"].fillna(-15.0).astype(float)

    # Pembobotan sampel agar kejadian badai ekstrem (Kp >= 5) tidak teredam rata-rata
    sample_weights = 1.0 + 0.55 * (y_kp ** 1.6)

    rf_kp = RandomForestRegressor(
        n_estimators=220, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    rf_kp.fit(X, y_kp, sample_weight=sample_weights)

    rf_dst = RandomForestRegressor(
        n_estimators=180, max_depth=12, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    rf_dst.fit(X, y_dst, sample_weight=sample_weights)

    return rf_kp, rf_dst

print("Melatih model Machine Learning GEMESTA...")
MODEL_KP, MODEL_DST = train_models(DATA_DF)
print("GEMESTA siap dijalankan!")

# ==============================================================================
# 3. HELPER FUNCTIONS
# ==============================================================================
def safe_pearson(s1, s2):
    valid = pd.DataFrame({"a": s1, "b": s2}).dropna()
    if len(valid) < 5 or valid["a"].std() == 0 or valid["b"].std() == 0:
        return 0.0
    r, _ = stats.pearsonr(valid["a"], valid["b"])
    return float(round(r, 4))

def classify_flare(flux):
    if flux >= 1e-4:
        return f"Kelas X{flux / 1e-4:.1f} (Ekstrem)"
    elif flux >= 1e-5:
        return f"Kelas M{flux / 1e-5:.1f} (Menengah-Kuat)"
    elif flux >= 1e-6:
        return f"Kelas C{flux / 1e-6:.1f} (Kecil)"
    elif flux >= 1e-7:
        return f"Kelas B{flux / 1e-7:.1f} (Tenang)"
    return "Kelas A (Sangat Tenang)"

# ==============================================================================
# 4. API ENDPOINTS
# ==============================================================================
@app.route("/api/explore")
def api_explore():
    start_year = int(request.args.get("start_year", 2014))
    end_year = int(request.args.get("end_year", 2025))
    if start_year > end_year:
        start_year, end_year = end_year, start_year

    sub = DATA_DF[(DATA_DF["Tahun"] >= start_year) & (DATA_DF["Tahun"] <= end_year)].copy()
    if sub.empty:
        return jsonify({"error": "Tidak ada data pada rentang tahun tersebut."}), 400

    # 1. Agregasi bulanan untuk grafik tren (kompatibel semua versi pandas)
    monthly = (
        sub.groupby(["Tahun", "Bulan"], as_index=False)
        .agg(
            Sunspot_Mean=("Jumlah_Spot", "mean"),
            LogFlux_Max=("Log10_Xray_Flux", "max"),
            Wind_Mean=("Flow Speed (km/s)", "mean"),
            Kp_Mean=("Kp Index", "mean"),
            Dst_Min=("Dst_Final", "min")
        )
        .sort_values(["Tahun", "Bulan"])
    )
    labels = [f"{int(r.Tahun)}-{int(r.Bulan):02d}" for r in monthly.itertuples()]

    # 2. Hitung korelasi Pearson (r) & Time-Lag (0 - 3 hari)
    r_spot_flux = safe_pearson(sub["Jumlah_Spot"], sub["Log10_Xray_Flux"])
    r_wind_kp = safe_pearson(sub["Flow Speed (km/s)"], sub["Kp Index"])
    r_spot_kp = safe_pearson(sub["Jumlah_Spot"], sub["Kp Index"])
    r_flux_kp_0 = safe_pearson(sub["Log10_Xray_Flux"], sub["Kp Index"])

    lag_days = [0, 1, 2, 3]
    r_flux_lags = [safe_pearson(sub["Log10_Xray_Flux"].shift(l), sub["Kp Index"]) for l in lag_days]
    r_spot_lags = [safe_pearson(sub["Jumlah_Spot"].shift(l), sub["Kp Index"]) for l in lag_days]
    r_wind_lags = [safe_pearson(sub["Flow Speed (km/s)"].shift(l), sub["Kp Index"]) for l in lag_days]

    # 3. Sampling scatter plot (maksimal 650 titik agar ringan & responsif di browser)
    scatter_src = sub.dropna(subset=["Jumlah_Spot", "Log10_Xray_Flux", "Flow Speed (km/s)", "Kp Index"])
    if len(scatter_src) > 650:
        scatter_src = scatter_src.sample(650, random_state=42)

    scatter_spot_flux = [
        {"x": round(float(r.Jumlah_Spot), 1), "y": round(float(r.Log10_Xray_Flux), 3)}
        for r in scatter_src.itertuples()
    ]
    scatter_wind_kp = [
        {"x": round(float(r._6), 1), "y": round(float(r._7), 2)}
        for r in scatter_src[["Jumlah_Spot", "Log10_Xray_Flux", "Flow Speed (km/s)", "Kp Index"]].itertuples()
    ]
    scatter_spot_kp = [
        {"x": round(float(r.Jumlah_Spot), 1), "y": round(float(r._7), 2)}
        for r in scatter_src[["Jumlah_Spot", "Log10_Xray_Flux", "Flow Speed (km/s)", "Kp Index"]].itertuples()
    ]

    # Garis regresi untuk scatter plot
    def reg_line(x_series, y_series):
        valid = pd.DataFrame({"x": x_series, "y": y_series}).dropna()
        if len(valid) < 5 or valid["x"].std() == 0:
            return []
        slope, intercept, _, _, _ = stats.linregress(valid["x"], valid["y"])
        xmin, xmax = float(valid["x"].min()), float(valid["x"].max())
        return [
            {"x": round(xmin, 2), "y": round(intercept + slope * xmin, 3)},
            {"x": round(xmax, 2), "y": round(intercept + slope * xmax, 3)}
        ]

    avg_sunspot = float(sub["Jumlah_Spot"].mean())
    max_kp = float(sub["Kp Index"].max())
    min_dst = float(sub["Dst_Final"].min())

    return jsonify({
        "start_year": start_year,
        "end_year": end_year,
        "total_days": int(len(sub)),
        "avg_sunspot": round(avg_sunspot, 1),
        "max_kp": round(max_kp, 2),
        "min_dst": round(min_dst, 1),
        "correlations": {
            "spot_flux": r_spot_flux,
            "wind_kp": r_wind_kp,
            "spot_kp": r_spot_kp,
            "flux_kp_0": r_flux_kp_0,
            "flux_kp_best_lag": max(r_flux_lags),
            "lag_labels": ["Hari H (Lag 0)", "Lag +1 Hari", "Lag +2 Hari", "Lag +3 Hari"],
            "r_flux_lags": r_flux_lags,
            "r_spot_lags": r_spot_lags,
            "r_wind_lags": r_wind_lags,
        },
        "trends": {
            "labels": labels,
            "sunspot": [round(float(v), 1) for v in monthly["Sunspot_Mean"].fillna(0)],
            "wind": [round(float(v), 1) for v in monthly["Wind_Mean"].fillna(400)],
            "kp": [round(float(v), 2) for v in monthly["Kp_Mean"].fillna(0)],
            "dst_min": [round(float(v), 1) for v in monthly["Dst_Min"].fillna(0)],
        },
        "scatter": {
            "spot_flux": scatter_spot_flux,
            "spot_flux_line": reg_line(sub["Jumlah_Spot"], sub["Log10_Xray_Flux"]),
            "wind_kp": scatter_wind_kp,
            "wind_kp_line": reg_line(sub["Flow Speed (km/s)"], sub["Kp Index"]),
            "spot_kp": scatter_spot_kp,
            "spot_kp_line": reg_line(sub["Jumlah_Spot"], sub["Kp Index"]),
        }
    })

@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    sunspot = float(payload.get("sunspot", 20))
    xray_flux = float(payload.get("xray_flux", 1e-7))
    wind_speed = float(payload.get("wind_speed", 380))

    xray_flux = max(xray_flux, 1e-9)
    log_flux = math.log10(xray_flux)

    inp = pd.DataFrame([{
        "Jumlah_Spot": sunspot,
        "Log10_Xray_Flux": log_flux,
        "Flow Speed (km/s)": wind_speed
    }])
    X_inp = build_ml_features(inp)

    pred_kp = float(np.clip(MODEL_KP.predict(X_inp)[0], 0.0, 9.0))
    pred_dst = float(MODEL_DST.predict(X_inp)[0])

    # Penentuan status badai & dampak infrastruktur
    if pred_kp < 4.0:
        level = "TENANG (G0 - Quiet)"
        theme = "green"
        summary = "Medan magnet Bumi berada dalam kondisi stabil dan aman. Tidak terdeteksi ancaman badai geomagnetik."
        impacts = {
            "satelit": "Operasi satelit LEO/GEO berjalan normal tanpa hambatan hambatan atmosferik tambahan.",
            "gps": "Akurasi sinyal navigasi GNSS/GPS sangat presisi pada tingkat standar.",
            "listrik": "Jaringan transmisi listrik tegangan tinggi beroperasi normal dan stabil."
        }
    elif pred_kp < 5.0:
        level = "AKTIF / WASPADA (Unsettled - Minor Alert)"
        theme = "yellow"
        summary = "Terjadi peningkatan tekanan angin Matahari pada magnetosfer. Aktivitas aurora mulai meningkat di lintang tinggi."
        impacts = {
            "satelit": "Fluktuasi minor pada orientasi satelit; tim kendali perlu memantau drag atmosfer bagian atas.",
            "gps": "Potensi gangguan kecil (scintillation) pada sinyal GPS di wilayah lintang tinggi/kutub.",
            "listrik": "Fluktuasi arus induksi lemah pada jaringan listrik lintang tinggi, namun masih dalam batas aman."
        }
    elif pred_kp < 7.0:
        level = "BADAI GEOMAGNETIK SEDANG (G1–G2 Storm)"
        theme = "orange"
        summary = "Partikel berenergi tinggi mengguncang perisai magnetik Bumi. Badai geomagnetik aktif sedang berlangsung!"
        impacts = {
            "satelit": "Peningkatan gaya hambat (drag) pada satelit orbit rendah sehingga memerlukan koreksi lintasan.",
            "gps": "Penurunan akurasi GPS sementara dan gangguan komunikasi radio frekuensi tinggi (HF) di lintang tinggi.",
            "listrik": "Alarm tegangan dapat terpicu pada sistem kelistrikan wilayah lintang utara/selatan."
        }
    else:
        level = "BADAI GEOMAGNETIK EKSTREM (G4–G5 Severe Storm)"
        theme = "red"
        summary = "PERINGATAN TINGGI! Hantaman plasma kecepatan super tinggi memicu badai geomagnetik hebat di Bumi."
        impacts = {
            "satelit": "Risiko tinggi muatan elektrostatis permukaan satelit, gangguan memori komputer, dan penurunan orbit cepat.",
            "gps": "Degradasi serius atau hilangnya kunci sinyal GPS/GNSS selama berjam-jam serta pemadaman radio HF.",
            "listrik": "Risiko arus induksi geomagnetik (GIC) kuat yang dapat merusak transformator dan memicu pemadaman listrik luas."
        }

    return jsonify({
        "predicted_kp": round(pred_kp, 2),
        "predicted_dst": round(pred_dst, 1),
        "flare_class": classify_flare(xray_flux),
        "level": level,
        "theme": theme,
        "summary": summary,
        "impacts": impacts,
        "inputs": {
            "sunspot": sunspot,
            "xray_flux": xray_flux,
            "wind_speed": wind_speed
        }
    })

# ==============================================================================
# 5. HTML + TAILWIND + CHART.JS + THREE.JS 3D SUNSPOT FRONTEND
# ==============================================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GEMESTA — Geomagnetik & Eksplorasi Matahari</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    body {
      font-family: 'Plus Jakarta Sans', sans-serif;
      background: linear-gradient(135deg, #FFFDF7 0%, #F5F3FF 50%, #EFF6FF 100%);
      color: #1E293B;
    }
    .cute-card {
      background: rgba(255, 255, 255, 0.92);
      backdrop-filter: blur(10px);
      border: 1.5px solid #E2E8F0;
      border-radius: 1.5rem;
      box-shadow: 0 10px 25px -5px rgba(99, 102, 241, 0.07), 0 4px 10px -6px rgba(245, 158, 11, 0.08);
      transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .cute-card:hover {
      box-shadow: 0 14px 30px -5px rgba(99, 102, 241, 0.12);
    }
    .tab-btn-active {
      background: linear-gradient(135deg, #F59E0B 0%, #EA580C 100%);
      color: white;
      box-shadow: 0 6px 16px rgba(234, 88, 12, 0.28);
    }
    .tab-btn-inactive {
      background: white;
      color: #475569;
      border: 1.5px solid #E2E8F0;
    }
    @keyframes floatSlow {
      0%, 100% { transform: translateY(0px); }
      50% { transform: translateY(-5px); }
    }
    .float-badge {
      animation: floatSlow 3.5s ease-in-out infinite;
    }
  </style>
</head>
<body class="min-h-screen pb-12">

  <!-- HEADER & 3D SUNSPOT HERO -->
  <header class="max-w-7xl mx-auto px-4 pt-6 pb-4">
    <div class="cute-card p-6 md:p-7 bg-gradient-to-r from-amber-50/90 via-white to-indigo-50/90 border-amber-200/70">
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        <!-- Brand & Intro -->
        <div class="lg:col-span-7 space-y-3">
          <div class="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-amber-100 text-amber-800 text-xs font-bold tracking-wide float-badge">
            <span>☀️ SPACE WEATHER & GEOMAGNETIC LAB (1996–2026)</span>
          </div>
          <h1 class="text-3xl md:text-4xl font-extrabold tracking-tight text-slate-900">
            GEMESTA <span class="text-transparent bg-clip-text bg-gradient-to-r from-amber-500 to-orange-600">✨</span>
          </h1>
          <p class="text-slate-600 text-sm md:text-base leading-relaxed">
            <strong>Geomagnetik & Eksplorasi Matahari Terpadu</strong> — Jelajahi hubungan ilmiah antara
            <span class="font-semibold text-amber-700">Bintik Matahari (Sunspot)</span>,
            <span class="font-semibold text-pink-600">Fluks Sinar-X</span>, dan
            <span class="font-semibold text-sky-600">Angin Matahari</span> terhadap guncangan medan magnet Bumi
            (<span class="font-semibold text-indigo-600">Indeks Kp & Dst</span>).
          </p>

          <!-- Navigation Tabs -->
          <div class="pt-2 flex flex-wrap gap-3">
            <button id="btnTab1" onclick="switchTab('tab1')" class="tab-btn-active px-5 py-2.5 rounded-2xl text-sm font-bold transition flex items-center gap-2 cursor-pointer">
              <span>📊</span> 1. Eksplorasi & Korelasi Historis (1996–2026)
            </button>
            <button id="btnTab2" onclick="switchTab('tab2')" class="tab-btn-inactive px-5 py-2.5 rounded-2xl text-sm font-bold transition flex items-center gap-2 cursor-pointer">
              <span>🤖</span> 2. Simulasi Prediksi Badai (Machine Learning)
            </button>
          </div>
        </div>

        <!-- 3D Interactive Sunspot Canvas -->
        <div class="lg:col-span-5 flex flex-col items-center">
          <div class="relative w-full h-56 md:h-60 rounded-3xl overflow-hidden bg-slate-950 border-2 border-amber-300/60 shadow-inner">
            <div id="sun3dContainer" class="w-full h-full cursor-grab active:cursor-grabbing"></div>
            <div class="absolute top-3 left-3 bg-slate-900/80 text-amber-300 text-[11px] font-semibold px-3 py-1 rounded-full border border-amber-500/30">
              🪐 Visualisasi 3D Sunspot (Geser untuk memutar)
            </div>
            <div id="sun3dStatus" class="absolute bottom-3 right-3 bg-slate-900/85 text-white text-xs font-bold px-3 py-1 rounded-full border border-white/15">
              Spot Aktif: 70 | Flare: Normal
            </div>
          </div>
        </div>
      </div>
    </div>
  </header>

  <!-- ===================================================================== -->
  <!-- TAB 1: EKSPLORASI & KORELASI DATA HISTORIS (1996-2026)                -->
  <!-- ===================================================================== -->
  <main id="tab1" class="max-w-7xl mx-auto px-4 space-y-6">
    <!-- Filter Rentang Tahun -->
    <div class="cute-card p-5 flex flex-col md:flex-row items-center justify-between gap-4">
      <div>
        <h2 class="text-lg font-extrabold text-slate-800">🔭 Filter Rentang Tahun Historis</h2>
        <p class="text-xs text-slate-500">Pilih periode siklus Matahari (1996–2026) untuk menghitung korelasi (<em>r</em>) dan grafik sebar secara otomatis.</p>
      </div>
      <div class="flex flex-wrap items-center gap-3">
        <div class="flex items-center gap-2 bg-slate-50 px-3.5 py-2 rounded-2xl border border-slate-200">
          <label class="text-xs font-bold text-slate-600">Tahun Awal:</label>
          <select id="startYear" class="bg-transparent text-sm font-extrabold text-indigo-700 focus:outline-none"></select>
        </div>
        <div class="flex items-center gap-2 bg-slate-50 px-3.5 py-2 rounded-2xl border border-slate-200">
          <label class="text-xs font-bold text-slate-600">Tahun Akhir:</label>
          <select id="endYear" class="bg-transparent text-sm font-extrabold text-indigo-700 focus:outline-none"></select>
        </div>
        <button onclick="loadExploreData()" class="px-5 py-2.5 rounded-2xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-700 hover:to-violet-700 text-white text-sm font-bold shadow-md transition cursor-pointer">
          ✨ Tampilkan Analisis
        </button>
      </div>
    </div>

    <!-- Ringkasan Korelasi (r) Cards -->
    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="cute-card p-4 border-l-4 border-amber-400">
        <div class="text-xs font-bold text-amber-700 uppercase">Sunspot ↔ Fluks Sinar-X</div>
        <div id="rSpotFlux" class="text-2xl font-extrabold text-slate-900 mt-1">r = +0.73</div>
        <div class="text-xs text-slate-500 mt-1">Korelasi positif kuat (searah)</div>
      </div>
      <div class="cute-card p-4 border-l-4 border-sky-500">
        <div class="text-xs font-bold text-sky-700 uppercase">Angin Matahari ↔ Indeks Kp</div>
        <div id="rWindKp" class="text-2xl font-extrabold text-slate-900 mt-1">r = +0.67</div>
        <div class="text-xs text-slate-500 mt-1">Pemicu paling langsung & dominan</div>
      </div>
      <div class="cute-card p-4 border-l-4 border-pink-500">
        <div class="text-xs font-bold text-pink-700 uppercase">Flare (Jeda 1–3 Hari) ↔ Kp</div>
        <div id="rFluxLag" class="text-2xl font-extrabold text-slate-900 mt-1">r = +0.26</div>
        <div class="text-xs text-slate-500 mt-1">Efek waktu tempuh plasma CME</div>
      </div>
      <div class="cute-card p-4 border-l-4 border-violet-500">
        <div class="text-xs font-bold text-violet-700 uppercase">Puncak Badai Periode Ini</div>
        <div id="statExtreme" class="text-2xl font-extrabold text-slate-900 mt-1">Kp 8.3</div>
        <div id="statSub" class="text-xs text-slate-500 mt-1">Min Dst: -422 nT</div>
      </div>
    </div>

    <!-- Grafik 1: Tren Aktivitas Matahari vs Kp Index -->
    <div class="cute-card p-5">
      <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 class="text-base font-extrabold text-slate-800">📈 Grafik Perbandingan Tren: Aktivitas Matahari vs. Indeks Kp</h3>
          <p class="text-xs text-slate-500">Rata-rata bulanan Bintik Matahari (Sunspot), Kecepatan Angin Matahari (km/s), dan Indeks Geomagnetik Kp.</p>
        </div>
        <span id="periodBadge" class="px-3 py-1 rounded-full bg-indigo-50 text-indigo-700 text-xs font-bold">Periode: 2014–2025</span>
      </div>
      <div class="h-72">
        <canvas id="trendChart"></canvas>
      </div>
    </div>

    <!-- Grafik 2 & 3: Scatter Plots -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <div class="cute-card p-5">
        <div class="flex items-center justify-between mb-2">
          <h3 class="text-base font-extrabold text-slate-800">☀️ Scatter: Sunspot vs. Fluks Sinar-X (Log10)</h3>
          <span id="badgeSpotFlux" class="px-2.5 py-1 rounded-full bg-amber-100 text-amber-800 text-xs font-extrabold">r = +0.73</span>
        </div>
        <p class="text-xs text-slate-500 mb-3">Semakin banyak sunspot, semakin tinggi energi ledakan solar flare.</p>
        <div class="h-64">
          <canvas id="scatterSpotFluxChart"></canvas>
        </div>
      </div>

      <div class="cute-card p-5">
        <div class="flex items-center justify-between mb-2">
          <h3 class="text-base font-extrabold text-slate-800">💨 Scatter: Kecepatan Angin vs. Indeks Kp</h3>
          <span id="badgeWindKp" class="px-2.5 py-1 rounded-full bg-sky-100 text-sky-800 text-xs font-extrabold">r = +0.67</span>
        </div>
        <p class="text-xs text-slate-500 mb-3">Kecepatan angin &gt; 550 km/s mendorong Kp masuk zona badai (Kp &ge; 5).</p>
        <div class="h-64">
          <canvas id="scatterWindKpChart"></canvas>
        </div>
      </div>
    </div>

    <!-- Grafik 4 & 5: Time-Lag & Sunspot vs Kp -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <div class="cute-card p-5">
        <div class="flex items-center justify-between mb-2">
          <h3 class="text-base font-extrabold text-slate-800">⏳ Bukti Jeda Waktu (Time-Lag 0–3 Hari) ke Kp</h3>
          <span class="px-2.5 py-1 rounded-full bg-pink-100 text-pink-800 text-xs font-extrabold">CME Transit 1–3d</span>
        </div>
        <p class="text-xs text-slate-500 mb-3">Korelasi Fluks Sinar-X terhadap Kp meningkat 1–3 hari setelah ledakan terjadi di Matahari.</p>
        <div class="h-64">
          <canvas id="lagChart"></canvas>
        </div>
      </div>

      <div class="cute-card p-5">
        <div class="flex items-center justify-between mb-2">
          <h3 class="text-base font-extrabold text-slate-800">🧲 Scatter: Sunspot vs. Indeks Kp</h3>
          <span id="badgeSpotKp" class="px-2.5 py-1 rounded-full bg-violet-100 text-violet-800 text-xs font-extrabold">r = +0.23</span>
        </div>
        <p class="text-xs text-slate-500 mb-3">Korelasi moderat jangka menengah mengikuti siklus 11 tahunan Matahari.</p>
        <div class="h-64">
          <canvas id="scatterSpotKpChart"></canvas>
        </div>
      </div>
    </div>
  </main>

  <!-- ===================================================================== -->
  <!-- TAB 2: SIMULASI PREDIKSI BADAI GEOMAGNETIK (MACHINE LEARNING)         -->
  <!-- ===================================================================== -->
  <main id="tab2" class="max-w-7xl mx-auto px-4 space-y-6 hidden">
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
      <!-- Input & Preset Panel -->
      <div class="lg:col-span-5 cute-card p-6 space-y-5">
        <div>
          <h2 class="text-lg font-extrabold text-slate-800">🎛️ Parameter Aktivitas Matahari</h2>
          <p class="text-xs text-slate-500 mt-0.5">Pilih tombol contoh kasus cepat atau masukkan angka sendiri untuk memprediksi dampak di Bumi.</p>
        </div>

        <!-- Tombol Preset -->
        <div class="space-y-2">
          <label class="text-xs font-bold text-slate-600 uppercase tracking-wider">Contoh Kasus Cepat (Preset):</label>
          <div class="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <button onclick="applyPreset('quiet')" class="px-3 py-2.5 rounded-2xl bg-emerald-50 hover:bg-emerald-100 text-emerald-800 border border-emerald-200 text-xs font-extrabold transition cursor-pointer">
              🌱 Simulasi Hari Tenang
            </button>
            <button onclick="applyPreset('moderate')" class="px-3 py-2.5 rounded-2xl bg-amber-50 hover:bg-amber-100 text-amber-800 border border-amber-200 text-xs font-extrabold transition cursor-pointer">
              ⚡ Simulasi Badai Sedang
            </button>
            <button onclick="applyPreset('extreme')" class="px-3 py-2.5 rounded-2xl bg-rose-50 hover:bg-rose-100 text-rose-800 border border-rose-200 text-xs font-extrabold transition cursor-pointer">
              🔥 Simulasi Badai Ekstrem
            </button>
          </div>
        </div>

        <!-- Kotak Input Manual -->
        <div class="space-y-4 pt-1">
          <div>
            <label class="flex justify-between text-xs font-bold text-slate-700 mb-1">
              <span>1. Jumlah Bintik Matahari (Sunspot)</span>
              <span class="text-amber-600">Rentang: 0 – 350</span>
            </label>
            <input id="inSunspot" type="number" step="1" min="0" max="500" value="135"
              class="w-full px-4 py-2.5 rounded-2xl bg-slate-50 border border-slate-200 text-sm font-bold text-slate-900 focus:outline-none focus:border-amber-500" />
          </div>

          <div>
            <label class="flex justify-between text-xs font-bold text-slate-700 mb-1">
              <span>2. Fluks Puncak Sinar-X (W/m²)</span>
              <span class="text-pink-600">Contoh: 1e-7 (B), 3.5e-5 (M), 5e-4 (X)</span>
            </label>
            <input id="inXray" type="number" step="any" min="1e-9" max="1e-2" value="0.000035"
              class="w-full px-4 py-2.5 rounded-2xl bg-slate-50 border border-slate-200 text-sm font-bold text-slate-900 focus:outline-none focus:border-pink-500" />
          </div>

          <div>
            <label class="flex justify-between text-xs font-bold text-slate-700 mb-1">
              <span>3. Kecepatan Angin Matahari (km/s)</span>
              <span class="text-sky-600">Normal: 300–450 km/s</span>
            </label>
            <input id="inWind" type="number" step="5" min="200" max="1500" value="610"
              class="w-full px-4 py-2.5 rounded-2xl bg-slate-50 border border-slate-200 text-sm font-bold text-slate-900 focus:outline-none focus:border-sky-500" />
          </div>
        </div>

        <button onclick="runPrediction()" class="w-full py-3.5 rounded-2xl bg-gradient-to-r from-amber-500 via-orange-500 to-rose-500 hover:opacity-95 text-white text-sm font-extrabold shadow-lg transition cursor-pointer">
          🚀 Prediksi Dampak ke Bumi
        </button>
      </div>

      <!-- Diagnosis & Visual Output Panel -->
      <div class="lg:col-span-7 space-y-6">
        <!-- Indikator Warna Diagnosis -->
        <div id="diagBox" class="cute-card p-6 border-2 border-amber-300 bg-amber-50/70 transition-all">
          <div class="flex flex-wrap items-center justify-between gap-4">
            <div>
              <span id="diagBadge" class="inline-block px-3 py-1 rounded-full text-xs font-extrabold uppercase bg-amber-200 text-amber-900">
                DIAGNOSIS MACHINE LEARNING
              </span>
              <h3 id="diagLevel" class="text-2xl font-extrabold text-slate-900 mt-2">
                BADAI GEOMAGNETIK SEDANG (G1–G2 Storm)
              </h3>
            </div>
            <div class="flex gap-3">
              <div class="bg-white/90 px-4 py-2.5 rounded-2xl border border-slate-200 text-center">
                <div class="text-[11px] font-bold text-slate-500">PREDIKSI Kp</div>
                <div id="diagKp" class="text-2xl font-extrabold text-indigo-700">5.35</div>
              </div>
              <div class="bg-white/90 px-4 py-2.5 rounded-2xl border border-slate-200 text-center">
                <div class="text-[11px] font-bold text-slate-500">ESTIMASI Dst</div>
                <div id="diagDst" class="text-2xl font-extrabold text-rose-600">-98 nT</div>
              </div>
            </div>
          </div>

          <p id="diagSummary" class="text-sm text-slate-700 mt-3 leading-relaxed font-medium">
            Partikel berenergi tinggi mengguncang perisai magnetik Bumi. Badai geomagnetik aktif sedang berlangsung!
          </p>

          <!-- Dampak Infrastruktur -->
          <div class="grid grid-cols-1 md:grid-cols-3 gap-3 mt-5">
            <div class="bg-white/95 p-3.5 rounded-2xl border border-slate-200/80">
              <div class="text-xs font-extrabold text-slate-800 mb-1">🛰️ Satelit & Radio</div>
              <p id="impSatelit" class="text-xs text-slate-600 leading-relaxed">-</p>
            </div>
            <div class="bg-white/95 p-3.5 rounded-2xl border border-slate-200/80">
              <div class="text-xs font-extrabold text-slate-800 mb-1">📍 Navigasi GPS</div>
              <p id="impGps" class="text-xs text-slate-600 leading-relaxed">-</p>
            </div>
            <div class="bg-white/95 p-3.5 rounded-2xl border border-slate-200/80">
              <div class="text-xs font-extrabold text-slate-800 mb-1">⚡ Jaringan Listrik</div>
              <p id="impListrik" class="text-xs text-slate-600 leading-relaxed">-</p>
            </div>
          </div>
        </div>

        <!-- Grafik Visualisasi Hasil Prediksi -->
        <div class="cute-card p-5">
          <div class="flex items-center justify-between mb-2">
            <h3 class="text-base font-extrabold text-slate-800">📊 Grafik Skala Keparahan Badai Geomagnetik (Kp Index 0–9)</h3>
            <span id="diagFlareTag" class="px-3 py-1 rounded-full bg-pink-100 text-pink-800 text-xs font-bold">Kelas M3.5</span>
          </div>
          <div class="h-52">
            <canvas id="predictChart"></canvas>
          </div>
        </div>
      </div>
    </div>
  </main>

  <script>
    // =========================================================================
    // 1. THREE.JS 3D INTERACTIVE SUNSPOT VISUALIZATION
    // =========================================================================
    let sunScene, sunCamera, sunRenderer, sunMesh, coronaMesh, spotGroup, windParticles;
    let isDragging = false, prevMouse = { x: 0, y: 0 };

    function initSun3D() {
      const container = document.getElementById("sun3dContainer");
      const w = container.clientWidth || 400;
      const h = container.clientHeight || 240;

      sunScene = new THREE.Scene();
      sunCamera = new THREE.PerspectiveCamera(45, w / h, 0.1, 1000);
      sunCamera.position.z = 4.2;

      sunRenderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      sunRenderer.setSize(w, h);
      sunRenderer.setPixelRatio(window.devicePixelRatio);
      container.appendChild(sunRenderer.domElement);

      // Bola Matahari utama dengan tekstur prosedural fotosfer
      const canvasTex = document.createElement("canvas");
      canvasTex.width = 512;
      canvasTex.height = 256;
      const ctx = canvasTex.getContext("2d");
      const grad = ctx.createLinearGradient(0, 0, 512, 256);
      grad.addColorStop(0, "#F59E0B");
      grad.addColorStop(0.5, "#EA580C");
      grad.addColorStop(1, "#FBBF24");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 512, 256);
      for (let i = 0; i < 1600; i++) {
        ctx.fillStyle = i % 2 === 0 ? "rgba(254, 240, 138, 0.16)" : "rgba(180, 83, 9, 0.16)";
        ctx.beginPath();
        ctx.arc(Math.random() * 512, Math.random() * 256, Math.random() * 4 + 1, 0, Math.PI * 2);
        ctx.fill();
      }
      const sunTexture = new THREE.CanvasTexture(canvasTex);

      const sunGeo = new THREE.SphereGeometry(1.35, 48, 48);
      const sunMat = new THREE.MeshBasicMaterial({ map: sunTexture });
      sunMesh = new THREE.Mesh(sunGeo, sunMat);
      sunScene.add(sunMesh);

      // Korona / atmosfer luar bercahaya
      const coronaGeo = new THREE.SphereGeometry(1.52, 32, 32);
      const coronaMat = new THREE.MeshBasicMaterial({
        color: 0xFB923C,
        transparent: true,
        opacity: 0.22,
        side: THREE.BackSide
      });
      coronaMesh = new THREE.Mesh(coronaGeo, coronaMat);
      sunScene.add(coronaMesh);

      // Grup bintik Matahari (Sunspots) 3D
      spotGroup = new THREE.Group();
      sunMesh.add(spotGroup);

      // Partikel angin Matahari
      const pGeo = new THREE.BufferGeometry();
      const pCount = 180;
      const pPos = new Float32Array(pCount * 3);
      for (let i = 0; i < pCount; i++) {
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        const r = 1.65 + Math.random() * 2.2;
        pPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
        pPos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
        pPos[i * 3 + 2] = r * Math.cos(phi);
      }
      pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
      const pMat = new THREE.PointsMaterial({ color: 0xFDE68A, size: 0.04, transparent: true, opacity: 0.8 });
      windParticles = new THREE.Points(pGeo, pMat);
      sunScene.add(windParticles);

      // Interaksi drag mouse
      container.addEventListener("mousedown", (e) => { isDragging = true; prevMouse = { x: e.clientX, y: e.clientY }; });
      window.addEventListener("mouseup", () => { isDragging = false; });
      window.addEventListener("mousemove", (e) => {
        if (!isDragging) return;
        sunMesh.rotation.y += (e.clientX - prevMouse.x) * 0.008;
        sunMesh.rotation.x += (e.clientY - prevMouse.y) * 0.008;
        prevMouse = { x: e.clientX, y: e.clientY };
      });

      updateSun3DSpots(70, 1e-6);
      animateSun3D();
    }

    function updateSun3DSpots(sunspotCount, xrayFlux) {
      if (!spotGroup) return;
      while (spotGroup.children.length > 0) {
        spotGroup.remove(spotGroup.children[0]);
      }
      const numSpots = Math.min(Math.max(Math.round(sunspotCount / 4.5), 0), 75);
      for (let i = 0; i < numSpots; i++) {
        // Sabuk lintang sunspot realistis (-35 deg sampai +35 deg)
        const lat = ((Math.random() - 0.5) * 70) * (Math.PI / 180);
        const lon = Math.random() * Math.PI * 2;
        const radius = 1.352;

        const x = radius * Math.cos(lat) * Math.cos(lon);
        const y = radius * Math.sin(lat);
        const z = radius * Math.cos(lat) * Math.sin(lon);

        const spotSize = 0.03 + Math.random() * 0.045;
        const spotGeo = new THREE.CircleGeometry(spotSize, 16);
        const spotMat = new THREE.MeshBasicMaterial({ color: 0x271005, side: THREE.DoubleSide });
        const spot = new THREE.Mesh(spotGeo, spotMat);
        spot.position.set(x, y, z);
        spot.lookAt(0, 0, 0);
        spotGroup.add(spot);
      }

      // Ubah intensitas korona berdasarkan fluks sinar-X
      let flareLabel = "Tenang";
      if (xrayFlux >= 1e-4) {
        coronaMesh.material.color.setHex(0xEF4444);
        coronaMesh.material.opacity = 0.48;
        flareLabel = "Kelas X (Ekstrem)";
      } else if (xrayFlux >= 1e-5) {
        coronaMesh.material.color.setHex(0xF97316);
        coronaMesh.material.opacity = 0.35;
        flareLabel = "Kelas M (Aktif)";
      } else {
        coronaMesh.material.color.setHex(0xFB923C);
        coronaMesh.material.opacity = 0.22;
        flareLabel = "Normal";
      }
      document.getElementById("sun3dStatus").innerText = `Spot Aktif: ${Math.round(sunspotCount)} | Flare: ${flareLabel}`;
    }

    function animateSun3D() {
      requestAnimationFrame(animateSun3D);
      if (sunMesh && !isDragging) {
        sunMesh.rotation.y += 0.0035;
      }
      if (windParticles) {
        windParticles.rotation.y -= 0.002;
        windParticles.rotation.x += 0.001;
      }
      if (sunRenderer && sunScene && sunCamera) {
        sunRenderer.render(sunScene, sunCamera);
      }
    }

    // =========================================================================
    // 2. TAB SWITCHING & YEAR DROPDOWN SETUP
    // =========================================================================
    function switchTab(tabId) {
      document.getElementById("tab1").classList.toggle("hidden", tabId !== "tab1");
      document.getElementById("tab2").classList.toggle("hidden", tabId !== "tab2");
      document.getElementById("btnTab1").className = tabId === "tab1"
        ? "tab-btn-active px-5 py-2.5 rounded-2xl text-sm font-bold transition flex items-center gap-2 cursor-pointer"
        : "tab-btn-inactive px-5 py-2.5 rounded-2xl text-sm font-bold transition flex items-center gap-2 cursor-pointer";
      document.getElementById("btnTab2").className = tabId === "tab2"
        ? "tab-btn-active px-5 py-2.5 rounded-2xl text-sm font-bold transition flex items-center gap-2 cursor-pointer"
        : "tab-btn-inactive px-5 py-2.5 rounded-2xl text-sm font-bold transition flex items-center gap-2 cursor-pointer";
    }

    function populateYears() {
      const sSel = document.getElementById("startYear");
      const eSel = document.getElementById("endYear");
      for (let y = 1996; y <= 2026; y++) {
        const opt1 = new Option(y, y, y === 2014, y === 2014);
        const opt2 = new Option(y, y, y === 2025, y === 2025);
        sSel.add(opt1);
        eSel.add(opt2);
      }
    }

    // =========================================================================
    // 3. TAB 1 CHARTS (TREND, SCATTER, TIME-LAG)
    // =========================================================================
    let chartInstances = {};
    function destroyChart(id) {
      if (chartInstances[id]) {
        chartInstances[id].destroy();
      }
    }

    async function loadExploreData() {
      const sy = document.getElementById("startYear").value;
      const ey = document.getElementById("endYear").value;
      const res = await fetch(`/api/explore?start_year=${sy}&end_year=${ey}`);
      const data = await res.json();
      if (data.error) return alert(data.error);

      document.getElementById("periodBadge").innerText = `Periode: ${data.start_year}–${data.end_year} (${data.total_days.toLocaleString()} hari)`;
      document.getElementById("rSpotFlux").innerText = `r = ${data.correlations.spot_flux >= 0 ? "+" : ""}${data.correlations.spot_flux}`;
      document.getElementById("rWindKp").innerText = `r = ${data.correlations.wind_kp >= 0 ? "+" : ""}${data.correlations.wind_kp}`;
      document.getElementById("rFluxLag").innerText = `r = ${data.correlations.flux_kp_best_lag >= 0 ? "+" : ""}${data.correlations.flux_kp_best_lag}`;
      document.getElementById("statExtreme").innerText = `Kp ${data.max_kp}`;
      document.getElementById("statSub").innerText = `Min Dst: ${data.min_dst} nT`;

      document.getElementById("badgeSpotFlux").innerText = `r = ${data.correlations.spot_flux}`;
      document.getElementById("badgeWindKp").innerText = `r = ${data.correlations.wind_kp}`;
      document.getElementById("badgeSpotKp").innerText = `r = ${data.correlations.spot_kp}`;

      updateSun3DSpots(data.avg_sunspot, 1e-6);

      // 1. Trend Chart
      destroyChart("trendChart");
      chartInstances["trendChart"] = new Chart(document.getElementById("trendChart"), {
        type: "line",
        data: {
          labels: data.trends.labels,
          datasets: [
            {
              label: "Bintik Matahari (Sunspot)",
              data: data.trends.sunspot,
              borderColor: "#F59E0B",
              backgroundColor: "rgba(245, 158, 11, 0.14)",
              fill: true,
              tension: 0.3,
              yAxisID: "ySun"
            },
            {
              label: "Kecepatan Angin Matahari (km/s)",
              data: data.trends.wind,
              borderColor: "#0284C7",
              borderDash: [4, 4],
              tension: 0.3,
              yAxisID: "yWind"
            },
            {
              label: "Indeks Geomagnetik Kp (0–9)",
              data: data.trends.kp,
              borderColor: "#7C3AED",
              borderWidth: 2.5,
              tension: 0.3,
              yAxisID: "yKp"
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          scales: {
            ySun: { type: "linear", position: "left", title: { display: true, text: "Sunspot" } },
            yWind: { type: "linear", position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Wind (km/s)" } },
            yKp: { type: "linear", position: "right", min: 0, max: 6, grid: { drawOnChartArea: false }, title: { display: true, text: "Kp Index" } }
          }
        }
      });

      // 2. Scatter Sunspot vs Log10 Flux
      destroyChart("scatterSpotFluxChart");
      chartInstances["scatterSpotFluxChart"] = new Chart(document.getElementById("scatterSpotFluxChart"), {
        type: "scatter",
        data: {
          datasets: [
            { label: "Observasi Harian", data: data.scatter.spot_flux, backgroundColor: "rgba(245, 158, 11, 0.45)", pointRadius: 3 },
            { label: "Garis Regresi", data: data.scatter.spot_flux_line, type: "line", borderColor: "#B45309", borderWidth: 2.5, pointRadius: 0 }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: {
            x: { title: { display: true, text: "Jumlah Sunspot" } },
            y: { title: { display: true, text: "Log10 Fluks Sinar-X (W/m²)" } }
          }
        }
      });

      // 3. Scatter Wind vs Kp
      destroyChart("scatterWindKpChart");
      chartInstances["scatterWindKpChart"] = new Chart(document.getElementById("scatterWindKpChart"), {
        type: "scatter",
        data: {
          datasets: [
            { label: "Observasi Harian", data: data.scatter.wind_kp, backgroundColor: "rgba(2, 132, 199, 0.45)", pointRadius: 3 },
            { label: "Garis Regresi", data: data.scatter.wind_kp_line, type: "line", borderColor: "#1D4ED8", borderWidth: 2.5, pointRadius: 0 }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: {
            x: { title: { display: true, text: "Kecepatan Angin Matahari (km/s)" } },
            y: { min: 0, max: 9, title: { display: true, text: "Indeks Kp (0–9)" } }
          }
        }
      });

      // 4. Time-Lag Bar Chart
      destroyChart("lagChart");
      chartInstances["lagChart"] = new Chart(document.getElementById("lagChart"), {
        type: "bar",
        data: {
          labels: data.correlations.lag_labels,
          datasets: [
            { label: "Fluks Sinar-X → Kp", data: data.correlations.r_flux_lags, backgroundColor: "#EC4899", borderRadius: 8 },
            { label: "Sunspot → Kp", data: data.correlations.r_spot_lags, backgroundColor: "#F59E0B", borderRadius: 8 },
            { label: "Angin Matahari → Kp", data: data.correlations.r_wind_lags, backgroundColor: "#0284C7", borderRadius: 8 }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: { y: { min: 0, max: 0.85, title: { display: true, text: "Korelasi Pearson (r)" } } }
        }
      });

      // 5. Scatter Sunspot vs Kp
      destroyChart("scatterSpotKpChart");
      chartInstances["scatterSpotKpChart"] = new Chart(document.getElementById("scatterSpotKpChart"), {
        type: "scatter",
        data: {
          datasets: [
            { label: "Observasi Harian", data: data.scatter.spot_kp, backgroundColor: "rgba(124, 58, 237, 0.42)", pointRadius: 3 },
            { label: "Garis Regresi", data: data.scatter.spot_kp_line, type: "line", borderColor: "#5B21B6", borderWidth: 2.5, pointRadius: 0 }
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          scales: {
            x: { title: { display: true, text: "Jumlah Sunspot" } },
            y: { min: 0, max: 9, title: { display: true, text: "Indeks Kp (0–9)" } }
          }
        }
      });
    }

    // =========================================================================
    // 4. TAB 2 PRESETS & ML PREDICTION
    // =========================================================================
    function applyPreset(type) {
      if (type === "quiet") {
        document.getElementById("inSunspot").value = 12;
        document.getElementById("inXray").value = 0.00000015;
        document.getElementById("inWind").value = 340;
      } else if (type === "moderate") {
        document.getElementById("inSunspot").value = 135;
        document.getElementById("inXray").value = 0.000035;
        document.getElementById("inWind").value = 610;
      } else if (type === "extreme") {
        document.getElementById("inSunspot").value = 260;
        document.getElementById("inXray").value = 0.0005;
        document.getElementById("inWind").value = 880;
      }
      runPrediction();
    }

    async function runPrediction() {
      const sunspot = parseFloat(document.getElementById("inSunspot").value || 0);
      const xray_flux = parseFloat(document.getElementById("inXray").value || 1e-8);
      const wind_speed = parseFloat(document.getElementById("inWind").value || 350);

      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sunspot, xray_flux, wind_speed })
      });
      const out = await res.json();

      updateSun3DSpots(sunspot, xray_flux);

      const box = document.getElementById("diagBox");
      const badge = document.getElementById("diagBadge");
      const themes = {
        green:  { box: "cute-card p-6 border-2 border-emerald-400 bg-emerald-50/80 transition-all", badge: "inline-block px-3 py-1 rounded-full text-xs font-extrabold uppercase bg-emerald-200 text-emerald-900", bar: "#10B981" },
        yellow: { box: "cute-card p-6 border-2 border-yellow-400 bg-yellow-50/80 transition-all",   badge: "inline-block px-3 py-1 rounded-full text-xs font-extrabold uppercase bg-yellow-200 text-yellow-900", bar: "#EAB308" },
        orange: { box: "cute-card p-6 border-2 border-amber-400 bg-amber-50/80 transition-all",     badge: "inline-block px-3 py-1 rounded-full text-xs font-extrabold uppercase bg-amber-200 text-amber-900", bar: "#F97316" },
        red:    { box: "cute-card p-6 border-2 border-rose-500 bg-rose-50/85 transition-all",       badge: "inline-block px-3 py-1 rounded-full text-xs font-extrabold uppercase bg-rose-200 text-rose-900", bar: "#EF4444" }
      };
      const t = themes[out.theme] || themes.green;
      box.className = t.box;
      badge.className = t.badge;

      document.getElementById("diagLevel").innerText = out.level;
      document.getElementById("diagKp").innerText = out.predicted_kp.toFixed(2);
      document.getElementById("diagDst").innerText = `${out.predicted_dst} nT`;
      document.getElementById("diagSummary").innerText = out.summary;
      document.getElementById("diagFlareTag").innerText = out.flare_class;

      document.getElementById("impSatelit").innerText = out.impacts.satelit;
      document.getElementById("impGps").innerText = out.impacts.gps;
      document.getElementById("impListrik").innerText = out.impacts.listrik;

      destroyChart("predictChart");
      chartInstances["predictChart"] = new Chart(document.getElementById("predictChart"), {
        type: "bar",
        data: {
          labels: ["Prediksi Saat Ini", "Batas Waspada (Kp 4)", "Ambang Badai (Kp 5)", "Badai Ekstrem (Kp 8)"],
          datasets: [{
            label: "Skala Indeks Kp (0–9)",
            data: [out.predicted_kp, 4.0, 5.0, 8.0],
            backgroundColor: [t.bar, "#FDE047", "#FB923C", "#F43F5E"],
            borderRadius: 10
          }]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          scales: { x: { min: 0, max: 9, title: { display: true, text: "Nilai Indeks Kp (0–9)" } } },
          plugins: { legend: { display: false } }
        }
      });
    }

    // Init saat halaman dimuat
    window.addEventListener("DOMContentLoaded", () => {
      populateYears();
      initSun3D();
      loadExploreData();
      runPrediction();
    });
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
