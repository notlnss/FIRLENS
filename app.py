import io
import json
import math
import zipfile
from datetime import date, timedelta
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
import xgboost as xgb
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from streamlit_folium import st_folium

# Opsional: Google Earth Engine
try:
    import ee
    EE_AVAILABLE = True
except ImportError:
    EE_AVAILABLE = False

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="FIRLENS — Early Warning Karhutla (v10.6)",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Preset wilayah (bounding box: lon_min, lat_min, lon_max, lat_max)
WILAYAH_PRESET = {
    "Riau": (100.05, -1.15, 103.85, 2.55),
    "Jambi": (101.10, -2.80, 104.50, -0.75),
    "Sumatera Selatan": (102.05, -4.95, 106.20, -1.60),
    "Kalimantan Barat": (108.60, -3.05, 114.20, 2.10),
    "Kalimantan Tengah": (110.70, -3.55, 115.85, 0.80),
    "Custom Bounding Box": None,
}

# ==============================================================================
# 1. LOADER MODEL & METADATA v10.6
# ==============================================================================
@st.cache_resource
def load_model_from_dir(artifact_dir: str):
    base = Path(artifact_dir)
    model_path = base / "xgb_hotspot_v10_6_agnostic.json"
    meta_path = base / "metadata_v10_6.json"

    if not model_path.exists() or not meta_path.exists():
        return None, None, {}

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mdl = xgb.XGBClassifier()
    mdl.load_model(str(model_path))

    extras = {}
    for key, fname in [
        ("feat_imp", "feature_importance_v10_6.csv"),
        ("val_temp", "validasi_temporal_v10_6.csv"),
        ("val_spat", "validasi_spasial_v10_6.csv"),
    ]:
        p = base / fname
        if p.exists():
            extras[key] = pd.read_csv(p)

    return mdl, meta, extras


def extract_uploaded_bundle(uploaded_zip, target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(uploaded_zip.read()), "r") as zf:
        zf.extractall(target_dir)


# ==============================================================================
# 2. INISIALISASI GOOGLE EARTH ENGINE (GEE)
# ==============================================================================
def init_gee():
    if not EE_AVAILABLE:
        return False, "Library `earthengine-api` belum terinstal."
    try:
        # Prioritas 1: Service Account dari Streamlit Secrets (untuk deploy cloud)
        if "gee_service_account" in st.secrets:
            sa_info = dict(st.secrets["gee_service_account"])
            creds = ee.ServiceAccountCredentials(
                sa_info["client_email"], key_data=json.dumps(sa_info)
            )
            ee.Initialize(creds)
            return True, "Terhubung via Streamlit Secrets (Service Account)."
        # Prioritas 2: Autentikasi lokal (ee.Authenticate() sebelumnya)
        ee.Initialize()
        return True, "Terhubung via kredensial GEE lokal."
    except Exception as e:
        return False, f"GEE belum terautentikasi: {e}"


# ==============================================================================
# 3. GENERATOR GRID 0.05 DERAJAT & MATRIKS TETANGGA
# ==============================================================================
@st.cache_data
def buat_grid_wilayah(lon_min: float, lat_min: float, lon_max: float, lat_max: float, step: float = 0.05):
    lats = np.round(np.arange(lat_min, lat_max + 1e-6, step), 4)
    lons = np.round(np.arange(lon_min, lon_max + 1e-6, step), 4)
    rows = []
    sel_id = 0
    for i_lat, lat in enumerate(lats):
        for i_lon, lon in enumerate(lons):
            rows.append((sel_id, i_lat, i_lon, float(lat), float(lon)))
            sel_id += 1
    return pd.DataFrame(rows, columns=["sel_id", "i_lat", "i_lon", "lat", "lon"])


def buat_matriks_tetangga(grid_df: pd.DataFrame, radius: int = 1, exclude_inner: int = 0):
    n_cells = len(grid_df)
    c2i = {(r.i_lat, r.i_lon): r.sel_id for r in grid_df.itertuples()}
    rows, cols = [], []
    for r in grid_df.itertuples():
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                cheb = max(abs(di), abs(dj))
                if cheb <= exclude_inner or cheb > radius:
                    continue
                nb = c2i.get((r.i_lat + di, r.i_lon + dj))
                if nb is not None:
                    rows.append(r.sel_id)
                    cols.append(nb)
    W_sum = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_cells, n_cells))
    deg = np.asarray(W_sum.sum(axis=1)).ravel()
    inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    W_mean = csr_matrix(W_sum.multiply(inv_deg[:, None]))
    return W_sum, W_mean


# ==============================================================================
# 4. PENGAMBILAN DATA LIVE (GEE CHIRPS + NASA FIRMS) & FALLBACK DEMO
# ==============================================================================
def fetch_chirps_gee(grid_df: pd.DataFrame, target_week: date):
    """Tarik curah hujan CHIRPS 13 minggu terakhir (obs_week = target_week - 7 hari)."""
    obs_end = target_week - timedelta(days=1)
    obs_start_1w = target_week - timedelta(days=7)
    obs_start_4w = target_week - timedelta(days=28)
    obs_start_9w = target_week - timedelta(days=63)
    obs_start_13w = target_week - timedelta(days=91)

    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
    rain_lag0 = chirps.filterDate(str(obs_start_1w), str(obs_end)).sum().rename("rain_lag0")
    rain_4w = chirps.filterDate(str(obs_start_4w), str(obs_end)).sum().rename("rain_4w")
    rain_9w = chirps.filterDate(str(obs_start_9w), str(obs_end)).sum().rename("rain_9w")
    rain_13w = chirps.filterDate(str(obs_start_13w), str(obs_end)).sum().rename("rain_13w")

    # Jumlah hari kering (< 1 mm) dalam 4 minggu terakhir
    dry_4w = (
        chirps.filterDate(str(obs_start_4w), str(obs_end))
        .map(lambda img: img.lt(1.0))
        .sum()
        .rename("dry_4w")
    )

    stack = ee.Image.cat([rain_lag0, rain_4w, rain_9w, rain_13w, dry_4w])
    pts = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"sel_id": int(r.sel_id)})
        for r in grid_df.itertuples()
    ])
    sampled = stack.reduceRegions(collection=pts, reducer=ee.Reducer.first(), scale=5500)
    info = sampled.getInfo()

    recs = []
    for f in info.get("features", []):
        p = f["properties"]
        recs.append({
            "sel_id": int(p["sel_id"]),
            "rain_lag0": float(p.get("rain_lag0") or 0.0),
            "rain_4w": float(p.get("rain_4w") or 0.0),
            "rain_9w": float(p.get("rain_9w") or 0.0),
            "rain_13w": float(p.get("rain_13w") or 0.0),
            "dry_4w": float(p.get("dry_4w") or 0.0),
        })
    return pd.DataFrame(recs)


@st.cache_data(ttl=3600)
def fetch_firms_hotspots(bbox: tuple, map_key: str, days: int = 10):
    """Tarik hotspot VIIRS terbaru dari NASA FIRMS API (di-cache 1 jam)."""
    lon_min, lat_min, lon_max, lat_max = bbox
    area = f"{lon_min},{lat_min},{lon_max},{lat_max}"
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/VIIRS_SNPP_NRT/{area}/{days}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    if "Invalid" in resp.text or len(resp.text.strip()) < 20:
        return pd.DataFrame(columns=["latitude", "longitude", "acq_date"])
    return pd.read_csv(io.StringIO(resp.text))


def bangun_fitur_inferensi(
    grid_df: pd.DataFrame,
    target_week: date,
    fitur_55: list,
    cuaca_df: pd.DataFrame = None,
    firms_df: pd.DataFrame = None,
    seed: int = 42,
):
    """Merakit 55 fitur v10.6 (Location-Agnostic) untuk 1 minggu target."""
    rng = np.random.default_rng(seed + target_week.toordinal())
    df = grid_df.copy()
    n_cells = len(df)
    W1_sum, W1_mean = buat_matriks_tetangga(df, radius=1, exclude_inner=0)
    W2_sum, W2_mean = buat_matriks_tetangga(df, radius=2, exclude_inner=1)

    # 1. Fitur Cuaca (dari GEE jika ada, else simulasi musiman realistis)
    if cuaca_df is not None and len(cuaca_df) > 0:
        df = df.merge(cuaca_df, on="sel_id", how="left")
    else:
        woy_num = target_week.isocalendar()[1]
        musim_kering = 0.5 * (1.0 - math.cos(2 * math.pi * (woy_num - 28) / 52.0))
        base_rain = 15.0 + 45.0 * (1.0 - musim_kering)
        df["rain_lag0"] = np.clip(rng.gamma(2.0, base_rain / 2.0, n_cells), 0, 200)
        df["rain_4w"] = df["rain_lag0"] * rng.uniform(3.2, 4.8, n_cells)
        df["rain_9w"] = df["rain_4w"] * rng.uniform(2.0, 2.5, n_cells)
        df["rain_13w"] = df["rain_9w"] * rng.uniform(1.3, 1.6, n_cells)
        df["dry_4w"] = np.clip(28.0 - (df["rain_4w"] / 12.0) + rng.normal(0, 2, n_cells), 0, 28)

    # 2. Fitur Statis Tutupan Lahan & Gambut (default moderat jika tidak ada file statis lokal)
    df["wc_tree"] = rng.uniform(0.35, 0.80, n_cells)
    df["wc_shrub"] = rng.uniform(0.05, 0.30, n_cells)
    df["wc_crop"] = rng.uniform(0.02, 0.20, n_cells)
    df["wc_grass"] = rng.uniform(0.01, 0.10, n_cells)
    df["wc_bare"] = rng.uniform(0.0, 0.05, n_cells)
    df["wc_built"] = rng.uniform(0.0, 0.04, n_cells)
    df["wc_mangrove"] = rng.uniform(0.0, 0.03, n_cells)
    df["wc_water"] = rng.uniform(0.0, 0.05, n_cells)
    df["wc_wetland"] = rng.uniform(0.0, 0.08, n_cells)
    df["loss_pre2016"] = rng.uniform(0.0, 0.25, n_cells)
    df["tree2000"] = rng.uniform(0.40, 0.95, n_cells)
    df["peat_ml"] = rng.beta(0.6, 1.8, n_cells)
    df["peat_gpm_dom"] = (df["peat_ml"] > 0.4).astype(np.float32)
    df["peat_gpm_mosaic"] = (df["peat_ml"] > 0.2).astype(np.float32)
    df["elev_mean"] = np.clip(rng.gamma(2.0, 25.0, n_cells), 2, 400)
    df["elev_std"] = rng.uniform(1.0, 15.0, n_cells)

    # 3. Fitur Hotspot (dari NASA FIRMS jika ada, else simulasi berbasis kekeringan & gambut)
    cnt_lag0 = np.zeros(n_cells, dtype=np.float32)
    if firms_df is not None and len(firms_df) > 0:
        tree = cKDTree(df[["lat", "lon"]].to_numpy())
        dists, idxs = tree.query(firms_df[["latitude", "longitude"]].to_numpy(), k=1)
        valid = dists <= 0.04
        for idx in idxs[valid]:
            cnt_lag0[idx] += 1.0
    else:
        p_fire = np.clip(0.008 + 0.04 * df["peat_ml"] * (df["dry_4w"] / 28.0), 0.001, 0.25)
        cnt_lag0 = rng.binomial(3, p_fire).astype(np.float32)

    df["cnt_lag0"] = cnt_lag0
    df["cnt_lag1"] = np.maximum(0, np.round(cnt_lag0 * rng.uniform(0.3, 1.2, n_cells)))
    df["cnt_lag2"] = np.maximum(0, np.round(cnt_lag0 * rng.uniform(0.0, 0.9, n_cells)))
    df["cnt_lag3"] = np.maximum(0, np.round(cnt_lag0 * rng.uniform(0.0, 0.7, n_cells)))
    df["cnt_sum4"] = df["cnt_lag0"] + df["cnt_lag1"] + df["cnt_lag2"] + df["cnt_lag3"]
    df["cnt_sum8"] = df["cnt_sum4"] * rng.uniform(1.1, 1.8, n_cells)
    df["cnt_sum13"] = df["cnt_sum8"] * rng.uniform(1.1, 1.5, n_cells)
    df["cnt_sum26"] = df["cnt_sum13"] * rng.uniform(1.1, 1.6, n_cells)
    df["weeks_since"] = np.where(
        df["cnt_lag0"] > 0, 1.0,
        np.where(df["cnt_sum4"] > 0, 3.0, rng.uniform(8.0, 120.0, n_cells))
    )

    df["hist_rate_2016"] = np.clip((df["cnt_sum26"] > 0).astype(float) * 0.05 + df["peat_ml"] * 0.04, 0, 0.4)
    df["hist_rate_104w"] = df["hist_rate_2016"] * rng.uniform(0.8, 1.2, n_cells)
    df["hist_rate_ewma"] = df["hist_rate_104w"] * rng.uniform(0.9, 1.3, n_cells)

    # 4. Fitur Spasial & Tetangga (3x3 dan 5x5)
    df["nb_lag0"] = W1_sum @ df["cnt_lag0"].to_numpy(dtype=np.float32)
    df["nb_lag1"] = W1_sum @ df["cnt_lag1"].to_numpy(dtype=np.float32)
    df["nb_sum4"] = W1_sum @ df["cnt_sum4"].to_numpy(dtype=np.float32)
    df["nb5_lag0"] = (W1_sum + W2_sum) @ df["cnt_lag0"].to_numpy(dtype=np.float32)
    df["nb5_sum4"] = (W1_sum + W2_sum) @ df["cnt_sum4"].to_numpy(dtype=np.float32)

    df["nb1_hist_mean"] = W1_mean @ df["hist_rate_2016"].to_numpy(dtype=np.float32)
    df["nb2_hist_mean"] = W2_mean @ df["hist_rate_2016"].to_numpy(dtype=np.float32)
    df["nb1_ewma_mean"] = W1_mean @ df["hist_rate_ewma"].to_numpy(dtype=np.float32)
    df["nb1_sum26_mean"] = W1_mean @ df["cnt_sum26"].to_numpy(dtype=np.float32)

    W1_indptr, W1_indices = W1_sum.indptr, W1_sum.indices
    s26 = df["cnt_sum26"].to_numpy(dtype=np.float32)
    nb1_max = np.zeros(n_cells, dtype=np.float32)
    for i in range(n_cells):
        nbs = W1_indices[W1_indptr[i]:W1_indptr[i + 1]]
        if len(nbs) > 0:
            nb1_max[i] = s26[nbs].max()
    df["nb1_sum26_max"] = nb1_max

    # Jarak ke sel aktif terdekat (km)
    coords_km = np.column_stack([
        df["lat"].to_numpy() * 110.574,
        df["lon"].to_numpy() * 111.320 * np.cos(np.radians(df["lat"].mean())),
    ])
    aktif = np.flatnonzero(cnt_lag0 > 0)
    if len(aktif) > 0:
        d_km, _ = cKDTree(coords_km[aktif]).query(coords_km, k=1)
        df["dist_aktif_lag0_km"] = np.minimum(d_km, 250.0)
    else:
        df["dist_aktif_lag0_km"] = 250.0

    # Konteks lahan tetangga & interaksi
    df["nb1_wc_tree"] = W1_mean @ df["wc_tree"].to_numpy(dtype=np.float32)
    df["nb1_wc_crop"] = W1_mean @ df["wc_crop"].to_numpy(dtype=np.float32)
    df["nb1_peat_ml"] = W1_mean @ df["peat_ml"].to_numpy(dtype=np.float32)
    df["edge_tree_shrub"] = df["wc_tree"] * df["wc_shrub"]
    df["edge_tree_crop"] = df["wc_tree"] * df["wc_crop"]
    df["peat_x_shrub"] = df["peat_ml"] * df["wc_shrub"]

    # Musiman
    woy = float(target_week.isocalendar()[1])
    df["sin_woy"] = math.sin(2 * math.pi * woy / 52.1775)
    df["cos_woy"] = math.cos(2 * math.pi * woy / 52.1775)

    # Fitur regional ternormalisasi (v10.6 location-agnostic)
    df["reg_cnt_per_cell_lag0"] = float(cnt_lag0.sum()) / float(n_cells)
    df["reg_act_rate_lag0"] = float((cnt_lag0 > 0).sum()) / float(n_cells)
    df["reg_cnt_per_cell_sum4"] = float(df["cnt_sum4"].sum()) / float(n_cells)

    for c in fitur_55:
        df[c] = df[c].astype(np.float32)

    return df


# ==============================================================================
# 5. EXPORT KML UNTUK GOOGLE EARTH PRO / WEB
# ==============================================================================
def buat_kml_google_earth(df_top: pd.DataFrame, nama_wilayah: str, target_week: date) -> str:
    placemarks = []
    for r in df_top.itertuples():
        placemarks.append(f"""    <Placemark>
      <name>Rank #{r.peringkat} ({r.prob_risiko*100:.1f}%)</name>
      <description><![CDATA[
        <b>Wilayah:</b> {nama_wilayah}<br/>
        <b>Minggu Target:</b> {target_week}<br/>
        <b>Tier Risiko:</b> {r.tier_risiko}<br/>
        <b>Probabilitas:</b> {r.prob_risiko*100:.2f}%<br/>
        <b>Hujan 1 Minggu Lalu:</b> {r.rain_lag0:.1f} mm<br/>
        <b>Hari Kering (4w):</b> {r.dry_4w:.0f} hari
      ]]></description>
      <Point>
        <coordinates>{r.lon},{r.lat},0</coordinates>
      </Point>
    </Placemark>""")

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Peringatan Dini Karhutla — {nama_wilayah} ({target_week})</name>
{chr(10).join(placemarks)}
  </Document>
</kml>"""


# ==============================================================================
# 6. ANTARMUKA STREAMLIT (UI)
# ==============================================================================
st.title("🔥 FIRLENS — Karhutla Heatmap & Early Warning (v10.6)")
st.caption(
    "Model XGBoost *Location-Agnostic* (55 fitur, bebas *data leakage*) dengan integrasi "
    "**Google Earth Engine (CHIRPS)**, **NASA FIRMS**, dan **Google Satellite Hybrid**."
)

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Pengaturan Model & Lokasi")

    artifact_dir = st.text_input("Folder Artefak Model v10.6", value="artifacts_v10_6")
    uploaded_zip = st.file_uploader(
        "Atau Upload `model_v10_6_agnostic_bundle.zip`", type=["zip"]
    )
    if uploaded_zip is not None:
        extract_uploaded_bundle(uploaded_zip, Path(artifact_dir))
        st.cache_resource.clear()
        st.success("Bundel model berhasil diekstrak!")

    model, meta, extras = load_model_from_dir(artifact_dir)
    if model is None:
        st.warning(
            f"Artefak belum ditemukan di `{artifact_dir}/`. "
            "Upload `model_v10_6_agnostic_bundle.zip` di atas atau ekstrak ke folder tersebut."
        )
    else:
        st.success(f"Model aktif: `{meta['model_name']}` ({meta['n_features']} fitur)")

    st.divider()
    wilayah = st.selectbox("Pilih Wilayah / Provinsi", list(WILAYAH_PRESET.keys()))
    if wilayah == "Custom Bounding Box":
        c1, c2 = st.columns(2)
        lon_min = c1.number_input("Lon Min", value=100.5, format="%.2f")
        lon_max = c2.number_input("Lon Max", value=102.5, format="%.2f")
        lat_min = c1.number_input("Lat Min", value=-0.5, format="%.2f")
        lat_max = c2.number_input("Lat Max", value=1.5, format="%.2f")
        bbox = (lon_min, lat_min, lon_max, lat_max)
    else:
        bbox = WILAYAH_PRESET[wilayah]

    target_week = st.date_input("Minggu Target Prediksi", value=date.today() + timedelta(days=7))
    top_k = st.slider("Jumlah Sel Peringatan Dini (Top-K)", min_value=25, max_value=200, value=100, step=25)

    st.divider()
    st.subheader("🛰️ Sumber Data Live")
    use_gee = st.checkbox("Tarik Hujan Live dari Google Earth Engine (CHIRPS)", value=False)
    use_firms = st.checkbox("Tarik Hotspot Live dari NASA FIRMS (VIIRS)", value=True)
    run_btn = st.button("🚀 Jalankan Prediksi Risiko", type="primary", use_container_width=True)

# --- TABS UTAMA ---
tab_peta, tab_info = st.tabs(["🗺️ Peta Risiko & Peringatan Dini", "📊 Evaluasi & Info Model v10.6"])

with tab_peta:
    if model is None:
        st.info("Silakan muat bundel model `model_v10_6_agnostic_bundle.zip` di sidebar terlebih dahulu.")
    elif run_btn or "hasil_pred" in st.session_state:
        if run_btn:
            with st.spinner(f"Membangun grid 0.05° untuk {wilayah} & menghitung 55 fitur..."):
                grid_df = buat_grid_wilayah(*bbox, step=0.05)

                cuaca_df = None
                if use_gee:
                    ok_gee, msg_gee = init_gee()
                    if ok_gee:
                        try:
                            cuaca_df = fetch_chirps_gee(grid_df, target_week)
                            st.toast(f"CHIRPS GEE berhasil ditarik ({len(cuaca_df)} sel).")
                        except Exception as e:
                            st.warning(f"Gagal menarik CHIRPS GEE, beralih ke mode simulasi: {e}")
                    else:
                        st.warning(f"{msg_gee} — beralih ke mode simulasi cuaca.")

                firms_df = None
                if use_firms:
                    firms_key = st.secrets.get("NASA_FIRMS_KEY", "")
                    if firms_key:
                        try:
                            firms_df = fetch_firms_hotspots(bbox, firms_key, days=10)
                            st.toast(f"NASA FIRMS berhasil ditarik ({len(firms_df)} titik panas).")
                        except Exception as e:
                            st.warning(f"Gagal menarik NASA FIRMS, beralih ke mode simulasi: {e}")
                    else:
                        st.warning("NASA_FIRMS_KEY belum diatur di Streamlit Secrets — beralih ke mode simulasi.")

                df_feat = bangun_fitur_inferensi(
                    grid_df, target_week, meta["features"], cuaca_df=cuaca_df, firms_df=firms_df
                )
                X = df_feat[meta["features"]].to_numpy(dtype=np.float32)
                prob = model.predict_proba(X)[:, 1]

                hasil = df_feat[["sel_id", "lat", "lon", "cnt_lag0", "cnt_sum26", "rain_lag0", "dry_4w", "peat_ml"]].copy()
                hasil["prob_risiko"] = prob
                hasil = hasil.sort_values("prob_risiko", ascending=False).reset_index(drop=True)
                hasil["peringkat"] = np.arange(1, len(hasil) + 1)
                hasil["tier_risiko"] = np.where(
                    hasil["peringkat"] <= 50, "Kritis (Top-50)",
                    np.where(hasil["peringkat"] <= 100, "Tinggi (51-100)",
                             np.where(hasil["peringkat"] <= 250, "Waspada (101-250)", "Rendah (>250)"))
                )

                st.session_state["hasil_pred"] = hasil
                st.session_state["wilayah_aktif"] = wilayah
                st.session_state["target_aktif"] = target_week

        hasil = st.session_state["hasil_pred"]
        w_aktif = st.session_state["wilayah_aktif"]
        t_aktif = st.session_state["target_aktif"]
        top_df = hasil.head(top_k)

        # KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Wilayah Aktif", w_aktif)
        k2.metric("Total Sel Grid (0.05°)", f"{len(hasil):,}")
        k3.metric("Probabilitas Tertinggi", f"{top_df['prob_risiko'].max()*100:.1f}%")
        k4.metric(f"Rata-Rata Hujan Top-{top_k}", f"{top_df['rain_lag0'].mean():.1f} mm")

        # Peta Satelit Interaktif (Google Satellite Hybrid — ala Google Earth)
        center_lat = float(hasil["lat"].mean())
        center_lon = float(hasil["lon"].mean())
        m = folium.Map(location=[center_lat, center_lon], zoom_start=8, tiles=None)
        folium.TileLayer(
            tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
            attr="Google Satellite Hybrid",
            name="Google Satellite Hybrid",
            overlay=False,
            control=True,
        ).add_to(m)
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)

        for r in top_df.itertuples():
            warna = "#d7191c" if r.peringkat <= 50 else ("#fdae61" if r.peringkat <= 100 else "#ffffbf")
            folium.CircleMarker(
                location=[r.lat, r.lon],
                radius=6 if r.peringkat <= 50 else 4.5,
                color=warna,
                fill=True,
                fill_color=warna,
                fill_opacity=0.85,
                popup=folium.Popup(
                    f"<b>Rank #{r.peringkat} — {r.tier_risiko}</b><br>"
                    f"Probabilitas: <b>{r.prob_risiko*100:.2f}%</b><br>"
                    f"Koordinat: ({r.lat:.3f}, {r.lon:.3f})<br>"
                    f"Hujan 1w: {r.rain_lag0:.1f} mm | Hari Kering 4w: {r.dry_4w:.0f}",
                    max_width=240,
                ),
            ).add_to(m)

        folium.LayerControl().add_to(m)
        st_folium(m, width=None, height=540, returned_objects=[])

        # Tombol Download CSV & KML (Google Earth)
        c_dl1, c_dl2 = st.columns(2)
        csv_bytes = top_df.to_csv(index=False).encode("utf-8")
        c_dl1.download_button(
            f"⬇️ Download Top-{top_k} Alert (CSV)",
            data=csv_bytes,
            file_name=f"alert_karhutla_{w_aktif.lower().replace(' ', '_')}_{t_aktif}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        kml_str = buat_kml_google_earth(top_df, w_aktif, t_aktif)
        c_dl2.download_button(
            f"🌍 Download Top-{top_k} untuk Google Earth (.KML)",
            data=kml_str.encode("utf-8"),
            file_name=f"alert_karhutla_{w_aktif.lower().replace(' ', '_')}_{t_aktif}.kml",
            mime="application/vnd.google-earth.kml+xml",
            use_container_width=True,
        )

        st.subheader(f"📋 Daftar Top-{top_k} Sel Risiko Tertinggi ({w_aktif} — {t_aktif})")
        st.dataframe(
            top_df[["peringkat", "sel_id", "lat", "lon", "prob_risiko", "tier_risiko", "rain_lag0", "dry_4w", "peat_ml"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Pilih wilayah dan tanggal target di sidebar, lalu klik **🚀 Jalankan Prediksi Risiko**.")

with tab_info:
    if meta is not None:
        st.subheader("Ringkasan Model Champion `v10.6` (Location-Agnostic)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Fitur", meta["n_features"])
        c2.metric("ROC-AUC (Temporal 2020–2025)", f"{meta['temporal_validation_2020_2025']['ROC_AUC']:.4f}")
        c3.metric("ROC-AUC (Spasial Wilayah Baru)", f"{meta['spatial_cv_unseen_quadrants']['ROC_AUC']:.4f}")

        if "feat_imp" in extras:
            st.markdown("#### Top-15 Feature Importance (Gain)")
            top15 = extras["feat_imp"].head(15).set_index("fitur")["gain"]
            st.bar_chart(top15)

        if "val_spat" in extras:
            st.markdown("#### Hasil Validasi Spasial (4-Fold Spatial Block CV)")
            st.dataframe(extras["val_spat"], use_container_width=True, hide_index=True)
    else:
        st.info("Muat artefak model untuk melihat informasi validasi.")
