from pathlib import Path
import pickle
import re
import base64
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt


# ============================================================
# KONFIGURASI
# ============================================================

st.set_page_config(
    page_title="Forecasting Harga Pangan",
    page_icon="📈",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR

DATA_DIR = PROJECT_DIR / "data" / "raw"
MODEL_DIR = PROJECT_DIR / "models"

ARTIFACT_PATH = (
    PROJECT_DIR
    / "streamlit"
    / "artifacts"
    / "preprocessing_artifacts.pkl"
)


# ============================================================
# CUSTOM LAYERS
# DEFINISI HARUS SAMA DENGAN NOTEBOOK SAAT TRAINING
# ============================================================

from tensorflow.keras import layers

@keras.utils.register_keras_serializable()
class SpatialGAT(layers.Layer):

    def __init__(
        self,
        units,
        adjacency,
        num_heads=4,
        dropout=0.2,
        activation="relu",
        **kwargs
    ):
        super().__init__(**kwargs)

        self.units = units
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.activation_name = activation
        self.activation_fn = keras.activations.get(activation)

        self.adjacency_np = np.asarray(adjacency, dtype=np.float32)
        self.num_nodes = self.adjacency_np.shape[0]

        self.proj = layers.Dense(
            units * num_heads,
            use_bias=False
        )

        self.attn_src = self.add_weight(
            name="attn_src",
            shape=(num_heads, units),
            initializer="glorot_uniform",
            trainable=True
        )

        self.attn_dst = self.add_weight(
            name="attn_dst",
            shape=(num_heads, units),
            initializer="glorot_uniform",
            trainable=True
        )

        self.dropout_layer = layers.Dropout(dropout)
        self.leaky_relu = layers.LeakyReLU(negative_slope=0.2)

    def call(
        self,
        x,
        training=None,
        return_attention=False
    ):
        # x: B,T,N,F
        z = self.proj(x)

        # B,T,N,H,U
        z = tf.reshape(
            z,
            [
                tf.shape(x)[0],
                tf.shape(x)[1],
                self.num_nodes,
                self.num_heads,
                self.units
            ]
        )

        # B,T,N,H
        e_src = tf.einsum(
            "btnhu,hu->btnh",
            z,
            self.attn_src
        )

        # B,T,N,H
        e_dst = tf.einsum(
            "btnhu,hu->btnh",
            z,
            self.attn_dst
        )

        # B,T,H,N -> score B,T,H,N,N
        e_src = tf.transpose(e_src, [0, 1, 3, 2])
        e_dst = tf.transpose(e_dst, [0, 1, 3, 2])

        scores = (
            e_src[..., :, None]
            + e_dst[..., None, :]
        )

        scores = self.leaky_relu(scores)

        # B,T,H,N,N
        mask = tf.constant(
            self.adjacency_np > 0,
            dtype=tf.bool
        )[None, None, None, :, :]

        scores = tf.where(
            mask,
            scores,
            tf.constant(-1e9, dtype=scores.dtype)
        )

        alpha = tf.nn.softmax(
            scores,
            axis=-1
        )

        alpha = self.dropout_layer(
            alpha,
            training=training
        )

        # B,T,H,N,U
        aggregated = tf.einsum(
            "bthij,btjhu->btihu",
            alpha,
            z
        )

        # B,T,N,H*U
        aggregated = tf.reshape(
            aggregated,
            [
                tf.shape(x)[0],
                tf.shape(x)[1],
                self.num_nodes,
                self.num_heads * self.units
            ]
        )

        output = self.activation_fn(aggregated)

        if return_attention:
            return output, alpha

        return output

    def get_config(self):
        config = super().get_config()
        config.update({
            "units": self.units,
            "adjacency": self.adjacency_np.tolist(),
            "num_heads": self.num_heads,
            "dropout": self.dropout_rate,
            "activation": self.activation_name,
        })
        return config


@keras.utils.register_keras_serializable()
class TemporalAttention(layers.Layer):

    def __init__(
        self,
        units,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.units = units

        self.score_dense = layers.Dense(
            units,
            activation="tanh"
        )

        self.score_vector = layers.Dense(
            1,
            use_bias=False
        )

    def call(
        self,
        x,
        return_attention=False
    ):
        # x: B,T,N,F
        score = self.score_dense(x)
        score = self.score_vector(score)

        score = tf.squeeze(
            score,
            axis=-1
        )  # B,T,N

        # B,N,T
        alpha = tf.nn.softmax(
            tf.transpose(
                score,
                [0, 2, 1]
            ),
            axis=-1
        )

        context = tf.einsum(
            "bnt,btnf->bnf",
            alpha,
            x
        )

        if return_attention:
            return context, alpha

        return context

    def get_config(self):
        config = super().get_config()
        config.update({
            "units": self.units
        })
        return config


# ============================================================
# CUSTOM LOSS
# DEFINISI SAMA DENGAN NOTEBOOK
# ============================================================

def masked_mse(y_true, y_pred):
    mask = tf.cast(
        tf.math.is_finite(y_true),
        tf.float32
    )

    y_true_clean = tf.where(
        tf.math.is_finite(y_true),
        y_true,
        tf.zeros_like(y_true)
    )

    squared_error = tf.square(
        y_true_clean - y_pred
    )

    masked_error = squared_error * mask

    return (
        tf.reduce_sum(masked_error) /
        tf.maximum(
            tf.reduce_sum(mask),
            1.0
        )
    )


def masked_mae(y_true, y_pred):
    mask = tf.cast(
        tf.math.is_finite(y_true),
        tf.float32
    )

    y_true_clean = tf.where(
        tf.math.is_finite(y_true),
        y_true,
        tf.zeros_like(y_true)
    )

    absolute_error = tf.abs(
        y_true_clean - y_pred
    )

    masked_error = absolute_error * mask

    return (
        tf.reduce_sum(masked_error) /
        tf.maximum(
            tf.reduce_sum(mask),
            1.0
        )
    )


# ============================================================
# LOAD ARTIFACTS
# ============================================================

@st.cache_resource
def load_artifacts():

    if not ARTIFACT_PATH.exists():

        raise FileNotFoundError(
            f"Artifacts tidak ditemukan: "
            f"{ARTIFACT_PATH}"
        )

    with open(
        ARTIFACT_PATH,
        "rb",
    ) as f:

        return pickle.load(f)


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():

    custom_objects = {
        "SpatialGAT": SpatialGAT,
        "Custom>SpatialGAT": SpatialGAT,
        "TemporalAttention": TemporalAttention,
        "Custom>TemporalAttention": TemporalAttention,
        "masked_mse": masked_mse,
        "Custom>masked_mse": masked_mse,
        "masked_mae": masked_mae,
        "Custom>masked_mae": masked_mae,
    }

    # Aplikasi tesis menggunakan model utama GAT + Temporal Attention.
    # LSTM dan GRU tetap digunakan sebagai baseline/perbandingan di notebook,
    # tetapi tidak perlu dimuat oleh aplikasi Streamlit.
    paths = {
        "GAT + Temporal Attention":
            MODEL_DIR / "gat_temporal_attention.keras",
    }

    models = {}

    for name, path in paths.items():

        if not path.exists():

            raise FileNotFoundError(
                f"Model {name} tidak ditemukan: {path}"
            )

        models[name] = keras.models.load_model(
            path,
            custom_objects=custom_objects,
            compile=False,
        )

    return models



# ============================================================
# LOAD SEMUA ARTIFACT & MODEL
# ============================================================

try:

    artifacts = load_artifacts()

    models = load_models()

except Exception as exc:

    st.error(
        "Gagal memuat artifacts atau model."
    )

    st.exception(exc)

    st.stop()


province_order = artifacts[
    "province_order"
]

province_names = artifacts[
    "province_names"
]

commodity_order = artifacts[
    "commodity_order"
]

target_names = artifacts[
    "target_names"
]

scalers = artifacts[
    "scalers"
]

adjacency_matrix = artifacts[
    "adjacency_matrix"
]

lookback = artifacts[
    "lookback"
]

horizon = artifacts[
    "horizon"
]


# ============================================================
# NAMA PROVINSI
# ============================================================

PROVINCE_CODE_MAP = {

    "II": "Aceh",

    "III": "Sumatera Utara",

    "IV": "Sumatera Barat",

    "IX": "Sumatera Selatan",

    "V": "Riau",

    "VI": "Kepulauan Riau",

    "VII": "Jambi",

    "VIII": "Bengkulu",

    "X": "Kepulauan Bangka Belitung",

    "XI": "Lampung",
}


def normalize_province(value):

    # Nilai kosong tidak dianggap sebagai provinsi.
    if pd.isna(value):
        return None

    text = str(value).strip()

    # Cocokkan langsung dengan nilai province_order dari artifact.
    # Ini membuat loader aman jika artifact menyimpan kode (II, III, ...)
    # atau nama provinsi (Aceh, Sumatera Utara, ...).
    for item in province_order:
        if text.lower() == str(item).strip().lower():
            return item

    # Jika Excel menggunakan kode provinsi, ubah ke representasi yang
    # digunakan oleh artifact.
    for code, name in PROVINCE_CODE_MAP.items():
        if text.lower() == code.lower():
            for item in province_order:
                if str(item).strip().lower() == code.lower():
                    return item
                if str(item).strip().lower() == name.lower():
                    return item

    # Jika Excel menggunakan nama provinsi, lakukan hal yang sama.
    for code, name in PROVINCE_CODE_MAP.items():
        if text.lower() == name.lower():
            for item in province_order:
                if str(item).strip().lower() == name.lower():
                    return item
                if str(item).strip().lower() == code.lower():
                    return item

    return None


def normalize_month(value):

    if pd.isna(value):
        return pd.NaT

    if isinstance(value, pd.Period):
        return value.asfreq("M")

    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).to_period("M")

    text = str(value).strip()
    if not text:
        return pd.NaT

    # Format seperti 2020-01 / 2020/01.
    if re.fullmatch(r"\d{4}[-/]\d{1,2}", text):
        try:
            return pd.Period(text.replace("/", "-"), freq="M")
        except Exception:
            return pd.NaT

    # Format Excel pada dataset: DD/MM/YYYY, dengan beberapa header
    # memiliki spasi setelah tanda '/'. Gunakan dayfirst=True agar
    # 03/02/2020 dibaca sebagai Februari 2020, bukan Maret 2020.
    cleaned = re.sub(r"\s*/\s*", "/", text)
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", cleaned):
        parsed = pd.to_datetime(
            cleaned,
            format="%d/%m/%Y",
            errors="coerce",
        )
        if pd.notna(parsed):
            return parsed.to_period("M")
        return pd.NaT

    parsed = pd.to_datetime(
        text,
        errors="coerce",
        dayfirst=True,
    )

    if pd.notna(parsed):
        return parsed.to_period("M")

    return pd.NaT


# ============================================================
# LOAD DATA RAW
# ============================================================

def find_excel_file(
    commodity
):

    if not DATA_DIR.exists():

        return None

    files = (
        list(
            DATA_DIR.glob("*.xlsx")
        )
        +
        list(
            DATA_DIR.glob("*.xls")
        )
    )

    target = (
        commodity
        .lower()
        .replace("_", " ")
    )

    for path in files:

        stem = (
            path.stem
            .lower()
            .replace("_", " ")
        )

        if stem == target:

            return path

    for path in files:

        stem = (
            path.stem
            .lower()
            .replace("_", " ")
        )

        if (
            target in stem
            or stem in target
        ):

            return path

    return None


def read_commodity_file(path):
    """
    Membaca file Excel asli penelitian.

    Struktur file:
        baris header : No | Komoditas (Rp) | tanggal | tanggal | ...
        baris data   : II | Aceh           | nilai  | nilai  | ...

    Pembacaan dilakukan dengan header=None agar format tanggal Excel tidak
    berubah menjadi nama kolom yang sulit dikenali oleh loader.
    """
    raw = pd.read_excel(path, header=None)

    if raw.empty:
        raise ValueError(f"File kosong: {path.name}")

    # Cari baris header yang memuat 'Komoditas (Rp)'. Jika tidak ditemukan,
    # gunakan baris pertama seperti format Excel yang terlihat pada dataset.
    header_row = None
    for r in range(min(10, len(raw))):
        vals = raw.iloc[r].astype(str).str.strip().str.lower().tolist()
        if any("komoditas" in v for v in vals):
            header_row = r
            break

    if header_row is None:
        header_row = 0

    header = raw.iloc[header_row].tolist()
    data = raw.iloc[header_row + 1:].copy()
    data.columns = [
        str(v).strip() if not pd.isna(v) else f"Unnamed_{i}"
        for i, v in enumerate(header)
    ]

    if data.empty:
        raise ValueError(f"Tidak ada baris data pada {path.name}.")

    # Kolom kode dan nama provinsi pada file asli adalah dua kolom pertama.
    # Tentukan kolom provinsi dari isinya agar tetap aman jika header berubah.
    province_col = None
    candidate_cols = list(data.columns[:2])

    for col in candidate_cols:
        sample = data[col].dropna().astype(str).str.strip()
        if any(normalize_province(v) is not None for v in sample.head(30)):
            province_col = col
            break

    if province_col is None:
        raise ValueError(
            f"Kolom provinsi tidak dapat dikenali pada {path.name}. "
            f"Dua kolom pertama: {candidate_cols}"
        )

    records = []

    for _, row in data.iterrows():
        province = normalize_province(row[province_col])
        if province is None:
            continue

        # Semua kolom selain dua kolom identitas dianggap kandidat periode.
        for col in data.columns:
            if col in candidate_cols:
                continue

            period = normalize_month(col)
            if pd.isna(period):
                continue

            value = row[col]
            # Excel dapat mengembalikan nilai sebagai string, int, float,
            # atau NaN. Hanya lakukan replace pada nilai bertipe string.
            if isinstance(value, str):
                value = value.strip()
                if value in {"-", "", "nan", "NaN", "None"}:
                    value = np.nan
                else:
                    # Data asli memakai titik/koma sebagai pemisah ribuan
                    # ketika nilai dibaca sebagai teks.
                    value = value.replace(",", "").replace(".", "")

            value = pd.to_numeric(value, errors="coerce")

            records.append({
                "province": province,
                "period": period,
                "value": value,
            })

    result = pd.DataFrame(records)

    if result.empty:
        raise ValueError(
            f"Tidak dapat membaca periode bulanan dari {path.name}. "
            f"Header yang terbaca: {header[:8]}"
        )

    result = (
        result
        .drop_duplicates(["province", "period"], keep="last")
        .sort_values(["province", "period"])
        .reset_index(drop=True)
    )

    return result


@st.cache_data
def load_raw_panel(
    commodity_order,
    province_order,
):

    all_data = []

    for commodity in commodity_order:

        path = find_excel_file(
            commodity
        )

        if path is None:

            raise FileNotFoundError(

                f"File komoditas "
                f"'{commodity}' "
                f"tidak ditemukan "
                f"di {DATA_DIR}"

            )

        df = read_commodity_file(
            path
        )

        df["commodity"] = commodity

        all_data.append(df)

    panel = pd.concat(
        all_data,
        ignore_index=True,
    )

    # Pastikan period benar-benar bertipe monthly Period sebelum pivot.
    panel["period"] = pd.PeriodIndex(
        panel["period"],
        freq="M",
    )

    panel = panel[
        panel["province"].isin(
            province_order
        )
    ].copy()

    panel = panel.pivot_table(

        index="period",

        columns=[
            "province",
            "commodity",
        ],

        values="value",

        aggfunc="mean",

    )

    columns = pd.MultiIndex.from_product(

        [
            province_order,
            commodity_order,
        ],

        names=[
            "province",
            "commodity",
        ],

    )

    return (
        panel
        .reindex(
            columns=columns
        )
        .sort_index()
    )


# ============================================================
# PREPROCESSING
# ============================================================

def apply_outlier_cap(
    panel,
    train_end,
):

    result = panel.copy()

    train_mask = (
        result.index <= train_end
    )

    for province in province_order:

        for commodity in commodity_order:

            col = (
                province,
                commodity,
            )

            train = (
                result.loc[
                    train_mask,
                    col,
                ]
                .dropna()
            )

            if len(train) == 0:

                continue

            q1 = train.quantile(
                0.25
            )

            q3 = train.quantile(
                0.75
            )

            iqr = q3 - q1

            lower = (
                q1
                - 1.5 * iqr
            )

            upper = (
                q3
                + 1.5 * iqr
            )

            result[col] = (
                result[col]
                .clip(
                    lower=lower,
                    upper=upper,
                )
            )

    return result


def interpolate_panel(
    panel
):

    return (
        panel
        .interpolate(
            method="linear",
            axis=0,
            limit_direction="both",
        )
        .ffill(axis=0)
        .bfill(axis=0)
    )


def make_model_input(
    panel,
    end_period,
):

    end_period = pd.Period(
        end_period,
        freq="M",
    )

    start_period = (
        end_period
        - lookback
        + 1
    )

    periods = pd.period_range(

        start=start_period,

        end=end_period,

        freq="M",

    )

    if len(periods) != lookback:

        raise ValueError(
            "Periode input "
            "tidak memenuhi "
            "lookback."
        )

    if not set(periods).issubset(
        set(panel.index)
    ):

        raise ValueError(

            f"Data 12 bulan "
            f"untuk {start_period} "
            f"s.d. {end_period} "
            f"tidak lengkap."

        )

    values = np.full(

        (
            lookback,
            len(province_order),
            len(commodity_order),
        ),

        np.nan,

        dtype=float,

    )

    for t, period in enumerate(
        periods
    ):

        for i, province in enumerate(
            province_order
        ):

            for j, commodity in enumerate(
                commodity_order
            ):

                values[
                    t,
                    i,
                    j,
                ] = panel.loc[
                    period,
                    (
                        province,
                        commodity,
                    ),
                ]

    scaled = np.full_like(
        values,
        np.nan,
    )

    for j, commodity in enumerate(
        commodity_order
    ):

        scaler = scalers[
            commodity
        ]

        column = values[
            :,
            :,
            j,
        ].reshape(-1, 1)

        valid = np.isfinite(
            column[:, 0]
        )

        if valid.any():

            temp = np.full_like(
                column,
                np.nan,
            )

            temp[valid] = (
                scaler.transform(
                    column[valid]
                )
            )

            scaled[
                :,
                :,
                j,
            ] = temp.reshape(
                lookback,
                len(province_order),
            )

    months = np.array(
        [
            period.month
            for period in periods
        ],
        dtype=float,
    )

    time_features = np.stack(

        [

            np.sin(
                2
                * np.pi
                * months
                / 12
            ),

            np.cos(
                2
                * np.pi
                * months
                / 12
            ),

        ],

        axis=-1,

    )

    time_features = np.repeat(

        time_features[:, None, :],

        len(province_order),

        axis=1,

    )

    model_values = np.concatenate(

        [
            scaled,
            time_features,
        ],

        axis=-1,

    )

    model_values = np.nan_to_num(

        model_values,

        nan=0.0,

        posinf=0.0,

        neginf=0.0,

    )

    return (

        model_values[
            None,
            ...
        ].astype(np.float32),

        periods,

    )


def inverse_predictions(
    prediction
):

    prediction = np.asarray(
        prediction,
        dtype=float,
    )[0]

    result = np.empty_like(
        prediction
    )

    for j, commodity in enumerate(
        commodity_order
    ):

        scaler = scalers[
            commodity
        ]

        values = prediction[
            :,
            :,
            j,
        ].reshape(-1, 1)

        result[
            :,
            :,
            j,
        ] = scaler.inverse_transform(
            values
        ).reshape(
            horizon,
            len(province_order),
        )

    return result


# ============================================================
# TAMPILAN APLIKASI
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 0.35rem;
    }
    .subtitle {
        color: #5f6368;
        font-size: 1.02rem;
        margin-bottom: 1.25rem;
    }
    .model-card {
        background: #e8f5f3;
        border: 1px solid #c6e6e1;
        border-radius: 12px;
        padding: 16px 18px;
        margin: 8px 0 16px 0;
    }
    .model-card-title {
        font-weight: 750;
        font-size: 1.08rem;
        margin-bottom: 6px;
    }
    .model-card-text {
        color: #4f5d5a;
        font-size: 0.94rem;
    }
    .result-card {
        border-radius: 14px;
        padding: 18px 18px 16px 18px;
        height: 100%;
        box-sizing: border-box;
        border: 1px solid #e2e6e8;
    }
    .result-card-up {
        background: #e8f5e9;
        border-color: #c8e6c9;
    }
    .result-card-down {
        background: #ffebee;
        border-color: #ffcdd2;
    }
    .result-card-flat {
        background: #e3f2fd;
        border-color: #bbdefb;
    }
    .price-label {
        color: #667085;
        font-size: 0.88rem;
        margin-bottom: 4px;
    }
    .price-value {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.1;
        margin-bottom: 8px;
    }
    .price-change {
        font-size: 0.9rem;
        font-weight: 650;
        margin-top: 4px;
    }
    .price-change-up {
        color: #16803a;
    }
    .price-change-down {
        color: #c62828;
    }
    .price-change-flat {
        color: #667085;
    }
    .price-reference {
        color: #667085;
        font-size: 0.78rem;
        margin-top: 5px;
    }
    .graph-card {
        background: #fafafa;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 12px 14px;
    }
    .node-item {
        padding: 8px 4px;
        border-bottom: 1px solid #eceff1;
        font-size: 0.91rem;
    }
    .small-note {
        color: #667085;
        font-size: 0.82rem;
    }

    /* Tombol utama dibuat senada dengan elemen informasi berwarna biru. */
    div[data-testid="stButton"] > button[kind="primary"] {
        background-color: #1976d2 !important;
        border-color: #1976d2 !important;
        color: white !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background-color: #1565c0 !important;
        border-color: #1565c0 !important;
    }
    div[data-testid="stButton"] > button[kind="primary"]:focus:not(:active) {
        box-shadow: 0 0 0 0.2rem rgba(25, 118, 210, 0.20) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# SIDEBAR — PENGATURAN PARAMETER
# ============================================================

# Nilai pilihan disimpan di session_state. Sidebar tetap menggunakan fragment
# agar interaksi widget ringan, lalu app rerun hanya ketika pilihan benar-benar
# berubah supaya dashboard utama selalu mengikuti provinsi/komoditas terbaru.
st.session_state.setdefault("selected_province_name", province_names[0])
st.session_state.setdefault("selected_commodity", commodity_order[0])

@st.fragment
def render_sidebar_controls():
    # Karena fragment dijalankan di dalam `with st.sidebar`, gunakan API st.*
    # biasa di sini. Memanggil st.sidebar.* dari dalam fragment tidak didukung.
    st.header("⚙️ Pengaturan Parameter")

    st.selectbox(
        "Pilih Provinsi Tujuan:",
        province_names,
        key="selected_province_name",
    )

    st.selectbox(
        "Pilih Komoditas Pangan:",
        commodity_order,
        format_func=lambda x: x.replace("_", " "),
        key="selected_commodity",
    )

    # Sidebar adalah fragment tersendiri. Karena fragment hanya me-rerun
    # dirinya sendiri, perubahan pilihan tidak otomatis me-render ulang
    # dashboard utama. Setelah pilihan benar-benar berubah, lakukan satu
    # app rerun agar judul, hasil, dan grafik mengikuti pilihan terbaru.
    current_selection = (
        st.session_state["selected_province_name"],
        st.session_state["selected_commodity"],
    )
    previous_selection = st.session_state.get("_last_sidebar_selection")

    if previous_selection is None:
        st.session_state["_last_sidebar_selection"] = current_selection
    elif current_selection != previous_selection:
        st.session_state["_last_sidebar_selection"] = current_selection

        # Hapus hasil lama agar hasil provinsi/komoditas sebelumnya tidak
        # tetap terlihat setelah pengguna mengganti parameter.
        for key in (
            "result_df",
            "province",
            "commodity",
            "input_end",
        ):
            st.session_state.pop(key, None)

        st.rerun(scope="app")

    st.markdown("### Horizon Prediksi (Bulan ke-depan):")
    st.info(
        f"Model GAT + Temporal Attention dilatih untuk menghasilkan "
        f"prediksi **{horizon} bulan ke depan**."
    )

    st.markdown("---")
    st.markdown(
        f"**Lookback:** {lookback} bulan  \n"
        f"**Horizon:** {horizon} bulan  \n"
        f"**Provinsi:** {len(province_order)}  \n"
        f"**Komoditas:** {len(commodity_order)}"
    )

    st.markdown("---")
    st.caption(
        "Data masukan berasal dari file Excel harga pangan pada folder "
        "data/raw dan diproses menggunakan preprocessing penelitian."
    )

with st.sidebar:
    render_sidebar_controls()

selected_province_name = st.session_state["selected_province_name"]
selected_commodity = st.session_state["selected_commodity"]

# Kombinasi provinsi-komoditas yang seluruh 73 periode pengamatan
# tidak memiliki data aktual.
FULLY_MISSING_SERIES = {
    ("Aceh", "Cabai_Rawit_Merah"),
    ("Sumatera Barat", "Cabai_Rawit_Merah"),
    ("Kepulauan Riau", "Cabai_Rawit_Merah"),
    ("Kepulauan Bangka Belitung", "Minyak_Goreng_Curah"),
}

selected_series_unavailable = (
    selected_province_name,
    selected_commodity,
) in FULLY_MISSING_SERIES

# ============================================================
# LOAD ARTIFACTS & MODEL SUDAH DILAKUKAN DI ATAS
# LOAD & PREPROCESS DATA
# ============================================================

try:
    raw_panel = load_raw_panel(
        tuple(commodity_order),
        tuple(province_order),
    )
except Exception as exc:
    st.error(
        "Data raw tidak dapat dimuat. Pastikan file Excel komoditas "
        "berada di folder data/raw."
    )
    st.exception(exc)
    st.stop()

all_periods = raw_panel.index.sort_values()

if len(all_periods) < lookback:
    st.error(
        f"Data hanya memiliki {len(all_periods)} periode; model membutuhkan "
        f"minimal {lookback} bulan."
    )
    st.stop()

train_n = int(len(all_periods) * 0.8)
train_end = all_periods[train_n - 1]

panel_processed = apply_outlier_cap(raw_panel, train_end)
panel_processed = interpolate_panel(panel_processed)

# ============================================================
# HEADER UTAMA
# ============================================================

commodity_display = selected_commodity.replace("_", " ")

st.markdown(
    '<div class="main-title">📈 Multivariate Time Series Forecasting Harga Pangan</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Harga Pangan Pokok Antar Provinsi di Indonesia dengan Pendekatan Graph Neural Network dan Mekanisme Attention</div>',
    unsafe_allow_html=True,
)

main_col, graph_col = st.columns([3.7, 1.55], gap="large")

with main_col:
    st.subheader(commodity_display)
    st.caption(
        f"Menampilkan hasil peramalan spasial-temporal untuk wilayah "
        f"{selected_province_name}."
    )

    st.markdown(
        """
        <div class="model-card">
            <div class="model-card-title">🔎 Eksekusi Model GAT + Temporal Attention</div>
            <div class="model-card-text">
                Model utama penelitian menggunakan data multivariat dari 10 provinsi
                dan 10 komoditas, dengan graph berbasis korelasi Pearson antarprovinsi.
                Model menggunakan input 12 bulan dan menghasilkan prediksi 3 bulan ke depan.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.success(
        f"Dataset aktual terdeteksi: {len(all_periods)} periode "
        f"({all_periods.min().strftime('%Y-%m')} s.d. {all_periods.max().strftime('%Y-%m')}). "
        "Model GAT + Temporal Attention siap melakukan inferensi."
    )

    valid_end_periods = all_periods[
        all_periods >= all_periods.min() + lookback - 1
    ]

    selected_end = st.selectbox(
        "Periode terakhir data input:",
        valid_end_periods,
        index=len(valid_end_periods) - 1,
        format_func=lambda x: x.strftime("%Y-%m"),
    )

    st.caption(
        f"Model akan menggunakan {lookback} bulan terakhir sampai "
        f"{selected_end.strftime('%Y-%m')} sebagai input."
    )

    if selected_series_unavailable:
        st.warning(
            f"⚠️ Data aktual tidak tersedia untuk **{selected_commodity.replace('_', ' ')} "
            f"— {selected_province_name}** pada seluruh periode pengamatan. "
            "Kombinasi ini tidak dapat digunakan untuk menampilkan prediksi."
        )

    @st.fragment
    def render_prediction_section():
        if selected_series_unavailable:
            st.button(
                "Jalankan Prediksi",
                type="primary",
                use_container_width=True,
                disabled=True,
            )
            return

        if st.button(
            "Jalankan Prediksi",
            type="primary",
            use_container_width=True,
        ):
            # Status/progress ditampilkan di area utama tanpa menutupi
            # dashboard. Ini memberi umpan balik selama proses inferensi
            # dan pembuatan grafik berlangsung.
            status_box = st.empty()
            progress_bar = st.progress(0, text="Menyiapkan data input...")

            try:
                status_box.info(
                    "⏳ **Status: proses prediksi sedang berlangsung.** "
                    "Menyiapkan 12 bulan data input untuk model GAT + Temporal Attention."
                )
                X, input_periods = make_model_input(
                    panel_processed,
                    selected_end,
                )
                progress_bar.progress(25, text="Data input siap. Menjalankan model GAT + Temporal Attention...")
    
                model = models["GAT + Temporal Attention"]
                prediction_scaled = model.predict(X, verbose=0)
                progress_bar.progress(65, text="Inferensi model selesai. Mengembalikan hasil ke skala harga...")
                prediction_original = inverse_predictions(prediction_scaled)
    
                province_idx = province_order.index(
                    dict(zip(province_names, province_order))[selected_province_name]
                )
                commodity_idx = commodity_order.index(selected_commodity)
    
                selected_prediction = prediction_original[
                    :, province_idx, commodity_idx
                ]
    
                forecast_periods = pd.period_range(
                    start=pd.Period(selected_end, freq="M") + 1,
                    periods=horizon,
                    freq="M",
                )
    
                result_df = pd.DataFrame({
                    "Periode": [p.strftime("%Y-%m") for p in forecast_periods],
                    "Prediksi Harga (Rp/kg)": np.round(selected_prediction, 2),
                })
    
                progress_bar.progress(85, text="Hasil prediksi siap. Menyiapkan visualisasi...")

                st.session_state["result_df"] = result_df
                st.session_state["province"] = selected_province_name
                st.session_state["commodity"] = selected_commodity
                st.session_state["input_end"] = selected_end

                progress_bar.progress(100, text="Prediksi selesai.")
                status_box.success(
                    "✅ **Status: prediksi selesai.** "
                    "Hasil estimasi dan grafik aktual–peramalan siap ditampilkan."
                )

            except Exception as exc:
                progress_bar.empty()
                status_box.empty()
                st.error("Prediksi gagal.")
                st.exception(exc)
    
        # ========================================================
        # HASIL PREDIKSI
        # ========================================================
    
        if "result_df" in st.session_state:
            result_df = st.session_state["result_df"]
            result_province = st.session_state["province"]
            result_commodity = st.session_state["commodity"].replace("_", " ")
            result_end = st.session_state["input_end"]
    
            st.subheader(
                f"Hasil Peramalan ({horizon} Bulan ke Depan)"
            )
            st.caption(
                f"Estimasi harga {result_commodity} — {result_province}. "
                f"Input terakhir: {result_end.strftime('%Y-%m')}"
            )
    
            # ====================================================
            # KARTU ESTIMASI 3 BULAN
            # ====================================================
            # Tabel dihilangkan karena horizon hanya 3 bulan.
            # Setiap kartu membandingkan harga dengan periode sebelumnya:
            # bulan pertama dibandingkan dengan harga aktual pada input terakhir,
            # sedangkan bulan berikutnya dibandingkan dengan prediksi sebelumnya.
            st.markdown("### 💰 Estimasi Harga 3 Bulan ke Depan")
    
            # Harga aktual pada periode terakhir yang digunakan sebagai baseline.
            baseline_period = pd.Period(result_end, freq="M")
            baseline_price = raw_panel.loc[baseline_period, (
                province_order[province_names.index(result_province)],
                st.session_state["commodity"],
            )]
    
            # Jika baseline aktual kosong, gunakan data yang sudah diproses
            # agar perhitungan perubahan tetap dapat ditampilkan.
            if pd.isna(baseline_price):
                baseline_price = panel_processed.loc[baseline_period, (
                    province_order[province_names.index(result_province)],
                    st.session_state["commodity"],
                )]
    
            previous_price = float(baseline_price) if pd.notna(baseline_price) else None
            card_cols = st.columns(len(result_df))
    
            for card_col, (_, row) in zip(card_cols, result_df.iterrows()):
                period_text = row["Periode"]
                forecast_price = float(row["Prediksi Harga (Rp/kg)"])
    
                if previous_price is None or not np.isfinite(previous_price):
                    change = np.nan
                    change_text = "Perubahan tidak dapat dihitung"
                    change_class = "price-change-flat"
                    reference_text = "Harga sebelumnya tidak tersedia"
                else:
                    change = forecast_price - previous_price
                    if change > 0:
                        change_text = f"↑ Naik Rp {abs(change):,.0f} /kg"
                        change_class = "price-change-up"
                    elif change < 0:
                        change_text = f"↓ Turun Rp {abs(change):,.0f} /kg"
                        change_class = "price-change-down"
                    else:
                        change_text = "→ Tetap (Rp 0)"
                        change_class = "price-change-flat"
    
                    if previous_price != 0:
                        pct = (change / previous_price) * 100
                        reference_text = (
                            f"Dibandingkan {baseline_period.strftime('%Y-%m') if row['Periode'] == result_df.iloc[0]['Periode'] else result_df.iloc[result_df.index.get_loc(row.name)-1]['Periode']} "
                            f"({pct:+.2f}%)"
                        )
                    else:
                        reference_text = "Harga sebelumnya Rp 0 /kg"
    
                with card_col:
                    if change_class == "price-change-up":
                        card_class = "result-card-up"
                    elif change_class == "price-change-down":
                        card_class = "result-card-down"
                    else:
                        card_class = "result-card-flat"

                    card_number = result_df.index.get_loc(row.name) + 1
                    card_html = f"""
                    <div class="result-card {card_class}">
                        <div class="price-label">Estimasi Harga Bulan ke-{card_number}</div>
                        <div class="price-label"><strong>{period_text}</strong></div>
                        <div class="price-value">Rp {forecast_price:,.0f} /kg</div>
                        <div class="price-change {change_class}">{change_text}</div>
                        <div class="price-reference">{reference_text}</div>
                    </div>
                    """
                    st.markdown(card_html, unsafe_allow_html=True)
    
                previous_price = forecast_price
    
            st.caption(
                "Perubahan bulan ke-1 dihitung terhadap harga aktual pada periode input terakhir; "
                "bulan ke-2 dan ke-3 dibandingkan dengan prediksi bulan sebelumnya."
            )
    
            st.subheader("📊 Grafik Data Aktual dan Hasil Peramalan")
    
            # Tampilkan 12 bulan aktual yang menjadi input model, lalu
            # sambungkan secara kronologis dengan 3 bulan hasil peramalan.
            province_code = province_order[province_names.index(result_province)]
            commodity_code = st.session_state["commodity"]
            actual_periods = pd.period_range(
                end=baseline_period,
                periods=lookback,
                freq="M",
            )
            actual_series = raw_panel.loc[
                raw_panel.index.intersection(actual_periods),
                (province_code, commodity_code),
            ]
    
            chart_actual = pd.DataFrame({
                "Periode": [p.strftime("%Y-%m") for p in actual_series.index],
                "Harga Aktual": actual_series.to_numpy(dtype=float),
            })
            chart_forecast = result_df.rename(
                columns={"Prediksi Harga (Rp/kg)": "Harga Peramalan"}
            )[["Periode", "Harga Peramalan"]]
    
            # Gunakan posisi numerik agar jarak 12 bulan aktual dan 3 bulan
            # forecast konsisten. Grafik tetap menggunakan Matplotlib agar
            # tampilannya sesuai desain aplikasi tesis.
            #
            # Grafik dirender sebagai PNG in-memory melalui st.image, bukan
            # st.pyplot. Cara ini lebih stabil di dalam st.fragment dan
            # menghindari kondisi grafik baru muncul setelah full screen.
            actual_labels = chart_actual["Periode"].tolist()
            forecast_labels = chart_forecast["Periode"].tolist()
            all_labels = actual_labels + forecast_labels

            actual_x = np.arange(len(actual_labels), dtype=float)
            forecast_x = np.arange(
                len(actual_labels),
                len(actual_labels) + len(forecast_labels),
                dtype=float,
            )

            fig, ax = plt.subplots(figsize=(9, 4.8), dpi=130)
            ax.plot(
                actual_x,
                chart_actual["Harga Aktual"].to_numpy(dtype=float),
                marker="o",
                linewidth=2,
                label="Data Aktual",
            )
            ax.plot(
                forecast_x,
                chart_forecast["Harga Peramalan"].to_numpy(dtype=float),
                marker="o",
                linewidth=2,
                linestyle="--",
                label="Hasil Peramalan",
            )

            # Garis pemisah antara periode aktual dan periode forecast.
            if len(actual_labels) > 0:
                ax.axvline(
                    x=len(actual_labels) - 0.5,
                    linestyle=":",
                    linewidth=1.5,
                    label="Awal Peramalan",
                )

            ax.set_xticks(np.arange(len(all_labels), dtype=float))
            ax.set_xticklabels(all_labels, rotation=45, ha="right")
            ax.set_xlabel("Periode")
            ax.set_ylabel("Harga (Rp/kg)")
            ax.set_title(
                f"Data Aktual dan Peramalan {result_commodity} — {result_province}"
            )
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()

            chart_buffer = BytesIO()
            fig.savefig(
                chart_buffer,
                format="png",
                dpi=130,
                bbox_inches="tight",
            )
            chart_buffer.seek(0)

            # Render grafik sebagai HTML <img> dengan ukuran yang stabil.
            # Ini menghindari browser baru melakukan repaint setelah resize/full screen.
            chart_b64 = base64.b64encode(
                chart_buffer.getvalue()
            ).decode("utf-8")

            st.markdown(
                f'''
                <div style="width:100%; overflow:hidden;">
                    <img
                        src="data:image/png;base64,{chart_b64}"
                        style="display:block; width:100%; height:auto;"
                    >
                </div>
                ''',
                unsafe_allow_html=True,
            )

            plt.close(fig)

            st.download_button(
                "⬇️ Download Hasil CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_gat_temporal_attention.csv",
                mime="text/csv",
            )
    render_prediction_section()

with graph_col:
    st.subheader("Graf")
    st.caption("10 Provinsi Wilayah Sumatera")

    st.markdown('<div class="graph-card">', unsafe_allow_html=True)
    st.markdown("**Provinsi Node**")
    for province_name in province_names:
        st.markdown(
            f'<div class="node-item">{province_name}</div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("")
    st.info(
        f"Graph menggunakan korelasi Pearson dengan threshold "
        f"{artifacts['corr_threshold']:.2f} dan self-loop. "
        f"Jumlah edge: {int(np.sum(np.asarray(adjacency_matrix) > 0))}."
    )

# ============================================================
# INFORMASI MODEL
# ============================================================

with st.expander("ℹ️ Informasi Model dan Penelitian"):
    st.write(
        "**Judul penelitian:** MULTIVARIATE TIME SERIES FORECASTING HARGA "
        "PANGAN POKOK ANTAR PROVINSI DI INDONESIA DENGAN PENDEKATAN GRAPH "
        "NEURAL NETWORK DAN MEKANISME ATTENTION"
    )
    st.write("**Model utama aplikasi:** GAT + Temporal Attention")
    st.write(f"**Lookback:** {lookback} bulan")
    st.write(f"**Horizon:** {horizon} bulan")
    st.write(f"**Jumlah provinsi:** {len(province_order)}")
    st.write(f"**Jumlah komoditas:** {len(commodity_order)}")
    st.write(f"**Graph:** {artifacts['graph_method']}")
    st.write(f"**Correlation threshold:** {artifacts['corr_threshold']}")
    st.write(
        f"**Jumlah edge:** {int(np.sum(np.asarray(adjacency_matrix) > 0))}"
    )
