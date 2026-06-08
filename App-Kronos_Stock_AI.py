import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.collections import LineCollection
from datetime import timedelta, date, datetime
import pytz
import pandas_market_calendars as mcal
from sklearn.metrics import r2_score
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import time

# ════════════════════════════════════════════════════════════════════════════════
#  YAHOO FINANCE IMPORT
# ════════════════════════════════════════════════════════════════════════════════
import yfinance as yf
# ════════════════════════════════════════════════════════════════════════════════

from newsapi import NewsApiClient
newsapi = NewsApiClient(api_key="cc25f3ce1da649059efadf4a2f162f12")

# ════════════════════════════════════════════════════════════════════════════════
#  PRE-TRAINING STOCK UNIVERSE
# ════════════════════════════════════════════════════════════════════════════════
PRETRAIN_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
    "JPM", "BAC", "GS", "MS",
    "JNJ", "PFE", "UNH",
    "KO", "PG", "WMT", "MCD",
    "XOM", "CVX",
    "TCS.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS",
    "ICICIBANK.NS", "WIPRO.NS", "BAJFINANCE.NS", "SBIN.NS",
    "HINDUNILVR.NS", "ITC.NS", "AXISBANK.NS", "KOTAKBANK.NS",
    "BTC-USD", "ETH-USD", "BNB-USD",
    "SPY", "QQQ", "IWM",
    "GLD", "SLV", "USO",
]

PRETRAINED_MODEL_PATH = "kronos_pretrained_base.keras"
PRETRAIN_START        = "2015-01-01"
SEQ_LEN               = 60


# ════════════════════════════════════════════════════════════════════════════════
#  YAHOO FINANCE FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════
def get_realtime_price(ticker):
    try:
        stock = yf.Ticker(ticker)
        price = stock.fast_info['last_price']
        return round(float(price), 2)
    except:
        return None


def download_stock_data(ticker, start, end):
    data = yf.download(ticker, start=start, end=end,
                       progress=False, auto_adjust=True)
    if data.empty and "." not in ticker:
        alt  = ticker + ".NS"
        temp = yf.download(alt, start=start, end=end,
                           progress=False, auto_adjust=True)
        if not temp.empty:
            return temp, alt
    if data.empty and "-" not in ticker:
        alt  = ticker + "-USD"
        temp = yf.download(alt, start=start, end=end,
                           progress=False, auto_adjust=True)
        if not temp.empty:
            return temp, alt
    return data, ticker
# ════════════════════════════════════════════════════════════════════════════════


# ── Feature Engineering ──────────────────────────────────────────────────────
def extract_features(close, high, low, volume, seq_len):
    log_returns  = np.log(close[1:]  / (close[:-1]  + 1e-8))
    high_returns = np.log(high[1:]   / (high[:-1]   + 1e-8))
    low_returns  = np.log(low[1:]    / (low[:-1]    + 1e-8))
    vol_norm     = (volume[1:] - volume.mean()) / (volume.std() + 1e-8)
    momentum     = close[1:] - close[:-1]
    momentum     = momentum / (np.std(momentum) + 1e-8)
    direction    = (log_returns > 0).astype(int)

    combined = np.column_stack([
        log_returns, high_returns, low_returns, vol_norm, momentum
    ])
    combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)

    X, y = [], []
    for i in range(len(combined) - seq_len):
        X.append(combined[i:i + seq_len])
        y.append([log_returns[i + seq_len], direction[i + seq_len]])

    return np.array(X), np.array(y), log_returns


def build_lstm_model(seq_len):
    inputs = Input(shape=(seq_len, 5))
    x = LSTM(128, return_sequences=True)(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = LSTM(64, return_sequences=True)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = LSTM(32)(x)
    x = Dropout(0.1)(x)
    out_return = Dense(1, name="return")(x)
    out_dir    = Dense(1, activation="sigmoid", name="direction")(x)
    model = Model(inputs, [out_return, out_dir])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss={"return": "mse", "direction": "binary_crossentropy"},
        loss_weights={"return": 1.0, "direction": 0.5}
    )
    return model


# ════════════════════════════════════════════════════════════════════════════════
#  PHASE 1 — PRE-TRAINING
# ════════════════════════════════════════════════════════════════════════════════
def pretrain_model(seq_len, progress_bar, status_text):
    all_X, all_y = [], []
    loaded        = 0
    end_date      = str(date.today())

    for i, sym in enumerate(PRETRAIN_UNIVERSE):
        try:
            status_text.markdown(
                f'<div class="pulse-marker">◉ PRE-TRAINING [{i+1}/{len(PRETRAIN_UNIVERSE)}] '
                f'Downloading {sym}...</div>', unsafe_allow_html=True
            )
            df = yf.download(sym, start=PRETRAIN_START, end=end_date,
                             progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.loc[:, ~df.columns.duplicated()]
            if len(df) < seq_len + 30:
                continue
            c = df['Close'].to_numpy().flatten().astype(float)
            h = df['High'].to_numpy().flatten().astype(float)
            l = df['Low'].to_numpy().flatten().astype(float)
            v = df['Volume'].to_numpy().flatten().astype(float)
            X, y, _ = extract_features(c, h, l, v, seq_len)
            if len(X) > 0:
                all_X.append(X)
                all_y.append(y)
                loaded += 1
        except Exception:
            continue
        progress_bar.progress((i + 1) / len(PRETRAIN_UNIVERSE))

    if loaded == 0:
        return None

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    idx = np.random.permutation(len(X_all))
    X_all = X_all[idx]
    y_all = y_all[idx]

    status_text.markdown(
        f'<div class="pulse-marker">◉ PRE-TRAINING — {len(X_all):,} sequences '
        f'from {loaded} stocks · Training now...</div>', unsafe_allow_html=True
    )

    model = build_lstm_model(seq_len)
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
        ReduceLROnPlateau(patience=3, factor=0.5, monitor='val_loss')
    ]
    model.fit(
        X_all,
        {"return": y_all[:, 0], "direction": y_all[:, 1]},
        epochs=30, batch_size=64, validation_split=0.1,
        callbacks=callbacks, verbose=0
    )
    model.save(PRETRAINED_MODEL_PATH)
    return model


# ════════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — FINE-TUNING
# ════════════════════════════════════════════════════════════════════════════════
def finetune_model(base_model, X_train, y_train, seq_len):
    for layer in base_model.layers[:4]:
        layer.trainable = False
    base_model.compile(
        optimizer=Adam(learning_rate=0.0003),
        loss={"return": "mse", "direction": "binary_crossentropy"},
        loss_weights={"return": 1.0, "direction": 0.5}
    )
    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
        ReduceLROnPlateau(patience=3, factor=0.5, monitor='val_loss')
    ]
    base_model.fit(
        X_train,
        {"return": y_train[:, 0], "direction": y_train[:, 1]},
        epochs=20, batch_size=16, validation_split=0.1,
        callbacks=callbacks, verbose=0
    )
    return base_model


# ── Other helpers ─────────────────────────────────────────────────────────────
def get_next_trading_days(data, future_days, ticker):
    last_date = data.index[-1]
    cal_map = {".NS": "NSE", ".BO": "BSE", ".L": "LSE",
               ".HK": "HKEX", ".T": "JPX", ".AX": "ASX", ".TO": "TSX"}
    cal_name = next((v for k, v in cal_map.items() if ticker.endswith(k)), "NYSE")
    cal      = mcal.get_calendar(cal_name)
    schedule = cal.schedule(start_date=last_date + timedelta(days=1),
                            end_date=last_date + timedelta(days=60))
    days = list(schedule.index[:future_days])
    if len(days) < future_days:
        last = days[-1] if days else last_date
        for i in range(1, future_days - len(days) + 1):
            days.append(last + timedelta(days=i))
    return days


def detect_war():
    try:
        news     = newsapi.get_top_headlines(language='en', page_size=10)
        keywords = ["war", "conflict", "attack", "military", "missile"]
        for article in news['articles']:
            if any(w in article['title'].lower() for w in keywords):
                return "War 🔴"
        return "Peace 🟢"
    except:
        return "Peace 🟢"


def get_market_status(ticker):
    try:
        from datetime import timezone, timedelta
        if ticker.endswith(".NS") or ticker.endswith(".BO"):
            ist_offset = timedelta(hours=5, minutes=30)
            now_local  = datetime.now(timezone.utc) + ist_offset
            open_h, open_m   = 9,  15
            close_h, close_m = 15, 30
            cal_name = "NSE"
        else:
            try:
                tz        = pytz.timezone("America/New_York")
                now_local = datetime.now(tz)
            except:
                et_offset = timedelta(hours=-4)
                now_local = datetime.now(timezone.utc) + et_offset
            open_h, open_m   = 9,  30
            close_h, close_m = 16, 0
            cal_name = "NYSE"
        if now_local.weekday() >= 5:
            return "Closed 🔴"
        now_mins   = now_local.hour * 60 + now_local.minute
        open_mins  = open_h  * 60 + open_m
        close_mins = close_h * 60 + close_m
        if open_mins <= now_mins < close_mins:
            try:
                cal      = mcal.get_calendar(cal_name)
                schedule = cal.schedule(
                    start_date=now_local.date(),
                    end_date=now_local.date()
                )
                if schedule.empty:
                    return "Closed 🔴"
            except:
                pass
            return "Open 🟢"
        else:
            return "Closed 🔴"
    except Exception:
        return "Closed 🔴"


def get_currency_symbol(ticker):
    if ticker.endswith(".NS") or ticker.endswith(".BO"):
        return "₹"
    elif ticker.endswith(".L"):
        return "£"
    elif ticker.endswith(".HK"):
        return "HK$"
    elif ticker.endswith(".T"):
        return "¥"
    elif ticker.endswith(".AX") or ticker.endswith(".TO"):
        return "A$"
    else:
        return "$"


# ════════════════════════════════════════════════════════════════════════════════
#  STREAMLIT PAGE CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="KRONOS · AI Stock Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ════════════════════════════════════════════════════════════════════════════════
#  ENHANCED CSS — CINEMATIC DARK THEME
# ════════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@300;400;500;600;700&display=swap');

:root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #0f1629;
    --bg-card: #131b2e;
    --bg-glass: rgba(19, 27, 46, 0.7);
    --border: rgba(255,255,255,0.06);
    --border-light: rgba(255,255,255,0.1);
    --accent-gold: #f0c96e;
    --accent-gold-dim: #c9a84c;
    --accent-blue: #60a5fa;
    --accent-cyan: #22d3ee;
    --accent-green: #34d399;
    --accent-red: #f87171;
    --accent-purple: #a78bfa;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --font-display: 'Inter', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

* { box-sizing: border-box; }

html, body, .stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-display) !important;
}

/* Hide Streamlit chrome */
header[data-testid="stHeader"], #MainMenu, footer, .stDeployButton {
    display: none !important;
}

.block-container {
    padding: 0 2rem 2rem !important;
    max-width: 1400px !important;
}

/* ═══════════════════════════════════════════════════════════════
   SIDEBAR — GLASSMORPHISM
   ═══════════════════════════════════════════════════════════════ */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--bg-secondary) 0%, var(--bg-primary) 100%) !important;
    border-right: 1px solid var(--border) !important;
}

section[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] .stMarkdown p {
    color: var(--text-muted) !important;
}

/* Input styling */
.stTextInput input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 12px !important;
    color: var(--accent-gold) !important;
    font-family: var(--font-mono) !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    padding: 12px 16px !important;
    transition: all 0.3s ease !important;
}

.stTextInput input:focus {
    border-color: var(--accent-gold) !important;
    box-shadow: 0 0 0 3px rgba(240, 201, 110, 0.15) !important;
    transform: translateY(-1px);
}

.stTextInput label {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    letter-spacing: 3px !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
    font-weight: 600 !important;
}

/* Slider */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--accent-gold) !important;
    border: none !important;
    box-shadow: 0 0 10px rgba(240, 201, 110, 0.4) !important;
}

.stSlider label {
    font-family: var(--font-mono) !important;
    font-size: 10px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
}

/* Checkbox */
.stCheckbox label {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
    color: var(--text-secondary) !important;
}

/* Button — GLOWING CTA */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-gold), var(--accent-gold-dim)) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 16px 0 !important;
    font-family: var(--font-mono) !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 4px !important;
    text-transform: uppercase !important;
    width: 100% !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    position: relative;
    overflow: hidden;
}

.stButton > button::before {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 100%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
    transition: left 0.5s ease;
}

.stButton > button:hover::before {
    left: 100%;
}

.stButton > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 12px 40px rgba(240, 201, 110, 0.35) !important;
}

.stButton > button:active {
    transform: translateY(-1px) !important;
}

/* ═══════════════════════════════════════════════════════════════
   METRICS — GLASS CARDS
   ═══════════════════════════════════════════════════════════════ */
div[data-testid="metric-container"] {
    background: var(--bg-glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 20px !important;
    backdrop-filter: blur(12px) !important;
    transition: all 0.3s ease !important;
}

div[data-testid="metric-container"]:hover {
    border-color: var(--border-light) !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3) !important;
}

div[data-testid="metric-container"] label {
    font-family: var(--font-mono) !important;
    font-size: 9px !important;
    letter-spacing: 3px !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
    font-weight: 600 !important;
}

div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: var(--font-mono) !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
}

div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    font-weight: 600 !important;
}

/* ═══════════════════════════════════════════════════════════════
   ANIMATIONS & EFFECTS
   ═══════════════════════════════════════════════════════════════ */
@keyframes pulse-glow {
    0%, 100% { opacity: 1; box-shadow: 0 0 20px rgba(240, 201, 110, 0.2); }
    50% { opacity: 0.8; box-shadow: 0 0 40px rgba(240, 201, 110, 0.4); }
}

@keyframes slide-in {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fade-in {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

.animate-in {
    animation: slide-in 0.6s cubic-bezier(0.4, 0, 0.2, 1) forwards;
}

.animate-fade {
    animation: fade-in 0.8s ease forwards;
}

/* Pulse marker for status */
.pulse-marker {
    background: linear-gradient(90deg, rgba(52, 211, 153, 0.1), rgba(52, 211, 153, 0.05)) !important;
    border-left: 3px solid var(--accent-green) !important;
    border-radius: 0 8px 8px 0 !important;
    padding: 12px 18px !important;
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    color: var(--accent-green) !important;
    letter-spacing: 1px !important;
    margin: 8px 0 !important;
    animation: pulse-glow 2s ease-in-out infinite;
}

/* ═══════════════════════════════════════════════════════════════
   PHASE BOXES
   ═══════════════════════════════════════════════════════════════ */
.phase-box {
    padding: 20px 24px;
    border-radius: 16px;
    margin-bottom: 12px;
    font-family: var(--font-mono);
    font-size: 12px;
    line-height: 1.8;
    transition: all 0.3s ease;
    border: 1px solid var(--border);
}

.phase-box:hover {
    transform: translateX(4px);
}

.phase-box.done {
    background: linear-gradient(135deg, rgba(52, 211, 153, 0.08), rgba(52, 211, 153, 0.02)) !important;
    border-left: 4px solid var(--accent-green) !important;
}

.phase-box.active {
    background: linear-gradient(135deg, rgba(240, 201, 110, 0.08), rgba(240, 201, 110, 0.02)) !important;
    border-left: 4px solid var(--accent-gold) !important;
    animation: pulse-glow 2s ease-in-out infinite;
}

.phase-box.wait {
    background: var(--bg-card) !important;
    border-left: 4px solid var(--text-muted) !important;
    opacity: 0.6;
}

.phase-title {
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 8px;
    font-weight: 700;
}

/* ═══════════════════════════════════════════════════════════════
   TICKER STRIP — HERO BANNER
   ═══════════════════════════════════════════════════════════════ */
.ticker-hero {
    display: flex;
    align-items: center;
    gap: 24px;
    padding: 20px 28px;
    background: linear-gradient(135deg, var(--bg-card), var(--bg-secondary));
    border: 1px solid var(--border);
    border-radius: 20px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}

.ticker-hero::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--accent-gold), var(--accent-cyan), var(--accent-purple));
    opacity: 0.6;
}

.ticker-name {
    font-size: 28px;
    font-weight: 800;
    color: var(--accent-gold);
    letter-spacing: 3px;
    font-family: var(--font-mono);
}

.ticker-pill {
    font-size: 10px;
    letter-spacing: 3px;
    text-transform: uppercase;
    padding: 6px 14px;
    border-radius: 20px;
    border: 1px solid var(--border-light);
    color: var(--text-muted);
    font-weight: 600;
    font-family: var(--font-mono);
}

.ticker-pill.lstm { 
    border-color: var(--accent-blue); 
    color: var(--accent-blue); 
    background: rgba(96, 165, 250, 0.1);
}

.ticker-pill.pre { 
    border-color: var(--accent-gold); 
    color: var(--accent-gold); 
    background: rgba(240, 201, 110, 0.1);
}

.ticker-pill.live { 
    border-color: var(--accent-green); 
    color: var(--accent-green); 
    background: rgba(52, 211, 153, 0.1);
    animation: pulse-glow 2s ease-in-out infinite;
}

.ticker-range {
    font-size: 12px;
    color: var(--text-muted);
    margin-left: auto;
    font-family: var(--font-mono);
}

/* ═══════════════════════════════════════════════════════════════
   SECTION LABELS
   ═══════════════════════════════════════════════════════════════ */
.section-label {
    font-family: var(--font-mono);
    font-size: 10px;
    letter-spacing: 5px;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 16px;
    font-weight: 600;
}

.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--border), transparent);
}

/* ═══════════════════════════════════════════════════════════════
   HEADER — CINEMATIC
   ═══════════════════════════════════════════════════════════════ */
.kronos-header {
    padding: 48px 0 36px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 36px;
    position: relative;
}

.kronos-wordmark {
    font-family: var(--font-display);
    font-size: 56px;
    font-weight: 900;
    letter-spacing: -3px;
    line-height: 1;
    background: linear-gradient(135deg, #f0c96e 0%, #c9a84c 30%, #60a5fa 70%, #22d3ee 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    position: relative;
}

.kronos-sub {
    font-family: var(--font-mono);
    font-size: 11px;
    letter-spacing: 6px;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-top: 10px;
    font-weight: 500;
}

.kronos-corner {
    position: absolute;
    right: 0;
    top: 48px;
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--text-muted);
    letter-spacing: 2px;
    text-align: right;
    line-height: 2;
}

/* ═══════════════════════════════════════════════════════════════
   EXPANDER & TABLES
   ═══════════════════════════════════════════════════════════════ */
.streamlit-expanderHeader {
    font-family: var(--font-mono) !important;
    font-size: 11px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
}

.streamlit-expanderContent {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 12px 12px !important;
}

/* Custom table styling */
.custom-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-family: var(--font-mono);
    border-radius: 12px;
    overflow: hidden;
}

.custom-table thead tr {
    background: linear-gradient(135deg, var(--bg-card), var(--bg-secondary));
    border-bottom: 2px solid var(--accent-gold);
}

.custom-table th {
    color: var(--accent-gold);
    font-size: 9px;
    font-weight: 700;
    padding: 14px 16px;
    letter-spacing: 3px;
    text-transform: uppercase;
    white-space: nowrap;
    text-align: left;
}

.custom-table td {
    color: var(--text-secondary);
    font-size: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
    transition: all 0.2s ease;
}

.custom-table tbody tr:hover td {
    color: var(--text-primary);
    background: rgba(255,255,255,0.03);
}

.custom-table tbody tr:last-child td {
    border-bottom: none;
}

/* ═══════════════════════════════════════════════════════════════
   STATUS INDICATORS
   ═══════════════════════════════════════════════════════════════ */
.status-indicator {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    font-family: var(--font-mono);
}

.status-green {
    background: rgba(52, 211, 153, 0.15);
    color: var(--accent-green);
    border: 1px solid rgba(52, 211, 153, 0.3);
}

.status-red {
    background: rgba(248, 113, 113, 0.15);
    color: var(--accent-red);
    border: 1px solid rgba(248, 113, 113, 0.3);
}

/* ═══════════════════════════════════════════════════════════════
   FOOTER
   ═══════════════════════════════════════════════════════════════ */
.kronos-footer {
    margin-top: 56px;
    padding: 28px 0;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 9px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--text-muted);
}

/* ═══════════════════════════════════════════════════════════════
   EMPTY STATE
   ═══════════════════════════════════════════════════════════════ */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 80px 20px;
    gap: 32px;
}

.empty-icon {
    font-size: 80px;
    color: rgba(240, 201, 110, 0.15);
    animation: pulse-glow 3s ease-in-out infinite;
}

.empty-title {
    font-family: var(--font-display);
    font-size: 32px;
    font-weight: 700;
    color: rgba(241, 245, 249, 0.3);
    text-align: center;
    letter-spacing: -1px;
}

.empty-subtitle {
    font-family: var(--font-mono);
    font-size: 13px;
    color: var(--text-muted);
    text-align: center;
    max-width: 400px;
    line-height: 1.6;
}

/* Divider */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 2.5rem 0 !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: var(--accent-gold) !important;
}

/* Alert */
.stAlert {
    border-radius: 12px !important;
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
    border: 1px solid var(--border) !important;
}
</style>
""", unsafe_allow_html=True)

# Auto-refresh
if 'last_refresh' not in st.session_state:
    st.session_state['last_refresh'] = time.time()
if time.time() - st.session_state['last_refresh'] > 30:
    st.session_state['last_refresh'] = time.time()
    st.rerun()

# ════════════════════════════════════════════════════════════════════════════════
#  HEADER
# ════════════════════════════════════════════════════════════════════════════════
now_str = datetime.now().strftime("%d %b %Y · %H:%M UTC")
st.markdown(f"""
<div class="kronos-header animate-in">
    <div class="kronos-wordmark">KRONOS</div>
    <div class="kronos-sub">AI-Powered Stock Prediction Engine</div>
    <div class="kronos-corner">
        {now_str}<br>
        LSTM NEURAL NETWORK · YAHOO FINANCE<br>
        v5.0 · {len(PRETRAIN_UNIVERSE)} STOCK UNIVERSE
    </div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:4px;
    text-transform:uppercase;color:#64748b;padding:0 0 20px;
    border-bottom:1px solid rgba(255,255,255,0.06);">
    ◈ CONFIGURATION PANEL
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    raw_ticker = st.text_input(
        "TICKER SYMBOL", "AAPL",
        help="Enter Yahoo Finance ticker (e.g., AAPL, TCS.NS, BTC-USD)"
    ).upper().strip()
    ticker = raw_ticker

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        start = st.text_input("FROM", "2015-01-01")
    with col2:
        end = st.text_input("TO", str(date.today()), disabled=True)

    future_days = st.slider("FORECAST HORIZON (days)", 1, 10, 5)

    st.markdown("<br>", unsafe_allow_html=True)

    force_pretrain = st.checkbox(
        "Force re-pretrain base model",
        value=False,
        help="Retrain from scratch. Takes 10-20 minutes."
    )

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ EXECUTE ANALYSIS")

    st.markdown("""
    <div style="margin-top:28px;padding:20px;background:linear-gradient(135deg, rgba(240,201,110,0.05), rgba(34,211,238,0.03));
    border:1px solid rgba(255,255,255,0.06);border-radius:16px;
    font-family:'JetBrains Mono',monospace;font-size:10px;line-height:2.2;color:#64748b;">
    <div style="color:#f0c96e;font-weight:700;margin-bottom:8px;letter-spacing:2px;">PHASE 1 · PRE-TRAIN</div>
    {0} stocks · 2015–today<br>
    Runs once · saves base model<br><br>
    <div style="color:#60a5fa;font-weight:700;margin-bottom:8px;letter-spacing:2px;">PHASE 2 · FINE-TUNE</div>
    Your stock · top layers only<br>
    Preserves market knowledge
    </div>
    """.format(len(PRETRAIN_UNIVERSE)), unsafe_allow_html=True)

# Reset cache on ticker change
if "last_ticker" not in st.session_state:
    st.session_state["last_ticker"] = ticker
if st.session_state["last_ticker"] != ticker:
    st.session_state["last_ticker"] = ticker
    st.cache_data.clear()
    st.cache_resource.clear()

# ════════════════════════════════════════════════════════════════════════════════
#  EMPTY STATE
# ════════════════════════════════════════════════════════════════════════════════
if not predict_btn:
    pretrain_exists = os.path.exists(PRETRAINED_MODEL_PATH)
    st.markdown(f"""
    <div class="empty-state animate-in">
        <div class="empty-icon">◈</div>
        <div class="empty-title">Ready for Analysis</div>
        <div class="empty-subtitle">Configure your parameters in the sidebar and click "Execute Analysis" to begin the LSTM prediction pipeline.</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        status = "done" if pretrain_exists else "active"
        label  = "✓ COMPLETE" if pretrain_exists else "◉ WILL RUN"
        st.markdown(f"""
        <div class="phase-box {status}">
            <div class="phase-title" style="color:{'#34d399' if pretrain_exists else '#f0c96e'};">
            Phase 1 · Pre-train
            </div>
            {label}<br>
            {len(PRETRAIN_UNIVERSE)} stocks · General patterns<br>
            {'Model: ' + PRETRAINED_MODEL_PATH if pretrain_exists else 'Est. time: 10-20 min'}
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="phase-box wait">
            <div class="phase-title" style="color:#64748b;">Phase 2 · Fine-tune</div>
            Awaiting execution<br>
            Stock-specific patterns<br>
            Est. time: ~30 seconds
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="phase-box wait">
            <div class="phase-title" style="color:#64748b;">Phase 3 · Predict</div>
            Awaiting fine-tune<br>
            Future price forecast<br>
            Up/down with confidence
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# ── Fetch war status ──────────────────────────────────────────────────────────
war_status = detect_war()

# ════════════════════════════════════════════════════════════════════════════════
#  PHASE 1 — PRE-TRAIN
# ════════════════════════════════════════════════════════════════════════════════
phase_bar    = st.empty()
phase_status = st.empty()

if not os.path.exists(PRETRAINED_MODEL_PATH) or force_pretrain:
    phase_status.markdown("""
    <div class="phase-box active">
        <div class="phase-title" style="color:#f0c96e;">◉ PHASE 1 · PRE-TRAINING BASE MODEL</div>
        Downloading market universe and training LSTM on all stocks...<br>
        This runs <b>once only</b> — subsequent runs load the saved model instantly.
    </div>
    """, unsafe_allow_html=True)

    pb = phase_bar.progress(0)
    base_model = pretrain_model(SEQ_LEN, pb, phase_status)
    phase_bar.empty()

    if base_model is None:
        st.error("❌ Pre-training failed — could not download enough stock data.")
        st.stop()

    phase_status.markdown("""
    <div class="phase-box done">
        <div class="phase-title" style="color:#34d399;">✓ PHASE 1 COMPLETE · BASE MODEL SAVED</div>
        Pre-trained on full market universe. Loading for fine-tuning...
    </div>
    """, unsafe_allow_html=True)
else:
    phase_status.markdown(f"""
    <div class="phase-box done">
        <div class="phase-title" style="color:#34d399;">✓ PHASE 1 · PRE-TRAINED BASE MODEL LOADED</div>
        {PRETRAINED_MODEL_PATH} · {len(PRETRAIN_UNIVERSE)} stocks · Ready for fine-tuning
    </div>
    """, unsafe_allow_html=True)
    base_model = load_model(PRETRAINED_MODEL_PATH)

# ════════════════════════════════════════════════════════════════════════════════
#  YAHOO FINANCE — DOWNLOAD TARGET STOCK DATA
# ════════════════════════════════════════════════════════════════════════════════
with st.spinner(f"◈ Fetching {ticker} data from Yahoo Finance..."):
    try:
        data, ticker = download_stock_data(ticker, start, end)
        if data is None or data.empty:
            st.error(f"❌ No data found for '{ticker}'")
            st.stop()
    except Exception as e:
        st.error(f"❌ Download failed: {e}")
        st.stop()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.loc[:, ~data.columns.duplicated()]

# Currency and market status
curr          = get_currency_symbol(ticker)
market_status = get_market_status(ticker)

if len(data) < SEQ_LEN + 20:
    st.error(f"❌ Need at least {SEQ_LEN + 20} trading days of data.")
    st.stop()

actual_start = data.index[0].strftime('%Y-%m-%d')
if actual_start != start:
    st.info(f"Data available from {actual_start} for {ticker}.")

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

close  = data["Close"].to_numpy().flatten().astype(float)
high   = data['High'].to_numpy().flatten().astype(float)
low    = data['Low'].to_numpy().flatten().astype(float)
volume = data['Volume'].to_numpy().flatten().astype(float)

# Build sequences
X, y, log_returns = extract_features(close, high, low, volume, SEQ_LEN)
split    = int(len(X) * 0.85)
X_train  = X[:split]
y_train  = y[:split]
X_test   = X[split:]

# ════════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — FINE-TUNE
# ════════════════════════════════════════════════════════════════════════════════
finetuned_path = f"kronos_finetuned_{ticker.replace('-','_').replace('.','_')}.keras"

with st.spinner(f"◈ Fine-tuning on {ticker}..."):
    if os.path.exists(finetuned_path) and not force_pretrain and st.session_state.get("last_finetuned") == ticker:
        model = load_model(finetuned_path)
        st.markdown(f"""
        <div class="phase-box done">
            <div class="phase-title" style="color:#34d399;">✓ PHASE 2 · FINE-TUNED MODEL LOADED</div>
            {finetuned_path} · Ready to predict
        </div>
        """, unsafe_allow_html=True)
    else:
        model = finetune_model(base_model, X_train, y_train, SEQ_LEN)
        model.save(finetuned_path)
        st.session_state["last_finetuned"] = ticker
        st.markdown(f"""
        <div class="phase-box done">
            <div class="phase-title" style="color:#34d399;">✓ PHASE 2 COMPLETE · FINE-TUNED ON {ticker}</div>
            Top LSTM layers adapted · General market knowledge preserved
        </div>
        """, unsafe_allow_html=True)

# ── Test Set Predictions ──────────────────────────────────────────────────────
pred             = model.predict(X_test, verbose=0)
y_pred_returns   = pred[0].flatten()
y_pred_direction = pred[1].flatten()

if len(y_pred_returns) == 0:
    st.error("❌ Prediction failed.")
    st.stop()

test_start_idx = split + SEQ_LEN + 1
actual_end_idx = min(test_start_idx + len(y_pred_returns), len(close))
actual_prices  = close[test_start_idx:actual_end_idx]
n_valid        = len(actual_prices)
pred_prices_ts = np.array([
    close[test_start_idx + i - 1] * np.exp(y_pred_returns[i])
    for i in range(n_valid)
    if (test_start_idx + i - 1) < len(close)
])
actual_prices = actual_prices[:len(pred_prices_ts)]

# ════════════════════════════════════════════════════════════════════════════════
#  YAHOO FINANCE — LIVE PRICE
# ════════════════════════════════════════════════════════════════════════════════
avg_volume = float(np.mean(volume[-10:]))
np.random.seed(42)
live_price = get_realtime_price(ticker)

if live_price is not None:
    live_change   = round(live_price - float(close[-1]), 2)
    live_pct      = round((live_change / float(close[-1])) * 100, 2)
    current_price = float(live_price)
else:
    live_change = live_pct = None
    current_price = float(close[-1])
# ════════════════════════════════════════════════════════════════════════════════

# ── Future Prediction Loop ────────────────────────────────────────────────────
future_dates  = get_next_trading_days(data, future_days, ticker)
future_prices, future_open, future_high_t, future_low_t, future_vol = [], [], [], [], []

work_close  = close.copy()
work_high   = high.copy()
work_low    = low.copy()
work_volume = volume.copy()
temp_ret    = log_returns.copy()
cur_price   = current_price
volatility  = np.std(log_returns[-20:])

for i in range(future_days):
    rc = work_close[-SEQ_LEN - 1:]
    rh = work_high[-SEQ_LEN - 1:]
    rl = work_low[-SEQ_LEN - 1:]

    rc_ret = np.log(rc[1:]  / (rc[:-1]  + 1e-8))
    rh_ret = np.log(rh[1:]  / (rh[:-1]  + 1e-8))
    rl_ret = np.log(rl[1:]  / (rl[:-1]  + 1e-8))
    rv     = (work_volume[-SEQ_LEN:] - work_volume.mean()) / (work_volume.std() + 1e-8)
    rm     = work_close[-SEQ_LEN:] - work_close[-SEQ_LEN - 1:-1]
    rm     = rm / (np.std(rm) + 1e-8)

    seq = np.column_stack([
        rc_ret[-SEQ_LEN:], rh_ret[-SEQ_LEN:],
        rl_ret[-SEQ_LEN:], rv[-SEQ_LEN:], rm[-SEQ_LEN:]
    ]).reshape(1, SEQ_LEN, 5)

    p_out  = model.predict(seq, verbose=0)
    p_ret  = float(p_out[0][0])
    p_dir  = float(p_out[1][0])

    direction_bias = 1.0 if p_dir >= 0.5 else -1.0
    noise          = np.random.normal(0, volatility * 0.5)
    p_ret          = (abs(p_ret) * direction_bias * 0.6) + noise
    recent_mean    = np.mean(work_close[-10:])
    if cur_price > recent_mean * 1.03:
        p_ret -= volatility * 0.3
    elif cur_price < recent_mean * 0.97:
        p_ret += volatility * 0.3
    if "War" in war_status:
        p_ret -= 0.002
    p_ret      = np.clip(p_ret, -0.04, 0.04)
    next_price = cur_price * np.exp(p_ret)

    if i == 0:
        base       = float(live_price) if live_price else float(close[-1])
        gap_sign   = 1.0 if direction_bias > 0 else -1.0
        gap_pct    = gap_sign * np.random.uniform(0.003, 0.010)
        op         = round(base * (1 + gap_pct), 2)
        if op == round(float(close[-1]), 2):
            op = round(float(close[-1]) * 1.005, 2)
    else:
        prev_close = float(future_prices[-1])
        gap_sign   = 1.0 if np.random.random() < (0.6 if direction_bias > 0 else 0.4) else -1.0
        gap_pct    = gap_sign * np.random.uniform(0.003, 0.010)
        op         = round(prev_close * (1 + gap_pct), 2)

    intraday_range = abs(np.random.normal(0, volatility * 1.2))
    hp = round(max(op, next_price) * (1 + intraday_range), 2)
    lp = round(min(op, next_price) * (1 - intraday_range), 2)

    future_prices.append(round(next_price, 2))
    future_open.append(op)
    future_high_t.append(hp)
    future_low_t.append(lp)
    future_vol.append(int(avg_volume * np.random.uniform(0.85, 1.15)))

    work_close  = np.append(work_close,  next_price)
    work_high   = np.append(work_high,   hp)
    work_low    = np.append(work_low,    lp)
    work_volume = np.append(work_volume, avg_volume)
    temp_ret    = np.append(temp_ret,    p_ret)
    cur_price   = next_price

yest_close = round(float(close[-1]), 2)
if round(future_open[0], 2) == yest_close:
    future_open[0] = round(yest_close * 1.005, 2)

# ── Ticker Hero Strip ─────────────────────────────────────────────────────────
base_price = float(live_price) if live_price else float(close[-1])
chg        = round(future_prices[0] - base_price, 2)
pct_chg    = round((chg / base_price) * 100, 2)
dir_col    = "#34d399" if chg >= 0 else "#f87171"
dir_sym    = "▲" if chg >= 0 else "▼"

st.markdown(f"""
<div class="ticker-hero animate-in">
    <div class="ticker-name">{ticker}</div>
    <div class="ticker-pill pre">PRE-TRAINED</div>
    <div class="ticker-pill lstm">LSTM</div>
    <div class="ticker-pill live">● LIVE</div>
    <div style="font-family:'JetBrains Mono',monospace;font-size:15px;
    color:{dir_col};letter-spacing:1px;font-weight:700;">
        {dir_sym} {curr}{abs(chg):.2f} &nbsp; ({pct_chg:+.2f}%)
    </div>
    <div class="ticker-range">
        {data.index[0].date()} → {data.index[-1].date()} &nbsp;·&nbsp;
        {len(data):,} sessions
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="pulse-marker">
    ◉ YAHOO FINANCE &nbsp;·&nbsp; {len(data):,} sessions &nbsp;·&nbsp;
    Universe: {len(PRETRAIN_UNIVERSE)} stocks pre-trained &nbsp;·&nbsp;
    Live: {f'{curr}{live_price:.2f}' if live_price else 'N/A'}
</div>
""", unsafe_allow_html=True)

# ── Metrics Grid ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Market Snapshot</div>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Last Close",     f"{curr}{float(close[-1]):.2f}")
m2.metric("Live Price",
          f"{curr}{live_price:.2f}" if live_price else "N/A",
          f"{live_change:+.2f} ({live_pct:+.2f}%)" if live_change else "")
m3.metric("Day 1 Forecast", f"{curr}{future_prices[0]:.2f}", f"{curr}{chg:+.2f} ({pct_chg:+.2f}%)")
m4.metric("Predicted High", f"{curr}{future_high_t[0]:.2f}")

m5, m6, m7, m8 = st.columns(4)
m5.metric("Predicted Low",  f"{curr}{future_low_t[0]:.2f}")
m6.metric("Signal",         f"{dir_sym} {'BULLISH' if chg >= 0 else 'BEARISH'}")
m7.metric("Geopolitical",   war_status)
m8.metric("Market",         market_status)

st.markdown("<hr>", unsafe_allow_html=True)

# ── Accuracy Metrics ───────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Model Accuracy — Test Set</div>', unsafe_allow_html=True)

mae     = float(np.mean(np.abs(pred_prices_ts - actual_prices)))
rmse    = float(np.sqrt(np.mean((pred_prices_ts - actual_prices) ** 2)))
mape    = float(np.mean(np.abs((actual_prices - pred_prices_ts) / (actual_prices + 1e-8))) * 100)
r2      = r2_score(actual_prices, pred_prices_ts)
dir_acc = float(np.mean(np.sign(np.diff(actual_prices)) == np.sign(np.diff(pred_prices_ts))) * 100)

a1, a2, a3, a4, a5 = st.columns(5)
a1.metric("MAE",            f"{curr}{mae:.2f}")
a2.metric("RMSE",           f"{curr}{rmse:.2f}")
a3.metric("MAPE",           f"{mape:.2f}%")
a4.metric("Direction Acc", f"{dir_acc:.1f}%")
a5.metric("R² Score",       f"{r2:.4f}")

st.markdown("<hr>", unsafe_allow_html=True)

# ── Enhanced Chart ────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Price History & LSTM Forecast</div>', unsafe_allow_html=True)

hist_dates = [d.to_pydatetime() for d in data.index]
anchor     = base_price
pred_dates = ([data.index[-1].to_pydatetime()]
              + [pd.Timestamp(d).to_pydatetime() for d in future_dates[:future_days]])
pred_y     = [anchor] + future_prices[:future_days]

fig, ax = plt.subplots(figsize=(16, 7))
fig.patch.set_facecolor('#0a0e1a')
ax.set_facecolor('#0a0e1a')

# Subtle grid
ax.grid(axis='y', color='#1e293b', linewidth=0.5, alpha=0.5, zorder=0)
ax.grid(axis='x', color='#1e293b', linewidth=0.3, alpha=0.3, zorder=0)

# Historical line with gradient effect
ax.plot(hist_dates, close, color='#60a5fa', linewidth=2, label='Historical', zorder=2, alpha=0.9)
ax.fill_between(hist_dates, close, alpha=0.08, color='#60a5fa', zorder=1)

# Forecast line with glow effect
ax.plot(pred_dates, pred_y, color='#f0c96e', linewidth=3,
        linestyle='--', label='LSTM Forecast', zorder=4)
ax.fill_between(pred_dates, pred_y, alpha=0.1, color='#f0c96e', zorder=2)

# Forecast points
ax.scatter(pred_dates[1:], pred_y[1:], color='#f0c96e', s=100, zorder=6,
           edgecolors='#0a0e1a', linewidths=2)
ax.scatter([pred_dates[0]], [pred_y[0]], color='#ffffff', s=120, zorder=7,
           edgecolors='#f0c96e', linewidths=3)

# Vertical separator
ax.axvline(x=data.index[-1].to_pydatetime(),
           color='#f0c96e', linewidth=1, linestyle='--', alpha=0.4, zorder=2)

# Price labels on forecast points
for px, py in zip(pred_dates[1:], pred_y[1:]):
    ax.annotate(f"{curr}{py:.2f}", xy=(px, py), xytext=(0, 16),
                textcoords='offset points', ha='center', fontsize=9,
                color='#f0c96e', fontweight='bold', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#0a0e1a', 
                         edgecolor='#f0c96e', alpha=0.9, linewidth=1))

ax.text(pred_dates[1], float(np.max(close)) * 1.005,
        'FORECAST ▶', color='#64748b', fontsize=8, fontfamily='monospace', va='bottom',
        fontweight='bold')

ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
fig.autofmt_xdate(rotation=25)
ax.tick_params(colors='#475569', labelsize=9, which='both')

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_color('#1e293b')
ax.spines['bottom'].set_color('#1e293b')
ax.spines['left'].set_linewidth(0.5)
ax.spines['bottom'].set_linewidth(0.5)

for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontfamily('monospace')
    label.set_fontsize(9)

ax.legend(loc='upper left', framealpha=0.3, facecolor='#0a0e1a',
          edgecolor='#1e293b', labelcolor='#94a3b8', fontsize=10,
          prop={'family': 'monospace'})

plt.tight_layout(pad=2)
st.pyplot(fig)
plt.close(fig)

st.markdown("<hr>", unsafe_allow_html=True)

# ── Model Info ────────────────────────────────────────────────────────────────
with st.expander("◈ MODEL ARCHITECTURE & TRAINING DETAILS"):
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Architecture",    "3× LSTM + BatchNorm")
    d2.metric("Hidden Units",    "128 → 64 → 32")
    d3.metric("Pre-train stocks", str(len(PRETRAIN_UNIVERSE)))
    d4.metric("Features",        "5 (OHLCV)")

    d5, d6, d7, d8 = st.columns(4)
    d5.metric("Pre-train epochs", "30 + EarlyStopping")
    d6.metric("Finetune epochs",  "20 + EarlyStopping")
    d7.metric("Frozen layers",    "First 4 (general)")
    d8.metric("Finetune LR",      "0.0003")

    st.markdown(f"""
    <div style="font-family:'JetBrains Mono',monospace;font-size:10px;
    color:#64748b;line-height:2;margin-top:16px;padding:16px;
    background:var(--bg-card);border-radius:12px;border:1px solid var(--border);">
    BASE MODEL : {PRETRAINED_MODEL_PATH}<br>
    FINE-TUNED : {finetuned_path}<br>
    UNIVERSE   : {', '.join(PRETRAIN_UNIVERSE[:10])} ... +{len(PRETRAIN_UNIVERSE)-10} more
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ── Data Tables ───────────────────────────────────────────────────────────────
def build_table(headers, rows, accent="#f0c96e"):
    th = "".join([f"<th>{h}</th>" for h in headers])
    rb = ""
    for i, row in enumerate(rows):
        cells = "".join([f"<td>{v}</td>" for v in row])
        rb += f'<tr>{cells}</tr>'

    rb = rb.replace('>1<', ' style="color:#f87171;font-weight:700;">1<')
    rb = rb.replace('>0<', ' style="color:#34d399;font-weight:700;">0<')

    return f"""
    <table class="custom-table">
        <thead><tr>{th}</tr></thead>
        <tbody>{rb}</tbody>
    </table>
    """

t1, t2 = st.columns(2)

with t1:
    st.markdown('<div class="section-label">LSTM Forecast</div>', unsafe_allow_html=True)

    def get_war_status_for_day(day_index):
        if day_index == 0:
            return "1" if "War" in war_status else "0"
        elif "War" in war_status:
            return "1"
        else:
            return "0"

    rows = [(
        str(future_dates[i].date()),
        f"{curr}{future_open[i]:.2f}",
        f"{curr}{future_high_t[i]:.2f}",
        f"{curr}{future_low_t[i]:.2f}",
        f"{curr}{future_prices[i]:.2f}",
        f"{future_vol[i]:,}",
        get_war_status_for_day(i)
    ) for i in range(len(future_dates))]
    st.markdown(build_table(['Date','Open','High','Low','Close','Volume','War'], rows), unsafe_allow_html=True)

with t2:
    st.markdown('<div class="section-label">Recent OHLCV — Yahoo Finance</div>', unsafe_allow_html=True)
    ohlcv = data[['Open','High','Low','Close','Volume']].tail(10).copy()
    if isinstance(ohlcv.columns, pd.MultiIndex):
        ohlcv.columns = ohlcv.columns.get_level_values(0)
    ohlcv.index = ohlcv.index.strftime('%Y-%m-%d')
    rows = []
    for idx, row in zip(ohlcv.index, ohlcv.values):
        o, h, l, c, v = row
        rows.append([idx, f"{curr}{float(o):.2f}", f"{curr}{float(h):.2f}",
                     f"{curr}{float(l):.2f}", f"{curr}{float(c):.2f}", f"{int(float(v)):,}"])
    st.markdown(build_table(['Date','Open','High','Low','Close','Volume'], rows), unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="kronos-footer">
    <span>◈ KRONOS · AI STOCK PREDICTION</span>
    <span>LSTM · {len(PRETRAIN_UNIVERSE)} STOCKS · YAHOO FINANCE · {datetime.now().strftime('%Y')}</span>
    <span>FOR RESEARCH PURPOSES ONLY</span>
</div>
""", unsafe_allow_html=True)