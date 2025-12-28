import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report


# =============================
# CONFIG
# =============================
TICKER = "TSLA"
START = "2015-01-01"
END = None

HORIZON_DAYS = 1        # "mañana": 1 día
THRESH_RET = 0.0        # sube si retorno futuro > 0 (puedes poner 0.002 para filtrar ruido)

TEST_RATIO = 0.2        # último 20% para test
SEED = 42

# Umbrales de decisión (ajusta a gusto)
BUY_PROBA = 0.55
SELL_PROBA = 0.45


# =============================
# INDICADORES / FEATURES
# =============================
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ret_1"] = out["Close"].pct_change(1)
    out["ret_2"] = out["Close"].pct_change(2)
    out["ret_5"] = out["Close"].pct_change(5)
    out["ret_10"] = out["Close"].pct_change(10)

    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_20"] = out["ret_1"].rolling(20).std()
    out["vol_60"] = out["ret_1"].rolling(60).std()

    out["sma_10"] = out["Close"].rolling(10).mean()
    out["sma_20"] = out["Close"].rolling(20).mean()
    out["sma_50"] = out["Close"].rolling(50).mean()
    out["sma_ratio_10_20"] = out["sma_10"] / out["sma_20"] - 1
    out["dist_sma_50"] = out["Close"] / out["sma_50"] - 1

    out["rsi_14"] = rsi(out["Close"], 14)

    out["hl_range"] = (out["High"] - out["Low"]) / out["Close"]
    out["oc_range"] = (out["Close"] - out["Open"]) / out["Open"]

    out["volu_ratio_20"] = out["Volume"] / out["Volume"].rolling(20).mean()

    return out

def make_label(df: pd.DataFrame, horizon: int, thresh: float) -> pd.Series:
    future_ret = df["Close"].shift(-horizon) / df["Close"] - 1
    return (future_ret > thresh).astype(int)

FEATURES = [
    "ret_1", "ret_2", "ret_5", "ret_10",
    "vol_10", "vol_20", "vol_60",
    "sma_ratio_10_20", "dist_sma_50",
    "rsi_14", "hl_range", "oc_range",
    "volu_ratio_20",
]


# =============================
# DESCARGA ROBUSTA (fix MultiIndex)
# =============================
def _normalize_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        ohlcv = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        new_cols = []
        for c in df.columns:
            if c[0] in ohlcv:
                new_cols.append(c[0])
            elif c[-1] in ohlcv:
                new_cols.append(c[-1])
            else:
                new_cols.append(str(c[0]))
        df.columns = new_cols
    df = df.loc[:, ~pd.Index(df.columns).duplicated()].copy()
    return df

def download_data(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, start=START, end=END, auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"No pude descargar datos de {ticker}.")
    df = _normalize_yf_columns(df)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Faltan columnas {missing}. Columnas actuales: {list(df.columns)}")

    if isinstance(df["Close"], pd.DataFrame):
        df["Close"] = df["Close"].iloc[:, 0]

    df = df.dropna().copy()
    return df


# =============================
# MAIN
# =============================
df = download_data(TICKER)
df = make_features(df)
df["y"] = make_label(df, HORIZON_DAYS, THRESH_RET)

# Limpieza: quita NaNs y quita la última fila sin label futuro
df = df.dropna().copy()
df = df.iloc[:-HORIZON_DAYS].copy()

X = df[FEATURES].copy()
y = df["y"].copy()

# Split temporal (no aleatorio)
n = len(df)
test_size = int(n * TEST_RATIO)
train_size = n - test_size

X_train, y_train = X.iloc[:train_size], y.iloc[:train_size]
X_test, y_test = X.iloc[train_size:], y.iloc[train_size:]

# Modelo
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", HistGradientBoostingClassifier(
        random_state=SEED,
        max_depth=3,
        learning_rate=0.06,
        max_iter=400
    ))
])

model.fit(X_train, y_train)

proba_test = model.predict_proba(X_test)[:, 1]
pred_test = (proba_test >= 0.5).astype(int)

auc = roc_auc_score(y_test, proba_test)
print(f"\n{TICKER} | ROC AUC (test): {auc:.4f}")
print(classification_report(y_test, pred_test, digits=4))

# =============================
# SEÑAL "DE HOY" (último día disponible)
# Entrenamos con TODO menos la última fila (ya tiene label en df, pero queremos predecir "próximo día")
# Para predecir el próximo día, usamos las features del último día disponible.
# =============================
raw = download_data(TICKER)
raw = make_features(raw).dropna().copy()

latest_date = raw.index.max()
X_latest = raw.loc[[latest_date], FEATURES].copy()

# Re-entrena con todo el historial etiquetado (df) para usar la mayor info posible
model.fit(X, y)

proba_up = float(model.predict_proba(X_latest)[:, 1][0])
proba_down = 1.0 - proba_up

print("\n================= SEÑAL DE HOY =================")
print(f"Activo: {TICKER}")
print(f"Fecha de datos (último cierre disponible): {latest_date.date()}")
print(f"Objetivo: ¿Sube el próximo día? (horizonte = {HORIZON_DAYS} día)")
print(f"Probabilidad SUBIR: {proba_up:.3f}")
print(f"Probabilidad BAJAR: {proba_down:.3f}")

if proba_up >= BUY_PROBA:
    print("📈 Señal: BUY (sesgo alcista)")
elif proba_up <= SELL_PROBA:
    print("📉 Señal: SELL / NO ENTRAR (sesgo bajista)")
else:
    print("⏸ Señal: NEUTRAL (sin ventaja clara)")
print("=================================================\n")
