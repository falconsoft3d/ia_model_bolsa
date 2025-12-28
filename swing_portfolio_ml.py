import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


# -----------------------------
# CONFIG (ajusta aquí)
# -----------------------------
TICKERS = [
    "TSLA"]  # ETFs líquidos para empezar

START = "2012-01-01"
END = None

HORIZON_DAYS = 5        # etiqueta: retorno a 5 días
THRESH_RET = 0.002      # positivo si retorno futuro > 0.2%
TOP_K = 3               # cuántos activos comprar cada día
PROBA_MIN = 0.55        # filtro mínimo de probabilidad

FEE_PER_TRADE = 0.0005  # 5 bps aprox por comprar o vender
TEST_START = "2020-01-01"  # entrenas antes, testeas desde aquí

SEED = 42


# -----------------------------
# FEATURES
# -----------------------------
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret_1"] = out["Close"].pct_change(1)
    out["ret_5"] = out["Close"].pct_change(5)
    out["ret_10"] = out["Close"].pct_change(10)

    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_20"] = out["ret_1"].rolling(20).std()

    out["sma_10"] = out["Close"].rolling(10).mean()
    out["sma_20"] = out["Close"].rolling(20).mean()
    out["sma_ratio_10_20"] = out["sma_10"] / out["sma_20"] - 1

    out["rsi_14"] = rsi(out["Close"], 14)

    out["hl_range"] = (out["High"] - out["Low"]) / out["Close"]
    out["volu_ratio_20"] = out["Volume"] / out["Volume"].rolling(20).mean()

    return out

def make_label(df: pd.DataFrame, horizon: int, thresh: float) -> pd.Series:
    future_ret = df["Close"].shift(-horizon) / df["Close"] - 1
    return (future_ret > thresh).astype(int)

FEATURES = [
    "ret_1", "ret_5", "ret_10",
    "vol_10", "vol_20",
    "sma_ratio_10_20",
    "rsi_14", "hl_range", "volu_ratio_20"
]


# -----------------------------
# DESCARGA Y PREPARA DATASET
# -----------------------------
def _normalize_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    yfinance a veces devuelve MultiIndex en columnas.
    Esta función aplana columnas y asegura OHLCV estándar.
    """
    if isinstance(df.columns, pd.MultiIndex):
        # Ejemplos comunes:
        # 1) ('Close','SPY') o ('SPY','Close')
        # 2) ('Price','Close') etc.
        # Intentamos quedarnos con el nivel que sea OHLCV.
        ohlcv = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        new_cols = []
        for c in df.columns:
            # c es una tupla
            if c[0] in ohlcv:
                new_cols.append(c[0])
            elif c[-1] in ohlcv:
                new_cols.append(c[-1])
            else:
                # fallback
                new_cols.append(str(c[0]))
        df.columns = new_cols

    # si hay columnas duplicadas (puede pasar), nos quedamos con la primera
    df = df.loc[:, ~pd.Index(df.columns).duplicated()].copy()

    return df

def download_one(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, start=START, end=END, auto_adjust=False, progress=False)

    if df.empty:
        raise RuntimeError(f"No pude descargar {ticker}")

    df = _normalize_yf_columns(df)

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"{ticker}: faltan columnas {missing}. Columnas actuales: {list(df.columns)}")

    # Asegura Close 1D (por si quedó raro)
    if isinstance(df["Close"], pd.DataFrame):
        df["Close"] = df["Close"].iloc[:, 0]

    df = df.dropna().copy()
    df = make_features(df)
    df["y"] = make_label(df, HORIZON_DAYS, THRESH_RET)
    df = df.dropna()
    df = df.iloc[:-HORIZON_DAYS]  # evita labels sin futuro
    df["ticker"] = ticker
    return df


frames = []
for t in TICKERS:
    frames.append(download_one(t))

data = pd.concat(frames, axis=0).sort_index()

# index = fecha; ticker en columna
data = data.reset_index()
if "Date" in data.columns:
    data = data.rename(columns={"Date": "date"})
elif "index" in data.columns:
    data = data.rename(columns={"index": "date"})
else:
    # fallback: si por alguna razón no se llama Date
    data = data.rename(columns={data.columns[0]: "date"})

data["date"] = pd.to_datetime(data["date"])
data = data.sort_values(["date", "ticker"]).reset_index(drop=True)


# -----------------------------
# WALK-FORWARD TRAIN/TEST
# Entrenas con todo lo anterior a cada fecha, y predices ese día.
# Para MVP: re-entrenas 1 vez al mes
# -----------------------------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", HistGradientBoostingClassifier(
        random_state=SEED,
        max_depth=3,
        learning_rate=0.06,
        max_iter=300
    ))
])

test_start = pd.to_datetime(TEST_START)

train_data = data[data["date"] < test_start].copy()
test_data = data[data["date"] >= test_start].copy()

if train_data.empty or test_data.empty:
    raise RuntimeError("Con ese TEST_START te quedaste sin train o sin test. Ajusta fechas.")

test_data["proba"] = np.nan

test_dates = sorted(test_data["date"].unique())
last_fit_month = None

for d in test_dates:
    month_key = (d.year, d.month)

    # Re-entrena al inicio de cada mes (o la primera vez)
    if last_fit_month is None or month_key != last_fit_month:
        hist = data[data["date"] < d]
        X_train = hist[FEATURES]
        y_train = hist["y"]
        model.fit(X_train, y_train)
        last_fit_month = month_key

    mask = (test_data["date"] == d)
    X_day = test_data.loc[mask, FEATURES]
    test_data.loc[mask, "proba"] = model.predict_proba(X_day)[:, 1]


# -----------------------------
# EVALUACIÓN ML (AUC) EN TEST
# -----------------------------
auc = roc_auc_score(test_data["y"], test_data["proba"])
print(f"\nROC AUC (test): {auc:.4f}")


# -----------------------------
# CONSTRUYE CARTERA: cada día compra TOP_K por proba (si pasan PROBA_MIN)
# Peso igual por activo (1/TOP_K)
# Long-only, re-balance diario
# -----------------------------
# IMPORTANTE: agregamos por (date,ticker) por si hay duplicados
test_agg = (
    test_data
    .groupby(["date", "ticker"], as_index=False)
    .agg({
        "Close": "last",
        "proba": "mean",
        "y": "last"
    })
)

close_pivot = test_agg.pivot(index="date", columns="ticker", values="Close").sort_index()
ret_daily = close_pivot.pct_change().fillna(0.0)

proba_pivot = test_agg.pivot(index="date", columns="ticker", values="proba").sort_index()

weights = pd.DataFrame(0.0, index=proba_pivot.index, columns=proba_pivot.columns)

for d in proba_pivot.index:
    p = proba_pivot.loc[d].dropna()
    p = p[p >= PROBA_MIN]
    if p.empty:
        continue
    chosen = p.sort_values(ascending=False).head(TOP_K).index
    weights.loc[d, chosen] = 1.0 / len(chosen)

# Costes por turnover
w_prev = weights.shift(1).fillna(0.0)
turnover = (weights - w_prev).abs().sum(axis=1) / 2.0

portfolio_ret = (weights * ret_daily).sum(axis=1) - turnover * FEE_PER_TRADE

# Benchmark
if "SPY" in ret_daily.columns:
    bench_ret = ret_daily["SPY"]
else:
    bench_ret = ret_daily.mean(axis=1)

equity_strat = (1 + portfolio_ret).cumprod()
equity_bench = (1 + bench_ret).cumprod()

def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return dd.min()

mdd_s = max_drawdown(equity_strat)
mdd_b = max_drawdown(equity_bench)

print("\n--- Backtest Cartera (test) ---")
print(f"Retorno total estrategia: {equity_strat.iloc[-1]-1:.2%}")
print(f"Retorno total benchmark:  {equity_bench.iloc[-1]-1:.2%}")
print(f"Max Drawdown estrategia:  {mdd_s:.2%}")
print(f"Max Drawdown benchmark:   {mdd_b:.2%}")
print(f"Turnover medio diario:    {turnover.mean():.3f}")

# Plot
plt.figure()
plt.plot(equity_bench.index, equity_bench.values, label="Benchmark")
plt.plot(equity_strat.index, equity_strat.values, label="Estrategia ML (ranking)")
plt.title("Equity Curve (Test)")
plt.xlabel("Fecha")
plt.ylabel("Equity")
plt.legend()
plt.tight_layout()
plt.show()

