import warnings
warnings.filterwarnings("ignore")

import sys
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QPushButton,
    QVBoxLayout, QHBoxLayout, QTextEdit, QComboBox, QMessageBox
)

START = "2015-01-01"
END = None
TEST_RATIO = 0.2
SEED = 42

BUY_PROBA = 0.55
SELL_PROBA = 0.45

FEATURES = [
    "ret_1", "ret_2", "ret_5", "ret_10",
    "vol_10", "vol_20", "vol_60",
    "sma_ratio_10_20", "dist_sma_50",
    "rsi_14", "hl_range", "oc_range",
    "volu_ratio_20",
]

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
        raise ValueError(f"No pude descargar datos de {ticker}. Revisa el ticker.")
    df = _normalize_yf_columns(df)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: faltan columnas {missing}.")
    if isinstance(df["Close"], pd.DataFrame):
        df["Close"] = df["Close"].iloc[:, 0]
    return df.dropna().copy()

def make_label(df: pd.DataFrame, horizon: int, thresh: float) -> pd.Series:
    future_ret = df["Close"].shift(-horizon) / df["Close"] - 1
    return (future_ret > thresh).astype(int)

def train_and_predict(ticker: str, horizon: int):
    thresh = 0.0 if horizon == 1 else 0.002

    raw = download_data(ticker)
    feat = make_features(raw).dropna().copy()

    df = feat.copy()
    df["y"] = make_label(df, horizon, thresh)
    df = df.dropna().copy()
    df = df.iloc[:-horizon].copy()

    if len(df) < 400:
        raise ValueError("Muy pocos datos para entrenar. Prueba otro ticker o amplía START.")

    X = df[FEATURES]
    y = df["y"]

    n = len(df)
    test_size = int(n * TEST_RATIO)
    train_size = n - test_size

    X_train, y_train = X.iloc[:train_size], y.iloc[:train_size]
    X_test, y_test = X.iloc[train_size:], y.iloc[train_size:]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(
            random_state=SEED,
            max_depth=3,
            learning_rate=0.06,
            max_iter=350
        ))
    ])
    model.fit(X_train, y_train)

    auc = None
    proba_test = model.predict_proba(X_test)[:, 1]
    if len(np.unique(y_test.values)) == 2:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y_test, proba_test))

    # Re-entrena con todo para señal final
    model.fit(X, y)

    latest_date = feat.index.max()
    X_latest = feat.loc[[latest_date], FEATURES]
    proba_up = float(model.predict_proba(X_latest)[:, 1][0])

    return {
        "ticker": ticker,
        "latest_date": latest_date.date(),
        "horizon": horizon,
        "thresh": thresh,
        "proba_up": proba_up,
        "proba_down": 1.0 - proba_up,
        "auc": auc,
        "rows": len(df),
    }

class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Señal IA Swing (prob. subir/bajar)")
        self.setMinimumSize(680, 440)

        # Inputs
        self.ticker_input = QLineEdit("TSLA")
        self.horizon_combo = QComboBox()
        self.horizon_combo.addItems(["1", "5", "10"])

        self.btn = QPushButton("Calcular señal")
        self.btn.clicked.connect(self.on_predict)

        # Output
        self.out = QTextEdit()
        self.out.setReadOnly(True)

        # Layout
        top = QHBoxLayout()
        top.addWidget(QLabel("Ticker:"))
        top.addWidget(self.ticker_input)
        top.addSpacing(20)
        top.addWidget(QLabel("Horizonte (días):"))
        top.addWidget(self.horizon_combo)
        top.addSpacing(20)
        top.addWidget(self.btn)

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(self.out)
        self.setLayout(layout)

    def on_predict(self):
        ticker = self.ticker_input.text().strip().upper()
        if not ticker:
            QMessageBox.critical(self, "Error", "Escribe un ticker (ej: TSLA, AAPL).")
            return

        horizon = int(self.horizon_combo.currentText())

        self.btn.setEnabled(False)
        self.out.setPlainText("Entrenando y calculando señal... (unos segundos)\n")
        QApplication.processEvents()

        try:
            r = train_and_predict(ticker, horizon)
        except Exception as e:
            self.btn.setEnabled(True)
            QMessageBox.critical(self, "Error", str(e))
            return

        p_up = r["proba_up"]
        if p_up >= BUY_PROBA:
            signal = "📈 BUY (sesgo alcista)"
        elif p_up <= SELL_PROBA:
            signal = "📉 SELL / NO ENTRAR (sesgo bajista)"
        else:
            signal = "⏸ NEUTRAL"

        auc_txt = "N/A" if r["auc"] is None else f"{r['auc']:.4f}"

        txt = (
            f"Activo: {r['ticker']}\n"
            f"Fecha (último cierre): {r['latest_date']}\n"
            f"Horizonte: {r['horizon']} día(s)\n"
            f"Etiqueta (umbral retorno): {r['thresh']}\n\n"
            f"Prob. SUBIR: {r['proba_up']:.3f}\n"
            f"Prob. BAJAR: {r['proba_down']:.3f}\n"
            f"Señal: {signal}\n\n"
            f"AUC (test): {auc_txt}\n"
            f"Filas entrenamiento: {r['rows']}\n"
        )
        self.out.setPlainText(txt)
        self.btn.setEnabled(True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = App()
    w.show()
    sys.exit(app.exec())
