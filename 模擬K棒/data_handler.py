import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def fetch_bitcoin_data(period='7d', interval='1m'):
    """
    使用 yfinance 抓取比特幣數據
    
    參數:
        period: 時間範圍 (例如: '7d', '1mo', '3mo')
        interval: 時間間隔 (例如: '1m', '5m', '1h', '1d')
    
    返回:
        DataFrame: 包含 OHLCV 數據
    """
    print(f"  正在從 Yahoo Finance 下載 BTC-USD 數據...")
    print(f"  期間: {period}, 間隔: {interval}")
    
    # 下載比特幣數據
    btc = yf.Ticker("BTC-USD")
    df = btc.history(period=period, interval=interval)
    
    # 確保數據不為空
    if df.empty:
        raise ValueError("無法獲取比特幣數據，請檢查網路連接")
    
    # 移除不需要的列
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    # 確保所有數據為 float
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 移除 NaN
    df = df.dropna()
    
    return df

def prepare_sequences(df, window_size=5):
    """
    將數據以 window_size 支 K 線為一個單位進行封裝
    預測目標：後一天的收盤價
    
    參數:
        df: DataFrame，包含 OHLCV 數據
        window_size: 窗口大小（預設為 5）
    
    返回:
        X: 輸入序列 (樣本數, window_size, 特徵數)
        y: 目標值 (樣本數,)
        scaler: MinMaxScaler 物件
    """
    # 使用收盤價作為主要特徵
    close_prices = df['Close'].values.reshape(-1, 1)
    
    # 正規化數據
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_prices)
    
    X, y = [], []
    
    # 創建序列
    for i in range(window_size, len(scaled_data)):
        # 輸入：前 window_size 天的收盤價
        X.append(scaled_data[i-window_size:i, 0])
        # 輸出：當天的收盤價（預測後一天）
        y.append(scaled_data[i, 0])
    
    X = np.array(X)
    y = np.array(y)
    
    # 為 LSTM 和 CNN 重塑數據
    # LSTM 需要 (樣本數, 時間步, 特徵數)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    
    return X, y, scaler

def add_technical_indicators(df):
    """
    添加技術指標（可選）
    """
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-10)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # 移動平均
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    
    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    
    # 填充 NaN
    df = df.bfill().ffill()
    
    return df
