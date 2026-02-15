import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd
import numpy as np
import io
import base64

# 設置中文字體 - 修正版
try:
    # Windows 系統
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
except:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

plt.rcParams['axes.unicode_minus'] = False

def create_charts(dates, actual, lstm_pred, cnn_pred, transfer_pred):
    """創建所有圖表 - 只顯示測試集（20%）"""
    charts = {}
    
    # 1. 價格對比圖
    charts['comparison'] = create_comparison_chart(
        dates, actual, lstm_pred, cnn_pred, transfer_pred
    )
    
    # 2. 誤差分析圖
    charts['error_analysis'] = create_error_chart(
        dates, actual, lstm_pred, cnn_pred, transfer_pred
    )
    
    # 3. K 線圖 - 真實數據（測試集 20%）
    charts['actual_kline'] = create_kline_chart(dates, actual, 'Real K-Line (Test Set 20%)')
    
    # 4. K 線圖 - LSTM 預測
    charts['lstm_kline'] = create_kline_chart(dates, lstm_pred, 'LSTM Prediction K-Line')
    
    # 5. K 線圖 - CNN 預測
    charts['cnn_kline'] = create_kline_chart(dates, cnn_pred, 'CNN Prediction K-Line')
    
    # 6. K 線圖 - Transfer Learning 預測
    charts['transfer_kline'] = create_kline_chart(dates, transfer_pred, 'Transfer Learning Prediction K-Line')
    
    return charts

def create_kline_chart(dates, prices, title):
    """創建 K 線圖 - 顯示所有測試集數據"""
    # 創建 DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Close': prices
    })
    df.set_index('Date', inplace=True)
    
    # 生成 OHLC 數據（基於收盤價）
    df['Open'] = df['Close'].shift(1).fillna(df['Close'])
    df['High'] = df['Close'] * 1.002
    df['Low'] = df['Close'] * 0.998
    
    # 確保 High 是最高，Low 是最低
    df['High'] = df[['Open', 'Close', 'High']].max(axis=1)
    df['Low'] = df[['Open', 'Close', 'Low']].min(axis=1)
    
    # 如果數據太多，只顯示最後 500 根
    if len(df) > 500:
        df = df.tail(500)
        title = f"{title} (Last 500 bars)"
    
    # 繪製 K 線圖
    try:
        fig, axes = mpf.plot(
            df,
            type='candle',
            style='charles',
            title=title,
            ylabel='Price (USD)',
            volume=False,
            returnfig=True,
            figsize=(16, 8)
        )
    except Exception as e:
        # 如果 mplfinance 失敗，使用 matplotlib 繪製
        print(f"  Warning: mplfinance error, using matplotlib instead: {e}")
        fig, ax = plt.subplots(figsize=(16, 8))
        ax.plot(df.index, df['Close'], linewidth=1.5, color='blue')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Price (USD)', fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
    
    return fig_to_base64(fig)

def create_comparison_chart(dates, actual, lstm_pred, cnn_pred, transfer_pred):
    """創建價格對比圖"""
    fig, ax = plt.subplots(figsize=(18, 9))
    
    # 如果數據太多，只顯示最後 500 個點
    if len(dates) > 500:
        dates = dates[-500:]
        actual = actual[-500:]
        lstm_pred = lstm_pred[-500:]
        cnn_pred = cnn_pred[-500:]
        transfer_pred = transfer_pred[-500:]
    
    ax.plot(dates, actual, label='Actual Price', linewidth=3, color='black', alpha=0.8, zorder=5)
    ax.plot(dates, lstm_pred, label='LSTM Prediction', linewidth=2, alpha=0.7, 
            linestyle='--', color='#FF6B6B')
    ax.plot(dates, cnn_pred, label='CNN Prediction', linewidth=2, alpha=0.7, 
            linestyle='--', color='#4ECDC4')
    ax.plot(dates, transfer_pred, label='Transfer Learning Prediction', linewidth=2, 
            alpha=0.7, linestyle='--', color='#95E1D3')
    
    ax.set_xlabel('Time', fontsize=13, fontweight='bold')
    ax.set_ylabel('Price (USD)', fontsize=13, fontweight='bold')
    ax.set_title('Bitcoin Price Prediction Comparison (Test Set 20%)', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 旋轉日期標籤
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    return fig_to_base64(fig)

def create_error_chart(dates, actual, lstm_pred, cnn_pred, transfer_pred):
    """創建誤差分析圖"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 12))
    
    # 如果數據太多，只顯示最後 500 個點
    if len(dates) > 500:
        dates = dates[-500:]
        actual = actual[-500:]
        lstm_pred = lstm_pred[-500:]
        cnn_pred = cnn_pred[-500:]
        transfer_pred = transfer_pred[-500:]
    
    # 絕對誤差
    lstm_error = np.abs(actual - lstm_pred)
    cnn_error = np.abs(actual - cnn_pred)
    transfer_error = np.abs(actual - transfer_pred)
    
    ax1.plot(dates, lstm_error, label='LSTM Error', linewidth=2, alpha=0.7, color='#FF6B6B')
    ax1.plot(dates, cnn_error, label='CNN Error', linewidth=2, alpha=0.7, color='#4ECDC4')
    ax1.plot(dates, transfer_error, label='Transfer Learning Error', linewidth=2, 
            alpha=0.7, color='#95E1D3')
    
    ax1.set_xlabel('Time', fontsize=12)
    ax1.set_ylabel('Absolute Error (USD)', fontsize=12)
    ax1.set_title('Model Prediction Absolute Error', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 百分比誤差
    lstm_pct_error = np.abs((actual - lstm_pred) / (actual + 1e-10)) * 100
    cnn_pct_error = np.abs((actual - cnn_pred) / (actual + 1e-10)) * 100
    transfer_pct_error = np.abs((actual - transfer_pred) / (actual + 1e-10)) * 100
    
    ax2.plot(dates, lstm_pct_error, label='LSTM Error', linewidth=2, alpha=0.7, color='#FF6B6B')
    ax2.plot(dates, cnn_pct_error, label='CNN Error', linewidth=2, alpha=0.7, color='#4ECDC4')
    ax2.plot(dates, transfer_pct_error, label='Transfer Learning Error', linewidth=2, 
            alpha=0.7, color='#95E1D3')
    
    ax2.set_xlabel('Time', fontsize=12)
    ax2.set_ylabel('Percentage Error (%)', fontsize=12)
    ax2.set_title('Model Prediction Percentage Error', fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    return fig_to_base64(fig)

def fig_to_base64(fig):
    """將 matplotlib 圖表轉換為 base64"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64
