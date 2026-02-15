from flask import Flask, render_template, jsonify, Response
import numpy as np
import pandas as pd
import os
import json
import time
import threading
from data_handler import fetch_bitcoin_data, prepare_sequences
from model_trainer import ModelTrainer
from visualizer import create_charts
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# 全局變量
trainer = None
models_ready = False
progress_data = {'step': 0, 'total': 5, 'message': '準備中...', 'percent': 0}
prediction_result = None
prediction_error = None
is_predicting = False

def update_progress(step, total, message):
    """更新進度"""
    global progress_data
    progress_data = {
        'step': step,
        'total': total,
        'message': message,
        'percent': int((step / total) * 100)
    }
    print(f"[進度] {message} ({step}/{total})")

def initialize_system():
    """初始化系統"""
    global trainer, models_ready
    
    print("\n" + "="*70)
    print("比特幣 K 線預測系統初始化")
    print("="*70)
    
    trainer = ModelTrainer(window_size=5)
    
    # 檢查模型是否已存在
    model_files = ['lstm_model.pth', 'cnn_model.pth', 'transfer_model.pth']
    all_exist = all(os.path.exists(os.path.join('saved_models', f)) for f in model_files)
    
    if all_exist:
        print("✓ 發現已保存的模型，系統就緒")
        models_ready = True
    else:
        print("⚠ 未發現模型，首次預測將進行訓練")
        models_ready = False
    
    print("="*70 + "\n")

# 啟動時初始化
initialize_system()

@app.route('/')
def index():
    """首頁"""
    return render_template('index.html')

@app.route('/api/progress')
def progress():
    """SSE 進度推送"""
    def generate():
        last_percent = -1
        while True:
            current_percent = progress_data['percent']
            # 只在進度變化時發送
            if current_percent != last_percent:
                yield f"data: {json.dumps(progress_data)}\n\n"
                last_percent = current_percent
            
            # 如果完成或出錯，停止推送
            if current_percent >= 100 or progress_data.get('error'):
                break
            
            time.sleep(0.3)
    
    return Response(generate(), mimetype='text/event-stream')

def run_prediction():
    """在背景執行預測（執行緒）"""
    global prediction_result, prediction_error, is_predicting
    
    try:
        print("\n" + "="*70)
        print("開始預測流程")
        print("="*70)
        
        # 1. 抓取數據
        update_progress(1, 5, '正在抓取比特幣數據...')
        print("\n[1/5] 使用 yfinance 抓取比特幣數據...")
        df = fetch_bitcoin_data(period='7d', interval='1m')
        
        # 只取最後 10000 根
        if len(df) > 10000:
            df = df.tail(10000)
        
        print(f"✓ 成功抓取 {len(df)} 根 1 分 K 線")
        print(f"  時間範圍: {df.index[0]} 至 {df.index[-1]}")
        print(f"  價格範圍: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
        
        # 2. 準備數據
        update_progress(2, 5, '正在準備訓練數據...')
        print("\n[2/5] 準備訓練數據（Window Size = 5）...")
        X, y, scaler = prepare_sequences(df, window_size=5)
        print(f"✓ 數據形狀: X={X.shape}, y={y.shape}")
        
        # 分割訓練集和測試集（80:20）
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        print(f"  訓練集: {len(X_train)} 樣本")
        print(f"  測試集: {len(X_test)} 樣本")
        
        # 3. 訓練或載入模型
        update_progress(3, 5, '正在訓練/載入模型（這可能需要幾分鐘）...')
        print("\n[3/5] 訓練/載入模型...")
        
        # LSTM 模型
        print("  → LSTM 模型")
        lstm_model = trainer.get_lstm_model(X_train, y_train)
        lstm_pred = trainer.predict(lstm_model, X_test)
        
        # CNN 模型
        print("  → CNN 模型")
        cnn_model = trainer.get_cnn_model(X_train, y_train)
        cnn_pred = trainer.predict(cnn_model, X_test)
        
        # Transfer Learning 模型
        print("  → Transfer Learning 模型")
        transfer_model = trainer.get_transfer_model(X_train, y_train)
        transfer_pred = trainer.predict(transfer_model, X_test)
        
        # 4. 反轉預測值為真實價格
        update_progress(4, 5, '正在轉換預測結果...')
        print("\n[4/5] 轉換預測結果...")
        
        # 獲取測試集對應的日期
        test_dates = df.index[train_size + 5:]
        actual_prices = df['Close'].iloc[train_size + 5:].values
        
        # 反轉正規化
        lstm_prices = scaler.inverse_transform(lstm_pred.reshape(-1, 1)).flatten()
        cnn_prices = scaler.inverse_transform(cnn_pred.reshape(-1, 1)).flatten()
        transfer_prices = scaler.inverse_transform(transfer_pred.reshape(-1, 1)).flatten()
        
        # 計算評估指標
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        
        def calc_metrics(actual, pred):
            rmse = np.sqrt(mean_squared_error(actual, pred))
            mae = mean_absolute_error(actual, pred)
            mape = np.mean(np.abs((actual - pred) / actual)) * 100
            
            # 方向準確率
            actual_dir = np.diff(actual) > 0
            pred_dir = np.diff(pred) > 0
            direction_acc = np.mean(actual_dir == pred_dir) * 100
            
            return {
                'rmse': round(float(rmse), 2),
                'mae': round(float(mae), 2),
                'mape': round(float(mape), 2),
                'direction_accuracy': round(float(direction_acc), 2)
            }
        
        lstm_metrics = calc_metrics(actual_prices, lstm_prices)
        cnn_metrics = calc_metrics(actual_prices, cnn_prices)
        transfer_metrics = calc_metrics(actual_prices, transfer_prices)
        
        print("\n" + "="*70)
        print("模型評估結果:")
        print("="*70)
        print(f"LSTM            - RMSE: ${lstm_metrics['rmse']:.2f}, 方向準確率: {lstm_metrics['direction_accuracy']:.1f}%")
        print(f"CNN             - RMSE: ${cnn_metrics['rmse']:.2f}, 方向準確率: {cnn_metrics['direction_accuracy']:.1f}%")
        print(f"Transfer Learn  - RMSE: ${transfer_metrics['rmse']:.2f}, 方向準確率: {transfer_metrics['direction_accuracy']:.1f}%")
        print("="*70)
        
        # 5. 生成圖表
        update_progress(5, 5, '正在生成圖表...')
        print("\n[5/5] 生成圖表...")
        
        # 只顯示測試集的 K 線（20%）
        charts = create_charts(
            test_dates, actual_prices, 
            lstm_prices, cnn_prices, transfer_prices
        )
        
        print("✓ 預測完成！\n")
        print(f"  測試集共 {len(test_dates)} 根 K 線")
        
        update_progress(5, 5, '完成！')
        
        prediction_result = {
            'charts': charts,
            'metrics': {
                'lstm': lstm_metrics,
                'cnn': cnn_metrics,
                'transfer': transfer_metrics
            },
            'latest_price': float(df['Close'].iloc[-1]),
            'data_info': {
                'total_bars': len(df),
                'train_bars': train_size + 5,
                'test_bars': len(test_dates),
                'start': str(df.index[0]),
                'end': str(df.index[-1])
            }
        }
        
    except Exception as e:
        import traceback
        error_msg = traceback.format_exc()
        print(f"\n錯誤:\n{error_msg}")
        prediction_error = str(e)
        update_progress(0, 5, f'錯誤: {str(e)}')
    
    finally:
        is_predicting = False

@app.route('/api/predict', methods=['GET'])
def predict():
    """執行預測（啟動背景執行緒）"""
    global prediction_result, prediction_error, is_predicting
    
    # 檢查是否正在預測
    if is_predicting:
        return jsonify({'error': '預測正在進行中，請稍候...'}), 400
    
    # 重置狀態
    prediction_result = None
    prediction_error = None
    is_predicting = True
    update_progress(0, 5, '準備中...')
    
    # 啟動背景執行緒
    thread = threading.Thread(target=run_prediction)
    thread.daemon = True
    thread.start()
    
    # 等待結果（最多等待 10 分鐘）
    max_wait = 600  # 10 分鐘
    waited = 0
    while is_predicting and waited < max_wait:
        time.sleep(1)
        waited += 1
    
    # 返回結果
    if prediction_error:
        return jsonify({'error': prediction_error}), 500
    elif prediction_result:
        return jsonify(prediction_result)
    else:
        return jsonify({'error': '預測超時，請重試'}), 500

@app.route('/api/clear_models', methods=['POST'])
def clear_models():
    """清除已保存的模型"""
    import shutil
    try:
        if os.path.exists('saved_models'):
            shutil.rmtree('saved_models')
            os.makedirs('saved_models')
        
        global models_ready
        models_ready = False
        
        return jsonify({'message': '模型已清除，下次預測將重新訓練'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Host 設定為 0.0.0.0，允許其他電腦透過 IP 訪問
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
