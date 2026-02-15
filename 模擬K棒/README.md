# 比特幣 K 線預測系統

基於深度學習的比特幣價格預測網站，使用 LSTM、CNN 和 Transfer Learning 三種模型。

## 系統規格

- **數據來源**: yfinance (Yahoo Finance)
- **窗口大小**: 5 支 K 線為一個單位
- **預測目標**: 後一天的價格走勢
- **模型**: 
  - LSTM (長短期記憶網絡)
  - CNN (卷積神經網絡)
  - Transfer Learning (基於預訓練 LSTM 的微調)
- **部署**: Host 0.0.0.0，支援其他電腦透過 IP 訪問

## 安裝步驟

1. 安裝依賴：
```bash
pip install -r requirements.txt
```

2. 運行應用：
```bash
python app.py
```

3. 訪問網站：
- 本機: http://localhost:5000
- 其他電腦: http://[你的IP]:5000

## 功能特點

✅ 使用 yfinance 自動抓取最新比特幣數據
✅ Window Size = 5，每 5 支 K 線預測後一天
✅ 三種深度學習模型對比
✅ 模型持久化，訓練一次後續秒開
✅ 完整的視覺化圖表
✅ 支援 IP 訪問，可在區域網路內使用

## 模型說明

### LSTM 模型
- 2 層 LSTM，隱藏層 50 個神經元
- 適合處理時間序列數據
- Dropout 0.2 防止過擬合

### CNN 模型
- 2 層 1D 卷積
- 提取局部特徵模式
- MaxPooling 降維

### Transfer Learning 模型
- 基於預訓練的 LSTM 特徵提取器
- 使用較小學習率 (0.0001) 進行微調
- 結合預訓練知識和新數據

## 評估指標

- **RMSE**: 均方根誤差（越小越好）
- **MAE**: 平均絕對誤差
- **MAPE**: 平均百分比誤差
- **方向準確率**: 預測漲跌方向的準確度

## 注意事項

- 首次運行需要訓練模型（約 2-3 分鐘）
- 訓練完成後模型會自動保存
- 後續使用會直接載入模型（秒開）
- 預測結果僅供參考，不構成投資建議

## 技術架構

- 後端: Flask
- 深度學習: PyTorch
- 數據來源: yfinance
- 視覺化: Matplotlib
- 數據處理: Pandas, NumPy, scikit-learn
