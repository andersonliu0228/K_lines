import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os

class LSTMModel(nn.Module):
    """LSTM 模型 - 優化版"""
    def __init__(self, input_size=1, hidden_size=128, num_layers=3):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=0.3)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)
        return out

class CNNModel(nn.Module):
    """CNN 模型 - 優化版"""
    def __init__(self, input_size=1):
        super(CNNModel, self).__init__()
        
        self.conv1 = nn.Conv1d(input_size, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 32, kernel_size=2)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(32, 16)
        self.fc2 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.batch_norm2 = nn.BatchNorm1d(64)
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.dropout(x)
        x = self.relu(self.batch_norm2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        x = self.relu(self.conv3(x))
        
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TransferModel(nn.Module):
    """Transfer Learning 模型 - 優化版"""
    def __init__(self, input_size=1, hidden_size=128):
        super(TransferModel, self).__init__()
        
        # 預訓練的特徵提取層（LSTM）
        self.feature_extractor = nn.LSTM(input_size, hidden_size, 2,
                                        batch_first=True, dropout=0.2)
        
        # 微調層
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        out, _ = self.feature_extractor(x)
        out = out[:, -1, :]
        
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)
        return out

class ModelTrainer:
    """模型訓練器"""
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = 'saved_models'
        
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
    
    def train_model(self, model, X_train, y_train, epochs=100, lr=0.001, model_name=''):
        """訓練模型 - 優化版"""
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        best_loss = float('inf')
        patience_counter = 0
        patience = 15
        
        model.train()
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            scheduler.step(avg_loss)
            
            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break
            
            # 每 10 個 epoch 顯示進度
            if (epoch + 1) % 10 == 0:
                progress_pct = int((epoch + 1) / epochs * 100)
                print(f"    {model_name} - Epoch {epoch+1}/{epochs} ({progress_pct}%), Loss: {avg_loss:.6f}")
        
        return model
    
    def load_or_train(self, model_name, model_class, X_train, y_train, epochs=100, lr=0.001):
        """載入或訓練模型"""
        model_path = os.path.join(self.model_dir, f'{model_name}.pth')
        model = model_class.to(self.device)
        
        if os.path.exists(model_path):
            print(f"    ✓ 載入已保存的模型")
            model.load_state_dict(torch.load(model_path, map_location=self.device))
        else:
            print(f"    → 開始訓練 {model_name}...")
            model = self.train_model(model, X_train, y_train, epochs, lr, model_name)
            torch.save(model.state_dict(), model_path)
            print(f"    ✓ 模型已保存")
        
        return model
    
    def get_lstm_model(self, X_train, y_train):
        """獲取 LSTM 模型"""
        model = LSTMModel(input_size=1, hidden_size=128, num_layers=3)
        return self.load_or_train('lstm_model', model, X_train, y_train, epochs=50)
    
    def get_cnn_model(self, X_train, y_train):
        """獲取 CNN 模型"""
        model = CNNModel(input_size=1)
        return self.load_or_train('cnn_model', model, X_train, y_train, epochs=50)
    
    def get_transfer_model(self, X_train, y_train):
        """獲取 Transfer Learning 模型（微調）"""
        model = TransferModel(input_size=1, hidden_size=128)
        
        # 如果 LSTM 模型存在，載入其權重作為預訓練
        lstm_path = os.path.join(self.model_dir, 'lstm_model.pth')
        if os.path.exists(lstm_path):
            print("    → 載入 LSTM 預訓練權重進行微調")
            lstm_state = torch.load(lstm_path, map_location=self.device)
            # 只載入 LSTM 層的權重
            try:
                model.feature_extractor.load_state_dict({
                    k.replace('lstm.', ''): v 
                    for k, v in lstm_state.items() 
                    if k.startswith('lstm.')
                }, strict=False)
            except:
                print("    ⚠ 無法載入預訓練權重，從頭訓練")
        
        # 使用較小的學習率進行微調
        return self.load_or_train('transfer_model', model, X_train, y_train, 
                                 epochs=40, lr=0.0005)
    
    def predict(self, model, X_test):
        """預測"""
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_test).to(self.device)
            predictions = model(X_tensor)
            return predictions.cpu().numpy().flatten()
