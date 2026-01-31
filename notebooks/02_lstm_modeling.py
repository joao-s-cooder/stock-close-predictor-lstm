import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
from dotenv import load_dotenv

# Configuração
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Usando dispositivo: {device}")
plt.rcParams['figure.figsize'] = (12, 6)

# 1. Carregar Dados
env_path = Path(__file__).resolve().parents[1] / 'config' / '.env'
load_dotenv(dotenv_path=env_path)

TICKERS = os.getenv('TICKERS', 'PETR4.SA').split(',')
ticker = TICKERS[0].strip()

# Caminho relativo ao script
load_dir = Path(__file__).resolve().parents[1] / 'data' / '02-preprocessed' / ticker

if not load_dir.exists():
    raise FileNotFoundError(f"Dados não encontrados em {load_dir}. Rode o script de preprocessamento primeiro.")

print(f"Carregando dados de {load_dir}...")
X_train = np.load(load_dir / 'X_train.npy')
y_train = np.load(load_dir / 'y_train.npy')
X_test = np.load(load_dir / 'X_test.npy')
y_test = np.load(load_dir / 'y_test.npy')

# Converter para Tensores
X_train_tensor = torch.from_numpy(X_train).float().to(device)
y_train_tensor = torch.from_numpy(y_train).float().unsqueeze(1).to(device) # [N, 1]
X_test_tensor = torch.from_numpy(X_test).float().to(device)
y_test_tensor = torch.from_numpy(y_test).float().unsqueeze(1).to(device)

print(f"X_train tensor: {X_train_tensor.shape}")

# 2. Modelo LSTM
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        
        out, _ = self.lstm(x, (h0, c0))
        # out shape: (batch, seq_len, hidden_size)
        # Pegar o último time step
        out = out[:, -1, :]
        out = self.fc(out)
        return out

model = LSTMModel().to(device)
print(model)

# 3. Treinamento
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 50
print("Iniciando treinamento...")
train_losses = []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    
    loss.backward()
    optimizer.step()
    
    train_losses.append(loss.item())
    
    if (epoch+1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# Plot Loss
plt.figure()
plt.plot(train_losses, label='Train Loss')
plt.title('Loss por Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(f'{ticker}_pytorch_loss.png')
print(f"Gráfico de Loss salvo em {ticker}_pytorch_loss.png")

# 4. Avaliação
model.eval()
with torch.no_grad():
    predicted = model(X_test_tensor).cpu().numpy()

# Inversão e Métricas
scaler_min = np.load(load_dir / 'scaler_min.npy')
scaler_scale = np.load(load_dir / 'scaler_scale.npy')

print(f"DEBUG: scaler_min={scaler_min}, scaler_scale={scaler_scale}")

predicted_prices = (predicted - scaler_min) / scaler_scale
real_prices = (y_test.reshape(-1, 1) - scaler_min) / scaler_scale

print(f"DEBUG: First 5 Real: {real_prices[:5].flatten()}")
print(f"DEBUG: First 5 Pred: {predicted_prices[:5].flatten()}")

# Métricas
rmse = np.sqrt(mean_squared_error(real_prices, predicted_prices))
mae = mean_absolute_error(real_prices, predicted_prices)

print(f"RMSE: {rmse:.6f}")
print(f"MAE: {mae:.6f}")

# Plot Previsão
plt.figure(figsize=(14,7))
plt.plot(real_prices, label='Preço Real', color='blue')
plt.plot(predicted_prices, label='Preço Previsto', color='red', alpha=0.7)
plt.title(f'Previsão PyTorch - {ticker}')
plt.legend()
plt.savefig(f'{ticker}_pytorch_prediction.png')
print(f"Gráfico de Previsão salvo em {ticker}_pytorch_prediction.png")

# 5. Salvar Modelo para Inferência
models_dir = Path(__file__).resolve().parents[1] / 'models'
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / f'{ticker}_lstm.pth'
torch.save(model.state_dict(), model_path)
print(f"Modelo salvo em {model_path}")

# Salvar metadata (opcional, mas útil)
import json
metadata = {
    'input_size': 1,
    'hidden_size': 50,
    'num_layers': 2,
    'dropout': 0.2,
    'scaler_min': float(scaler_min),
    'scaler_scale': float(scaler_scale)
}
with open(models_dir / f'{ticker}_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=4)
print(f"Metadados salvos em {models_dir / f'{ticker}_metadata.json'}")
