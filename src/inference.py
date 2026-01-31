import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path

# Definição da Classe do Modelo LSTM
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        device = x.device
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.fc(out)
        return out

class StockPredictor:
    def __init__(self, ticker='PETR4.SA'):
        self.ticker = ticker
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Caminhos
        self.base_dir = Path(__file__).resolve().parents[1]
        self.models_dir = self.base_dir / 'models'
        self.model_path = self.models_dir / f'{ticker}_lstm.pth'
        self.meta_path = self.models_dir / f'{ticker}_metadata.json'
        
        if not self.model_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(f"Modelo ou metadados não encontrados para {ticker} em {self.models_dir}")

        # Carregar Metadados
        with open(self.meta_path, 'r') as f:
            self.meta = json.load(f)
            
        self.scaler_min = self.meta['scaler_min']
        self.scaler_scale = self.meta['scaler_scale']
        
        # Inicializar e Carregar Modelo
        self.model = LSTMModel(
            input_size=self.meta['input_size'],
            hidden_size=self.meta['hidden_size'],
            num_layers=self.meta['num_layers'],
            dropout=self.meta['dropout']
        )
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Modelo {ticker} carregado com sucesso!")

    def preprocess(self, prices):
        """
        Normaliza os dados de entrada.
        Espera uma lista ou array de preços.
        Fórmula Transform: X_scaled = X * scale_ + min_
        """
        prices = np.array(prices).reshape(-1, 1)
        prices_scaled = prices * self.scaler_scale + self.scaler_min
        
        # Converter para tensor [1, seq_len, 1]
        tensor = torch.from_numpy(prices_scaled).float().unsqueeze(0).to(self.device)
        return tensor

    def postprocess(self, prediction_tensor):
        """
        Desnormaliza a saída do modelo.
        Fórmula Inverse: X = (X_scaled - min_) / scale_
        """
        prediction = prediction_tensor.cpu().item()
        price = (prediction - self.scaler_min) / self.scaler_scale
        return price

    def predict_next_day(self, last_60_days_prices):
        """
        Recebe uma lista de 60 preços e retorna a previsão para o próximo dia.
        """
        if len(last_60_days_prices) != 60:
            raise ValueError(f"Esperado 60 dias de preços, recebido {len(last_60_days_prices)}")
            
        input_tensor = self.preprocess(last_60_days_prices)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            
        predicted_price = self.postprocess(output)
        return predicted_price

if __name__ == "__main__":
    # Teste rápido
    try:
        predictor = StockPredictor('PETR4.SA')
        # Gera dados dummy
        dummy_prices = [30.0 + np.random.normal() for _ in range(60)]
        prediction = predictor.predict_next_day(dummy_prices)
        print(f"Previsão teste para PETR4.SA: R$ {prediction:.2f}")
    except Exception as e:
        print(f"Erro no teste: {e}")
