import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
from dotenv import load_dotenv

# Configuração visual
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("Iniciando EDA e Preprocessamento...")

# 1. Carregar Variáveis de Ambiente e Dados
# Carrega .env do diretório config
env_path = Path(__file__).resolve().parents[1] / 'config' / '.env'
load_dotenv(dotenv_path=env_path)

# Ajuste de path para rodar do script
RAW_PATH = Path(__file__).resolve().parents[1] / 'data' / 'raw'
PROCESSED_PATH = Path(__file__).resolve().parents[1] / 'data' / '02-preprocessed'
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

TICKERS = os.getenv('TICKERS', 'PETR4.SA').split(',')

print(f"Raw Path: {RAW_PATH}")
print(f"Tickers: {TICKERS}")

def load_data(ticker):
    file_path = RAW_PATH / f"{ticker}.parquet"
    if not file_path.exists():
        print(f"Arquivo não encontrado: {file_path}")
        return None
    
    df = pd.read_parquet(file_path)
    df.sort_index(inplace=True)
    return df

# 2. Análise Exploratória (EDA)
ticker = TICKERS[0].strip()
if not ticker:
    print("Nenhum ticker definido.")
    exit()

df = load_data(ticker)

if df is not None:
    print(f"Dados de {ticker}: {df.shape}")
    print(df.tail())
    
    # Salvar plot
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['Close'], label='Fechamento')
    plt.title(f'Histórico de Preços - {ticker}')
    plt.legend()
    plt.savefig(f'{ticker}_price_history.png')
    print("Plot salvo.")

    # Médias Móveis
    df['MA7'] = df['Close'].rolling(window=7).mean()
    df['MA30'] = df['Close'].rolling(window=30).mean()

# 3. Pré-processamento
if df is not None:
    data = df[['Close']].values

    # Normalização
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    print(f"Min: {scaled_data.min()}, Max: {scaled_data.max()}")

    def create_sequences(data, seq_length=60):
        X, y = [], []
        for i in range(seq_length, len(data)):
            X.append(data[i-seq_length:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)

    # Hiperparâmetro: tamanho da janela (lookback)
    SEQ_LENGTH = 60

    X, y = create_sequences(scaled_data, SEQ_LENGTH)

    print(f"X shape: {X.shape} (Amostras, Time steps)")
    print(f"y shape: {y.shape} (Amostras,)")

    # Reshape para LSTM [samples, time steps, features]
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    print(f"X reshaped for LSTM: {X.shape}")

    # Divisão Treino e Teste
    train_size = int(len(X) * 0.8)

    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")

    # 4. Salvar Dados Processados
    save_dir = PROCESSED_PATH / ticker
    save_dir.mkdir(parents=True, exist_ok=True)

    np.save(save_dir / 'X_train.npy', X_train)
    np.save(save_dir / 'y_train.npy', y_train)
    np.save(save_dir / 'X_test.npy', X_test)
    np.save(save_dir / 'y_test.npy', y_test)
    np.save(save_dir / 'scaler_min.npy', scaler.min_)
    np.save(save_dir / 'scaler_scale.npy', scaler.scale_)

    print(f"Dados salvos em {save_dir}")
