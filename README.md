# 📈 Stock Price Prediction (End-to-End MLOps)

> Este projeto implementa um pipeline completo de Machine Learning (MLOps) para previsão de preços de ações, desde a extração de dados até o deploy de uma API em nuvem. Modelagem realizada com **PyTorch (LSTM)** e servida via **Flask** + **Docker** no **Google Cloud Platform**.

## 🚀 Funcionalidades

- **Extração de Dados**: Pipeline automatizado para coleta de dados históricos do Yahoo Finance (`yfinance`).
- **Pré-processamento**: Limpeza, normalização (MinMax) e criação de sequências temporais (Time Series).
- **Modelagem (Deep Learning)**: Redes Neurais recorrentes do tipo **LSTM** (Long Short-Term Memory) implementadas em **PyTorch**.
- **API de Inferência**: API RESTful (`Flask`) para realizar previsões em tempo real.
- **Microserviço**: Aplicação "Dockerizada" com servidor de produção `gunicorn`.
- **Monitoramento**: Métricas de performance (latência, throughput) exportadas para o **Prometheus**.
- **Deploy**: Preparado para execução Serverless no **Google Cloud Run**.

---

## 🛠️ Tecnologias Utilizadas

- **Linguagem**: Python 3.10
- **ML/DL**: PyTorch, Scikit-Learn, NumPy, Pandas
- **API**: Flask, Gunicorn
- **DevOps**: Docker, Google Cloud Run
- **Observabilidade**: Prometheus-Flask-Exporter

---

## 📂 Estrutura do Projeto

```
/
├── config/              # Arquivos de configuração (.env)
├── data/                # Armazenamento local (Raw, Preprocessed)
├── models/              # Modelos treinados (.pth) e metadados
├── notebooks/           # Jupyter Notebooks para EDA e Modelagem
├── src/
│   ├── pipelines/       # Scripts de ETL
│   ├── inference.py     # Lógica de inferência e normalização
│   └── app.py           # Aplicação da API Flask
├── tests/               # Testes automatizados
├── Dockerfile           # Definição da imagem Docker
└── requirements.txt     # Dependências do projeto
```

---

## ⚡ Como Executar Localmente

### 1. Pré-requisitos
- Python 3.10+
- Pip
- Docker (opcional)

### 2. Instalação
Clone o repositório e instale as dependências:
```bash
git clone https://github.com/seu-usuario/fiap-stage-four.git
cd fiap-stage-four
pip install -r requirements.txt
```

### 3. Pipeline de Dados
Execute a extração e o pré-processamento:
```bash
# Extração (Yahoo Finance -> Raw)
python -m src.pipelines.extract_data_pipeline

# (Opcional) Executar os notebooks em /notebooks para gerar os dados processados e treinar o modelo
```
*Ou utilize os scripts convertidos:*
```bash
python notebooks/01_eda_preprocessing.py
python notebooks/02_lstm_modeling.py
```

### 4. API de Previsão
Inicie o servidor Flask:
```bash
python src/app.py
```
Acesse `http://localhost:5000/health` para verificar o status.

### 5. Testando a Previsão
Envie uma requisição POST com os preços dos últimos 60 dias:
```bash
curl -X POST http://localhost:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"ticker": "PETR4.SA", "prices": [30.0, 30.1, ... 60 valores ...]}'
```

---

## 🐳 Executando com Docker

1. **Build da Imagem**:
```bash
docker build -t stock-api .
```

2. **Run**:
```bash
docker run -p 8080:8080 -e PORT=8080 stock-api
```

---

## ☁️ Deploy no Google Cloud Platform (GCP)

Este projeto está configurado para o **Cloud Run**.

1. **Build na Nuvem**:
```bash
gcloud builds submit --tag gcr.io/PROJECT-ID/fiap-stock-prediction
```

2. **Deploy**:
```bash
gcloud run deploy stock-prediction-api \
  --image gcr.io/PROJECT-ID/fiap-stock-prediction \
  --platform managed \
  --allow-unauthenticated
```

---

## 📊 Monitoramento
A API expõe métricas no formato Prometheus em `/metrics`.
Exemplo de métricas coletadas:
- `flask_http_request_total`
- `flask_http_request_duration_seconds`

---