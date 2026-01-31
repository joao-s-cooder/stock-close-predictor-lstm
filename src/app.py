from flask import Flask, request, jsonify
from src.inference import StockPredictor
from prometheus_flask_exporter import PrometheusMetrics
import logging

app = Flask(__name__)
metrics = PrometheusMetrics(app)
logging.basicConfig(level=logging.INFO)

# Cache do preditor para evitar recarregar o modelo a cada request
predictors = {}

def get_predictor(ticker):
    if ticker not in predictors:
        try:
            predictors[ticker] = StockPredictor(ticker)
        except FileNotFoundError:
            return None
    return predictors[ticker]

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint de previsão.
    Payload esperado:
    {
        "ticker": "PETR4.SA",
        "prices": [30.1, 30.2, ... (60 valores)]
    }
    """
    data = request.get_json()
    
    if not data:
        return jsonify({"error": "No input data provided"}), 400
        
    ticker = data.get('ticker', 'PETR4.SA')
    prices = data.get('prices')
    
    if not prices or len(prices) != 60:
        return jsonify({"error": "Field 'prices' must contain exactly 60 values"}), 400

    predictor = get_predictor(ticker)
    if not predictor:
        return jsonify({"error": f"Model for ticker {ticker} not found"}), 404

    try:
        prediction = predictor.predict_next_day(prices)
        return jsonify({
            "ticker": ticker,
            "prediction": round(prediction, 2)
        })
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

import os

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
