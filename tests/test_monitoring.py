import unittest
import json
import numpy as np
from src.app import app

class TestMonitoring(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_metrics_endpoint(self):
        # 1. Faz uma request normal para gerar tráfego
        dummy_prices = [30.0 + np.random.normal(0, 0.5) for _ in range(60)]
        payload = {"ticker": "PETR4.SA", "prices": dummy_prices}
        self.app.post('/predict', data=json.dumps(payload), content_type='application/json')
        
        # 2. Chama o endpoint de métricas
        response = self.app.get('/metrics')
        print(f"\nMetrics Status: {response.status_code}")
        
        data = response.data.decode('utf-8')
        
        # 3. Verifica se contém chaves do Prometheus
        self.assertEqual(response.status_code, 200)
        self.assertIn('flask_http_request_total', data)
        self.assertIn('flask_http_request_duration_seconds', data)
        
        print("Metrics Output Sample:\n", data[:200])

if __name__ == '__main__':
    unittest.main()
