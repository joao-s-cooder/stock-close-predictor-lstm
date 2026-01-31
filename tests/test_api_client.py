import unittest
import json
import numpy as np
from src.app import app

class TestStockAPI(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_predict_endpoint(self):
        # Gerar dados dummy (60 dias)
        dummy_prices = [30.0 + np.random.normal(0, 0.5) for _ in range(60)]
        
        payload = {
            "ticker": "PETR4.SA",
            "prices": dummy_prices
        }
        
        response = self.app.post('/predict',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        
        data = json.loads(response.data)
        
        print(f"\nResponse Code: {response.status_code}")
        print(f"Response Data: {data}")

        self.assertEqual(response.status_code, 200)
        self.assertIn('prediction', data)
        self.assertIsInstance(data['prediction'], float)
        self.assertGreater(data['prediction'], 0)

    def test_invalid_input(self):
        payload = {"ticker": "PETR4.SA", "prices": [10.0]} # Tamanho errado
        response = self.app.post('/predict',
                                 data=json.dumps(payload),
                                 content_type='application/json')
        self.assertEqual(response.status_code, 400)

if __name__ == '__main__':
    unittest.main()
