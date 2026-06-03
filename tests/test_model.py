import os
import shutil
import numpy as np
import pandas as pd
import unittest
from src.model import DetectorFraude, MODEL_DIR

class TestDetectorFraude(unittest.TestCase):
    
    def setUp(self):
        # Gera dados sintéticos imitando as variáveis da transação
        self.num_samples = 120
        self.num_features = 30
        
        columns = ['scaled_time', 'scaled_amount'] + [f'V{i}' for i in range(1, 29)]
        X_data = np.random.randn(self.num_samples, self.num_features)
        self.X = pd.DataFrame(X_data, columns=columns)
        
        # Variável alvo binária: 90% normal (0) e 10% fraude (1)
        self.y = pd.Series(np.random.choice([0, 1], size=self.num_samples, p=[0.90, 0.10]))
        
        self.test_model_name = "test_detector_fraude.joblib"
        
    def tearDown(self):
        # Limpa arquivo temporário criado nos testes
        test_path = os.path.join(MODEL_DIR, self.test_model_name)
        if os.path.exists(test_path):
            os.remove(test_path)
            
    def test_isolation_forest_unsupervised(self):
        detector = DetectorFraude(model_type="isolation_forest", contamination=0.1)
        detector.train(self.X)
        
        preds, scores = detector.predict(self.X)
        self.assertEqual(len(preds), self.num_samples)
        self.assertEqual(len(scores), self.num_samples)
        np.testing.assert_array_equal(np.unique(preds), np.intersect1d(np.unique(preds), [0, 1]))
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))
        
    def test_logistic_regression_supervised(self):
        detector = DetectorFraude(model_type="logistic_regression")
        # Supervisionado exige a passagem da variável alvo y
        detector.train(self.X, self.y)
        
        preds, scores = detector.predict(self.X)
        self.assertEqual(len(preds), self.num_samples)
        np.testing.assert_array_equal(np.unique(preds), np.intersect1d(np.unique(preds), [0, 1]))
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))
        
    def test_random_forest_with_smote(self):
        detector = DetectorFraude(model_type="random_forest", sampling_method="smote")
        detector.train(self.X, self.y)
        
        preds, scores = detector.predict(self.X)
        metrics = detector.evaluate(self.X, self.y)
        
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1_score", metrics)
        self.assertEqual(metrics["confusion_matrix"]["tp"] + metrics["confusion_matrix"]["fp"] + 
                         metrics["confusion_matrix"]["fn"] + metrics["confusion_matrix"]["tn"], self.num_samples)

    def test_xgboost_with_undersampling(self):
        detector = DetectorFraude(model_type="xgboost", sampling_method="undersampling")
        detector.train(self.X, self.y)
        
        preds, scores = detector.predict(self.X)
        self.assertEqual(len(preds), self.num_samples)
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))

    def test_save_and_load(self):
        detector = DetectorFraude(model_type="logistic_regression", sampling_method="smote")
        detector.train(self.X, self.y)
        
        # Salva o modelo
        detector.save(self.test_model_name)
        
        # Carrega o modelo
        loaded = DetectorFraude.load(self.test_model_name)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.model_type, "logistic_regression")
        self.assertEqual(loaded.sampling_method, "smote")
        
        # Compara as saídas preditas
        preds_orig, scores_orig = detector.predict(self.X)
        preds_load, scores_load = loaded.predict(self.X)
        
        np.testing.assert_array_equal(preds_orig, preds_load)
        np.testing.assert_array_equal(scores_orig, scores_load)

if __name__ == "__main__":
    unittest.main()
