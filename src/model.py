import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import precision_recall_fscore_support, precision_recall_curve, auc

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

class DetectorFraude:
    """
    Classe para detecção de fraudes em transações.
    Suporta algoritmos Não-Supervisionados (Isolation Forest, LOF)
    e Supervisionados (Regressão Logística, Random Forest, XGBoost)
    com balanceamento de dados (SMOTE, Undersampling).
    """
    def __init__(self, model_type="isolation_forest", contamination=0.0017, sampling_method="none", **kwargs):
        self.model_type = model_type
        self.contamination = contamination
        self.sampling_method = sampling_method
        self.kwargs = kwargs
        self.model = None
        
        # Inicializa o modelo correspondente
        self._initialize_model()

    def _initialize_model(self):
        # 1. Modelos Não-Supervisionados (Detecção de Anomalias)
        if self.model_type == "isolation_forest":
            self.model = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_jobs=-1,
                **self.kwargs
            )
        elif self.model_type == "local_outlier_factor":
            self.model = LocalOutlierFactor(
                contamination=self.contamination,
                novelty=True,
                n_jobs=-1,
                **self.kwargs
            )
            
        # 2. Modelos Supervisionados (Classificação)
        elif self.model_type == "logistic_regression":
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                **self.kwargs
            )
        elif self.model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=50,
                max_depth=10,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
                **self.kwargs
            )
        elif self.model_type == "xgboost":
            # scale_pos_weight ajuda a lidar com o desbalanceamento se não houver amostragem
            scale_pos = 10 if self.sampling_method == "none" else 1
            self.model = XGBClassifier(
                scale_pos_weight=scale_pos,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
                **self.kwargs
            )
        else:
            raise ValueError(f"Tipo de modelo desconhecido: {self.model_type}")

    def train(self, X, y=None):
        """Treina o modelo nos recursos fornecidos."""
        # Se for modelo supervisionado, exige variável alvo y
        is_supervised = self.model_type in ["logistic_regression", "random_forest", "xgboost"]
        
        if is_supervised:
            if y is None:
                raise ValueError(f"O modelo supervisionado {self.model_type} requer a variável alvo y para o treino.")
            
            print(f"Treinando modelo supervisionado {self.model_type} com amostragem={self.sampling_method}...")
            
            # Aplicar técnicas de balanceamento de dados de treino
            if self.sampling_method == "smote":
                from imblearn.over_sampling import SMOTE
                print("Aplicando SMOTE (Oversampling) nos dados de treino...")
                smote = SMOTE(random_state=42)
                X_res, y_res = smote.fit_resample(X, y)
                self.model.fit(X_res, y_res)
                
            elif self.sampling_method == "undersampling":
                print("Aplicando Undersampling (Subamostragem) nos dados de treino...")
                # Separa fraudes e normais
                fraude_idx = y[y == 1].index
                normal_idx = y[y == 0].sample(n=len(fraude_idx), random_state=42).index
                combined_idx = fraude_idx.union(normal_idx)
                
                X_res = X.loc[combined_idx]
                y_res = y.loc[combined_idx]
                
                # Embaralha os dados subamostrados
                shuffled_idx = np.random.permutation(X_res.index)
                X_res = X_res.loc[shuffled_idx]
                y_res = y_res.loc[shuffled_idx]
                
                self.model.fit(X_res, y_res)
            else:
                # Treinamento sem amostragem adicional
                self.model.fit(X, y)
        else:
            # Algoritmos Não-Supervisionados (Ignoram y no fit)
            print(f"Treinando modelo não-supervisionado {self.model_type} com contaminação={self.contamination}...")
            self.model.fit(X)
            
        print("Treinamento finalizado.")

    def predict(self, X):
        """
        Prediz se a transação é fraudulenta ou normal.
        Retorna:
            predictions: array binário (1 para fraude/anomalia, 0 para normal)
            scores: probabilidade ou pontuação de anomalia (valores em [0, 1])
        """
        if self.model is None:
            raise ValueError("O modelo não foi treinado. Chame train() ou load() primeiro.")
            
        is_supervised = self.model_type in ["logistic_regression", "random_forest", "xgboost"]
        
        if is_supervised:
            # Predição direta de classes
            preds = self.model.predict(X)
            # Garantir formato int binário
            predictions = np.where(preds == 1, 1, 0)
            
            # Escore é a probabilidade da classe 1 (fraude)
            scores = self.model.predict_proba(X)[:, 1]
            
        else:
            # Modelos Não-Supervisionados: sklearn retorna 1 para inlier e -1 para outlier
            raw_preds = self.model.predict(X)
            predictions = np.where(raw_preds == -1, 1, 0)
            
            # Cálculo dos escores normalizados
            if self.model_type == "isolation_forest":
                scores_raw = -self.model.decision_function(X)
                # Normaliza escores brutos [-0.5, 0.5] para o intervalo [0, 1]
                scores = (scores_raw + 0.3) / 0.6
            elif self.model_type == "local_outlier_factor":
                scores_raw = -self.model.score_samples(X)
                # Normaliza LOF (geralmente normal ~ 1.0, outliers > 1.5)
                scores = (scores_raw - 1.0) / 2.0
                
            scores = np.clip(scores, 0.0, 1.0)
            
        return predictions, scores

    def evaluate(self, X_test, y_test):
        """Avalia o modelo contra as classes de teste reais (ground truth)."""
        predictions, scores = self.predict(X_test)
        
        # Precisão, Recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average='binary', zero_division=0
        )
        
        # AUPRC (Área sob a curva de Precision-Recall)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, scores)
        auprc = auc(rec_curve, prec_curve)
        
        # Matriz de Confusão
        tp = int(np.sum((predictions == 1) & (y_test == 1)))
        fp = int(np.sum((predictions == 1) & (y_test == 0)))
        fn = int(np.sum((predictions == 0) & (y_test == 1)))
        tn = int(np.sum((predictions == 0) & (y_test == 0)))
        
        metrics = {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "auprc": float(auprc),
            "confusion_matrix": {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn
            }
        }
        return metrics

    def save(self, filename="detector.joblib"):
        """Salva o modelo no diretório de modelos."""
        if not os.path.exists(MODEL_DIR):
            os.makedirs(MODEL_DIR)
            
        filepath = os.path.join(MODEL_DIR, filename)
        joblib.dump({
            "model_type": self.model_type,
            "contamination": self.contamination,
            "sampling_method": self.sampling_method,
            "kwargs": self.kwargs,
            "model": self.model
        }, filepath)
        print(f"Modelo salvo em {filepath}")

    @classmethod
    def load(cls, filename="detector.joblib"):
        """Carrega o modelo do diretório de modelos."""
        filepath = os.path.join(MODEL_DIR, filename)
        if not os.path.exists(filepath):
            return None
            
        data = joblib.load(filepath)
        detector = cls(
            model_type=data["model_type"],
            contamination=data["contamination"],
            sampling_method=data.get("sampling_method", "none"),
            **data["kwargs"]
        )
        detector.model = data["model"]
        print(f"Modelo carregado de {filepath}")
        return detector
