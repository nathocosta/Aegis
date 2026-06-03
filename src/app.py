import os
import time
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

from src.data import get_train_test_data, TransactionSimulator
from src.model import DetectorFraude

# Inicializa FastAPI
app = FastAPI(
    title="API de Detecção de Fraude em Transações",
    description="Backend API que serve modelos de ML para identificação de transações suspeitas.",
    version="1.0.0"
)

# Variáveis globais para os dados, modelo e simulador
X_train = None
X_test = None
y_train = None
y_test = None
active_detector = None
simulator = None
training_in_progress = False

# Caminho para os arquivos estáticos do frontend
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Modelos para Corpos de Requisição (Pydantic)
class PredictionRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="Dicionário contendo as variáveis V1-V28, scaled_amount, scaled_time")

class RetrainRequest(BaseModel):
    model_type: str = Field("isolation_forest", description="isolation_forest, local_outlier_factor, logistic_regression, random_forest ou xgboost")
    contamination: float = Field(0.0017, ge=0.0001, le=0.1, description="Taxa de contaminação (proporção esperada de fraudes)")
    sampling_method: str = Field("none", description="Método de amostragem: none, smote ou undersampling")

@app.on_event("startup")
def startup_event():
    """Inicializa as partições de dados, carrega ou treina o modelo padrão e configura o simulador."""
    global X_train, X_test, y_train, y_test, active_detector, simulator
    
    print("Inicializando o servidor e carregando os dados...")
    try:
        # 1. Carrega e divide os dados
        X_train, X_test, y_train, y_test = get_train_test_data()
        print(f"Dados carregados. Treino: {X_train.shape[0]}, Teste: {X_test.shape[0]}")
        
        # 2. Inicializa o simulador
        simulator = TransactionSimulator(X_test, y_test)
        
        # 3. Carrega o modelo pré-existente ou treina um novo Isolation Forest por padrão
        detector = DetectorFraude.load()
        if detector is not None:
            active_detector = detector
            print(f"Modelo pré-treinado carregado: {active_detector.model_type} com amostragem {active_detector.sampling_method}")
        else:
            print("Nenhum modelo pré-treinado encontrado. Treinando Isolation Forest padrão...")
            active_detector = DetectorFraude(model_type="isolation_forest", contamination=0.0017)
            active_detector.train(X_train)
            active_detector.save()
            print("Modelo padrão treinado e salvo com sucesso.")
            
    except Exception as e:
        print(f"Erro durante a inicialização do servidor: {e}")
        import traceback
        traceback.print_exc()

@app.get("/")
def get_dashboard():
    """Serve a interface gráfica do painel."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Arquivo index.html do painel não foi encontrado.")
    return FileResponse(index_path)

@app.get("/api/metrics")
def get_metrics():
    """Retorna estatísticas gerais e métricas de avaliação do modelo atual."""
    global X_train, X_test, y_train, y_test, active_detector
    
    if active_detector is None or X_test is None:
        raise HTTPException(status_code=503, detail="O sistema ainda está inicializando ou o conjunto de dados está ausente.")
        
    try:
        # Avaliação do modelo no conjunto de teste
        eval_metrics = active_detector.evaluate(X_test, y_test)
        
        # Estatísticas gerais da base completa
        total_transactions = int(len(y_train) + len(y_test))
        total_fraud = int(np.sum(y_train) + np.sum(y_test))
        fraud_ratio = float(total_fraud / total_transactions)
        
        return {
            "model": {
                "type": active_detector.model_type,
                "contamination": active_detector.contamination,
                "sampling_method": active_detector.sampling_method
            },
            "dataset_stats": {
                "total_transactions": total_transactions,
                "total_normal": total_transactions - total_fraud,
                "total_fraud": total_fraud,
                "fraud_ratio_pct": fraud_ratio * 100
            },
            "evaluation": eval_metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao calcular as métricas: {str(e)}")

@app.get("/api/stream")
def stream_transaction(fraud_prob: float = 0.05):
    """
    Simula uma transação em tempo real e aplica o classificador ativo.
    fraud_prob: Probabilidade de injetar uma fraude na fila (padrão de 5% para visualização).
    """
    global active_detector, simulator
    
    if active_detector is None or simulator is None:
        raise HTTPException(status_code=503, detail="O modelo ou o simulador não foi inicializado.")
        
    try:
        start_time = time.perf_counter()
        
        # 1. Busca a próxima transação do simulador
        tx = simulator.get_next_transaction(fraud_probability=fraud_prob)
        
        # 2. Converte as variáveis em DataFrame compatível com o Sklearn
        features_dict = tx["features"]
        df_row = pd.DataFrame([features_dict])
        
        # 3. Executa a predição
        pred, score = active_detector.predict(df_row)
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        return {
            "transaction_data": tx["display"],
            "true_class": tx["true_class"],
            "prediction": {
                "is_anomaly": int(pred[0]),
                "anomaly_score": float(score[0]),
                "processing_time_ms": float(round(elapsed_ms, 3))
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao processar transação simulada: {str(e)}")

@app.post("/api/predict")
def predict_transaction(request: PredictionRequest):
    """
    Prediz se uma transação customizada enviada pelo formulário é anômala.
    """
    global active_detector
    
    if active_detector is None:
        raise HTTPException(status_code=503, detail="O modelo não foi treinado ou carregado.")
        
    try:
        start_time = time.perf_counter()
        
        # Converte em DataFrame
        df_row = pd.DataFrame([request.features])
        
        # Preenche possíveis colunas ausentes com 0.0
        expected_cols = list(X_train.columns)
        for col in expected_cols:
            if col not in df_row.columns:
                df_row[col] = 0.0
                
        df_row = df_row[expected_cols]
        
        pred, score = active_detector.predict(df_row)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        return {
            "is_anomaly": int(pred[0]),
            "anomaly_score": float(score[0]),
            "processing_time_ms": float(round(elapsed_ms, 3))
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na análise de predição: {str(e)}")

@app.post("/api/retrain")
def retrain_model(request: RetrainRequest):
    """
    Retreina o modelo sob demanda com os hiperparâmetros e método de amostragem especificados.
    """
    global active_detector, X_train, y_train, training_in_progress
    
    if X_train is None:
        raise HTTPException(status_code=503, detail="O conjunto de dados de treinamento ainda não foi carregado.")
        
    if training_in_progress:
        raise HTTPException(status_code=409, detail="O treinamento já está em andamento.")
        
    try:
        training_in_progress = True
        
        # Cria e treina o novo detector com os parâmetros da requisição
        new_detector = DetectorFraude(
            model_type=request.model_type,
            contamination=request.contamination,
            sampling_method=request.sampling_method
        )
        
        # Para modelos supervisionados ou não-supervisionados
        new_detector.train(X_train, y_train)
        new_detector.save()
        
        # Atualiza a referência ativa
        active_detector = new_detector
        training_in_progress = False
        
        return get_metrics()
        
    except Exception as e:
        training_in_progress = False
        raise HTTPException(status_code=500, detail=f"O retreinamento do modelo falhou: {str(e)}")

# Monta o diretório de arquivos estáticos para servir o painel
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
else:
    print(f"Aviso: Diretório de estáticos {STATIC_DIR} não encontrado.")
