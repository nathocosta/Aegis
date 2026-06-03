# 🛡️ Aegis: Painel de Detecção de Fraude em Transações Financeiras

O **Aegis** é uma aplicação completa de ponta a ponta (end-to-end) projetada para detectar anomalias e transações financeiras potencialmente fraudulentas em tempo real. A ferramenta combina algoritmos avançados de Machine Learning no backend com um painel interativo e visual no frontend para monitoramento dinâmico.

Esta solução foi desenvolvida com foco em alta performance e flexibilidade, permitindo ao usuário alternar entre modelos supervisionados e não-supervisionados sob demanda, bem como ajustar estratégias de balanceamento de dados direto pela interface.

---

## 🚀 Funcionalidades Principais

* **Simulação de Fluxo em Tempo Real**: Um gerador de transações integrado consome o conjunto de testes e simula o processamento contínuo de transações com taxa de fraude ajustável.
* **Retreinamento Interativo**: Possibilidade de trocar e retreinar o modelo de Machine Learning ativo instantaneamente a partir do painel.
* **Métricas de Performance ao Vivo**: Exibição em tempo real de matriz de confusão, precisão, recall, F1-score e **AUPRC** (Area Under the Precision-Recall Curve), ideal para dados altamente desbalanceados.
* **Predição Manual Customizada**: Formulário dedicado para testar valores personalizados de atributos de transação e verificar a classificação do modelo.
* **Download Inteligente do Dataset**: O repositório permanece leve (~3MB) pois baixa automaticamente a base de dados de cartões de crédito (150MB) na primeira inicialização da aplicação.

---

## 🛠️ Stack Tecnológica

* **Backend**: Python 3, FastAPI, Uvicorn, Pandas, NumPy, Joblib.
* **Machine Learning**: Scikit-Learn, XGBoost, Imbalanced-Learn.
* **Frontend**: HTML5 estrutural, CSS3 moderno (design responsivo com tons escuros/glassmorfismo) e JavaScript (Vanilla ES6) para requisições e atualizações dinâmicas da interface via Fetch API.
* **Testes**: Framework `unittest` padrão do Python.

---

## 🧠 Modelos de Aprendizado de Máquina Suportados

O Aegis foi projetado para demonstrar e comparar abordagens clássicas e modernas de detecção de fraude:

1. **Abordagens Não-Supervisionadas (Detecção de Anomalias)**:
   * **Isolation Forest**: Excelente para detectar outliers isolando observações de forma randômica.
   * **Local Outlier Factor (LOF)**: Mede o desvio de densidade local de um dado em relação aos seus vizinhos.

2. **Abordagens Supervisionadas (Classificação)**:
   * **Regressão Logística**: Modelo linear estatístico robusto.
   * **Random Forest**: Algoritmo ensemble baseado em árvores de decisão.
   * **XGBoost**: Gradient Boosting de alto desempenho e extremo rigor analítico.

3. **Técnicas de Balanceamento de Dados (Resampling)**:
   * **SMOTE** (Synthetic Minority Over-sampling Technique): Geração de dados sintéticos da classe minoritária (fraude).
   * **Undersampling**: Subamostragem aleatória da classe majoritária (normal) para parear com a quantidade de fraudes.

---

## 📁 Estrutura do Repositório

```text
Aegis/
│
├── data/                    # Diretório onde o dataset creditcard.csv é baixado
├── models/                  # Diretório onde os modelos treinados são salvos (.joblib)
├── src/
│   ├── static/              # Arquivos estáticos do Frontend (index.html, styles.css, app.js)
│   ├── app.py               # Servidor FastAPI e rotas de endpoints da API
│   ├── data.py              # Download, carregamento, pré-processamento e simulador de transações
│   └── model.py             # Classe invólucro do classificador/detector de fraude
│
├── tests/
│   └── test_model.py        # Casos de testes unitários para a classe de ML
│
├── .gitignore               # Configurações de exclusão de arquivos no Git
├── requirements.txt         # Dependências do Python
└── run.py                   # Script centralizador de inicialização
```

---

## 📦 Como Instalar e Executar

Siga os passos abaixo para rodar a aplicação localmente no Windows ou Unix.

### Pré-requisitos
* Ter o Python instalado (versão 3.8 ou superior).

### Inicialização Simplificada (Recomendado)
O projeto acompanha o script `run.py`, que gerencia automaticamente a criação do ambiente virtual (`.venv`), a instalação de dependências e a execução do servidor FastAPI:

1. Abra o terminal (PowerShell ou Bash) na pasta raiz do projeto.
2. Execute o comando:
   ```bash
   python run.py
   ```
3. O script irá:
   * Criar o ambiente virtual `.venv` (se ainda não existir).
   * Instalar/atualizar as dependências necessárias através do `requirements.txt`.
   * Iniciar o servidor Uvicorn em `http://127.0.0.1:8000`.
   * Abrir automaticamente o painel Aegis no seu navegador padrão.

*Nota: Na primeira vez que a aplicação rodar, ela fará o download do dataset oficial `creditcard.csv` (~150MB) e treinará o modelo padrão Isolation Forest de forma automática.*

---

## 🧪 Executando os Testes

Os testes validam o comportamento do treinamento de modelos supervisionados, não-supervisionados, aplicação de SMOTE, undersampling, persistência de arquivos (.joblib) e predições de pontuação.

Para executar a suíte de testes unitários usando o interpretador do ambiente virtual, execute:

```bash
.venv/Scripts/python -m unittest tests/test_model.py
```
*(No Linux ou MacOS, utilize `.venv/bin/python -m unittest tests/test_model.py`)*

---

## 📊 Dataset Utilizado
O Aegis utiliza o famoso dataset **Credit Card Fraud Detection** disponível originalmente no Kaggle, que contém transações de cartão de crédito realizadas por portadores europeus em setembro de 2013. Contém apenas variáveis numéricas que passaram por uma transformação PCA (V1 a V28), além de Time, Amount e Class (onde Class = 1 indica fraude e 0 indica normal).

---

## 📄 Licença
Este projeto é livre e foi desenvolvido para fins acadêmicos e demonstração técnica de habilidades em Engenharia de Machine Learning.
