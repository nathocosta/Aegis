// Estados Globais do Painel
let isStreaming = true;
let streamIntervalId = null;

// Contadores estatísticos
let scannedCount = 0;
let normalCount = 0;
let anomalyCount = 0;

// Referências de Gráficos (Chart.js)
let scoreChart = null;
const MAX_CHART_POINTS = 20;
const chartLabels = Array(MAX_CHART_POINTS).fill("");
const chartData = Array(MAX_CHART_POINTS).fill(0);
const chartColors = Array(MAX_CHART_POINTS).fill("#6366f1");

// Configurações do modelo ativo carregados do backend
let activeModelName = "Isolation Forest";
let activeContamination = 0.0017;
let activeSamplingMethod = "none";

document.addEventListener("DOMContentLoaded", () => {
    // 1. Inicializa Navegação de Abas
    initTabs();
    
    // 2. Inicializa o Gráfico dinâmico
    initCharts();
    
    // 3. Carrega as métricas e configurações iniciais do backend
    fetchSystemMetrics();
    
    // 4. Configura o Simulador de Transações
    toggleStream(true);
    document.getElementById("stream-toggle").addEventListener("change", (e) => {
        toggleStream(e.target.checked);
    });
    
    document.getElementById("clear-stream").addEventListener("click", () => {
        const ledger = document.getElementById("stream-ledger");
        ledger.innerHTML = "";
        scannedCount = 0;
        normalCount = 0;
        anomalyCount = 0;
        updateCounters();
        addEmptyState(ledger);
    });
    
    // 5. Configura formulários, sliders e presets
    setupFormListeners();
    setupQuickFills();
});

// Navegação entre abas
function initTabs() {
    const navLinks = document.querySelectorAll(".nav-link");
    const tabPanes = document.querySelectorAll(".tab-pane");

    navLinks.forEach(link => {
        link.addEventListener("click", (e) => {
            e.preventDefault();
            const tabId = link.getAttribute("data-tab");
            
            navLinks.forEach(l => l.classList.remove("active"));
            tabPanes.forEach(p => p.classList.remove("active"));
            
            link.classList.add("active");
            document.getElementById(`${tabId}-tab`).classList.add("active");
        });
    });
}

// Configuração e inicialização do Chart.js
function initCharts() {
    const ctx = document.getElementById("score-distribution-chart").getContext("2d");
    
    scoreChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: chartLabels,
            datasets: [
                {
                    label: 'Escore de Suspeita da Transação',
                    data: chartData,
                    borderColor: '#6366f1',
                    borderWidth: 2,
                    backgroundColor: 'rgba(99, 102, 241, 0.05)',
                    fill: true,
                    tension: 0.4,
                    pointBackgroundColor: chartColors,
                    pointBorderColor: chartColors,
                    pointRadius: 4
                },
                {
                    label: 'Limite de Alerta',
                    data: Array(MAX_CHART_POINTS).fill(0.5),
                    borderColor: 'rgba(239, 68, 68, 0.5)',
                    borderWidth: 1.5,
                    borderDash: [5, 5],
                    fill: false,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    labels: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 10 } }
                }
            },
            scales: {
                y: {
                    min: 0,
                    max: 1.0,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#9ca3af', font: { family: 'Plus Jakarta Sans', size: 9 } }
                },
                x: {
                    grid: { display: false },
                    ticks: { display: false }
                }
            },
            animation: { duration: 200 }
        }
    });
}

// Mapeia nomes técnicos dos modelos para o formato de exibição amigável em PT-BR
function getModelDisplayName(techName) {
    const mapping = {
        "isolation_forest": "Isolation Forest",
        "local_outlier_factor": "Local Outlier Factor",
        "logistic_regression": "Regressão Logística",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost"
    };
    return mapping[techName] || techName;
}

// Mapeia nomes técnicos de amostragem
function getSamplingDisplayName(techName) {
    const mapping = {
        "none": "Nenhuma",
        "smote": "SMOTE",
        "undersampling": "Undersampling"
    };
    return mapping[techName] || techName;
}

// Busca as métricas globais e o status do modelo no backend FastAPI
async function fetchSystemMetrics() {
    try {
        const response = await fetch("/api/metrics");
        if (!response.ok) throw new Error("Métricas do servidor indisponíveis.");
        const data = await response.json();
        
        // Atualiza os emblemas do cabeçalho
        activeModelName = getModelDisplayName(data.model.type);
        activeContamination = data.model.contamination;
        activeSamplingMethod = getSamplingDisplayName(data.model.sampling_method);
        
        document.getElementById("active-model-name").textContent = activeModelName;
        document.getElementById("active-contamination-rate").textContent = `${(activeContamination * 100).toFixed(3)}%`;
        document.getElementById("active-sampling-method").textContent = activeSamplingMethod;
        
        // Exibe ou oculta badges do cabeçalho dependendo do tipo de modelo (Supervisionado ou Não)
        const isSupervised = ["logistic_regression", "random_forest", "xgboost"].includes(data.model.type);
        if (isSupervised) {
            document.getElementById("contamination-badge").style.display = "none";
            document.getElementById("sampling-badge").style.display = "flex";
        } else {
            document.getElementById("contamination-badge").style.display = "flex";
            document.getElementById("sampling-badge").style.display = "none";
        }
        
        // Atualiza os cartões KPI superiores
        document.getElementById("kpi-f1").textContent = `${(data.evaluation.f1_score * 100).toFixed(2)}%`;
        document.getElementById("kpi-auprc").textContent = `AUPRC: ${(data.evaluation.auprc * 100).toFixed(2)}%`;
        
        // Atualiza a Matriz de Confusão
        const cm = data.evaluation.confusion_matrix;
        document.getElementById("matrix-tn").textContent = cm.tn.toLocaleString();
        document.getElementById("matrix-fp").textContent = cm.fp.toLocaleString();
        document.getElementById("matrix-fn").textContent = cm.fn.toLocaleString();
        document.getElementById("matrix-tp").textContent = cm.tp.toLocaleString();
        
        // Cálculos adicionais para o relatório resumido
        const precision = data.evaluation.precision;
        const recall = data.evaluation.recall;
        const fpr = cm.fp / (cm.fp + cm.tn);
        
        document.getElementById("summary-precision").textContent = `${(precision * 100).toFixed(2)}%`;
        document.getElementById("summary-recall").textContent = `${(recall * 100).toFixed(2)}%`;
        document.getElementById("summary-fpr").textContent = `${(fpr * 100).toFixed(4)}%`;
        
    } catch (error) {
        console.error("Erro ao buscar métricas:", error);
    }
}

// Inicia/Pausa a simulação automática
function toggleStream(start) {
    isStreaming = start;
    const toggleInput = document.getElementById("stream-toggle");
    toggleInput.checked = start;
    
    if (start) {
        if (!streamIntervalId) {
            streamIntervalId = setInterval(fetchNextTransaction, 2000);
        }
    } else {
        if (streamIntervalId) {
            clearInterval(streamIntervalId);
            streamIntervalId = null;
        }
    }
}

// Busca transações simuladas da API
async function fetchNextTransaction() {
    try {
        const response = await fetch("/api/stream?fraud_prob=0.08");
        if (!response.ok) return;
        const data = await response.json();
        
        processIncomingTransaction(data);
    } catch (error) {
        console.warn("Backend indisponível. Pausando simulação automática.");
        toggleStream(false);
    }
}

// Mapeia nomes de comerciantes para PT-BR
function translateMerchant(merchant) {
    const translationMap = {
        "Supermarket": "Supermercado",
        "Gas Station": "Posto de Combustível",
        "Online Electronics": "Eletrônicos Online",
        "Coffee Shop": "Cafeteria",
        "App Store": "Loja de Aplicativos",
        "Luxury Fashion": "Roupas de Luxo",
        "Fast Food": "Fast Food",
        "Ride Share": "Aplicativo de Corrida",
        "Unknown Online Shop": "Loja Online Desconhecida"
    };
    return translationMap[merchant] || merchant;
}

// Cria o item da transação na fila e atualiza o gráfico
function processIncomingTransaction(data) {
    const ledger = document.getElementById("stream-ledger");
    
    const spinner = ledger.querySelector(".empty-state");
    if (spinner) ledger.innerHTML = "";
    
    const tx = data.transaction_data;
    const pred = data.prediction;
    const isAnomaly = pred.is_anomaly === 1;
    
    const row = document.createElement("div");
    row.className = `tx-row`;
    
    const timeFormatted = formatSecondsToTime(tx.time_offset);
    const ptMerchant = translateMerchant(tx.merchant);
    
    row.innerHTML = `
        <div class="tx-badge ${isAnomaly ? 'anomaly' : 'normal'}">
            <i class="fa-solid ${isAnomaly ? 'fa-triangle-exclamation' : 'fa-check'}"></i>
        </div>
        <div class="tx-merchant">
            <span class="merchant-name">${escapeHTML(ptMerchant)}</span>
            <span class="card-num">${escapeHTML(tx.card)}</span>
        </div>
        <div class="tx-time">${timeFormatted}</div>
        <div class="tx-amount">R$ ${tx.amount.toFixed(2)}</div>
        <div class="tx-score">
            <span class="score-lbl">Escore</span>
            <span class="score-val ${isAnomaly ? 'high-risk' : 'low-risk'}">${pred.anomaly_score.toFixed(3)}</span>
        </div>
    `;
    
    ledger.insertBefore(row, ledger.firstChild);
    
    if (ledger.childNodes.length > 40) {
        ledger.removeChild(ledger.lastChild);
    }
    
    // Contagem estatística da seção do browser
    scannedCount++;
    if (isAnomaly) {
        anomalyCount++;
    } else {
        normalCount++;
    }
    updateCounters();
    
    // Envia o valor ao gráfico Chart.js
    updateChart(pred.anomaly_score, isAnomaly);
}

function updateCounters() {
    document.getElementById("kpi-scanned").textContent = scannedCount.toLocaleString();
    document.getElementById("kpi-normal").textContent = normalCount.toLocaleString();
    document.getElementById("kpi-anomalies").textContent = anomalyCount.toLocaleString();
    
    const normalPct = scannedCount > 0 ? (normalCount / scannedCount * 100).toFixed(1) : "0.0";
    const anomalyPct = scannedCount > 0 ? (anomalyCount / scannedCount * 100).toFixed(1) : "0.0";
    
    document.getElementById("kpi-normal-pct").textContent = `${normalPct}% Aprovadas`;
    document.getElementById("kpi-anomalies-pct").textContent = `${anomalyPct}% Bloqueadas`;
}

function updateChart(newScore, isAnomaly) {
    if (!scoreChart) return;
    
    chartData.shift();
    chartData.push(newScore);
    
    chartColors.shift();
    chartColors.push(isAnomaly ? '#ef4444' : '#6366f1');
    
    scoreChart.data.datasets[0].data = chartData;
    scoreChart.data.datasets[0].pointBackgroundColor = chartColors;
    scoreChart.data.datasets[0].pointBorderColor = chartColors;
    
    scoreChart.update();
}

// Inicializa Ouvintes de Formulários e Ajustes de Parâmetro
function setupFormListeners() {
    // Controladores de exibição para sliders PCA no simulador
    const sliders = ["v3", "v4", "v10", "v12", "v14", "v17"];
    sliders.forEach(s => {
        const slider = document.getElementById(`slider-${s}`);
        const display = document.getElementById(`val-${s}`);
        
        slider.addEventListener("input", (e) => {
            display.textContent = parseFloat(e.target.value).toFixed(1);
        });
    });
    
    // Mostra/Oculta campos de configuração dependendo do algoritmo selecionado (Supervisionado ou Não)
    const selectModelType = document.getElementById("select-model-type");
    const samplingGroup = document.getElementById("sampling-form-group");
    const contaminationGroup = document.getElementById("contamination-form-group");

    selectModelType.addEventListener("change", (e) => {
        const val = e.target.value;
        const isSupervised = ["logistic_regression", "random_forest", "xgboost"].includes(val);
        if (isSupervised) {
            samplingGroup.style.display = "block";
            contaminationGroup.style.display = "none";
        } else {
            samplingGroup.style.display = "none";
            contaminationGroup.style.display = "block";
        }
    });

    // Slider de contaminação dinâmico
    const contSlider = document.getElementById("input-contamination");
    const contDisplay = document.getElementById("contamination-display");
    contSlider.addEventListener("input", (e) => {
        const pct = (parseFloat(e.target.value) * 100).toFixed(3);
        contDisplay.textContent = `${e.target.value} (${pct}%)`;
    });
    
    // Formulário de simulação de predição manual
    const manualForm = document.getElementById("manual-prediction-form");
    manualForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const amount = parseFloat(document.getElementById("input-amount").value);
        const time = parseInt(document.getElementById("input-time").value);
        
        // Conversão com RobustScaler: (valor - mediana) / IQR
        const scaledAmount = (amount - 22.0) / 77.165;
        const scaledTime = (time - 84600) / 47000;
        
        const features = {
            "scaled_amount": scaledAmount,
            "scaled_time": scaledTime
        };
        
        for (let i = 1; i <= 28; i++) {
            features[`V${i}`] = 0.0;
        }
        
        sliders.forEach(s => {
            const key = s.toUpperCase();
            features[key] = parseFloat(document.getElementById(`slider-${s}`).value);
        });
        
        try {
            document.getElementById("result-heading").textContent = "Analisando...";
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ features })
            });
            
            if (!response.ok) throw new Error("Erro na chamada de predição.");
            const res = await response.json();
            
            displayManualPredictionResult(res, amount);
        } catch (err) {
            alert(`Erro na análise: ${err.message}`);
            resetResultCard();
        }
    });
    
    // Formulário de retreinamento do modelo
    const retrainForm = document.getElementById("retrain-form");
    const modal = document.getElementById("retrain-loading-modal");
    
    retrainForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const modelType = document.getElementById("select-model-type").value;
        const contamination = parseFloat(document.getElementById("input-contamination").value);
        const samplingMethod = document.getElementById("select-sampling-method").value;
        
        modal.classList.add("open");
        
        try {
            const response = await fetch("/api/retrain", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ 
                    model_type: modelType, 
                    contamination: contamination,
                    sampling_method: samplingMethod
                })
            });
            
            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || "Falha no retreinamento.");
            }
            
            await fetchSystemMetrics();
            alert("Modelo atualizado e retreinado com sucesso!");
        } catch (err) {
            alert(`Erro ao retreinar o modelo: ${err.message}`);
        } finally {
            modal.classList.remove("open");
        }
    });
}

// Renderiza a caixa de resultados de análise manual em PT-BR
function displayManualPredictionResult(data, originalAmount) {
    const card = document.getElementById("prediction-result-card");
    const title = document.getElementById("result-heading");
    const desc = document.getElementById("result-description");
    const icon = document.getElementById("result-icon");
    const statsContainer = card.querySelector(".result-stats");
    
    card.classList.remove("card-normal", "card-anomaly");
    icon.className = "fa-solid";
    
    statsContainer.style.display = "flex";
    document.getElementById("result-flag").textContent = data.is_anomaly === 1 ? "ANOMALIA (RISCO ELEVADO)" : "NORMAL (LIBERADA)";
    document.getElementById("result-flag").className = data.is_anomaly === 1 ? "danger-text" : "success-text";
    document.getElementById("result-score").textContent = data.anomaly_score.toFixed(4);
    document.getElementById("result-latency").textContent = `${data.processing_time_ms.toFixed(2)} ms`;
    
    if (data.is_anomaly === 1) {
        card.classList.add("card-anomaly");
        icon.classList.add("fa-triangle-exclamation");
        title.textContent = "Potencial Fraude Identificada";
        desc.textContent = `Atenção: O modelo de inteligência artificial isolou esta transação de R$ ${originalAmount.toFixed(2)} como atípica. Recomenda-se bloqueio preventivo.`;
    } else {
        card.classList.add("card-normal");
        icon.classList.add("fa-circle-check");
        title.textContent = "Transação Autorizada";
        desc.textContent = `Sucesso: O comportamento e o perfil de recursos da transação de R$ ${originalAmount.toFixed(2)} estão em conformidade com o histórico padrão.`;
    }
}

// Configura botões de preenchimento rápido (Presets de teste)
function setupQuickFills() {
    document.getElementById("fill-normal").addEventListener("click", () => {
        document.getElementById("input-amount").value = "45.00";
        document.getElementById("input-time").value = "42000";
        
        const sliders = ["v3", "v4", "v10", "v12", "v14", "v17"];
        sliders.forEach(s => {
            const slider = document.getElementById(`slider-${s}`);
            const display = document.getElementById(`val-${s}`);
            slider.value = "0.2";
            display.textContent = "0.2";
        });
    });
    
    document.getElementById("fill-fraud").addEventListener("click", () => {
        document.getElementById("input-amount").value = "2499.00";
        document.getElementById("input-time").value = "85100";
        
        // Padrões clássicos de fraude no conjunto de dados (altamente negativos em V10, V12, V14, V17)
        const valMap = {
            "v3": "-1.8",
            "v4": "4.5",  // Alta velocidade
            "v10": "-6.2", // Desvio severo de perfil
            "v12": "-5.5", // Lojista de alto risco
            "v14": "-7.8", // Equipamento suspeito
            "v17": "-8.2"  // Localização atípica
        };
        
        Object.keys(valMap).forEach(s => {
            const slider = document.getElementById(`slider-${s}`);
            const display = document.getElementById(`val-${s}`);
            slider.value = valMap[s];
            display.textContent = valMap[s];
        });
    });
}

function resetResultCard() {
    const card = document.getElementById("prediction-result-card");
    card.classList.remove("card-normal", "card-anomaly");
    document.getElementById("result-icon").className = "fa-solid fa-microchip";
    document.getElementById("result-heading").textContent = "Aguardando Análise";
    document.getElementById("result-description").textContent = "Preencha as variáveis da transação no formulário à esquerda e clique em Analisar Transação.";
    card.querySelector(".result-stats").style.display = "none";
}

function addEmptyState(container) {
    container.innerHTML = `
        <div class="empty-state">
            <i class="fa-solid fa-circle-play" style="cursor: pointer;" onclick="toggleStream(true)"></i>
            <p>Histórico limpo. Ative a simulação ou envie uma transação manual.</p>
        </div>
    `;
}

function formatSecondsToTime(seconds) {
    const hrs = Math.floor((seconds % 86400) / 3600);
    const mins = Math.floor((seconds % 3600) / 60);
    const secs = Math.floor(seconds % 60);
    return `${hrs.toString().padStart(2, '0')}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
}

function escapeHTML(str) {
    return str.replace(/[&<>'"]/g, 
        tag => ({
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            "'": '&#39;',
            '"': '&quot;'
        }[tag] || tag)
    );
}
