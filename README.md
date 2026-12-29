# Detecção de Fraude em Transações de Cartão de Crédito

Desafio de Projeto de Machine Learning do Bootcamp Santander - Dados com Python e IA, em parceria com a [DIO](https://web.dio.me/track/santander-dados-com-python-e-ia). Projeto desenvolvido em Python no Google Colab para detectar transações fraudulentas em um cenário real altamente desbalanceado, priorizando as métricas corretas de negócio e a explicabilidade das decisões do modelo.

---

## 1. O Problema e o Desbalanceamento dos Dados

O objetivo é classificar transações de cartão de crédito como **normais (`Class = 0`)** ou **fraudulentas (`Class = 1`)** a partir do dataset real [`creditcard.csv`](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) (284.807 transações, 31 colunas). As variáveis `V1` a `V28` foram transformadas via **PCA** para proteção de privacidade, enquanto `Time` marca o tempo em segundos e `Amount` o valor da transação.

### Por que o desbalanceamento muda a forma de avaliar?
Na base de dados, **99,83%** das transações são normais e apenas **0,17%** são fraudes. 
* **A armadilha da acurácia:** Um modelo que responde *"não é fraude"* para todas as transações atingiria **99,83% de acurácia**, mas não pegaria nenhuma fraude real.
* **O foco correto:** A avaliação sai da acurácia e vai exclusivamente para a **classe de fraude (`1`)**:
  * **Recall (Revocação):** Das fraudes reais, quantas o modelo conseguiu capturar? Em prevenção a fraudes, deixar passar um golpe (Falso Negativo) gera prejuízo financeiro direto.
  * **Precisão (Precision):** De todas as transações bloqueadas como fraude, quantas eram golpes de fato? Precisão muito baixa gera falsos alarmes e atrito com clientes legítimos (Falso Positivo).
  * **F1-Score:** Média harmônica que equilibra Precisão e Recall.
  * **Curva Precision-Recall:** Mais informativa que a curva ROC em bases muito desbalanceadas, pois foca diretamente no desempenho sobre a classe minoritária.

---

## 2. Preparação dos Dados

1. **Coleta direta via URL:** O dataset é lido diretamente do link oficial via `pd.read_csv(url)`, evitando versionar um arquivo pesado (>100 MB) no repositório do GitHub.
2. **Análise Exploratória e Limpeza:** Verificação de estrutura (`df.info()`), estatísticas (`df.describe()`), ausência de valores nulos (`df.isna().sum()`) e medição do desbalanceamento com `value_counts(normalize=True)`.
3. **Engenharia de Atributos (`Feature Engineering`):**
   * Criação da variável `Amount_log = np.log1p(df["Amount"])` para comprimir a forte assimetria dos valores financeiros e lidar corretamente com valores iguais a zero.
   * Remoção da coluna `Amount` bruta para evitar redundância e multicolinearidade.
4. **Divisão Estratificada (`train_test_split`):** Separação em **70% treino** e **30% teste** utilizando `stratify=y` e `random_state=42`, garantindo que o conjunto de teste mantenha exatamente a mesma proporção real de fraudes (**148 fraudes** e **85.295 transações normais**).
5. **Prevenção de Vazamento de Dados (`Data Leakage`):** A padronização com `StandardScaler` e o balanceamento (Undersampling e SMOTE) foram aplicados **exclusivamente nos dados de treino**, utilizando `Pipeline` e `ImbPipeline`.

---

## 3. Comparação entre os Modelos (Classe `1` - Fraude)

Todos os modelos abaixo foram avaliados exatamente sobre o mesmo conjunto de teste real (**85.443 transações**, sendo **148 fraudes**):

| Modelo / Estratégia | Precisão (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) | Observação |
| :--- | :---: | :---: | :---: | :--- |
| **Regressão Logística (Baseline, limiar 0.5)** | `0.87` | `0.66` | `0.75` | Boa precisão, mas deixa passar muitas fraudes. |
| **Regressão Logística (Limiar 0.3)** | `0.85` | `0.71` | `0.77` | Reduzir o limiar aumentou o recall com pouca perda de precisão. |
| **Regressão Logística + Undersampling (50/50)** | `0.08` | `0.87` | `0.15` | Captura mais fraudes, mas gera excesso de falsos alarmes. |
| **Regressão Logística + SMOTE (50/50)** | `0.06` | `0.87` | `0.11` | Empata em recall com o undersampling, mas com mais falsos alarmes. |
| **Random Forest (`class_weight="balanced"`)** | `0.84` | `0.76` | `0.79` | Bom equilíbrio sem distorcer a proporção real no teste. |
| **XGBoost (`scale_pos_weight=10`)** | **`0.94`** | **`0.78`** | **`0.85`** | **Melhor desempenho geral:** maior precisão, maior recall entre os modelos com peso e maior F1. |

> *Nota:* Os modelos com Undersampling e SMOTE na Regressão Logística mostraram que forçar uma proporção artificial de 50/50 desloca a fronteira linear de decisão, disparando muitos bloqueios falsos em clientes legítimos. Já os modelos baseados em árvores com ajuste de peso (`class_weight` e `scale_pos_weight`) mantiveram alta precisão aliada a um bom recall.

---

## 4. Limiar de Decisão e Explicabilidade (SHAP)

### Limiar de Decisão (`Threshold`)
Por padrão, classificadores atribuem a classe `1` apenas quando a probabilidade prevista é $\ge 0.5$. Ao reduzir o limiar para **`0.3`** na Regressão Logística:
* O **Recall** subiu de **`0.66` para `0.71`** (+5 pontos percentuais na detecção de fraudes).
* A **Precisão** teve queda mínima, de **`0.87` para `0.85`**.
* O **F1-Score** melhorou de **`0.75` para `0.77`**.

### O que o SHAP mostrou
Para abrir a "caixa-preta" do **XGBoost**, utilizamos o **SHAP (SHapley Additive exPlanations)** focado nas transações de fraude do conjunto de teste:
* Em vez de depender apenas da importância global (`feature_importances_`), o SHAP permitiu visualizar exatamente quais variáveis PCA (como `V14`, `V17`, `V12`, `V10`, `V4`, entre outras) e em qual direção (positiva ou negativa) mais pesaram para empurrar uma transação para a classificação de fraude.
* Os gráficos `shap.plots.bar` (visão global) e `shap.plots.waterfall` (explicação individual por transação) tornam o modelo auditável para times de risco e negócio.

---

## 5. O que eu mudei e evoluí em relação ao caminho base

Além de seguir todo o pipeline proposto no desafio, implementei as seguintes melhorias técnicas:
1. **Eliminação de *Data Leakage*:** O `StandardScaler` foi encapsulado dentro de um `Pipeline` (aplicado apenas no treino), e o `Amount_scaled` pré-split foi removido.
2. **Testes reais de Undersampling e SMOTE sem vazamento:** Ambas as técnicas foram integradas exclusivamente ao conjunto de treino (usando `ImbPipeline` no caso do SMOTE) e comparadas de forma justa no mesmo `X_test` original.
3. **Resolução de convergência na Regressão Logística:** Com `Time` e `Amount_log` padronizados dentro do `Pipeline`, o otimizador `lbfgs` passou a convergir corretamente sem o aviso `ConvergenceWarning`.
4. **Correção e ampliação do `GridSearchCV`:** Correção do parâmetro `n_estimators` (que estava sendo ignorado), inclusão de `scale_pos_weight` na busca com `scoring="recall"` e avaliação direta do `grid.best_estimator_` no conjunto de teste.
5. **Explicabilidade e Visualização aprimoradas:** Gráfico de importância de variáveis do XGBoost com nomes reais das colunas ordenados (Top 15 em barras horizontais) e análise SHAP direcionada especificamente às fraudes reais do `X_test`.

---

## Como Executar

1. Abra o notebook `Detecção_de_Anomalias_em_Transações_em_Python.ipynb` no **Google Colab**.
2. Execute todas as células em sequência (*Ambiente de execução → Executar tudo*).
3. Os dados serão baixados automaticamente da URL oficial e todas as métricas, curvas e gráficos serão reproduzidos.

## Desenvolvido por:
[![LinkedIn](https://shields.io)](https://www.linkedin.com/in/johabfreitas/)
