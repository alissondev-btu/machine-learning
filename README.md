# 📊 Previsão de Energia Solar com Machine Learning

Este projeto utiliza algoritmos de **aprendizado de máquina** para prever a geração de **energia solar** a partir de variáveis meteorológicas.  
Foram testados dois modelos principais: **Regressão Linear** e **Gradient Boosting Regressor**.

---

## 🚀 Funcionalidades

- Carregamento e visualização de dados meteorológicos (CSV).  
- Pré-processamento e divisão em **treino** e **teste**.  
- Treinamento de dois modelos de Machine Learning:
  - 🔹 Regressão Linear  
  - 🔹 Gradient Boosting Regressor  
- Avaliação de desempenho dos modelos com métricas estatísticas.  
- Visualização gráfica dos resultados e comparações.

---

## 🛠️ Bibliotecas Utilizadas

- [pandas](https://pandas.pydata.org/) → manipulação de dados  
- [scikit-learn](https://scikit-learn.org/) → modelos de ML e métricas  
- [matplotlib](https://matplotlib.org/) → geração de gráficos  

---

## 📂 Estrutura do Projeto

1. **Instalação das bibliotecas**  
   ```python
   !pip install pandas scikit-learn matplotlib
   ```

2. **Importação das bibliotecas**  
   ```python
   import pandas as pd
   from sklearn.ensemble import GradientBoostingRegressor
   from sklearn.linear_model import LinearRegression
   from sklearn.model_selection import train_test_split
   from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
   import matplotlib.pyplot as plt
   ```

3. **Carregamento dos dados**  
   ```python
   arquivo = "Energia Solar.csv"
   df = pd.read_csv(arquivo, sep=";", decimal=".", encoding="UTF-8")
   display(df.head(15))
   ```

4. **Divisão em treino e teste**  
   - **Entrada (X):** Fotoperiodo, TAR, UR, Extraterrestre  
   - **Saída (Y):** Energia Solar  
   ```python
   df_treino, df_teste = train_test_split(df, test_size=0.2, random_state=42)
   X_treino = df_treino[['Fotoperiodo', 'TAR', 'UR', 'Extraterrestre']]
   Y_treino = df_treino['Energia Solar']
   ```

5. **Treinamento dos modelos**  
   ```python
   modelo_RL = LinearRegression()
   modelo_RL.fit(X_treino, Y_treino)

   modelo_GB = GradientBoostingRegressor(random_state=42)
   modelo_GB.fit(X_treino, Y_treino)
   ```

6. **Avaliação com métricas**  
   - **MAE (Erro Absoluto Médio)**  
   - **MSE (Erro Quadrático Médio)**  
   - **R² (Coeficiente de Determinação)**  

---

## 📊 Resultados Esperados

### ✅ Comparação dos Modelos
- **Regressão Linear**: Simples e interpretável, mas pode ter baixa precisão.  
- **Gradient Boosting Regressor**: Algoritmo mais robusto, geralmente obtém melhor performance.  

### 📈 Exemplos de Gráficos Gerados

1. **Previsão vs Valores Reais**  
   Mostra o quão próximas estão as previsões dos valores reais de energia solar.  

   ```python
   plt.figure(figsize=(8,6))
   plt.scatter(Y_teste, modelo_RL.predict(X_teste), label="Regressão Linear", alpha=0.7)
   plt.scatter(Y_teste, modelo_GB.predict(X_teste), label="Gradient Boosting", alpha=0.7)
   plt.plot([Y_teste.min(), Y_teste.max()], [Y_teste.min(), Y_teste.max()], 'k--')
   plt.xlabel("Valores Reais")
   plt.ylabel("Previsões")
   plt.legend()
   plt.show()
   ```

   Exemplo de saída:  
   ![Exemplo Gráfico](https://i.ibb.co/X35tWrx/regression-vs-true.png)

2. **Erro dos Modelos**  
   Pode ser visualizado em histogramas ou gráficos de linha mostrando os resíduos (diferença entre previsão e real).  

---

## ▶️ Como Executar

1. Clone este repositório:  
   ```bash
   git clone https://github.com/seuusuario/seu-repositorio.git
   cd seu-repositorio
   ```

2. Abra o Jupyter Notebook:  
   ```bash
   jupyter notebook machine.ipynb
   ```

3. Execute as células passo a passo.  

---

## 📌 Observações

- O arquivo de entrada deve se chamar **`Energia Solar.csv`**.  
- O CSV deve conter ao menos as seguintes colunas:  
  - `Fotoperiodo`  
  - `TAR` (Temperatura do Ar)  
  - `UR` (Umidade Relativa)  
  - `Extraterrestre`  
  - `Energia Solar` (variável alvo)  
