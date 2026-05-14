import pandas as pd
import numpy as np
import seaborn as sns
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import plotly.express as px

# Carregar dataset
data1 = pd.read_csv("Teen_Mental_Health_Dataset.csv")

# Visualizar primeiras linhas
print(data1.head())

# Gráfico de dispersão com regressão
fig = px.scatter(
    data1,
    x="Age",
    y="MediaHours",
    trendline="ols",
    width=800
)

fig.show()

# Obter resultados da regressão
results = px.get_trendline_results(fig)

# Extrair parâmetros
params = results.iloc[0]["px_fit_results"].params

print(f"Intercepto (a): {params[0]}")
print(f"Coeficiente angular (b): {params[1]}")
print(f"Equação: y = {params[1]:.2f}x + {params[0]:.2f}")

# Resumo completo da regressão
print(results.iloc[0]["px_fit_results"].summary())