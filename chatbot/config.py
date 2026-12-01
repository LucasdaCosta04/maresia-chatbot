"""Parametros ajustaveis da Maresia (limiares, caminhos e fuso horario).

Responsabilidade na arquitetura: concentrar num so lugar todas as constantes
que influenciam o comportamento do chatbot. Os demais modulos (modelo,
dialogo, entidades, app, treino e avaliacao) importam daqui, entao mudar um
valor neste arquivo muda o comportamento do sistema inteiro sem tocar em
nenhuma regra de codigo.

Grupos de parametros:
- politica de decisao (limiar de confianca, margem, falhas seguidas);
- caminhos de dados e do modelo treinado;
- hiperparametros do TF-IDF e da Regressao Logistica;
- politica de esclarecimento e de pedidos multiplos;
- limites da API.
"""

from pathlib import Path

# Raiz do repositorio (pasta acima de chatbot/), base de todos os caminhos.
_RAIZ = Path(__file__).resolve().parent.parent

# --- Politica de decisao ---
# Probabilidade minima da intencao mais provavel para a resposta ser aceita.
LIMIAR_CONFIANCA = 0.45
# Diferenca minima entre a 1a e a 2a intencao para aceitar sem hesitacao.
MARGEM_MINIMA = 0.15
# Falhas de entendimento seguidas antes de oferecer um atendente humano.
MAX_FALHAS_SEGUIDAS = 2
# Base de conhecimento (cardapio, funcionamento, reserva e respostas fixas).
CAMINHO_BASE = _RAIZ / "dados" / "base_conhecimento.json"
# Pasta onde o modelo treinado e gravado (nao versionada).
CAMINHO_MODELO = _RAIZ / "modelos"
# Fuso usado para "hoje", "amanha", "aberto agora" e regras de reserva.
FUSO_HORARIO = "America/Sao_Paulo"

# --- Dados e modelo ---
# Dataset de treino do classificador (CSV com cabecalho frase,intencao).
CAMINHO_DATASET = _RAIZ / "dados" / "intencoes_treino.csv"
# Arquivo do modelo treinado, salvo dentro de CAMINHO_MODELO.
ARQUIVO_MODELO = CAMINHO_MODELO / "classificador.joblib"

# --- Vetorizador (TF-IDF) ---
# Faixa de n-gramas do TF-IDF de palavras (unigramas e bigramas).
NGRAM_PALAVRAS = (1, 2)
# Faixa de n-gramas do TF-IDF de caracteres (tolera erros de digitacao).
NGRAM_CARACTERES = (2, 5)
# Usa 1 + log(tf) para suavizar palavras repetidas na mesma frase.
SUBLINEAR_TF = True

# --- Classificador (Regressao Logistica) ---
# Inverso da forca de regularizacao: maior = menos regularizacao.
C_REGULARIZACAO = 10
# Compensa classes desbalanceadas ajustando o peso de cada uma.
CLASS_WEIGHT = "balanced"
# Maximo de iteracoes do otimizador.
MAX_ITER = 1000
# Semente aleatoria para resultados reprodutiveis.
SEMENTE = 42

# --- Politica de esclarecimento ---
# Soma minima das duas maiores probabilidades para pedir esclarecimento.
SOMA_ESCLARECIMENTO = 0.70
# Probabilidade minima da 2a intencao para ela entrar no esclarecimento.
MIN_SEGUNDA_ESCLARECIMENTO = 0.20

# --- Intencoes e avaliacao ---
# Rotulo da intencao de assuntos sem relacao com o restaurante.
INTENCAO_FORA_ESCOPO = "fora_escopo"
# Numero de dobras da validacao cruzada estratificada.
FOLDS_VALIDACAO = 5

# --- Pedidos multiplos ---
# Trechos com menos palavras que isso sao descartados, para "arroz e feijao"
# nao virar dois pedidos.
MIN_PALAVRAS_PEDIDO = 2

# --- API ---
# Tamanho maximo (em caracteres) de uma mensagem recebida pela API.
MAX_CARACTERES_MENSAGEM = 500
