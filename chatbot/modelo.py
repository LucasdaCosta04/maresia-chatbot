"""Classificador de intencoes da Maresia: TF-IDF + Regressao Logistica.

Responsabilidade na arquitetura: e o mecanismo de IA do chatbot. Recebe a
mensagem do cliente, estima a probabilidade de cada intencao
(cardapio_alergenicos, reserva, horario_localizacao, fora_escopo) e aplica a
politica de decisao, que diz se a intencao e aceita, se a Maresia recusa o
assunto (abstencao), se pergunta entre duas opcoes (esclarecimento) ou se
admite que nao entendeu (fallback). O dialogo (dialogo.py) usa essa Decisao
para montar a resposta.

Fluxo: carregar_dataset -> treinar_modelo -> salvar_modelo. Em uso:
carregar_modelo -> classificar (prever_probabilidades + decidir).
Tambem detecta mensagens com mais de um pedido (detectar_pedidos_multiplos).
"""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from chatbot.config import (
    ARQUIVO_MODELO,
    C_REGULARIZACAO,
    CAMINHO_DATASET,
    CLASS_WEIGHT,
    INTENCAO_FORA_ESCOPO,
    LIMIAR_CONFIANCA,
    MARGEM_MINIMA,
    MAX_ITER,
    MIN_PALAVRAS_PEDIDO,
    MIN_SEGUNDA_ESCLARECIMENTO,
    NGRAM_CARACTERES,
    NGRAM_PALAVRAS,
    SEMENTE,
    SOMA_ESCLARECIMENTO,
    SUBLINEAR_TF,
)
from chatbot.preprocessamento import preprocessar

# Folga para erros de arredondamento de ponto flutuante nas comparacoes
# inclusivas (ex.: 0.60 - 0.45 da 0.14999999999999997 em vez de 0.15).
_TOLERANCIA = 1e-9

# Tipos possiveis de Decisao devolvidos por decidir().
TIPOS_DECISAO = ("aceita", "abstencao", "esclarecimento", "fallback")


def carregar_dataset(caminho=CAMINHO_DATASET) -> tuple[list[str], list[str]]:
    """Le o CSV de treino (cabecalho frase,intencao) e devolve (frases, intencoes).

    Args:
        caminho (str | Path): caminho do CSV em UTF-8. Padrao: CAMINHO_DATASET.

    Returns:
        tuple[list[str], list[str]]: frases e rotulos, na mesma ordem do arquivo.
    """
    frases, intencoes = [], []
    with open(caminho, encoding="utf-8", newline="") as arquivo:
        # Percorre cada linha do CSV (ja como dicionario pelo cabecalho) e
        # separa a frase e o rotulo em duas listas paralelas.
        for linha in csv.DictReader(arquivo):
            frases.append(linha["frase"])
            intencoes.append(linha["intencao"])
    return frases, intencoes


def construir_pipeline() -> Pipeline:
    """Monta o pipeline (ainda nao treinado) de vetorizacao + classificacao.

    Dois TF-IDF lado a lado (FeatureUnion):
    - "palavras": captura termos e expressoes ("reservar mesa");
    - "caracteres": n-gramas de caracteres dentro das palavras, que toleram
      erros de digitacao ("resevar", "camarao" x "camaroes").
    Os dois aplicam o mesmo preprocessar() antes de vetorizar.

    Returns:
        Pipeline: etapas "vetorizadores" (FeatureUnion) e "classificador"
        (LogisticRegression), prontas para fit().
    """
    vetorizadores = FeatureUnion([
        ("palavras", TfidfVectorizer(
            preprocessor=preprocessar,
            analyzer="word",
            ngram_range=NGRAM_PALAVRAS,
            sublinear_tf=SUBLINEAR_TF,
        )),
        ("caracteres", TfidfVectorizer(
            preprocessor=preprocessar,
            analyzer="char_wb",
            ngram_range=NGRAM_CARACTERES,
            sublinear_tf=SUBLINEAR_TF,
        )),
    ])
    # Nao passamos multi_class (depreciado no scikit-learn): com o solver
    # lbfgs e mais de 2 classes a regressao ja e multinomial (softmax), entao
    # as probabilidades das intencoes somam 1.
    classificador = LogisticRegression(
        C=C_REGULARIZACAO,
        class_weight=CLASS_WEIGHT,
        max_iter=MAX_ITER,
        random_state=SEMENTE,
        solver="lbfgs",
    )
    return Pipeline([("vetorizadores", vetorizadores), ("classificador", classificador)])


def treinar_modelo(frases: list[str], intencoes: list[str]) -> Pipeline:
    """Treina um pipeline novo com as frases e seus rotulos.

    Args:
        frases (list[str]): mensagens de exemplo (texto original).
        intencoes (list[str]): rotulo de cada frase, na mesma ordem.

    Returns:
        Pipeline: pipeline de construir_pipeline() ja treinado.
    """
    modelo = construir_pipeline()
    modelo.fit(frases, intencoes)
    return modelo


def salvar_modelo(modelo: Pipeline, caminho=ARQUIVO_MODELO) -> Path:
    """Salva o modelo treinado com joblib, criando a pasta se preciso.

    Args:
        modelo (Pipeline): pipeline treinado.
        caminho (str | Path): arquivo de destino. Padrao: ARQUIVO_MODELO.

    Returns:
        Path: caminho onde o modelo foi gravado.
    """
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, caminho)
    return caminho


def carregar_modelo(caminho=ARQUIVO_MODELO) -> Pipeline:
    """Carrega o modelo salvo. Erro claro se ele ainda nao foi treinado.

    Args:
        caminho (str | Path): arquivo .joblib. Padrao: ARQUIVO_MODELO.

    Returns:
        Pipeline: o pipeline treinado.

    Raises:
        FileNotFoundError: se o arquivo nao existe (rode python treinar.py).
    """
    caminho = Path(caminho)
    # Sem o arquivo, falha com uma mensagem que diz como resolver, em vez do
    # erro generico do joblib.
    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo nao encontrado em '{caminho}'. "
            "Treine o classificador antes com: python treinar.py"
        )
    return joblib.load(caminho)


def prever_probabilidades(modelo: Pipeline, texto: str) -> dict[str, float]:
    """Devolve {intencao: probabilidade} para o texto (soma 1).

    Args:
        modelo (Pipeline): pipeline treinado.
        texto (str): mensagem original (o pipeline faz o pre-processamento).

    Returns:
        dict[str, float]: probabilidade de cada intencao conhecida pelo modelo.
    """
    probabilidades = modelo.predict_proba([texto])[0]
    # Percorre as classes do modelo junto com as probabilidades previstas,
    # na mesma ordem, para montar o dicionario intencao -> probabilidade.
    return {
        str(intencao): float(prob)
        for intencao, prob in zip(modelo.classes_, probabilidades)
    }


@dataclass
class Decisao:
    """Resultado da politica de decisao sobre as probabilidades do modelo.

    Attributes:
        tipo (str): "aceita", "abstencao", "esclarecimento" ou "fallback".
        intencao (str | None): intencao aceita (ou a mais provavel, nos
            outros casos).
        confianca (float): probabilidade da intencao mais provavel.
        candidatas (list[str]): as duas intencoes oferecidas no
            esclarecimento (vazia nos outros tipos).
        probabilidades (dict[str, float]): todas as probabilidades, para
            depuracao e para o painel da interface.
    """

    tipo: str
    intencao: str | None
    confianca: float
    candidatas: list[str] = field(default_factory=list)
    probabilidades: dict[str, float] = field(default_factory=dict)


def _maior_ou_igual(valor: float, limite: float) -> bool:
    """Comparacao inclusiva (>=) tolerante a arredondamento.

    Args:
        valor (float): valor medido.
        limite (float): limite minimo.

    Returns:
        bool: True se valor >= limite, com folga de _TOLERANCIA.
    """
    return valor >= limite - _TOLERANCIA


def decidir(probabilidades: dict[str, float]) -> Decisao:
    """Aplica a politica de decisao, nesta ordem: aceita, abstencao,
    esclarecimento, fallback.

    Args:
        probabilidades (dict[str, float]): probabilidade de cada intencao.

    Returns:
        Decisao: o tipo da decisao, a intencao e a confianca.
    """
    # Intencoes da mais provavel para a menos provavel.
    ordenadas = sorted(probabilidades.items(), key=lambda item: item[1], reverse=True)
    top1, prob1 = ordenadas[0]
    prob2 = ordenadas[1][1] if len(ordenadas) > 1 else 0.0

    # a) Aceita: o modelo esta confiante (>= limiar) E a 1a intencao se
    # destaca da 2a (margem). Sem a margem, um 0.46 x 0.44 seria aceito
    # mesmo sendo praticamente um empate.
    if (
        top1 != INTENCAO_FORA_ESCOPO
        and _maior_ou_igual(prob1, LIMIAR_CONFIANCA)
        and _maior_ou_igual(prob1 - prob2, MARGEM_MINIMA)
    ):
        return Decisao("aceita", top1, prob1, [], probabilidades)

    # b) Abstencao: se o mais provavel e fora do escopo, a Maresia recusa
    # com educacao, mesmo com confianca baixa. Melhor nao responder do que
    # inventar uma resposta sobre um assunto que nao e do restaurante.
    if top1 == INTENCAO_FORA_ESCOPO:
        return Decisao("abstencao", top1, prob1, [], probabilidades)

    # c) Esclarecimento: entre as intencoes de dominio, as duas primeiras
    # concentram a maior parte da probabilidade e a 2a nao e desprezivel.
    # Ou seja, a mensagem e do dominio, mas o modelo hesita entre duas:
    # perguntar e melhor do que chutar. fora_escopo nunca vira candidata.
    # O laco percorre as intencoes ordenadas e guarda so as de dominio.
    dominio = [item for item in ordenadas if item[0] != INTENCAO_FORA_ESCOPO]
    if len(dominio) >= 2:
        (intencao_a, prob_a), (intencao_b, prob_b) = dominio[0], dominio[1]
        if (
            _maior_ou_igual(prob_a + prob_b, SOMA_ESCLARECIMENTO)
            and _maior_ou_igual(prob_b, MIN_SEGUNDA_ESCLARECIMENTO)
        ):
            return Decisao(
                "esclarecimento", top1, prob1, [intencao_a, intencao_b], probabilidades
            )

    # d) Fallback: a probabilidade esta espalhada e nada se destaca;
    # a Maresia diz que nao entendeu e sugere os assuntos que conhece.
    return Decisao("fallback", top1, prob1, [], probabilidades)


def classificar(modelo: Pipeline, texto: str) -> Decisao:
    """Atalho: preve as probabilidades do texto e aplica decidir().

    Args:
        modelo (Pipeline): pipeline treinado.
        texto (str): mensagem original do cliente.

    Returns:
        Decisao: resultado da politica de decisao.
    """
    return decidir(prever_probabilidades(modelo, texto))


# --- Pedidos multiplos ----------------------------------------------------------
# Separadores de pedidos, aplicados ao texto ORIGINAL (sem pre-processar):
# - pontuacao ? ! ; e o ponto final ("." entre digitos, como em "2.5", nao divide);
# - conjuncoes como palavras inteiras, sem diferenciar maiusculas e com ou sem
#   acento. As compostas ("e tambem", "alem disso") vem antes de "e" na
#   alternancia, para casarem inteiras.
# Virgula e "ou" NAO dividem: "camarao, lula ou polvo" e um pedido so.
_RE_SEPARADORES = re.compile(
    r"[?!;]|(?<!\d)\.(?!\d)"
    r"|\b(?:e\s+tamb[eé]m|al[eé]m\s+disso|e|mas)\b",
    re.IGNORECASE,
)
# Uma palavra (sequencia de letras, digitos ou "_"), para contar o tamanho do trecho.
_RE_PALAVRA = re.compile(r"\w+")


def dividir_pedidos(texto: str) -> list[str]:
    """Divide uma mensagem nos trechos que podem ser pedidos diferentes.

    Ex.: "quero reservar e também ver o cardápio" ->
    ["quero reservar", "ver o cardápio"]. Trechos com menos de
    MIN_PALAVRAS_PEDIDO palavras sao descartados ("arroz e feijão" -> []).

    Args:
        texto (str): mensagem original do cliente.

    Returns:
        list[str]: trechos com tamanho suficiente, na ordem do texto.
    """
    # Percorre os pedacos separados por pontuacao/conjuncao, limpando espacos
    # e virgulas das pontas.
    trechos = (trecho.strip(" ,") for trecho in _RE_SEPARADORES.split(texto))
    # Percorre os trechos limpos e mantem so os que tem palavras suficientes.
    return [t for t in trechos if len(_RE_PALAVRA.findall(t)) >= MIN_PALAVRAS_PEDIDO]


def detectar_pedidos_multiplos(modelo: Pipeline, texto: str) -> Decisao | None:
    """Detecta uma mensagem com pedidos de assuntos diferentes.

    Classifica cada trecho de dividir_pedidos() com a politica normal
    (classificar). Se 2 ou mais intencoes de DOMINIO diferentes forem
    aceitas (fora_escopo nao conta), devolve uma Decisao de esclarecimento
    com essas intencoes como candidatas, na ordem em que aparecem no texto,
    e as probabilidades do texto inteiro. Senao, devolve None.

    Args:
        modelo (Pipeline): pipeline treinado.
        texto (str): mensagem original do cliente.

    Returns:
        Decisao | None: esclarecimento com as candidatas, ou None se a
        mensagem tem um pedido so.
    """
    trechos = dividir_pedidos(texto)
    # Um trecho so (ou nenhum): nao ha como ser pedido multiplo.
    if len(trechos) < 2:
        return None

    aceitas = []
    # Percorre cada trecho da mensagem, classifica-o sozinho e guarda a
    # intencao de dominio aceita, sem repetir intencoes ja vistas.
    for trecho in trechos:
        decisao = classificar(modelo, trecho)
        if (
            decisao.tipo == "aceita"
            and decisao.intencao != INTENCAO_FORA_ESCOPO
            and decisao.intencao not in aceitas
        ):
            aceitas.append(decisao.intencao)
    # Menos de duas intencoes de dominio diferentes: e um pedido so.
    if len(aceitas) < 2:
        return None

    probabilidades = prever_probabilidades(modelo, texto)
    intencao, confianca = max(probabilidades.items(), key=lambda item: item[1])
    return Decisao("esclarecimento", intencao, confianca, aceitas, probabilidades)
