"""Pre-processamento do texto para o classificador de intencoes.

Responsabilidade na arquitetura: e a primeira etapa do caminho de IA
(mensagem -> pre-processamento -> TF-IDF -> Regressao Logistica). Deixa o
texto do cliente num formato padrao, para que "Vc abre hj?" e "voce abre
hoje" virem a mesma entrada para o modelo.

Usado SO pelo classificador (treino e predicao) e pelas regras do dialogo
que comparam palavras-chave. A extracao de entidades tem a sua propria
normalizacao em entidades.py.

Etapas, nesta ordem:
1. minusculas;
2. remocao de acentos (o "c" cedilha vira "c");
3. expansao de abreviacoes de chat, por palavra inteira;
4. cada numero vira o token "num";
5. pontuacao, emojis e simbolos viram espaco;
6. espacos colapsados e strip.

As stopwords NAO sao removidas: foi uma decisao empirica. Remove-las baixou
a acuracia da validacao cruzada de 0,828 para 0,819, porque palavras curtas
como "pra", "de" e "a" ajudam a diferenciar as intencoes (ex.: "mesa pra 4"
x "mesa de jantar").
"""

import re
import unicodedata

# Abreviacoes de chat -> forma completa. A chave ja esta em minusculas e sem
# acento, porque a expansao roda depois das etapas 1 e 2.
ABREVIACOES = {
    "vc": "voce",
    "vcs": "voces",
    "q": "que",
    "hj": "hoje",
    "qnto": "quanto",
    "qnt": "quanto",
    "tb": "tambem",
    "tbm": "tambem",
    "pq": "porque",
    "p/": "para",
    "pra": "para",
    "msm": "mesmo",
    "blz": "beleza",
    "obg": "obrigado",
    "td": "tudo",
    "cmg": "comigo",
    "oq": "o que",
    "dps": "depois",
}

# Classe de caracteres que conta como "parte de uma palavra" nas fronteiras.
_ALFANUM = "a-z0-9"


def _padrao_abreviacao(abreviacao: str) -> str:
    """Monta o regex de uma abreviacao casando so palavra inteira.

    Antes da abreviacao nao pode haver letra ou digito. Depois, so exige
    fronteira se a abreviacao termina em letra/digito: "p/" casa em "p/mim",
    mas "q" nao casa dentro de "quero".

    Args:
        abreviacao (str): chave de ABREVIACOES, ja em minusculas e sem acento.

    Returns:
        str: padrao de expressao regular (ainda nao compilado).
    """
    padrao = rf"(?<![{_ALFANUM}]){re.escape(abreviacao)}"
    # Abreviacao terminada em letra/digito ("vc"): exige que a palavra acabe
    # ali. Terminada em simbolo ("p/"): o proprio simbolo ja e a fronteira.
    if abreviacao[-1].isalnum():
        padrao += rf"(?![{_ALFANUM}])"
    return padrao


# Abreviacoes mais longas primeiro, para "qnto" ter prioridade sobre "qnt".
# O laco percorre as abreviacoes ordenadas por tamanho e cria um grupo nomeado
# (a0, a1, ...) para cada uma, juntando tudo num unico regex de alternativas.
_RE_ABREVIACOES = re.compile(
    "|".join(
        f"(?P<a{i}>{_padrao_abreviacao(abrev)})"
        for i, abrev in enumerate(sorted(ABREVIACOES, key=len, reverse=True))
    )
)
# Mesmo laco, na mesma ordem: liga o nome de cada grupo a forma completa,
# para a substituicao descobrir qual abreviacao casou.
_ABREV_POR_GRUPO = {
    f"a{i}": ABREVIACOES[abrev]
    for i, abrev in enumerate(sorted(ABREVIACOES, key=len, reverse=True))
}

# Sequencia numerica, com separadores internos ":", "," ou "." (19:30, 2,5).
_RE_NUMERO = re.compile(r"\d+(?:[:.,]\d+)*")
# Tudo que nao e letra a-z, digito ou espaco.
_RE_NAO_ALFANUM = re.compile(r"[^a-z0-9 ]+")
# Qualquer sequencia de espacos em branco (colapsada para um espaco so).
_RE_ESPACOS = re.compile(r"\s+")


def _remover_acentos(texto: str) -> str:
    """Decompoe em NFKD e descarta as marcas combinantes (acentos, cedilha).

    Assim "a" com til vira "a" e "c" cedilha vira "c".

    Args:
        texto (str): texto em minusculas.

    Returns:
        str: o mesmo texto sem acentos nem cedilha.
    """
    decomposto = unicodedata.normalize("NFKD", texto)
    # Percorre cada caractere decomposto e mantem so os que nao sao marcas
    # combinantes (o acento separado da letra base).
    return "".join(c for c in decomposto if not unicodedata.combining(c))


def _expandir_abreviacoes(texto: str) -> str:
    """Troca cada abreviacao de ABREVIACOES pela forma completa.

    A forma completa entra cercada de espacos, para nao grudar na palavra
    vizinha ("p/mim" -> " para mim"); os espacos extras saem na etapa 6.

    Args:
        texto (str): texto em minusculas e sem acento.

    Returns:
        str: texto com as abreviacoes expandidas.
    """
    return _RE_ABREVIACOES.sub(
        lambda m: f" {_ABREV_POR_GRUPO[m.lastgroup]} ", texto
    )


def _substituir_numeros(texto: str) -> str:
    """Troca cada sequencia numerica pelo token "num" separado por espacos.

    Ex.: "19:30" -> " num ", "20h" -> " num h".

    Args:
        texto (str): texto ja sem acentos e com abreviacoes expandidas.

    Returns:
        str: texto com os numeros trocados por "num".
    """
    return _RE_NUMERO.sub(" num ", texto)


def preprocessar(texto: str) -> str:
    """Normaliza uma mensagem para o classificador de intencoes.

    Aplica as 6 etapas descritas no cabecalho do modulo, nesta ordem.
    Ex.: "Mesa p/ 4 às 20h!! 😀" -> "mesa para num as num h".

    Args:
        texto (str): mensagem original do cliente.

    Returns:
        str: texto normalizado (pode ser vazio se so havia simbolos).
    """
    texto = texto.lower()
    texto = _remover_acentos(texto)
    texto = _expandir_abreviacoes(texto)
    texto = _substituir_numeros(texto)
    texto = _RE_NAO_ALFANUM.sub(" ", texto)
    return _RE_ESPACOS.sub(" ", texto).strip()
