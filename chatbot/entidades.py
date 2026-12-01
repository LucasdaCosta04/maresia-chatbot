"""Extracao de entidades das mensagens com regex e dicionarios.

Responsabilidade na arquitetura: complementa o classificador. O modelo diz
QUAL e o assunto (a intencao); este modulo diz os DETALHES citados na
mensagem: pratos, alergenicos (e grupos como "frutos do mar"), restricoes
alimentares, categorias do cardapio, faixa de preco, numero de pessoas,
data (inclusive relativa: "amanha", "sabado que vem"), horario, periodo do
dia e nome de quem reserva. O dialogo usa essas entidades para detalhar as
respostas e preencher os slots da reserva.

Pratos, alergenicos e sinonimos vem da base de conhecimento (CAMINHO_BASE).
Este modulo so extrai: regras de negocio (dia fechado, limite de pessoas,
janela de reserva) ficam no dialogo.py e no conhecimento.py.

Todas as funcoes internas recebem o texto ja normalizado por _normalizar()
(minusculas, sem acento, mesmo comprimento do original), o que permite
recortar o nome da pessoa do texto original nas mesmas posicoes.
"""

import json
import re
import unicodedata
from datetime import date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from chatbot.config import CAMINHO_BASE, FUSO_HORARIO

# Numeros por extenso aceitos em pessoas, datas e horarios.
_NUMEROS = {
    "um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4,
    "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9, "dez": 10,
    "onze": 11, "doze": 12, "treze": 13, "quatorze": 14, "catorze": 14,
    "quinze": 15, "dezesseis": 16, "dezessete": 17, "dezoito": 18,
    "dezenove": 19, "vinte": 20,
}
# Alternancia dos numeros por extenso, do mais longo ao mais curto, para
# "dezesseis" casar antes de "seis".
_PALAVRAS_NUM = "|".join(sorted(_NUMEROS, key=len, reverse=True))
# Um numero de 1 ou 2 digitos ou por extenso.
_N = rf"(?:\d{{1,2}}|{_PALAVRAS_NUM})"

# Dias da semana na ordem de date.weekday() (segunda = 0).
_DIAS_SEMANA = ["segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo"]
# Meses na ordem do calendario (janeiro = indice 0).
_MESES = [
    "janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho",
    "agosto", "setembro", "outubro", "novembro", "dezembro",
]
# Formas de "para" usadas em pedidos ("mesa pra 4", "p/ 2").
_PRA = r"(?:pra|para|pro|p/)"

# Restricoes alimentares: ids iguais aos campos booleanos dos pratos na base.
_RESTRICOES = {
    "vegetariano": r"\bvegetarian[oa]s?\b|\bnao\s+como\s+carne\b",
    "vegano": r"\bvegan[oa]?s?\b",
    "sem_gluten": r"\bsem\s+gluten\b|\bgluten\s+free\b|\bceliac[oa]s?\b"
                  r"|\bintoleran\w*\s+(?:a\s+|ao\s+)?gluten\b",
    "sem_lactose": r"\bsem\s+lactose\b|\bzero\s+lactose\b|\blactose\s+free\b"
                   r"|\bintoleran\w*\s+(?:a\s+)?lactose\b",
}

# Categorias do cardapio: ids iguais ao campo "categoria" dos pratos na base.
_CATEGORIAS = {
    "entrada": r"\bentradas?\b|\bpetiscos?\b|\baperitivos?\b",
    "prato_principal": r"\bpratos?\s+principa(?:l|is)\b|\bprincipais\b",
    "acompanhamento": r"\bacompanhamentos?\b",
    "salada": r"\bsaladas?\b",
    "sobremesa": r"\bsobremesas?\b|\bdoces?\b",
}

# Preco: so vale com contexto de dinheiro na mensagem, para "ate 10 pessoas"
# ou "ate as 20h" nao virarem faixa de preco.
_RE_CONTEXTO_PRECO = re.compile(
    r"r\$|\b(?:reais|real|contos?|pila|prec\w*|cust\w*|valor\w*|gastar|orcamento"
    r"|barat\w*|car[oa]s?)\b"
)
# Um valor em reais, com "R$" opcional e ate 2 casas decimais (49,90).
_NUM_PRECO = r"(?:r\$\s*)?(\d{1,4}(?:[.,]\d{1,2})?)"
# "entre 50 e 100 reais".
_RE_PRECO_ENTRE = re.compile(
    r"\bentre\s+" + _NUM_PRECO + r"(?:\s*(?:reais|real))?\s+e\s+" + _NUM_PRECO
)
# Teto de preco ("ate 50", "no maximo 80").
_RE_PRECO_MAX = re.compile(
    r"\b(?:ate|abaixo de|menos de|no maximo|inferior a|nao passe de|max)\s+" + _NUM_PRECO
)
# Piso de preco ("acima de 100", "a partir de 60").
_RE_PRECO_MIN = re.compile(
    r"\b(?:acima de|mais de|a partir de|pelo menos|superior a|minimo de)\s+" + _NUM_PRECO
)
# Pedido de ordenacao do mais caro para o mais barato.
_RE_MAIS_CARO = re.compile(r"\b(?:mais\s+car[oa]s?|maior(?:es)?\s+prec\w*)\b")
# Pedido de ordenacao do mais barato para o mais caro.
_RE_MAIS_BARATO = re.compile(
    r"\b(?:mais\s+(?:barat[oa]s?|em conta|economic[oa]s?)|menor(?:es)?\s+prec\w*|barat\w*)\b"
)

# Pista de alergia logo antes do termo: o termo vale como alergenico, nao prato.
_RE_PISTA_ALERGIA = re.compile(
    r"(?:alergi\w*|alergic\w*|intoleran\w*|sem|livres?\s+de|nao\s+(?:como|posso\s+comer"
    r"|tem|tenham?|levam?|leve|contem|contenham?|possuem?|vem\s+com))"
    r"\s+(?:(?:a|ao|aos|as|de|do|da|com)\s+)?$"
)

# Padroes de numero de pessoas, em ordem de prioridade, cada um com o tipo de
# calculo: "soma" (adultos + criancas), "mais_um" (eu e mais N), "n" (o
# proprio numero), "n_sem_um" (igual a "n", mas ignora "pra um/uma", que
# costuma ser artigo) e "dois" (casal, "eu e minha esposa").
_RE_PESSOAS = [
    (re.compile(rf"\b({_N})\s+adultos?\s+e\s+({_N})\s+criancas?\b"), "soma"),
    (re.compile(rf"\beu\s+e\s+mais\s+({_N})\b"), "mais_um"),
    (re.compile(rf"\b({_N})\s+(?:pessoas?|lugares|lugar|convidados|adultos?)\b"), "n"),
    (re.compile(rf"\bmesa\s+{_PRA}\s*({_N})\b(?!\s*(?:h\b|hs\b|hrs\b|:|/|horas?\b))"), "n"),
    (re.compile(rf"\bsomos\s+(?:em\s+)?({_N})\b"), "n"),
    (re.compile(
        rf"\b{_PRA}\s*({_N})\b"
        r"(?!\s*(?:h\b|hs\b|hrs\b|:|/|horas?\b|e\s+meia|(?:da|de)\s+(?:manha|tarde|noite)))"
        rf"(?!\s+de\s+(?:{'|'.join(_MESES)}))"
    ), "n_sem_um"),
    (re.compile(r"\beu\s+e\s+(?:(?:a|o)\s+)?(?:minha|meu|ela|ele)\b"), "dois"),
    (re.compile(r"\bcasal\b|\ba\s+dois\b"), "dois"),
]

# Datas relativas e absolutas.
_RE_DEPOIS_AMANHA = re.compile(r"\b(?:depois|dps)\s+de\s+amanha\b")
_RE_AMANHA = re.compile(r"\b(?:amanha|amnh)\b")
_RE_HOJE = re.compile(r"\b(?:hoje|hj)\b")
# dd/mm ou dd/mm/aaaa (ou aa), sem fazer parte de outro numero com barra.
_RE_DATA_BARRA = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?(?![\d/])")
# "25 de dezembro" (com ano opcional).
_RE_DATA_MES = re.compile(
    rf"\b({_N})\s+de\s+({'|'.join(_MESES)})(?:\s+de\s+(\d{{4}}))?\b"
)
# "dia 25" (sem mes).
_RE_DIA_N = re.compile(r"\bdia\s+(\d{1,2})\b(?!\s*/)")
# Dia da semana, com "proximo/proxima" antes ou "que vem" depois.
_RE_DIA_SEMANA = re.compile(
    r"\b(?:(proxim[oa])\s+)?(" + "|".join(_DIAS_SEMANA) + r")(?:\s+feira)?"
    r"(?:\s+(que\s+vem))?\b"
)

# Periodo do dia citado na mensagem (almoco ou jantar/noite).
_RE_PERIODO = re.compile(
    r"\b(?P<almoco>almoco|almocar|almocando)\b|\b(?P<jantar>jantar|janta|jantinha|noite)\b"
)
# "meio dia", "meia noite" e "... e meia".
_RE_MEIO_DIA = re.compile(r"\b(meio\s+dia|meia\s+noite)(\s+e\s+meia)?\b")
# Horario: marcador opcional ("as", "pelas"), hora (digito ou extenso),
# minutos ("20h30", "19:45", "e meia") e periodo ("da noite").
_RE_HORA = re.compile(
    r"(?P<marc>\b(?:as|das|pelas|pras|umas|ate\s+as|a(?=\s+uma\b))\s+)?"
    rf"(?<![\d/:])(?P<h>\d{{1,2}}|{_PALAVRAS_NUM})"
    r"(?:\s*(?P<hsep>hrs|hs|horas?|h)\s*(?P<m1>\d{2})?(?!\d)|:(?P<m2>\d{2}))?"
    r"(?:\s+e\s+(?P<emin>meia|quinze|trinta|\d{2}))?"
    r"(?:\s+(?:da|de)\s+(?P<per>manha|tarde|noite|madrugada))?"
    r"(?![\w/])"
)
# Minutos por extenso aceitos depois de "e" ("oito e meia").
_MINUTOS_EXTENSO = {"meia": 30, "quinze": 15, "trinta": 30}

# Expressoes que antecedem o nome de quem reserva.
_RE_GATILHO_NOME = re.compile(
    r"\b(?:(?:em|no)\s+nome\s+(?:de|do|da)|meu\s+nome\s+(?:e|eh)|me\s+chamo"
    rf"|(?:reserva|reservar|mesa)\s+{_PRA}\s*(?:(?:o|a)\s+)?)\s*"
)
# Proxima palavra (so letras) a partir de uma posicao.
_RE_PALAVRA = re.compile(r"[ \t]*([a-z]+)")
# Conectores que podem ficar dentro de um nome ("Maria da Silva").
_CONECTORES_NOME = {"da", "de", "do", "das", "dos"}
# Palavras que encerram o nome (numeros, datas, pronomes e palavras comuns).
_PARADAS_NOME = (
    set(_NUMEROS) | set(_DIAS_SEMANA) | set(_MESES) | {
        "a", "o", "as", "os", "e", "eu", "mim", "nos", "gente", "familia", "mesa",
        "pessoa", "pessoas", "hoje", "hj", "amanha", "depois", "dia", "proximo",
        "proxima", "que", "vem", "esta", "essa", "semana", "almoco", "jantar",
        "janta", "noite", "tarde", "manha", "meio", "minha", "meu", "sou", "com",
        "sem", "por", "favor", "obrigado", "obrigada", "pra", "para", "pro",
        "casal", "agora", "aniversario", "hora", "horas", "feira", "um", "uma",
        "amigos", "amigas", "grupo", "empresa", "galera", "turma", "ela", "ele",
    }
)


def _normalizar(texto: str) -> str:
    """Minusculas e sem acento, caractere a caractere (mesmo comprimento).

    Hifen e sublinhado viram espaco. Manter o comprimento permite usar as
    posicoes encontradas no texto normalizado para recortar o original.

    Args:
        texto (str): texto original.

    Returns:
        str: texto normalizado, com o mesmo numero de caracteres.
    """
    saida = []
    # Percorre cada caractere do texto e troca-o pela sua letra base em
    # minuscula (sem acento), um para um.
    for caractere in texto:
        decomposto = unicodedata.normalize("NFD", caractere.lower())
        base = decomposto[0] if decomposto else caractere
        saida.append(" " if base in "-_" else base)
    return "".join(saida)


def _regex_termo(termo: str) -> re.Pattern:
    """Regex de um termo normalizado, com plural opcional e borda de palavra.

    Args:
        termo (str): termo ja normalizado, possivelmente com varias palavras.

    Returns:
        re.Pattern: regex que aceita qualquer quantidade de espacos entre as
        palavras e um "s" final opcional.
    """
    # Percorre as palavras do termo, escapando cada uma para o regex.
    partes = [re.escape(p) for p in termo.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(partes) + r"s?(?!\w)")


@lru_cache(maxsize=1)
def _carregar_base() -> dict:
    """Le a base de conhecimento uma unica vez.

    Returns:
        dict: conteudo de CAMINHO_BASE (cacheado durante a execucao).
    """
    with open(CAMINHO_BASE, encoding="utf-8") as arquivo:
        return json.load(arquivo)


@lru_cache(maxsize=1)
def _indice_pratos() -> list:
    """Lista (sinonimo, regex, candidatos) do sinonimo mais longo ao mais curto.

    Um sinonimo e generico quando aparece, como palavra inteira, dentro de um
    sinonimo de outro prato; nesse caso tem mais de um candidato.

    Returns:
        list[tuple[str, re.Pattern, list[str]]]: termo normalizado, regex do
        termo e ids dos pratos que ele pode indicar (na ordem do cardapio).
    """
    cardapio = _carregar_base()["cardapio"]
    termos = {}
    # Percorre cada prato e junta, normalizados, os sinonimos e o nome
    # (sem o trecho entre parenteses) que podem indica-lo.
    for prato in cardapio:
        nome = re.sub(r"\(.*?\)", "", prato["nome"])
        brutos = prato["sinonimos"] + [nome]
        termos[prato["id"]] = {" ".join(_normalizar(t).split()) for t in brutos}

    indice = {}
    # Percorre cada prato e cada um dos seus termos para descobrir quais
    # pratos aquele termo pode indicar.
    for prato in cardapio:
        for termo in termos[prato["id"]]:
            regex = _regex_termo(termo)
            contido = re.compile(r"(?<!\w)" + re.escape(termo) + r"(?!\w)")
            # Percorre o cardapio e marca como candidato o proprio prato e
            # todo prato que tenha um termo contendo este como palavra inteira.
            candidatos = [
                outro["id"] for outro in cardapio
                if outro["id"] == prato["id"]
                or any(contido.search(t) for t in termos[outro["id"]])
            ]
            # O mesmo termo pode vir de mais de um prato: une os candidatos
            # ja registrados com os novos, mantendo a ordem do cardapio.
            anteriores = indice.get(termo, (regex, []))[1]
            unidos = [c for c in (p["id"] for p in cardapio)
                      if c in candidatos or c in anteriores]
            indice[termo] = (regex, unidos)
    # Percorre o indice e o devolve ordenado do termo mais longo ao mais curto.
    return sorted(
        ((t, r, c) for t, (r, c) in indice.items()),
        key=lambda item: len(item[0]), reverse=True,
    )


@lru_cache(maxsize=1)
def _indice_alergenicos() -> list:
    """Lista (sinonimo, regex, valor) do sinonimo mais longo ao mais curto.

    O valor e o id do alergenico, ou ("grupo", termo) para as variacoes de
    alergenicos.termos_ambiguos da base ("frutos do mar").

    Returns:
        list[tuple[str, re.Pattern, str | tuple[str, str]]]: termo, regex e valor.
    """
    secao = _carregar_base()["alergenicos"]
    indice = {}
    # Percorre cada alergenico e cada sinonimo dele (mais o proprio id),
    # registrando o termo normalizado; o primeiro registro de um termo vence.
    for item in secao["itens"].values():
        for sinonimo in item["sinonimos"] + [item["id"].replace("_", " ")]:
            termo = " ".join(_normalizar(sinonimo).split())
            indice.setdefault(termo, item["id"])
    # Percorre os grupos ambiguos ("frutos do mar") e suas variacoes,
    # registrando-os como grupo, sem sobrescrever termos ja cadastrados.
    for grupo in secao.get("termos_ambiguos", []):
        for variacao in grupo["variacoes"] + [grupo["termo"]]:
            termo = " ".join(_normalizar(variacao).split())
            indice.setdefault(termo, ("grupo", grupo["termo"]))
    # Percorre o indice montando o regex de cada termo, do mais longo ao mais curto.
    return sorted(
        ((t, _regex_termo(t), i) for t, i in indice.items()),
        key=lambda item: len(item[0]), reverse=True,
    )


def _sobrepoe(inicio: int, fim: int, ocupados: list) -> bool:
    """Diz se o intervalo [inicio, fim) se sobrepoe a algum intervalo ocupado.

    Args:
        inicio (int): posicao inicial do trecho.
        fim (int): posicao final (exclusiva) do trecho.
        ocupados (list[tuple[int, int]]): intervalos ja usados.

    Returns:
        bool: True se houver sobreposicao.
    """
    # Percorre os intervalos ocupados procurando algum que cruze o novo.
    return any(inicio < f and i < fim for i, f in ocupados)


def _casar_termos(texto: str, indice: list, ocupados: list) -> list:
    """Casa termos do mais longo ao mais curto sem sobreposicao.

    Como o indice vem do termo mais longo ao mais curto, "risoto de frutos do
    mar" ocupa o trecho antes de "frutos do mar" ter a chance de casar.

    Args:
        texto (str): texto normalizado.
        indice (list): saida de _indice_pratos() ou _indice_alergenicos().
        ocupados (list[tuple[int, int]]): intervalos ja usados; a lista e
            alterada no lugar com os novos achados.

    Returns:
        list[tuple[int, int, str, object]]: (inicio, fim, termo, valor) de
        cada achado, em ordem de posicao no texto.
    """
    achados = []
    # Percorre cada termo do indice (do mais longo ao mais curto).
    for termo, regex, valor in indice:
        # Percorre todas as ocorrencias do termo no texto e guarda as que nao
        # caem dentro de um trecho ja ocupado por um termo mais longo.
        for casamento in regex.finditer(texto):
            inicio, fim = casamento.span()
            if not _sobrepoe(inicio, fim, ocupados):
                ocupados.append((inicio, fim))
                achados.append((inicio, fim, termo, valor))
    return sorted(achados)


def _unicos(valores) -> list:
    """Remove repetidos mantendo a ordem da primeira ocorrencia.

    Args:
        valores (Iterable): valores quaisquer (hashable).

    Returns:
        list: valores sem repeticao.
    """
    return list(dict.fromkeys(valores))


@lru_cache(maxsize=1)
def _ids_grupos() -> dict:
    """Termo do grupo ("frutos do mar") -> ids dos alergenicos que ele cobre.

    Returns:
        dict[str, list[str]]: mapeamento lido de alergenicos.termos_ambiguos.
    """
    # Percorre os grupos ambiguos da base, ligando o termo aos ids cobertos.
    return {
        grupo["termo"]: grupo["ids"]
        for grupo in _carregar_base()["alergenicos"].get("termos_ambiguos", [])
    }


def _extrair_pratos_alergenicos(texto: str) -> tuple:
    """Pratos, pratos ambiguos, alergenicos e grupos de alergenicos.

    Prato vence, salvo pista de alergia: "risoto de frutos do mar" e prato;
    "sem frutos do mar" e o grupo. Os ids de um grupo entram em alergenicos.

    Args:
        texto (str): texto normalizado.

    Returns:
        tuple[list[str], dict[str, list[str]], list[str], list[str]]: ids dos
        pratos; termo ambiguo -> ids candidatos; ids dos alergenicos; termos
        dos grupos citados.
    """
    alergenicos = _casar_termos(texto, _indice_alergenicos(), [])
    # Percorre os alergenicos achados e separa os que vem logo depois de uma
    # pista de alergia ("sem", "alergico a"): esses trechos ficam reservados
    # e nao podem virar prato.
    com_pista = [(i, f) for i, f, _, _ in alergenicos if _RE_PISTA_ALERGIA.search(texto[:i])]

    pratos, ambiguos, spans_pratos = [], {}, []
    # Percorre os pratos achados fora dos trechos reservados: termo com um so
    # candidato e prato definido; com varios, fica como ambiguo.
    for inicio, fim, termo, candidatos in _casar_termos(texto, _indice_pratos(), list(com_pista)):
        spans_pratos.append((inicio, fim))
        if len(candidatos) > 1:
            ambiguos.setdefault(termo, candidatos)
        else:
            pratos.append(candidatos[0])

    ids_alergenicos, grupos = [], []
    # Percorre os alergenicos achados e descarta os que fazem parte do nome
    # de um prato ("risoto de camarao" nao e pergunta sobre camarao).
    for inicio, fim, _, valor in alergenicos:
        if _sobrepoe(inicio, fim, spans_pratos):
            continue
        # Grupo ("frutos do mar"): registra o grupo e todos os ids que ele
        # cobre; senao, registra o id do proprio alergenico.
        if isinstance(valor, tuple):
            grupos.append(valor[1])
            ids_alergenicos += _ids_grupos()[valor[1]]
        else:
            ids_alergenicos.append(valor)
    return _unicos(pratos), ambiguos, _unicos(ids_alergenicos), _unicos(grupos)


def _extrair_restricoes(texto: str) -> list:
    """Restricoes alimentares citadas (vegetariano, vegano, sem gluten...).

    Args:
        texto (str): texto normalizado.

    Returns:
        list[str]: ids de _RESTRICOES encontrados, na ordem do dicionario.
    """
    # Percorre cada restricao conhecida e guarda as que tem padrao no texto.
    return [nome for nome, padrao in _RESTRICOES.items() if re.search(padrao, texto)]


def _extrair_categorias(texto: str) -> list:
    """Categorias do cardapio citadas (entrada, sobremesa...).

    Args:
        texto (str): texto normalizado.

    Returns:
        list[str]: ids de _CATEGORIAS encontrados, na ordem do dicionario.
    """
    # Percorre cada categoria conhecida e guarda as que tem padrao no texto.
    return [nome for nome, padrao in _CATEGORIAS.items() if re.search(padrao, texto)]


def _valor(texto: str) -> float:
    """'49,90' -> 49.9.

    Args:
        texto (str): valor com virgula ou ponto decimal.

    Returns:
        float: o valor numerico.
    """
    return float(texto.replace(",", "."))


def _extrair_preco(texto: str) -> dict | None:
    """Faixa de preco e ordem pedidas: {"min", "max", "ordem"}; None se nao ha.

    "ate 50 reais" -> max 50; "acima de 100 reais" -> min 100; "entre 50 e
    100 reais" -> min 50 e max 100; "mais barato"/"barato" -> ordem "barato";
    "mais caro" -> ordem "caro".

    Args:
        texto (str): texto normalizado.

    Returns:
        dict | None: {"min": float | None, "max": float | None,
        "ordem": "caro" | "barato" | None}, ou None sem faixa nem ordem.
    """
    # Sem nenhuma palavra de dinheiro, numeros como "ate 10" nao sao preco.
    if not _RE_CONTEXTO_PRECO.search(texto):
        return None
    minimo = maximo = None
    entre = _RE_PRECO_ENTRE.search(texto)
    # "entre X e Y" define as duas pontas (em qualquer ordem); senao, procura
    # teto e piso separadamente.
    if entre:
        minimo, maximo = sorted((_valor(entre.group(1)), _valor(entre.group(2))))
    else:
        achado = _RE_PRECO_MAX.search(texto)
        maximo = _valor(achado.group(1)) if achado else None
        achado = _RE_PRECO_MIN.search(texto)
        minimo = _valor(achado.group(1)) if achado else None
    # "mais caro" tem prioridade sobre "barato" quando os dois aparecem.
    if _RE_MAIS_CARO.search(texto):
        ordem = "caro"
    elif _RE_MAIS_BARATO.search(texto):
        ordem = "barato"
    else:
        ordem = None
    # Contexto de dinheiro sem faixa nem ordem ("quanto custa?"): nao e filtro.
    if minimo is None and maximo is None and ordem is None:
        return None
    return {"min": minimo, "max": maximo, "ordem": ordem}


def _numero(token: str) -> int:
    """'4' ou 'quatro' -> 4.

    Args:
        token (str): numero em digitos ou por extenso (chave de _NUMEROS).

    Returns:
        int: o valor inteiro.
    """
    return int(token) if token.isdigit() else _NUMEROS[token]


def _extrair_pessoas(texto: str) -> int | None:
    """Numero de pessoas citado na mensagem.

    Args:
        texto (str): texto normalizado.

    Returns:
        int | None: quantidade de pessoas, ou None se nao ha.
    """
    # Percorre os padroes de _RE_PESSOAS em ordem de prioridade.
    for regex, tipo in _RE_PESSOAS:
        # Percorre as ocorrencias do padrao; a primeira valida decide.
        for casamento in regex.finditer(texto):
            # Cada tipo de padrao calcula a quantidade de um jeito.
            if tipo == "dois":
                return 2
            if tipo == "soma":
                return _numero(casamento.group(1)) + _numero(casamento.group(2))
            if tipo == "mais_um":
                return _numero(casamento.group(1)) + 1
            # "pra uma" costuma ser artigo ("pra uma ocasiao"): tenta a proxima.
            if tipo == "n_sem_um" and casamento.group(1) in ("um", "uma"):
                continue
            return _numero(casamento.group(1))
    return None


def _data_valida(ano: int, mes: int, dia: int) -> date | None:
    """Monta a data, ou None se ela nao existe (ex.: 31/02).

    Args:
        ano (int): ano com 4 digitos.
        mes (int): mes de 1 a 12.
        dia (int): dia do mes.

    Returns:
        date | None: a data, ou None se for invalida.
    """
    # date() lanca ValueError para datas impossiveis; aqui isso vira None.
    try:
        return date(ano, mes, dia)
    except ValueError:
        return None


def _proximo_dia_do_mes(hoje: date, dia: int) -> date | None:
    """Proxima data (a partir de hoje) com esse dia do mes.

    Args:
        hoje (date): data de referencia.
        dia (int): dia do mes pedido ("dia 25").

    Returns:
        date | None: a primeira data >= hoje com esse dia, ou None.
    """
    ano, mes = hoje.year, hoje.month
    # Percorre ate 13 meses a partir do atual, procurando o primeiro mes em
    # que esse dia existe e ainda nao passou (ex.: "dia 31" pula meses curtos).
    for _ in range(13):
        candidata = _data_valida(ano, mes, dia)
        if candidata and candidata >= hoje:
            return candidata
        ano, mes = (ano + 1, 1) if mes == 12 else (ano, mes + 1)
    return None


def _dia_mes_sem_ano(hoje: date, dia: int, mes: int) -> date | None:
    """dd/mm sem ano: este ano, ou o proximo se a data ja passou.

    Args:
        hoje (date): data de referencia.
        dia (int): dia do mes.
        mes (int): mes de 1 a 12.

    Returns:
        date | None: a data escolhida, ou None se for invalida.
    """
    candidata = _data_valida(hoje.year, mes, dia)
    # Data que ja passou este ano: vale a do ano que vem.
    if candidata and candidata < hoje:
        candidata = _data_valida(hoje.year + 1, mes, dia)
    return candidata


def _extrair_data(texto: str, hoje: date) -> date | None:
    """Data citada na mensagem, absoluta ou relativa.

    Ordem de prioridade: depois de amanha, amanha, hoje, dd/mm(/aaaa),
    "25 de dezembro", "dia 25" e dia da semana.

    Args:
        texto (str): texto normalizado.
        hoje (date): data de referencia para as datas relativas.

    Returns:
        date | None: a data reconhecida, ou None.
    """
    # Datas relativas simples.
    if _RE_DEPOIS_AMANHA.search(texto):
        return hoje + timedelta(days=2)
    if _RE_AMANHA.search(texto):
        return hoje + timedelta(days=1)
    if _RE_HOJE.search(texto):
        return hoje

    casamento = _RE_DATA_BARRA.search(texto)
    # dd/mm com ano (2 ou 4 digitos) ou sem ano.
    if casamento:
        dia, mes, ano = casamento.groups()
        if ano:
            ano = int(ano) + (2000 if len(ano) == 2 else 0)
            return _data_valida(ano, int(mes), int(dia))
        return _dia_mes_sem_ano(hoje, int(dia), int(mes))

    casamento = _RE_DATA_MES.search(texto)
    # "25 de dezembro", com ou sem ano.
    if casamento:
        dia, mes = _numero(casamento.group(1)), _MESES.index(casamento.group(2)) + 1
        if casamento.group(3):
            return _data_valida(int(casamento.group(3)), mes, dia)
        return _dia_mes_sem_ano(hoje, dia, mes)

    casamento = _RE_DIA_N.search(texto)
    # "dia 25": proxima ocorrencia desse dia.
    if casamento:
        return _proximo_dia_do_mes(hoje, int(casamento.group(1)))

    casamento = _RE_DIA_SEMANA.search(texto)
    # Dia da semana: o proximo (hoje conta, salvo "proximo"/"que vem").
    if casamento:
        proximo, nome, que_vem = casamento.groups()
        delta = (_DIAS_SEMANA.index(nome) - hoje.weekday()) % 7
        if delta == 0 and (proximo or que_vem):
            delta = 7
        return hoje + timedelta(days=delta)
    return None


def _extrair_periodo(texto: str) -> str | None:
    """Periodo do dia citado: "almoco" ou "jantar".

    Args:
        texto (str): texto normalizado.

    Returns:
        str | None: "almoco", "jantar" ou None.
    """
    casamento = _RE_PERIODO.search(texto)
    if not casamento:
        return None
    return "almoco" if casamento.group("almoco") else "jantar"


def _formatar(hora: int, minuto: int) -> str:
    """Formata hora e minuto como "HH:MM".

    Args:
        hora (int): hora de 0 a 23.
        minuto (int): minuto de 0 a 59.

    Returns:
        str: horario com dois digitos em cada parte.
    """
    return f"{hora:02d}:{minuto:02d}"


def _extrair_horario(texto: str, periodo: str | None) -> tuple:
    """Retorna (horario, horario_ambiguo); no maximo um dos dois preenchido.

    "8h" sem periodo e ambiguo ("08:00|20:00"); com "da noite" ou com o
    periodo "jantar" na mesma mensagem, vira "20:00".

    Args:
        texto (str): texto normalizado.
        periodo (str | None): periodo de _extrair_periodo(), usado para
            desfazer a ambiguidade de horas de 1 a 11.

    Returns:
        tuple[str | None, str | None]: ("HH:MM", None), (None, "HH:MM|HH:MM")
        ou (None, None).
    """
    casamento = _RE_MEIO_DIA.search(texto)
    # "meio dia" e "meia noite" (com "e meia" opcional) tem hora fixa.
    if casamento:
        hora = 12 if casamento.group(1).startswith("meio") else 0
        return _formatar(hora, 30 if casamento.group(2) else 0), None

    # Percorre cada numero que pode ser hora; o primeiro valido decide.
    for casamento in _RE_HORA.finditer(texto):
        g = casamento.groupdict()
        # Numero solto, sem "as", "h", ":", "e meia" nem periodo: nao e hora
        # (pode ser numero de pessoas).
        if not any(g[k] for k in ("marc", "hsep", "m2", "emin", "per")):
            continue
        hora = _numero(g["h"])
        minuto_txt = g["m1"] or g["m2"] or g["emin"]
        # Minutos: ausentes (0), em digitos ou por extenso ("e meia").
        if minuto_txt is None:
            minuto = 0
        elif minuto_txt.isdigit():
            minuto = int(minuto_txt)
        else:
            minuto = _MINUTOS_EXTENSO[minuto_txt]
        # Hora ou minuto impossivel: procura a proxima ocorrencia.
        if hora > 23 or minuto > 59:
            continue

        # Periodo explicito ("da noite"): converte para 24h e encerra.
        if g["per"]:
            if g["per"] in ("tarde", "noite") and 1 <= hora <= 11:
                hora += 12
            return _formatar(hora, minuto), None
        # Ja esta em 24h (0, 12-23) ou foi escrita com zero ("08h").
        if hora == 0 or hora >= 12 or g["h"].startswith("0"):
            return _formatar(hora, minuto), None
        # Periodo citado em outro ponto da mensagem desfaz a ambiguidade
        # ("almoco as 2" e 14h; "jantar as 8" e 20h).
        if periodo == "jantar" or (periodo == "almoco" and hora <= 4):
            return _formatar(hora + 12, minuto), None
        if periodo == "almoco":
            return _formatar(hora, minuto), None
        # Sem nenhuma pista: devolve as duas leituras para o dialogo perguntar.
        return None, f"{_formatar(hora, minuto)}|{_formatar(hora + 12, minuto)}"
    return None, None


def _extrair_nome(original: str, texto: str) -> str | None:
    """Nome apos 'em nome de', 'meu nome e', 'me chamo' ou 'reserva pro'.

    Junta ate 4 palavras depois do gatilho, aceitando conectores no meio
    ("Maria da Silva") e parando em palavras comuns, datas ou numeros. O nome
    sai do texto original (para manter acentos), com a inicial maiuscula.

    Args:
        original (str): texto original (mesmo comprimento do normalizado).
        texto (str): texto normalizado.

    Returns:
        str | None: o nome formatado, ou None se nao ha.
    """
    # Percorre cada gatilho de nome encontrado na mensagem.
    for gatilho in _RE_GATILHO_NOME.finditer(texto):
        posicao, palavras, pendentes = gatilho.end(), [], []
        # Le palavra a palavra depois do gatilho, ate juntar 4 palavras ou
        # achar uma palavra que encerra o nome.
        while len(palavras) < 4:
            casamento = _RE_PALAVRA.match(texto, posicao)
            if not casamento:
                break
            token = casamento.group(1)
            inicio, fim = casamento.span(1)
            # Conector depois de uma palavra do nome fica pendente: so entra
            # se vier outra palavra do nome depois dele.
            if token in _CONECTORES_NOME and palavras:
                pendentes.append(original[inicio:fim].lower())
            # Palavra comum, ou conector logo no inicio: o nome acabou.
            elif token in _PARADAS_NOME or token in _CONECTORES_NOME:
                break
            # Palavra do nome: entra com a inicial maiuscula, junto com os
            # conectores pendentes.
            else:
                bruto = original[inicio:fim]
                palavras.extend(pendentes)
                palavras.append(bruto[0].upper() + bruto[1:].lower())
                pendentes = []
            posicao = fim
        if palavras:
            return " ".join(palavras)
    return None


def extrair_entidades(texto: str, referencia: datetime | None = None) -> dict:
    """Extrai pratos, alergenicos (e grupos), restricoes, categorias, preco,
    pessoas, data, horario, periodo e nome.

    `referencia` e o "agora" usado para datas relativas (padrao: agora no
    FUSO_HORARIO). Sempre devolve todas as chaves, com None ou vazio.

    Args:
        texto (str): mensagem original do cliente (None e tratado como "").
        referencia (datetime | None): instante de referencia para "hoje",
            "amanha" e dias da semana.

    Returns:
        dict: chaves "pratos", "pratos_ambiguos", "alergenicos",
        "grupos_alergenicos", "restricoes", "categorias", "preco", "pessoas",
        "data" (ISO), "dia_semana", "horario", "horario_ambiguo", "periodo"
        e "nome".
    """
    # Sem referencia (uso real), vale o relogio atual no fuso do restaurante.
    if referencia is None:
        referencia = datetime.now(ZoneInfo(FUSO_HORARIO))
    normalizado = _normalizar(texto or "")

    pratos, pratos_ambiguos, alergenicos, grupos = _extrair_pratos_alergenicos(normalizado)
    data = _extrair_data(normalizado, referencia.date())
    periodo = _extrair_periodo(normalizado)
    horario, horario_ambiguo = _extrair_horario(normalizado, periodo)

    return {
        "pratos": pratos,
        "pratos_ambiguos": pratos_ambiguos,
        "alergenicos": alergenicos,
        "grupos_alergenicos": grupos,
        "restricoes": _extrair_restricoes(normalizado),
        "categorias": _extrair_categorias(normalizado),
        "preco": _extrair_preco(normalizado),
        "pessoas": _extrair_pessoas(normalizado),
        "data": data.isoformat() if data else None,
        "dia_semana": _DIAS_SEMANA[data.weekday()] if data else None,
        "horario": horario,
        "horario_ambiguo": horario_ambiguo,
        "periodo": periodo,
        "nome": _extrair_nome(texto or "", normalizado),
    }
