"""Valida a base de conhecimento (dados/base_conhecimento.json).

Responsabilidade na arquitetura: protege a fonte de verdade das respostas.
Todo texto factual da Maresia (cardapio, alergenicos, funcionamento, regras
de reserva) sai da base; um erro nela vira resposta errada para o cliente,
inclusive sobre alergenicos. Este script barra esses erros antes de subir o
servidor.

Verifica JSON valido em UTF-8, indentacao de 2 espacos, chaves sem acento,
cardapio com exatamente 23 pratos e ids unicos, alergenicos citados nos
pratos, coerencia dos booleanos, funcionamento (segunda fechada, horarios
HH:MM), regras de reserva, intencoes e temas reservados (pix, pagamento,
delivery, entrega). Onibus nao e reservado na base: como_chegar.onibus
orienta o transporte publico, mas o tema continua fora do treino
(scripts/checar_dataset.py). Imprime um resumo.
Retorna codigo de saida 1 se encontrar algum erro.

Uso: python scripts/checar_base.py [caminho_do_json]
"""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

# Caminho padrao da base e limites esperados.
CAMINHO_PADRAO = Path(__file__).resolve().parent.parent / "dados" / "base_conhecimento.json"
TOTAL_PRATOS = 23
MAX_PESSOAS = 10
# Intencoes que precisam existir na lista "intencoes" da base.
INTENCOES_OBRIGATORIAS = (
    "cardapio_alergenicos",
    "reserva",
    "horario_localizacao",
    "fora_escopo",
)
# RDC 26/2015 da ANVISA + moluscos e gergelim.
ALERGENICOS_OBRIGATORIOS = (
    "trigo_gluten",
    "crustaceos",
    "ovos",
    "peixes",
    "amendoim",
    "soja",
    "leite",
    "castanhas",
    "latex_natural",
    "moluscos",
    "gergelim",
)
# Alergenicos incompativeis com prato vegetariano / vegano.
ANIMAIS_MARINHOS = {"peixes", "crustaceos", "moluscos"}
DE_ORIGEM_ANIMAL = ANIMAIS_MARINHOS | {"leite", "ovos"}
# Dias esperados em funcionamento.dias.
DIAS = ("segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo")
# Campos obrigatorios de cada prato e o tipo aceito para cada um.
CAMPOS_PRATO = {
    "id": str,
    "nome": str,
    "categoria": str,
    "descricao": str,
    "preco": (int, float),
    "serve_pessoas": int,
    "sinonimos": list,
    "alergenicos": list,
    "pode_conter": list,
    "vegetariano": bool,
    "vegano": bool,
    "sem_gluten": bool,
    "sem_lactose": bool,
}
# Categorias validas de prato.
CATEGORIAS = {"entrada", "prato_principal", "acompanhamento", "salada", "sobremesa"}
# Temas reservados para o desafio ao vivo e para os casos de teste
# (ver dados/LEIAME_dados.md). Aplicados ao texto normalizado.
TEMAS_RESERVADOS = {
    "pix": r"pix",
    "pagamento": r"pagamentos?",
    "delivery": r"delivery",
    "entrega": r"entreg\w*",
}
# Unico emoji aceito nos textos (no maximo um por texto).
EMOJI_PERMITIDO = "\U0001F30A"  # 🌊
FAIXAS_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿]")
# Horario HH:MM valido (00:00 a 23:59).
PADRAO_HORA = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
# Identificador em snake_case, so ASCII minusculo.
PADRAO_ID = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")


def normalizar(texto):
    """Minusculas, sem acento, sem pontuacao e com espacos simples.

    Args:
        texto (str): texto original.

    Returns:
        str: texto normalizado.
    """
    texto = unicodedata.normalize("NFKD", texto.lower())
    # Percorre os caracteres decompostos descartando as marcas de acento.
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^\w\s]", " ", texto)
    return " ".join(texto.split())


def minutos(hora):
    """Converte 'HH:MM' em minutos desde a meia-noite.

    Args:
        hora (str): horario "HH:MM".

    Returns:
        int: minutos desde a meia-noite.
    """
    horas, mins = hora.split(":")
    return int(horas) * 60 + int(mins)


def percorrer(no, caminho="$"):
    """Gera (caminho, chave, valor) para todo o JSON.

    Args:
        no (object): no atual do JSON.
        caminho (str): caminho do no, no estilo "$.cardapio[0]".

    Yields:
        tuple[str, str, object]: caminho do objeto pai, chave e valor.
    """
    # Objeto: percorre cada chave, gera a entrada e desce no valor.
    if isinstance(no, dict):
        for chave, valor in no.items():
            yield caminho, chave, valor
            yield from percorrer(valor, f"{caminho}.{chave}")
    # Lista: percorre cada item pelo indice e desce nele.
    elif isinstance(no, list):
        for indice, valor in enumerate(no):
            yield from percorrer(valor, f"{caminho}[{indice}]")


def textos(no):
    """Gera todas as strings (chaves e valores) do JSON.

    Args:
        no (object): no atual do JSON.

    Yields:
        str: cada chave e cada valor de texto encontrado.
    """
    # Objeto: percorre cada chave, gera a chave e desce no valor.
    if isinstance(no, dict):
        for chave, valor in no.items():
            yield chave
            yield from textos(valor)
    # Lista: percorre cada item e desce nele.
    elif isinstance(no, list):
        for valor in no:
            yield from textos(valor)
    elif isinstance(no, str):
        yield no


def checar_formato(bruto, erros):
    """Indentacao com espacos em multiplos de 2 e sem tabulacao.

    Args:
        bruto (str): conteudo do arquivo como texto.
        erros (list[str]): lista de erros, alterada no lugar.
    """
    # Percorre cada linha do arquivo conferindo o recuo inicial.
    for numero, linha in enumerate(bruto.splitlines(), start=1):
        recuo = linha[: len(linha) - len(linha.lstrip())]
        if "\t" in recuo:
            erros.append(f"linha {numero}: tabulacao na indentacao")
        elif len(recuo) % 2:
            erros.append(f"linha {numero}: indentacao nao e multipla de 2")


def checar_chaves(base, erros):
    """Chaves em portugues sem acento (ASCII, minusculas, snake_case).

    Args:
        base (dict): base de conhecimento.
        erros (list[str]): lista de erros, alterada no lugar.
    """
    # Percorre todas as chaves do JSON, em qualquer profundidade.
    for caminho, chave, _ in percorrer(base):
        if not PADRAO_ID.match(chave):
            erros.append(f"{caminho}: chave '{chave}' fora do padrao snake_case sem acento")


def checar_cardapio(base, ids_alergenicos, erros):
    """Quantidade, ids, campos, alergenicos e coerencia dos booleanos.

    Args:
        base (dict): base de conhecimento.
        ids_alergenicos (set[str]): ids cadastrados em "alergenicos".
        erros (list[str]): lista de erros, alterada no lugar.

    Returns:
        list: o cardapio lido (vazio se ausente ou invalido).
    """
    cardapio = base.get("cardapio")
    if not isinstance(cardapio, list):
        erros.append("cardapio: ausente ou nao e lista")
        return []
    if len(cardapio) != TOTAL_PRATOS:
        erros.append(f"cardapio: {len(cardapio)} pratos, esperado {TOTAL_PRATOS}")

    # Percorre os pratos validos contando quantas vezes cada id aparece.
    contagem_ids = Counter(prato.get("id") for prato in cardapio if isinstance(prato, dict))
    # Percorre a contagem procurando ids repetidos.
    for id_prato, vezes in contagem_ids.items():
        if vezes > 1:
            erros.append(f"cardapio: id '{id_prato}' repetido {vezes} vezes")

    # Percorre cada prato validando campos, valores e coerencia.
    for indice, prato in enumerate(cardapio):
        if not isinstance(prato, dict):
            erros.append(f"cardapio[{indice}]: nao e objeto")
            continue
        rotulo = prato.get("id", f"cardapio[{indice}]")
        # Percorre os campos obrigatorios conferindo presenca e tipo.
        for campo, tipo in CAMPOS_PRATO.items():
            valor = prato.get(campo)
            # bool e subclasse de int: nao aceitar True como numero.
            if not isinstance(valor, tipo) or (tipo is not bool and isinstance(valor, bool)):
                erros.append(f"{rotulo}: campo '{campo}' ausente ou com tipo errado")
        # Percorre os campos de novo: com algum tipo errado, as checagens
        # seguintes quebrariam, entao o prato e pulado.
        if any(not isinstance(prato.get(c), CAMPOS_PRATO[c]) for c in CAMPOS_PRATO):
            continue

        if not PADRAO_ID.match(prato["id"]):
            erros.append(f"{rotulo}: id nao esta em snake_case")
        if prato["categoria"] not in CATEGORIAS:
            erros.append(f"{rotulo}: categoria '{prato['categoria']}' invalida")
        if prato["preco"] <= 0:
            erros.append(f"{rotulo}: preco deve ser positivo")
        if prato["serve_pessoas"] < 1:
            erros.append(f"{rotulo}: serve_pessoas deve ser >= 1")
        if not prato["sinonimos"]:
            erros.append(f"{rotulo}: sinonimos vazio")

        alerg = set(prato["alergenicos"])
        contem = set(prato["pode_conter"])
        # Percorre os alergenicos citados no prato que nao existem na base.
        for id_alerg in sorted((alerg | contem) - ids_alergenicos):
            erros.append(f"{rotulo}: alergenico '{id_alerg}' nao existe em 'alergenicos'")
        # Percorre os alergenicos que estao, ao mesmo tempo, na receita e em "pode conter".
        for id_alerg in sorted(alerg & contem):
            erros.append(f"{rotulo}: '{id_alerg}' esta em alergenicos e em pode_conter")

        # Coerencia: "sem" exige ausencia tambem em pode_conter (criterio seguro).
        if prato["sem_gluten"] != ("trigo_gluten" not in alerg | contem):
            erros.append(f"{rotulo}: sem_gluten incoerente com trigo_gluten")
        if prato["sem_lactose"] != ("leite" not in alerg | contem):
            erros.append(f"{rotulo}: sem_lactose incoerente com leite")
        if prato["vegetariano"] and alerg & ANIMAIS_MARINHOS:
            erros.append(f"{rotulo}: vegetariano=true com {sorted(alerg & ANIMAIS_MARINHOS)}")
        if prato["vegano"] and alerg & DE_ORIGEM_ANIMAL:
            erros.append(f"{rotulo}: vegano=true com {sorted(alerg & DE_ORIGEM_ANIMAL)}")
        if prato["vegano"] and not prato["vegetariano"]:
            erros.append(f"{rotulo}: vegano=true exige vegetariano=true")
    return cardapio


def checar_alergenicos(base, erros):
    """Os 11 alergenicos obrigatorios, com id, nome, sinonimos e aviso.

    Args:
        base (dict): base de conhecimento.
        erros (list[str]): lista de erros, alterada no lugar.

    Returns:
        set[str]: ids dos alergenicos cadastrados.
    """
    secao = base.get("alergenicos")
    if not isinstance(secao, dict):
        erros.append("alergenicos: ausente ou nao e objeto")
        return set()
    if not str(secao.get("aviso_padrao", "")).strip():
        erros.append("alergenicos: aviso_padrao ausente")
    itens = secao.get("itens", {})
    # Percorre os alergenicos obrigatorios conferindo se cada um foi cadastrado.
    for id_alerg in ALERGENICOS_OBRIGATORIOS:
        if id_alerg not in itens:
            erros.append(f"alergenicos: falta '{id_alerg}'")
    # Percorre os alergenicos cadastrados validando id, nome e sinonimos.
    for chave, item in itens.items():
        if item.get("id") != chave:
            erros.append(f"alergenicos.{chave}: id interno diferente da chave")
        if not item.get("nome") or not item.get("sinonimos"):
            erros.append(f"alergenicos.{chave}: nome ou sinonimos vazio")
        # Percorre os sinonimos: "frutos do mar" e grupo, nao sinonimo de um so.
        for sinonimo in item.get("sinonimos", []):
            if normalizar(sinonimo).startswith("fruto"):
                erros.append(f"alergenicos.{chave}: 'frutos do mar' nao pode ser sinonimo")
    # Percorre os grupos ambiguos e cada id que eles cobrem, exigindo que exista.
    for termo in secao.get("termos_ambiguos", []):
        for id_alerg in termo.get("ids", []):
            if id_alerg not in itens:
                erros.append(f"termos_ambiguos '{termo.get('termo')}': id '{id_alerg}' inexistente")
    return set(itens)


def checar_funcionamento(base, erros):
    """Segunda fechada, demais dias com turnos HH:MM coerentes.

    Args:
        base (dict): base de conhecimento.
        erros (list[str]): lista de erros, alterada no lugar.

    Returns:
        list[tuple[str, str, int]]: (dia, turno, duracao em minutos) de cada
        turno valido, usado em checar_reserva().
    """
    dias = base.get("funcionamento", {}).get("dias", {})
    turnos = []
    # Percorre os dias da semana validando a configuracao de cada um.
    for dia in DIAS:
        info = dias.get(dia)
        if not isinstance(info, dict):
            erros.append(f"funcionamento: falta o dia '{dia}'")
            continue
        if dia == "segunda" and (info.get("aberto") or info.get("almoco") or info.get("jantar")):
            erros.append("funcionamento: segunda-feira deve estar FECHADO")
        if info.get("aberto") and not (info.get("almoco") or info.get("jantar")):
            erros.append(f"funcionamento.{dia}: aberto sem nenhum turno")
        # Percorre os dois turnos do dia validando formato e ordem dos horarios.
        for turno in ("almoco", "jantar"):
            faixa = info.get(turno)
            if faixa is None:
                continue
            abre, fecha = faixa.get("abre", ""), faixa.get("fecha", "")
            if not (PADRAO_HORA.match(abre) and PADRAO_HORA.match(fecha)):
                erros.append(f"funcionamento.{dia}.{turno}: horario fora do formato HH:MM")
            elif minutos(abre) >= minutos(fecha):
                erros.append(f"funcionamento.{dia}.{turno}: abre >= fecha")
            else:
                turnos.append((dia, turno, minutos(fecha) - minutos(abre)))
    if not str(base.get("funcionamento", {}).get("observacao_feriados", "")).strip():
        erros.append("funcionamento: observacao_feriados ausente")
    return turnos


def checar_reserva(base, turnos, erros):
    """max_pessoas, antecedencia, janela e politicas.

    Args:
        base (dict): base de conhecimento.
        turnos (list[tuple[str, str, int]]): saida de checar_funcionamento().
        erros (list[str]): lista de erros, alterada no lugar.
    """
    reserva = base.get("reserva", {})
    if reserva.get("max_pessoas") != MAX_PESSOAS:
        erros.append(f"reserva: max_pessoas = {reserva.get('max_pessoas')}, esperado {MAX_PESSOAS}")
    if reserva.get("antecedencia_minima_horas") != 1:
        erros.append("reserva: antecedencia_minima_horas deve ser 1")
    folga = reserva.get("janela", {}).get("ultima_reserva_minutos_antes_fechar")
    # Folga invalida, ou valida: confere que nenhum turno fica sem janela de reserva.
    if not isinstance(folga, int) or folga < 0:
        erros.append("reserva: janela.ultima_reserva_minutos_antes_fechar invalida")
    else:
        # Percorre os turnos: a folga precisa ser menor que a duracao do turno.
        for dia, turno, duracao in turnos:
            if folga >= duracao:
                erros.append(f"reserva: janela vazia em {dia}/{turno}")
    # Percorre os campos de politica obrigatorios.
    for campo in ("tolerancia_atraso_minutos", "politica_alteracao", "politica_cancelamento"):
        if not reserva.get(campo):
            erros.append(f"reserva: campo '{campo}' ausente")


def checar_respostas(base, erros):
    """Intencoes obrigatorias, 2-3 respostas fixas e uso de emoji.

    Args:
        base (dict): base de conhecimento.
        erros (list[str]): lista de erros, alterada no lugar.
    """
    intencoes = base.get("intencoes", [])
    # Percorre as intencoes pegando o nome de cada uma.
    nomes = [item.get("intencao") for item in intencoes]
    # Percorre as intencoes obrigatorias conferindo se existem.
    for nome in INTENCOES_OBRIGATORIAS:
        if nome not in nomes:
            erros.append(f"intencoes: falta '{nome}'")
    # Percorre a contagem de nomes procurando intencoes repetidas.
    for nome, vezes in Counter(nomes).items():
        if vezes > 1:
            erros.append(f"intencoes: '{nome}' repetida")
    # Percorre as intencoes validando o formato de frases e respostas fixas.
    for item in intencoes:
        nome = item.get("intencao")
        if not isinstance(item.get("frases"), list):
            erros.append(f"intencoes.{nome}: 'frases' deve ser lista")
        respostas = item.get("respostas_fixas", [])
        if nome in INTENCOES_OBRIGATORIAS and not 2 <= len(respostas) <= 3:
            erros.append(f"intencoes.{nome}: esperado 2 a 3 respostas_fixas")
    # Percorre as secoes de mensagens gerais exigindo conteudo.
    for chave in ("fallback", "esclarecimento", "encaminhamento_humano"):
        if not base.get(chave):
            erros.append(f"'{chave}' ausente ou vazio")

    # Percorre todos os textos da base conferindo o uso de emoji.
    for texto in textos(base):
        emojis = FAIXAS_EMOJI.findall(texto)
        # Percorre os emojis achados procurando algum diferente do permitido.
        if any(e != EMOJI_PERMITIDO for e in emojis):
            erros.append(f"emoji nao permitido em '{texto[:50]}'")
        if texto.count(EMOJI_PERMITIDO) > 1:
            erros.append(f"mais de um emoji em '{texto[:50]}'")


def checar_temas(base, erros):
    """Nenhuma mencao a temas reservados em chaves ou valores.

    Args:
        base (dict): base de conhecimento.
        erros (list[str]): lista de erros, alterada no lugar.
    """
    # Percorre todos os textos da base (chaves e valores).
    for texto in textos(base):
        chave = normalizar(texto)
        # Percorre os temas reservados procurando algum no texto.
        for tema, padrao in TEMAS_RESERVADOS.items():
            if re.search(rf"\b{padrao}\b", chave):
                erros.append(f"tema reservado '{tema}' em '{texto[:60]}'")


def checar(caminho):
    """Valida a base e devolve (lista de erros, resumo).

    Args:
        caminho (str | Path): arquivo JSON da base.

    Returns:
        tuple[list[str], dict]: erros encontrados e resumo de contagens
        (resumo vazio se o arquivo nao pode ser lido).
    """
    erros = []
    resumo = {}
    # Arquivo ausente, fora de UTF-8 ou JSON invalido: reporta e para.
    try:
        bruto = Path(caminho).read_text(encoding="utf-8")
        base = json.loads(bruto)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"nao foi possivel ler {caminho}: {exc}"], resumo
    if not isinstance(base, dict):
        return ["raiz do JSON deve ser um objeto"], resumo

    checar_formato(bruto, erros)
    checar_chaves(base, erros)
    ids_alergenicos = checar_alergenicos(base, erros)
    cardapio = checar_cardapio(base, ids_alergenicos, erros)
    turnos = checar_funcionamento(base, erros)
    checar_reserva(base, turnos, erros)
    checar_respostas(base, erros)
    checar_temas(base, erros)

    # Percorre o cardapio guardando so os pratos que sao objetos.
    pratos = [p for p in cardapio if isinstance(p, dict)]
    # Cada contagem do resumo percorre os pratos somando os que tem o atributo.
    resumo = {
        "pratos": len(pratos),
        "por categoria": dict(sorted(Counter(p.get("categoria") for p in pratos).items())),
        "vegetarianos": sum(bool(p.get("vegetariano")) for p in pratos),
        "veganos": sum(bool(p.get("vegano")) for p in pratos),
        "sem gluten": sum(bool(p.get("sem_gluten")) for p in pratos),
        "sem lactose": sum(bool(p.get("sem_lactose")) for p in pratos),
        "alergenicos cadastrados": len(ids_alergenicos),
        "turnos de funcionamento": len(turnos),
        "intencoes": len(base.get("intencoes", [])),
    }
    return erros, resumo


def main(argv):
    """Valida a base e imprime o resumo e os erros.

    Args:
        argv (list[str]): argumentos da linha de comando (caminho opcional).

    Returns:
        int: 0 sem erros; 1 com algum erro.
    """
    caminho = Path(argv[1]) if len(argv) > 1 else CAMINHO_PADRAO
    erros, resumo = checar(caminho)

    print(f"Arquivo: {caminho}")
    # Percorre o resumo imprimindo cada contagem.
    for chave, valor in resumo.items():
        print(f"  {chave:<25} {valor}")

    if erros:
        print(f"\n{len(erros)} erro(s) encontrado(s):")
        # Percorre os erros imprimindo um por linha.
        for erro in erros:
            print(f"  - {erro}")
        return 1
    print("\nNenhum erro encontrado.")
    return 0


# Execucao direta: o codigo de saida indica se a checagem passou.
if __name__ == "__main__":
    sys.exit(main(sys.argv))
