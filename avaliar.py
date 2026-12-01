"""Avaliacao cega da Maresia sobre os 34 casos de dados/casos_teste.csv.

Responsabilidade na arquitetura: mede o chatbot inteiro (regras,
classificador, entidades, base e dialogo), e nao so o classificador. Gera
as evidencias de validacao e analise de resultados: taxa de acerto por
categoria, taxas de decisao (recusa, nao entendi, esclarecimento,
encaminhamento), metricas por intencao da validacao cruzada, curva de
limiar, comparacao de abordagens, verificacao de vazamento e a analise de
cada falha.

Uso:
    python avaliar.py

Cada caso roda numa conversa nova (GerenciadorDialogo + EstadoConversa),
com "agora" fixo em quarta 18/11/2026 18:00 (America/Sao_Paulo) e sorteio
com semente fixa, entao duas execucoes geram arquivos identicos.
O avaliador so mede: nao altera casos, dados, modelo nem dialogo.

Saidas em resultados/: resultados_casos.csv, matriz_testes.md,
resumo_metricas.json, metricas_completas.json, matriz_confusao.png,
limiar_confianca.csv/.png, comparacao_abordagens.csv/.png e
verificacao_vazamento.csv.
"""

import csv
import importlib.util
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.naive_bayes import MultinomialNB  # noqa: E402

import chatbot.modelo as modelo_mod  # noqa: E402
from chatbot.config import (  # noqa: E402
    ARQUIVO_MODELO,
    CAMINHO_DATASET,
    FOLDS_VALIDACAO,
    FUSO_HORARIO,
    SEMENTE,
)
from chatbot.dialogo import EstadoConversa, GerenciadorDialogo, carregar_base  # noqa: E402
from treinar import metricas_por_intencao  # noqa: E402

# Raiz do repositorio e pasta padrao das saidas.
_RAIZ = Path(__file__).resolve().parent
PASTA_RESULTADOS = _RAIZ / "resultados"

# scripts/ nao e um pacote: carrega o checador dos casos pelo caminho
# (mesmo jeito de testes/test_casos_teste.py) para reaproveitar a leitura,
# a normalizacao e a medida de similaridade.
_spec = importlib.util.spec_from_file_location(
    "checar_casos_teste", _RAIZ / "scripts" / "checar_casos_teste.py"
)
checar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checar)

# "Agora" dos casos de teste (ver dados/LEIAME_dados.md, Data de referencia).
AGORA_REFERENCIA = datetime(2026, 11, 18, 18, 0, tzinfo=ZoneInfo(FUSO_HORARIO))
# Limiares testados na varredura: o laco gera 9 valores de 0,30 a 0,70.
LIMIARES = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0,30 ... 0,70
# Rotulo usado na matriz de confusao quando a resposta nao tem intencao.
SEM_INTENCAO = "nenhuma"
# Linhas/colunas da matriz de confusao dos casos.
ROTULOS_CONFUSAO = list(checar.INTENCOES_DOMINIO) + ["fora_escopo", SEM_INTENCAO]

# Colunas de resultados/resultados_casos.csv, na ordem gravada.
COLUNAS_CASOS = [
    "id",
    "categoria",
    "contexto",
    "mensagem",
    "tipo_esperado",
    "intencao_esperada",
    "resposta_deve_conter",
    "tipo_obtido",
    "intencao_obtida",
    "confianca",
    "margem",
    "encaminhado",
    "passou",
    "motivo_falha",
    "resposta",
]

# Paleta (categorica em ordem fixa + tinta de texto) dos graficos.
_COR_1, _COR_2, _COR_3 = "#2a78d6", "#eb6834", "#1baf7a"
_TINTA, _TINTA_SECUNDARIA, _GRADE = "#0b0b0b", "#52514e", "#e4e3df"


# --- Formatacao ---------------------------------------------------------------


def _num(valor) -> str:
    """Float com 4 casas (ponto decimal) para CSV; vazio se None.

    Args:
        valor (float | None): valor numerico.

    Returns:
        str: valor formatado, ou "" para None.
    """
    return "" if valor is None else f"{valor:.4f}"


def _pct(acertos: int, total: int) -> str:
    """Percentual com virgula decimal, ex.: '76,5%'.

    Args:
        acertos (int): numerador.
        total (int): denominador.

    Returns:
        str: percentual com 1 casa, ou "-" se total for zero.
    """
    return f"{100 * acertos / total:.1f}%".replace(".", ",") if total else "-"


def _placar(acertos: int, total: int) -> str:
    """Ex.: '26/34 = 76,5%'.

    Args:
        acertos (int): numerador.
        total (int): denominador.

    Returns:
        str: fracao seguida do percentual.
    """
    return f"{acertos}/{total} = {_pct(acertos, total)}"


# --- Avaliacao dos casos ------------------------------------------------------


def criar_gerenciador(modelo, base: dict | None = None) -> GerenciadorDialogo:
    """GerenciadorDialogo com relogio fixo e sorteio com semente fixa.

    Args:
        modelo (Pipeline): classificador treinado.
        base (dict | None): base de conhecimento (carregada se None).

    Returns:
        GerenciadorDialogo: gerenciador deterministico para a avaliacao.
    """
    return GerenciadorDialogo(
        modelo,
        base,
        aleatorio=random.Random(SEMENTE),
        agora=lambda: AGORA_REFERENCIA,
    )


def _margem(probabilidades: dict[str, float]) -> float | None:
    """Diferenca entre a 1a e a 2a probabilidade (None sem classificador).

    Args:
        probabilidades (dict[str, float]): probabilidades da resposta.

    Returns:
        float | None: margem, ou None se ha menos de 2 intencoes.
    """
    # Resposta de regra (sem classificador) nao tem margem.
    if len(probabilidades) < 2:
        return None
    primeira, segunda = sorted(probabilidades.values(), reverse=True)[:2]
    return primeira - segunda


def avaliar_caso(modelo, caso: dict, base: dict | None = None) -> dict:
    """Roda um caso numa conversa nova e confere tipo, intencao e texto.

    Args:
        modelo (Pipeline): classificador treinado.
        caso (dict): linha de dados/casos_teste.csv.
        base (dict | None): base de conhecimento.

    Returns:
        dict: uma linha de resultado com as chaves de COLUNAS_CASOS
        ("passou" e "encaminhado" como bool).
    """
    gerente = criar_gerenciador(modelo, base)
    estado = EstadoConversa()
    contexto = caso["contexto"]
    # Percorre as mensagens de contexto do caso (separadas por " || ") e as
    # envia antes, para montar o estado da conversa que o caso exige.
    for anterior in contexto.split(checar.SEPARADOR_CONTEXTO) if contexto else []:
        gerente.responder(anterior, estado)
    resposta = gerente.responder(caso["mensagem"], estado)

    tipos = caso["tipo_esperado"].split("|")
    intencao_esperada = caso["intencao_esperada"]
    trecho = caso["resposta_deve_conter"]
    motivos = []
    # O caso so passa se as tres conferencias passarem; cada falha vira um motivo.
    if resposta.tipo not in tipos:
        motivos.append(f"tipo: esperado {caso['tipo_esperado']}, obtido {resposta.tipo}")
    if intencao_esperada and resposta.intencao != intencao_esperada:
        motivos.append(
            f"intencao: esperada {intencao_esperada}, obtida {resposta.intencao or SEM_INTENCAO}"
        )
    if trecho and trecho not in checar.normalizar_trecho(resposta.texto):
        motivos.append(f"texto: falta '{trecho}'")

    return {
        "id": caso["id"],
        "categoria": caso["categoria"],
        "contexto": contexto,
        "mensagem": caso["mensagem"],
        "tipo_esperado": caso["tipo_esperado"],
        "intencao_esperada": intencao_esperada,
        "resposta_deve_conter": trecho,
        "tipo_obtido": resposta.tipo,
        "intencao_obtida": resposta.intencao or "",
        "confianca": resposta.confianca,
        "margem": _margem(resposta.probabilidades),
        # Pelo estado, nao pelo tipo: o 1o turno da reserva que encaminha um
        # grupo grande sai como "aceita" (ver ANALISE_FALHAS["T32"]).
        "encaminhado": estado.encaminhado,
        "passou": not motivos,
        "motivo_falha": "; ".join(motivos),
        "resposta": resposta.texto,
    }


def avaliar_casos(modelo, casos: list[dict], base: dict | None = None) -> list[dict]:
    """Avalia todos os casos, cada um numa conversa independente.

    Args:
        modelo (Pipeline): classificador treinado.
        casos (list[dict]): linhas de dados/casos_teste.csv.
        base (dict | None): base de conhecimento (carregada se None).

    Returns:
        list[dict]: um resultado por caso, na ordem do arquivo.
    """
    base = base if base is not None else carregar_base()
    # Percorre os casos avaliando cada um numa conversa nova.
    return [avaliar_caso(modelo, caso, base) for caso in casos]


def resumir_por_categoria(resultados: list[dict]) -> dict[str, dict]:
    """{categoria: {"acertos", "total"}}, na ordem de checar.DISTRIBUICAO.

    Args:
        resultados (list[dict]): saida de avaliar_casos().

    Returns:
        dict[str, dict]: acertos e total de cada categoria presente.
    """
    # Percorre os resultados contando casos por categoria (todos e so os que passaram).
    total = Counter(r["categoria"] for r in resultados)
    acertos = Counter(r["categoria"] for r in resultados if r["passou"])
    ordem = list(checar.DISTRIBUICAO) + sorted(set(total) - set(checar.DISTRIBUICAO))
    # Percorre as categorias na ordem oficial, ignorando as sem casos.
    return {c: {"acertos": acertos[c], "total": total[c]} for c in ordem if total[c]}


def _taxa(quantidade: int, total: int) -> dict:
    """Quantidade e percentual (1 casa) de um desfecho.

    Args:
        quantidade (int): casos com o desfecho.
        total (int): total de casos.

    Returns:
        dict: {"quantidade": int, "percentual": float}.
    """
    return {
        "quantidade": quantidade,
        "percentual": round(100 * quantidade / total, 1) if total else 0.0,
    }


def taxas_de_decisao(resultados: list[dict]) -> dict:
    """Como a Maresia terminou cada caso, em quantidade e percentual.

    - recusa: abstencao (entendeu que o assunto e fora_escopo);
    - nao_entendi: fallback (nenhuma intencao se destacou);
    - esclarecimento: perguntou em vez de chutar;
    - encaminhamento_humano: a conversa foi passada para um atendente,
      medida por EstadoConversa.encaminhado (inclui o encaminhamento de
      grupo grande, que sai com tipo "aceita");
    - por_tipo: contagem bruta de cada tipo de resposta.

    Args:
        resultados (list[dict]): saida de avaliar_casos().

    Returns:
        dict: "total_casos", as quatro taxas acima e "por_tipo".
    """
    total = len(resultados)
    # Percorre os resultados contando quantas vezes cada tipo de resposta saiu.
    tipos = Counter(r["tipo_obtido"] for r in resultados)
    return {
        "total_casos": total,
        "recusa": _taxa(tipos["abstencao"], total),
        "nao_entendi": _taxa(tipos["fallback"], total),
        "esclarecimento": _taxa(tipos["esclarecimento"], total),
        "encaminhamento_humano": _taxa(sum(bool(r["encaminhado"]) for r in resultados), total),
        "por_tipo": {tipo: tipos[tipo] for tipo in sorted(tipos)},
    }


# --- Analise de falhas ----------------------------------------------------------
# Causa raiz e melhoria de cada falha conhecida dos casos cegos. Os casos de
# dados/casos_teste.csv nao sao alterados para "passar": a falha fica
# registrada e a correcao, quando aplicada, vai para o codigo, a base ou o
# treino. Uma falha nova sem entrada aqui aparece como "sem análise registrada".
ANALISE_FALHAS = {
    "T13": {
        "causa": (
            "detectar_pedidos_multiplos só conta trechos aceitos pela política normal. "
            "\"quero dar uma olhada no cardápio\" fica com 0,44 em cardapio_alergenicos, "
            "logo abaixo do limiar de 0,45, e vira fallback. Sobra uma única intenção "
            "aceita (reserva, 0,81), a mensagem inteira é aceita como reserva e o pedido "
            "do cardápio se perde."
        ),
        "melhoria": (
            "Na detecção de pedidos múltiplos, contar também trechos cuja intenção de "
            "domínio mais provável difere da do outro trecho com margem mínima, mesmo "
            "abaixo do limiar; ou ampliar o treino com formas de \"ver/dar uma olhada no "
            "cardápio\" sem copiar o caso."
        ),
        "situacao": "proposta",
    },
    "T18": {
        "causa": (
            "\"delivery\" é tema reservado e nunca aparece no treino. Sem a palavra "
            "decisiva, o modelo se apoia em \"vocês\" e no bairro \"Campeche\" e dá 0,59 "
            "para horario_localizacao (fora_escopo 0,13). A intenção é aceita, nenhum "
            "subtema da base casa e sai uma resposta fixa genérica."
        ),
        "melhoria": (
            "Quando horario_localizacao for aceita sem nenhum subtema reconhecido, pedir "
            "esclarecimento (ou tratar como fallback) em vez de sortear a resposta fixa; "
            "se a equipe liberar o tema, registrar na base que o restaurante não faz "
            "delivery."
        ),
        "situacao": "proposta",
    },
    "T32": {
        "causa": (
            "A regra de negócio funciona: a resposta cita o limite de 10 pessoas, passa o "
            "contato e marca a conversa como encaminhada. Mas o primeiro turno do fluxo "
            "de reserva é embrulhado por _tratar_decisao com tipo \"aceita\", então o "
            "tipo não mostra o encaminhamento."
        ),
        "melhoria": (
            "_iniciar_reserva devolver o tipo \"encaminhamento\" quando a validação "
            "encaminha, e _tratar_decisao repassá-lo. Enquanto isso, a taxa de "
            "encaminhamento em metricas_completas.json é medida pelo estado da conversa, "
            "não pelo tipo."
        ),
        "situacao": "proposta",
    },
    "T34": {
        "causa": (
            "Com MAX_FALHAS_SEGUIDAS = 2, a segunda mensagem incompreensível do contexto "
            "já encaminha para um atendente e zera o contador. A mensagem do caso é a "
            "terceira falha e recomeça a contagem (fallback). O caso esperava o "
            "encaminhamento justamente nela: a expectativa diverge da regra documentada."
        ),
        "melhoria": (
            "Depois de um encaminhamento, novas falhas na mesma conversa repetirem o "
            "contato do atendente em vez de recomeçar do zero. O caso cego não foi "
            "alterado para não ajustar o teste ao resultado."
        ),
        "situacao": "proposta",
    },
}

# Falhas achadas fora dos casos cegos (sondagem manual) e ja corrigidas. Ficam
# fora da taxa de acerto: os casos cegos continuam sendo a medida principal.
MELHORIAS_APLICADAS = [
    {
        "id": "A1",
        "mensagem": "qual o horário? / qual o expediente?",
        "causa": (
            "O treino tinha várias frases fora_escopo do tipo \"qual o horário do "
            "banco/cartório/detran…\". Sem o complemento, \"qual o horário?\" ficava mais "
            "perto delas (fora_escopo 0,59 contra horario_localizacao 0,40) e a Maresia "
            "recusava a pergunta mais comum do domínio."
        ),
        "melhoria": (
            "Dataset v1.6: +12 frases curtas de horario_localizacao. Testes de ponta a "
            "ponta em testes/test_integracao.py passam pelo classificador real. "
            "\"qual o horário do banco hoje?\" continua em fora_escopo."
        ),
        "situacao": "aplicada",
    },
    {
        "id": "A2",
        "mensagem": "como faço pra chegar de ônibus?",
        "causa": (
            "\"ônibus\" é tema reservado no treino e a base não tinha transporte público: "
            "a mensagem caía em fallback."
        ),
        "melhoria": (
            "como_chegar.onibus na base (TICEN → TISAN pela SC-401) e regra "
            "_consultar_onibus no diálogo (ônibus + destino no restaurante), sem frases "
            "de ônibus no treino. O caso T22 (ônibus TICEN–UFSC) continua recusado."
        ),
        "situacao": "aplicada",
    },
]


def analisar_falhas(resultados: list[dict]) -> list[dict]:
    """Falhas dos casos com a causa e a melhoria de ANALISE_FALHAS.

    Args:
        resultados (list[dict]): saida de avaliar_casos().

    Returns:
        list[dict]: uma entrada por caso que falhou, com id, categoria,
        mensagem, motivo, causa, melhoria e situacao.
    """
    sem_analise = {"causa": "Sem análise registrada.", "melhoria": "-", "situacao": "pendente"}
    # Percorre os resultados e, para cada caso que falhou, junta a analise registrada.
    return [
        {
            "id": r["id"],
            "categoria": r["categoria"],
            "mensagem": r["mensagem"],
            "motivo_falha": r["motivo_falha"],
            **ANALISE_FALHAS.get(r["id"], sem_analise),
        }
        for r in resultados if not r["passou"]
    ]


# --- Validacao cruzada e abordagens -------------------------------------------


def criar_folds() -> StratifiedKFold:
    """Os mesmos folds de treinar.py (FOLDS_VALIDACAO, shuffle, SEMENTE).

    Returns:
        StratifiedKFold: divisor estratificado com semente fixa.
    """
    return StratifiedKFold(n_splits=FOLDS_VALIDACAO, shuffle=True, random_state=SEMENTE)


def validacao_cruzada(pipeline, frases: list[str], intencoes: list[str]) -> dict:
    """Acuracia e F1-macro (media e desvio) nos folds de treinar.py.

    Args:
        pipeline (Pipeline): pipeline nao treinado (clonado em cada fold).
        frases (list[str]): frases do dataset.
        intencoes (list[str]): rotulos das frases.

    Returns:
        dict: "acuracia_media", "acuracia_desvio", "f1_macro_media" e
        "f1_macro_desvio".
    """
    resultados = cross_validate(
        pipeline, frases, intencoes, cv=criar_folds(), scoring=["accuracy", "f1_macro"]
    )
    acuracias, f1s = resultados["test_accuracy"], resultados["test_f1_macro"]
    return {
        "acuracia_media": float(np.mean(acuracias)),
        "acuracia_desvio": float(np.std(acuracias)),
        "f1_macro_media": float(np.mean(f1s)),
        "f1_macro_desvio": float(np.std(f1s)),
    }


def abordagens() -> dict:
    """As 4 abordagens comparadas, todas derivadas de construir_pipeline().

    Returns:
        dict[str, Pipeline]: nome da abordagem -> pipeline nao treinado.
    """
    atual = modelo_mod.construir_pipeline()
    so_palavras = clone(atual).set_params(vetorizadores__caracteres="drop")
    so_caracteres = clone(atual).set_params(vetorizadores__palavras="drop")
    naive_bayes = clone(so_palavras).set_params(classificador=MultinomialNB())
    return {
        "TF-IDF palavras + LR": so_palavras,
        "TF-IDF caracteres + LR": so_caracteres,
        "TF-IDF palavras + caracteres + LR (atual)": atual,
        "TF-IDF palavras + MultinomialNB (linha de base)": naive_bayes,
    }


def validacao_por_intencao(frases: list[str], intencoes: list[str]) -> dict:
    """Precisao, recall, F1 e matriz de confusao do modelo atual nos folds de treinar.py.

    Args:
        frases (list[str]): frases do dataset.
        intencoes (list[str]): rotulos das frases.

    Returns:
        dict: saida de treinar.metricas_por_intencao().
    """
    previstas = cross_val_predict(
        modelo_mod.construir_pipeline(), frases, intencoes, cv=criar_folds()
    )
    return metricas_por_intencao(intencoes, previstas, sorted(set(intencoes)))


def comparar_abordagens(frases: list[str], intencoes: list[str]) -> list[dict]:
    """Validacao cruzada de cada abordagem, nos mesmos folds.

    Args:
        frases (list[str]): frases do dataset.
        intencoes (list[str]): rotulos das frases.

    Returns:
        list[dict]: uma linha por abordagem, com o nome e as metricas.
    """
    # Percorre as abordagens rodando a mesma validacao cruzada em cada uma.
    return [
        {"abordagem": nome, **validacao_cruzada(pipeline, frases, intencoes)}
        for nome, pipeline in abordagens().items()
    ]


# --- Limiar de confianca ------------------------------------------------------


def varrer_limiar(modelo, casos: list[dict], base: dict | None = None,
                  limiares=LIMIARES) -> list[dict]:
    """Repete a avaliacao para cada LIMIAR_CONFIANCA (so em memoria).

    Args:
        modelo (Pipeline): classificador treinado.
        casos (list[dict]): linhas de dados/casos_teste.csv.
        base (dict | None): base de conhecimento.
        limiares (list[float]): limiares a testar. Padrao: LIMIARES.

    Returns:
        list[dict]: por limiar, "limiar", "acertos", "total", "fallbacks" e
        "abstencoes".
    """
    base = base if base is not None else carregar_base()
    original = modelo_mod.LIMIAR_CONFIANCA
    linhas = []
    # O limiar e trocado no modulo do modelo durante a varredura; o finally
    # garante que o valor original volta mesmo se a avaliacao falhar.
    try:
        # Percorre cada limiar, avaliando todos os casos com ele.
        for limiar in limiares:
            modelo_mod.LIMIAR_CONFIANCA = limiar
            resultados = avaliar_casos(modelo, casos, base)
            tipos = Counter(r["tipo_obtido"] for r in resultados)
            linhas.append({
                "limiar": limiar,
                "acertos": sum(r["passou"] for r in resultados),
                "total": len(resultados),
                "fallbacks": tipos["fallback"],
                "abstencoes": tipos["abstencao"],
            })
    finally:
        modelo_mod.LIMIAR_CONFIANCA = original
    return linhas


# --- Vazamento ----------------------------------------------------------------


def verificar_vazamento(casos: list[dict], frases_treino: list[str]) -> list[dict]:
    """Frase de treino mais parecida com cada caso (checar_casos_teste).

    Args:
        casos (list[dict]): linhas de dados/casos_teste.csv.
        frases_treino (list[str]): frases do dataset.

    Returns:
        list[dict]: por caso, a frase mais parecida, a similaridade e se
        passou do limite de vazamento.
    """
    # Percorre os casos pegando so a mensagem de cada um.
    similares = checar.medir_similaridade([c["mensagem"] for c in casos], frases_treino)
    # Percorre cada caso junto com a sua frase de treino mais parecida.
    return [
        {
            "id": caso["id"],
            "mensagem": caso["mensagem"],
            "frase_treino_mais_parecida": frase,
            "similaridade": valor,
            "acima_do_limite": valor > checar.LIMITE_SIMILARIDADE,
        }
        for caso, (frase, valor) in zip(casos, similares)
    ]


# --- Gravacao -----------------------------------------------------------------


def _gravar_csv(caminho: Path, colunas: list[str], linhas: list[dict]) -> None:
    """Grava linhas num CSV UTF-8 com quebra LF.

    Floats viram texto com 4 casas, None vira "" e bool vira "sim"/"nao".

    Args:
        caminho (Path): arquivo de destino.
        colunas (list[str]): cabecalho, na ordem das colunas.
        linhas (list[dict]): uma linha por dicionario.
    """
    with open(caminho, "w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=colunas, lineterminator="\n")
        escritor.writeheader()
        # Percorre as linhas e converte cada valor para o formato do CSV.
        for linha in linhas:
            escritor.writerow({
                chave: _num(valor) if isinstance(valor, float) or valor is None
                else ("sim" if valor is True else "nao" if valor is False else valor)
                for chave, valor in linha.items()
            })


def _salvar_figura(figura, caminho: Path) -> None:
    """Grava a figura em PNG (120 dpi) e libera a memoria.

    Args:
        figura (matplotlib.figure.Figure): figura pronta.
        caminho (Path): arquivo de destino.
    """
    # Sem metadado "Software" para o PNG nao mudar com a versao do matplotlib.
    figura.savefig(caminho, dpi=120, metadata={"Software": None})
    plt.close(figura)


def _estilizar_eixos(eixos) -> None:
    """Estilo comum dos graficos: sem bordas de cima/direita e traco discreto.

    Args:
        eixos (matplotlib.axes.Axes): eixos a estilizar.
    """
    # Percorre as bordas de cima e da direita, escondendo-as.
    for lado in ("top", "right"):
        eixos.spines[lado].set_visible(False)
    # Percorre as bordas da esquerda e de baixo, aplicando a cor de grade.
    for lado in ("left", "bottom"):
        eixos.spines[lado].set_color(_GRADE)
    eixos.tick_params(colors=_TINTA_SECUNDARIA)


def _celula(texto: str) -> str:
    """Texto seguro para uma celula de tabela Markdown.

    Args:
        texto (str): conteudo da celula.

    Returns:
        str: texto com "|" escapado.
    """
    return str(texto).replace("|", "\\|")


def _decimal(valor: float, casas: int = 3) -> str:
    """Numero com virgula decimal ("0,827").

    Args:
        valor (float): numero a formatar.
        casas (int): casas decimais.

    Returns:
        str: numero formatado.
    """
    return f"{valor:.{casas}f}".replace(".", ",")


def _secoes_completas(completas: dict) -> list[str]:
    """Taxas de decisao, metricas por intencao e analise de falhas em Markdown.

    Args:
        completas (dict): conteudo de metricas_completas.json.

    Returns:
        list[str]: linhas de Markdown a acrescentar em matriz_testes.md.
    """
    taxas = completas["taxas_casos"]
    total = taxas["total_casos"]
    linhas = [
        "",
        "## Taxas de decisão nos casos",
        "",
        "| Desfecho | Casos | % |",
        "|---|---|---|",
    ]
    # Percorre os desfechos na ordem da tabela, escrevendo uma linha para cada.
    for chave, nome in (
        ("recusa", "Recusa (`abstencao`, fora do escopo)"),
        ("nao_entendi", "Não entendi (`fallback`)"),
        ("esclarecimento", "Esclarecimento"),
        ("encaminhamento_humano", "Encaminhamento humano"),
    ):
        linhas.append(
            f"| {nome} | {taxas[chave]['quantidade']}/{total} "
            f"| {_pct(taxas[chave]['quantidade'], total)} |"
        )

    vc = completas["validacao_cruzada"]
    linhas += [
        "",
        f"## Métricas por intenção — validação cruzada ({vc['folds']} folds, "
        f"{completas['dataset']['n_frases']} frases)",
        "",
        f"Acurácia {_decimal(vc['acuracia_media'])} ± {_decimal(vc['acuracia_desvio'])}; "
        f"F1-macro {_decimal(vc['f1_macro_media'])} ± {_decimal(vc['f1_macro_desvio'])}.",
        "",
        "| Intenção | Precisão | Recall | F1 | Suporte |",
        "|---|---|---|---|---|",
    ]
    # Percorre as intencoes escrevendo a linha de metricas de cada uma.
    for intencao, m in vc["por_intencao"].items():
        linhas.append(
            f"| {intencao} | {_decimal(m['precisao'])} | {_decimal(m['recall'])} "
            f"| {_decimal(m['f1'])} | {m['suporte']} |"
        )
    rotulos = vc["matriz_confusao"]["rotulos"]
    linhas += [
        "",
        "Matriz de confusão (linhas = intenção real, colunas = prevista):",
        "",
        "| real \\ prevista | " + " | ".join(rotulos) + " |",
        "|---|" + "---|" * len(rotulos),
    ]
    # Percorre cada intencao real junto com a sua linha da matriz.
    for rotulo, valores in zip(rotulos, vc["matriz_confusao"]["valores"]):
        linhas.append(f"| {rotulo} | " + " | ".join(str(v) for v in valores) + " |")

    linhas += ["", "## Análise das falhas", ""]
    if not completas["analise_falhas"]:
        linhas.append("Nenhum caso falhou.")
    # Percorre as falhas escrevendo uma subsecao com causa e melhoria de cada uma.
    for falha in completas["analise_falhas"]:
        linhas += [
            f"### {falha['id']} ({falha['categoria']}) — melhoria {falha['situacao']}",
            "",
            f"- **Mensagem:** {falha['mensagem']}",
            f"- **Resultado:** {falha['motivo_falha']}",
            f"- **Causa raiz:** {falha['causa']}",
            f"- **Melhoria:** {falha['melhoria']}",
            "",
        ]
    linhas += ["## Melhorias aplicadas fora dos casos cegos", ""]
    # Percorre as melhorias ja aplicadas escrevendo causa e correcao de cada uma.
    for item in completas["melhorias_aplicadas"]:
        linhas += [
            f"### {item['id']} — \"{item['mensagem']}\"",
            "",
            f"- **Causa raiz:** {item['causa']}",
            f"- **Melhoria aplicada:** {item['melhoria']}",
            "",
        ]
    return linhas


def gravar_matriz_testes(caminho: Path, resultados: list[dict], resumo: dict,
                         completas: dict | None = None) -> None:
    """Tabela por categoria, total e lista de falhas em Markdown.

    Com `completas` (o conteudo de metricas_completas.json), acrescenta as
    taxas de decisao, as metricas por intencao e a analise de cada falha.

    Args:
        caminho (Path): arquivo de destino.
        resultados (list[dict]): saida de avaliar_casos().
        resumo (dict): conteudo de resumo_metricas.json.
        completas (dict | None): conteudo de metricas_completas.json.
    """
    por_categoria = resumo["por_categoria"]
    linhas = [
        "# Matriz de testes — avaliação cega da Maresia",
        "",
        f"Data de referência: quarta-feira, 18/11/2026 18:00 ({FUSO_HORARIO}). "
        f"Dataset de treino: {resumo['dataset']['n_frases']} frases.",
        "",
        "| Categoria | Acertos/Total | % |",
        "|---|---|---|",
    ]
    # Percorre as categorias escrevendo o placar de cada uma.
    for categoria, valores in por_categoria.items():
        linhas.append(
            f"| {categoria} | {valores['acertos']}/{valores['total']} "
            f"| {_pct(valores['acertos'], valores['total'])} |"
        )
    total = resumo["casos"]
    linhas.append(
        f"| **total** | **{total['acertos']}/{total['total']}** "
        f"| **{_pct(total['acertos'], total['total'])}** |"
    )
    linhas += ["", "## Casos que falharam", ""]
    # Percorre os resultados separando os casos que falharam.
    falhas = [r for r in resultados if not r["passou"]]
    if falhas:
        linhas += ["| Id | Categoria | Mensagem | Motivo |", "|---|---|---|---|"]
        # Percorre as falhas escrevendo uma linha da tabela para cada uma.
        for r in falhas:
            mensagem = r["mensagem"].replace("|", "\\|")
            motivo = r["motivo_falha"].replace("|", "\\|")
            linhas.append(f"| {r['id']} | {r['categoria']} | {mensagem} | {motivo} |")
    else:
        linhas.append("Nenhum caso falhou.")
    if completas is not None:
        linhas += _secoes_completas(completas)
    # Remove as linhas vazias do fim, uma a uma, para o arquivo terminar com
    # exatamente uma quebra de linha.
    while linhas and not linhas[-1]:
        linhas.pop()
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8", newline="\n")


def gravar_matriz_confusao(caminho: Path, resultados: list[dict]) -> None:
    """Intencao esperada x obtida nos casos (vazio vira 'nenhuma').

    Args:
        caminho (Path): arquivo PNG de destino.
        resultados (list[dict]): saida de avaliar_casos().
    """
    # Percorre os rotulos ligando cada um ao seu indice na matriz.
    indice = {rotulo: i for i, rotulo in enumerate(ROTULOS_CONFUSAO)}
    matriz = np.zeros((len(ROTULOS_CONFUSAO), len(ROTULOS_CONFUSAO)), dtype=int)
    # Percorre os casos somando 1 na celula (esperada, obtida) de cada um.
    for r in resultados:
        esperada = r["intencao_esperada"] or SEM_INTENCAO
        obtida = r["intencao_obtida"] or SEM_INTENCAO
        matriz[indice[esperada], indice[obtida]] += 1

    figura, eixos = plt.subplots(figsize=(7.5, 6))
    eixos.imshow(matriz, cmap="Blues", vmin=0, vmax=max(1, matriz.max()))
    limite_escuro = matriz.max() / 2
    # Percorre cada celula (linha i, coluna j) escrevendo a contagem; o texto
    # fica branco nas celulas escuras para manter o contraste.
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            eixos.text(
                j, i, str(matriz[i, j]), ha="center", va="center", fontsize=11,
                color="white" if matriz[i, j] > limite_escuro else _TINTA,
            )
    eixos.set_xticks(range(len(ROTULOS_CONFUSAO)), ROTULOS_CONFUSAO, rotation=30, ha="right")
    eixos.set_yticks(range(len(ROTULOS_CONFUSAO)), ROTULOS_CONFUSAO)
    eixos.set_xlabel("Intenção obtida", color=_TINTA_SECUNDARIA)
    eixos.set_ylabel("Intenção esperada", color=_TINTA_SECUNDARIA)
    eixos.set_title(f"Matriz de confusão — {len(resultados)} casos de teste", color=_TINTA)
    eixos.tick_params(colors=_TINTA_SECUNDARIA, length=0)
    # Percorre todas as bordas do grafico escondendo-as.
    for lado in eixos.spines.values():
        lado.set_visible(False)
    figura.tight_layout()
    _salvar_figura(figura, caminho)


def gravar_grafico_limiar(caminho: Path, linhas: list[dict], limiar_atual: float) -> None:
    """Acertos, fallbacks e abstencoes por limiar, com o limiar atual marcado.

    Args:
        caminho (Path): arquivo PNG de destino.
        linhas (list[dict]): saida de varrer_limiar().
        limiar_atual (float): LIMIAR_CONFIANCA em uso (linha tracejada).
    """
    # Percorre as linhas da varredura pegando o limiar de cada uma (eixo x).
    limiares = [l["limiar"] for l in linhas]
    figura, eixos = plt.subplots(figsize=(8, 4.8))
    series = [
        ("acertos", "Acertos", _COR_1),
        ("fallbacks", "Fallbacks", _COR_2),
        ("abstencoes", "Abstenções", _COR_3),
    ]
    # Percorre as tres series, desenhando a linha de cada uma e o rotulo no fim.
    for chave, nome, cor in series:
        # Percorre as linhas da varredura pegando o valor desta serie.
        valores = [l[chave] for l in linhas]
        eixos.plot(limiares, valores, color=cor, linewidth=2, marker="o", markersize=6, label=nome)
        eixos.annotate(
            f"{nome}: {valores[-1]}", (limiares[-1], valores[-1]), xytext=(8, 0),
            textcoords="offset points", va="center", color=_TINTA_SECUNDARIA, fontsize=9,
        )
    eixos.axvline(limiar_atual, color=_TINTA_SECUNDARIA, linestyle="--", linewidth=1)
    eixos.annotate(
        f"limiar atual ({limiar_atual:.2f})".replace(".", ","), (limiar_atual, 1),
        xycoords=("data", "axes fraction"), xytext=(4, -4), textcoords="offset points",
        va="top", color=_TINTA_SECUNDARIA, fontsize=9,
    )
    # Percorre os limiares formatando o rotulo de cada marca com virgula.
    eixos.set_xticks(limiares, [f"{x:.2f}".replace(".", ",") for x in limiares])
    eixos.set_xlim(limiares[0] - 0.02, limiares[-1] + 0.09)
    eixos.set_ylim(0, linhas[0]["total"] + 1)
    eixos.grid(axis="y", color=_GRADE, linewidth=0.8)
    eixos.set_axisbelow(True)
    eixos.set_xlabel("LIMIAR_CONFIANCA", color=_TINTA_SECUNDARIA)
    eixos.set_ylabel(f"Casos (de {linhas[0]['total']})", color=_TINTA_SECUNDARIA)
    eixos.set_title("Efeito do limiar de confiança nos casos de teste", color=_TINTA)
    eixos.legend(frameon=False, loc="center left")
    _estilizar_eixos(eixos)
    figura.tight_layout()
    _salvar_figura(figura, caminho)


def gravar_grafico_abordagens(caminho: Path, linhas: list[dict]) -> None:
    """Barras horizontais de acuracia e F1-macro (media +- desvio).

    Args:
        caminho (Path): arquivo PNG de destino.
        linhas (list[dict]): saida de comparar_abordagens().
    """
    # Percorre as abordagens pegando o nome de cada uma (eixo y).
    nomes = [l["abordagem"] for l in linhas]
    posicoes = np.arange(len(nomes))
    altura = 0.36
    figura, eixos = plt.subplots(figsize=(9, 4.8))
    series = [
        ("acuracia", "Acurácia", _COR_1, -altura / 2),
        ("f1_macro", "F1-macro", _COR_2, altura / 2),
    ]
    # Percorre as duas metricas (acuracia e F1), desenhando um conjunto de barras para cada.
    for chave, nome, cor, deslocamento in series:
        # Percorre as abordagens pegando a media e o desvio desta metrica.
        medias = [l[f"{chave}_media"] for l in linhas]
        desvios = [l[f"{chave}_desvio"] for l in linhas]
        eixos.barh(
            posicoes + deslocamento, medias, height=altura - 0.04, xerr=desvios, color=cor,
            label=nome, error_kw={"ecolor": _TINTA_SECUNDARIA, "elinewidth": 1, "capsize": 3},
        )
        # Percorre cada barra escrevendo o valor da media logo depois do desvio.
        for y, media, desvio in zip(posicoes + deslocamento, medias, desvios):
            eixos.text(
                media + desvio + 0.01, y, f"{media:.3f}".replace(".", ","),
                va="center", fontsize=8, color=_TINTA_SECUNDARIA,
            )
    eixos.set_yticks(posicoes, nomes)
    eixos.invert_yaxis()
    marcas = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    # Percorre as marcas do eixo x formatando cada rotulo com virgula.
    eixos.set_xticks(marcas, [f"{x:.1f}".replace(".", ",") for x in marcas])
    eixos.set_xlim(0, 1.12)
    eixos.grid(axis="x", color=_GRADE, linewidth=0.8)
    eixos.set_axisbelow(True)
    eixos.set_xlabel(f"Validação cruzada estratificada ({FOLDS_VALIDACAO} folds)",
                     color=_TINTA_SECUNDARIA)
    eixos.set_title("Comparação de abordagens (média ± desvio)", color=_TINTA)
    eixos.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    _estilizar_eixos(eixos)
    figura.tight_layout()
    _salvar_figura(figura, caminho)


# --- Orquestracao -------------------------------------------------------------


def gerar_resultados(caminho_modelo=ARQUIVO_MODELO, pasta_saida=PASTA_RESULTADOS,
                     caminho_dataset=CAMINHO_DATASET, caminho_casos=checar.CAMINHO_CASOS) -> dict:
    """Roda toda a avaliacao, grava os arquivos e devolve o resumo.

    Args:
        caminho_modelo (str | Path): modelo treinado. Padrao: ARQUIVO_MODELO.
        pasta_saida (str | Path): pasta das saidas. Padrao: resultados/.
        caminho_dataset (str | Path): CSV de treino. Padrao: CAMINHO_DATASET.
        caminho_casos (str | Path): CSV dos casos de teste.

    Returns:
        dict: o mesmo conteudo gravado em resumo_metricas.json.
    """
    modelo = modelo_mod.carregar_modelo(caminho_modelo)
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    _, casos = checar.ler_casos(caminho_casos)
    frases, intencoes = modelo_mod.carregar_dataset(caminho_dataset)
    base = carregar_base()

    resultados = avaliar_casos(modelo, casos, base)
    por_categoria = resumir_por_categoria(resultados)
    comparacao = comparar_abordagens(frases, intencoes)
    # Percorre a comparacao ate achar a linha do modelo atual.
    atual = next(l for l in comparacao if l["abordagem"].endswith("(atual)"))
    limiar = varrer_limiar(modelo, casos, base)
    vazamento = verificar_vazamento(casos, frases)

    # Percorre os resultados somando os casos que passaram.
    acertos = sum(r["passou"] for r in resultados)
    resumo = {
        "casos": {
            "acertos": acertos,
            "total": len(resultados),
            "percentual": round(100 * acertos / len(resultados), 1),
        },
        # Percorre as categorias acrescentando o percentual de acerto de cada uma.
        "por_categoria": {
            c: {**v, "percentual": round(100 * v["acertos"] / v["total"], 1)}
            for c, v in por_categoria.items()
        },
        "validacao_cruzada": {
            "folds": FOLDS_VALIDACAO,
            "semente": SEMENTE,
            # Percorre as metricas do modelo atual (menos o nome) arredondando cada uma.
            **{chave: round(valor, 4) for chave, valor in atual.items() if chave != "abordagem"},
        },
        "data_referencia": AGORA_REFERENCIA.isoformat(),
        "limiar_confianca": modelo_mod.LIMIAR_CONFIANCA,
        "dataset": {"arquivo": Path(caminho_dataset).name, "n_frases": len(frases)},
    }
    completas = {
        "dataset": resumo["dataset"],
        "data_referencia": resumo["data_referencia"],
        "limiar_confianca": resumo["limiar_confianca"],
        "validacao_cruzada": {
            **resumo["validacao_cruzada"],
            **validacao_por_intencao(frases, intencoes),
        },
        "casos": {**resumo["casos"], "por_categoria": resumo["por_categoria"]},
        "taxas_casos": taxas_de_decisao(resultados),
        "analise_falhas": analisar_falhas(resultados),
        "melhorias_aplicadas": MELHORIAS_APLICADAS,
    }

    _gravar_csv(pasta / "resultados_casos.csv", COLUNAS_CASOS, resultados)
    gravar_matriz_testes(pasta / "matriz_testes.md", resultados, resumo, completas)
    # Percorre os dois JSONs de metricas, gravando cada um com chaves ordenadas
    # (saida identica entre execucoes).
    for nome, conteudo in (("resumo_metricas.json", resumo), ("metricas_completas.json", completas)):
        (pasta / nome).write_text(
            json.dumps(conteudo, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n",
        )
    gravar_matriz_confusao(pasta / "matriz_confusao.png", resultados)
    _gravar_csv(pasta / "limiar_confianca.csv", list(limiar[0]), limiar)
    gravar_grafico_limiar(pasta / "limiar_confianca.png", limiar, modelo_mod.LIMIAR_CONFIANCA)
    _gravar_csv(pasta / "comparacao_abordagens.csv", list(comparacao[0]), comparacao)
    gravar_grafico_abordagens(pasta / "comparacao_abordagens.png", comparacao)
    _gravar_csv(pasta / "verificacao_vazamento.csv", list(vazamento[0]), vazamento)
    return resumo


def formatar_tabela(resumo: dict) -> str:
    """Tabela por categoria e total para o terminal.

    Args:
        resumo (dict): conteudo de resumo_metricas.json.

    Returns:
        str: tabela de texto alinhada.
    """
    linhas = [f"{'Categoria':<16} {'Resultado':>16}", "-" * 33]
    # Percorre as categorias escrevendo o placar de cada uma.
    for categoria, valores in resumo["por_categoria"].items():
        linhas.append(f"{categoria:<16} {_placar(valores['acertos'], valores['total']):>16}")
    linhas.append("-" * 33)
    total = resumo["casos"]
    linhas.append(f"{'total':<16} {_placar(total['acertos'], total['total']):>16}")
    return "\n".join(linhas)


def main(caminho_modelo=ARQUIVO_MODELO, pasta_saida=PASTA_RESULTADOS) -> int:
    """Ponto de entrada de linha de comando: avalia, grava e imprime o resumo.

    Args:
        caminho_modelo (str | Path): modelo treinado.
        pasta_saida (str | Path): pasta das saidas.

    Returns:
        int: 0 em sucesso; 1 se o modelo ainda nao foi treinado.
    """
    # Sem modelo treinado nao ha o que avaliar: orienta a rodar o treino.
    if not Path(caminho_modelo).exists():
        print(f"Modelo nao encontrado em '{caminho_modelo}'. Rode antes: python treinar.py")
        return 1
    resumo = gerar_resultados(caminho_modelo, pasta_saida)
    vc = resumo["validacao_cruzada"]
    print("Avaliacao cega dos casos de teste (agora = qua 18/11/2026 18:00)")
    print()
    print(formatar_tabela(resumo))
    print()
    print(
        f"Validacao cruzada ({vc['folds']} folds): acuracia "
        f"{vc['acuracia_media']:.3f} ± {vc['acuracia_desvio']:.3f}, "
        f"F1-macro {vc['f1_macro_media']:.3f}".replace(".", ",")
    )
    taxas = json.loads((Path(pasta_saida) / "metricas_completas.json").read_text(
        encoding="utf-8"))["taxas_casos"]
    total = taxas["total_casos"]
    print(
        "Taxas nos casos: recusa "
        f"{_placar(taxas['recusa']['quantidade'], total)}, nao entendi "
        f"{_placar(taxas['nao_entendi']['quantidade'], total)}, encaminhamento "
        f"{_placar(taxas['encaminhamento_humano']['quantidade'], total)}"
    )
    print(f"Resultados gravados em: {pasta_saida}")
    return 0


# Execucao direta: o codigo de saida indica sucesso (0) ou modelo ausente (1).
if __name__ == "__main__":
    sys.exit(main())
