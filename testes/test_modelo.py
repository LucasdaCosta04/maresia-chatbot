"""Testes do classificador de intencoes e da politica de decisao.

Responsabilidade na arquitetura: cobrem o mecanismo de IA da Maresia. A
politica de decisao (decidir) e testada com probabilidades montadas a mao,
para fixar exatamente os limites de aceitacao, abstencao, esclarecimento e
fallback; o classificador e a deteccao de pedidos multiplos sao testados
com um modelo treinado no dataset real.

Convencao: as funcoes de teste nao retornam valor; falham por assert.
"""

import pytest

from chatbot.config import INTENCAO_FORA_ESCOPO
from chatbot.modelo import (
    Decisao,
    carregar_dataset,
    carregar_modelo,
    classificar,
    decidir,
    detectar_pedidos_multiplos,
    dividir_pedidos,
    prever_probabilidades,
    salvar_modelo,
    treinar_modelo,
)

# Apelidos curtos das quatro intencoes, para os testes caberem numa linha.
CARD = "cardapio_alergenicos"
RES = "reserva"
HOR = "horario_localizacao"
FORA = INTENCAO_FORA_ESCOPO


def _probs(card=0.0, res=0.0, hor=0.0, fora=0.0):
    """Monta o dicionario de probabilidades das quatro intencoes.

    Args:
        card (float): probabilidade de cardapio_alergenicos.
        res (float): probabilidade de reserva.
        hor (float): probabilidade de horario_localizacao.
        fora (float): probabilidade de fora_escopo.

    Returns:
        dict[str, float]: {intencao: probabilidade}.
    """
    return {CARD: card, RES: res, HOR: hor, FORA: fora}


# --- decidir: probabilidades montadas a mao, sem treinar ---------------------

def test_aceita_com_confianca_alta():
    """Confianca alta e margem grande: aceita, sem candidatas."""
    decisao = decidir(_probs(res=0.80, card=0.10, hor=0.05, fora=0.05))
    assert isinstance(decisao, Decisao)
    assert decisao.tipo == "aceita"
    assert decisao.intencao == RES
    assert decisao.confianca == pytest.approx(0.80)
    assert decisao.candidatas == []


def test_aceita_no_limite_confianca_045_margem_015():
    """Exatamente no limiar (0,45) e na margem minima (0,15): aceita (limites inclusivos)."""
    decisao = decidir(_probs(res=0.45, card=0.30, hor=0.15, fora=0.10))
    assert decisao.tipo == "aceita"
    assert decisao.intencao == RES


def test_aceita_no_limite_com_diferenca_que_arredonda_para_baixo():
    """A tolerancia de ponto flutuante aceita uma margem de 0,15 calculada como 0,1499..."""
    # 0.60 - 0.45 da 0.14999999999999997 em ponto flutuante.
    decisao = decidir(_probs(res=0.60, card=0.45))
    assert decisao.tipo == "aceita"


def test_margem_014_nao_aceita():
    """Margem abaixo de 0,15 nao aceita; com duas intencoes fortes, pede esclarecimento."""
    decisao = decidir(_probs(res=0.45, card=0.31, hor=0.14, fora=0.10))
    assert decisao.tipo != "aceita"
    assert decisao.tipo == "esclarecimento"


def test_confianca_044_nao_aceita():
    """Confianca abaixo do limiar nao aceita."""
    decisao = decidir(_probs(res=0.44, card=0.18, hor=0.18, fora=0.20))
    assert decisao.tipo != "aceita"


def test_abstencao_com_fora_escopo_no_topo():
    """fora_escopo como mais provavel: abstencao."""
    decisao = decidir(_probs(fora=0.95, res=0.03, card=0.01, hor=0.01))
    assert decisao.tipo == "abstencao"
    assert decisao.intencao == FORA
    assert decisao.candidatas == []


def test_abstencao_com_fora_escopo_no_topo_mesmo_com_confianca_baixa():
    """fora_escopo no topo, mesmo com confianca baixa, ainda e abstencao."""
    decisao = decidir(_probs(fora=0.30, res=0.25, card=0.25, hor=0.20))
    assert decisao.tipo == "abstencao"


def test_esclarecimento_no_limite_soma_070():
    """As duas primeiras somando exatamente 0,70: esclarecimento entre elas."""
    # Distribuicao real (soma 1): 0.40 + 0.30 = 0.70, margem 0.10.
    decisao = decidir(_probs(res=0.40, card=0.30, hor=0.20, fora=0.10))
    assert decisao.tipo == "esclarecimento"
    assert decisao.candidatas == [RES, CARD]


def test_soma_069_cai_no_fallback():
    """Soma das duas primeiras abaixo de 0,70: fallback."""
    decisao = decidir(_probs(res=0.40, card=0.29, hor=0.21, fora=0.10))
    assert decisao.tipo == "fallback"


# Os dois testes abaixo usam dicionarios que NAO somam 1 de proposito: com
# probabilidades normalizadas, soma >= 0.70 com 2a em 0.20 ou 0.19 sempre
# cai na regra (a). Aqui o fora_escopo alto derruba a margem da regra (a)
# para isolar o limite MIN_SEGUNDA_ESCLARECIMENTO da regra (c).

def test_esclarecimento_no_limite_soma_070_segunda_020():
    """Segunda intencao de dominio exatamente em 0,20: entra no esclarecimento."""
    decisao = decidir(_probs(res=0.50, fora=0.40, card=0.20, hor=0.0))
    assert decisao.tipo == "esclarecimento"
    assert decisao.candidatas == [RES, CARD]


def test_segunda_019_cai_no_fallback():
    """Segunda intencao de dominio em 0,19: fallback."""
    decisao = decidir(_probs(res=0.51, fora=0.41, card=0.19, hor=0.0))
    assert decisao.tipo == "fallback"


def test_fallback_com_probabilidades_espalhadas():
    """Probabilidades espalhadas: fallback, mantendo a mais provavel como intencao."""
    decisao = decidir(_probs(res=0.28, card=0.26, hor=0.24, fora=0.22))
    assert decisao.tipo == "fallback"
    assert decisao.candidatas == []
    assert decisao.intencao == RES


def test_fora_escopo_nunca_entra_em_candidatas():
    """fora_escopo em 2o lugar nao vira candidata do esclarecimento."""
    # fora_escopo e o 2o mais provavel, mas so intencoes de dominio entram.
    decisao = decidir(_probs(res=0.42, fora=0.30, card=0.28, hor=0.0))
    assert decisao.tipo == "esclarecimento"
    assert FORA not in decisao.candidatas
    assert decisao.candidatas == [RES, CARD]


def test_decisao_guarda_as_probabilidades():
    """A Decisao carrega todas as probabilidades recebidas (para o painel)."""
    probs = _probs(res=0.80, card=0.10, hor=0.05, fora=0.05)
    assert decidir(probs).probabilidades == probs


# --- modelo treinado com o dataset real --------------------------------------

@pytest.fixture(scope="module")
def modelo():
    """Classificador treinado com o dataset real (uma vez por modulo).

    Returns:
        Pipeline: modelo treinado.
    """
    frases, intencoes = carregar_dataset()
    return treinar_modelo(frases, intencoes)


def test_dataset_tem_as_quatro_intencoes():
    """O dataset tem frases e exatamente as quatro intencoes esperadas."""
    frases, intencoes = carregar_dataset()
    assert len(frases) == len(intencoes) > 0
    assert set(intencoes) == {CARD, RES, HOR, FORA}


@pytest.mark.parametrize(
    "texto, esperada",
    [
        ("quero reservar uma mesa para 4 pessoas", RES),
        ("vocês têm prato sem glúten?", CARD),
        ("que horas vocês abrem?", HOR),
    ],
)
def test_modelo_real_acerta_frases_claras(modelo, texto, esperada):
    """Frases claras recebem a intencao certa e as probabilidades somam 1.

    Args:
        modelo (Pipeline): modelo treinado.
        texto (str): mensagem de teste.
        esperada (str): intencao correta.
    """
    probs = prever_probabilidades(modelo, texto)
    assert max(probs, key=probs.get) == esperada
    assert sum(probs.values()) == pytest.approx(1.0)
    assert set(probs) == {CARD, RES, HOR, FORA}


def test_classificar_devolve_decisao(modelo):
    """classificar() devolve uma Decisao com a intencao certa.

    Args:
        modelo (Pipeline): modelo treinado.
    """
    decisao = classificar(modelo, "quero reservar uma mesa para 4 pessoas")
    assert isinstance(decisao, Decisao)
    assert decisao.intencao == RES


# --- salvar e carregar --------------------------------------------------------

def test_salvar_e_carregar(modelo, tmp_path):
    """O modelo salvo e recarregado preve as mesmas probabilidades.

    Args:
        modelo (Pipeline): modelo treinado.
        tmp_path (Path): pasta temporaria do pytest.
    """
    caminho = tmp_path / "sub" / "modelo.joblib"
    salvar_modelo(modelo, caminho)
    assert caminho.exists()
    carregado = carregar_modelo(caminho)
    texto = "que horas vocês abrem?"
    assert prever_probabilidades(carregado, texto) == pytest.approx(
        prever_probabilidades(modelo, texto)
    )


def test_carregar_modelo_inexistente_da_erro_claro(tmp_path):
    """Sem o arquivo, o erro diz como treinar o modelo.

    Args:
        tmp_path (Path): pasta temporaria do pytest.
    """
    with pytest.raises(FileNotFoundError, match="python treinar.py"):
        carregar_modelo(tmp_path / "nao_existe.joblib")


# --- dividir_pedidos ------------------------------------------------------------

@pytest.mark.parametrize("separador", ["?", "!", ";", "."])
def test_dividir_por_pontuacao(separador):
    """?, !, ; e . separam pedidos.

    Args:
        separador (str): pontuacao testada.
    """
    assert dividir_pedidos(f"quero reservar{separador} ver o cardapio") == [
        "quero reservar", "ver o cardapio"
    ]


@pytest.mark.parametrize(
    "conjuncao",
    ["e", "E", "mas", "MAS", "e também", "e tambem", "E TAMBÉM", "além disso", "alem disso"],
)
def test_dividir_por_conjuncao(conjuncao):
    """Conjuncoes separam pedidos, com ou sem acento e em qualquer caixa.

    Args:
        conjuncao (str): conjuncao testada.
    """
    assert dividir_pedidos(f"quero reservar {conjuncao} ver o cardapio") == [
        "quero reservar", "ver o cardapio"
    ]


def test_conjuncao_composta_antes_de_e_sozinho():
    """"e também" casa inteira, sem deixar "também" no segundo trecho."""
    # Se "e" casasse primeiro, sobraria "também ver o cardápio" no 2o trecho.
    assert dividir_pedidos("quero reservar e também ver o cardápio") == [
        "quero reservar", "ver o cardápio"
    ]


def test_varias_divisoes_na_mesma_mensagem():
    """Pontuacao e conjuncao juntas geram tres trechos."""
    texto = "Que horas abrem? Tem prato vegano, e além disso quero reservar uma mesa."
    assert dividir_pedidos(texto) == ["Que horas abrem", "Tem prato vegano", "quero reservar uma mesa"]


@pytest.mark.parametrize(
    "texto", ["tem camarão, lula ou polvo hoje", "pode ser sexta ou sábado à noite"]
)
def test_virgula_e_ou_nao_dividem(texto):
    """Virgula e "ou" nao separam pedidos.

    Args:
        texto (str): mensagem com virgula ou "ou".
    """
    assert dividir_pedidos(texto) == [texto]


@pytest.mark.parametrize("texto", ["tem estacionamento", "o estacionamento é próprio", "esse prato"])
def test_e_dentro_de_palavra_nao_divide(texto):
    """A letra "e" dentro de uma palavra nao e conjuncao.

    Args:
        texto (str): mensagem com "e" dentro de palavras.
    """
    assert dividir_pedidos(texto) == [texto]


def test_e_acentuado_nao_divide():
    """"é" (verbo) nao separa pedidos."""
    # "é" (verbo) nao e a conjuncao "e".
    assert dividir_pedidos("o pudim é sem lactose") == ["o pudim é sem lactose"]


def test_ponto_entre_digitos_nao_divide():
    """Ponto decimal ("59.90") nao separa pedidos."""
    assert dividir_pedidos("custa 59.90 a porção") == ["custa 59.90 a porção"]


def test_trechos_curtos_sao_descartados():
    """Trechos com menos de MIN_PALAVRAS_PEDIDO palavras sao descartados."""
    assert dividir_pedidos("arroz e feijão") == []
    assert dividir_pedidos("quero reservar uma mesa e sim") == ["quero reservar uma mesa"]


def test_texto_vazio():
    """Texto vazio nao gera trechos."""
    assert dividir_pedidos("") == []


# --- detectar_pedidos_multiplos (modelo treinado) -------------------------------

# Mensagem com dois pedidos de assuntos diferentes (reserva e cardapio).
T14 = "quero reservar uma mesa para sábado e também saber se vocês têm prato sem glúten"


def test_t14_vira_esclarecimento(modelo):
    """Dois assuntos viram esclarecimento com as candidatas e as probabilidades do texto inteiro.

    Args:
        modelo (Pipeline): modelo treinado.
    """
    decisao = detectar_pedidos_multiplos(modelo, T14)
    assert decisao is not None
    assert decisao.tipo == "esclarecimento"
    assert decisao.candidatas == [RES, CARD]
    assert decisao.probabilidades == pytest.approx(prever_probabilidades(modelo, T14))
    assert decisao.confianca == pytest.approx(max(decisao.probabilidades.values()))


def test_candidatas_na_ordem_do_texto(modelo):
    """As candidatas seguem a ordem em que os assuntos aparecem.

    Args:
        modelo (Pipeline): modelo treinado.
    """
    texto = "vocês têm prato sem glúten? quero reservar uma mesa para sábado"
    assert detectar_pedidos_multiplos(modelo, texto).candidatas == [CARD, RES]


def test_tres_assuntos(modelo):
    """Tres assuntos diferentes viram tres candidatas.

    Args:
        modelo (Pipeline): modelo treinado.
    """
    texto = "que horas vocês abrem? tem prato vegano? quero reservar uma mesa"
    assert detectar_pedidos_multiplos(modelo, texto).candidatas == [HOR, CARD, RES]


def test_um_assunto_so_devolve_none(modelo):
    """Mensagem com um pedido so nao e pedido multiplo.

    Args:
        modelo (Pipeline): modelo treinado.
    """
    assert detectar_pedidos_multiplos(modelo, "quero reservar uma mesa para 4 pessoas") is None


@pytest.mark.parametrize(
    "texto, intencao",
    [
        ("que horas vocês abrem e tem estacionamento?", HOR),
        ("tem prato sem glúten e a moqueca leva leite?", CARD),
    ],
)
def test_dois_trechos_da_mesma_intencao_devolve_none(modelo, texto, intencao):
    """Dois trechos da mesma intencao nao viram pedido multiplo.

    Args:
        modelo (Pipeline): modelo treinado.
        texto (str): mensagem com dois trechos.
        intencao (str): intencao comum aos dois trechos.
    """
    trechos = dividir_pedidos(texto)
    assert len(trechos) == 2
    # Percorre os dois trechos confirmando que cada um, sozinho, e aceito
    # com a mesma intencao.
    for trecho in trechos:
        decisao = classificar(modelo, trecho)
        assert (decisao.tipo, decisao.intencao) == ("aceita", intencao)
    assert detectar_pedidos_multiplos(modelo, texto) is None


def test_fora_escopo_nao_conta_como_pedido(modelo):
    """Um trecho fora do escopo nao conta como segundo pedido.

    Args:
        modelo (Pipeline): modelo treinado.
    """
    texto = "quero reservar uma mesa e qual a previsão do tempo amanhã"
    assert classificar(modelo, "qual a previsão do tempo amanhã").intencao == FORA
    assert detectar_pedidos_multiplos(modelo, texto) is None
