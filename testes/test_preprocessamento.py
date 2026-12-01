"""Testes do pre-processamento usado pelo classificador de intencoes.

Responsabilidade na arquitetura: travam o contrato de preprocessar(), a
primeira etapa do mecanismo de IA. Se a normalizacao mudar (acentos,
abreviacoes, numeros, pontuacao), o vocabulario do TF-IDF muda junto e o
modelo treinado deixa de bater com o texto de entrada.

Convencao: as funcoes de teste nao retornam valor; falham por assert.
"""

import pytest

from chatbot.preprocessamento import ABREVIACOES, preprocessar


def test_minusculas():
    """Tudo vira minuscula."""
    assert preprocessar("QUERO RESERVAR") == "quero reservar"


def test_remove_acentos():
    """Acentos e pontuacao sao removidos."""
    assert preprocessar("Você já está aí? Não!") == "voce ja esta ai nao"


def test_cedilha_vira_c():
    """O "c" cedilha vira "c", em minuscula e maiuscula."""
    assert preprocessar("Açaí e PREÇO") == "acai e preco"


# O laco da lista percorre cada abreviacao conhecida, gerando um caso por par.
@pytest.mark.parametrize(
    "abreviacao, esperado",
    [(abrev, completo) for abrev, completo in ABREVIACOES.items()],
)
def test_cada_abreviacao_e_expandida(abreviacao, esperado):
    """Cada abreviacao de ABREVIACOES vira a forma completa no meio da frase.

    Args:
        abreviacao (str): abreviacao de chat.
        esperado (str): forma completa.
    """
    assert preprocessar(f"xx {abreviacao} yy") == f"xx {esperado} yy"


def test_abreviacao_no_inicio_e_no_fim():
    """Abreviacoes nas pontas da frase tambem sao expandidas."""
    assert preprocessar("vcs abrem hj") == "voces abrem hoje"


def test_abreviacao_colada_em_pontuacao():
    """Pontuacao logo depois da abreviacao nao impede a expansao."""
    assert preprocessar("vc abre hj?") == "voce abre hoje"


def test_p_barra_vira_para():
    """"p/" vira "para" e o numero vira "num"."""
    assert preprocessar("mesa p/ 4") == "mesa para num"


def test_p_barra_colado_na_palavra_seguinte():
    """"p/mim" (sem espaco) vira "para mim"."""
    assert preprocessar("reserva p/mim") == "reserva para mim"


def test_q_nao_e_trocado_dentro_de_quero():
    """"q" isolado vira "que", mas nao dentro de "quero"."""
    assert preprocessar("quero q vc reserve") == "quero que voce reserve"


@pytest.mark.parametrize("palavra", ["quero", "pratos", "prazo", "obgd", "tdo", "vcz"])
def test_abreviacao_nao_casa_dentro_de_palavra(palavra):
    """Palavras que comecam com uma abreviacao ficam intactas.

    Args:
        palavra (str): palavra que contem uma abreviacao no inicio.
    """
    assert preprocessar(palavra) == palavra


def test_qnto_tem_prioridade_sobre_qnt():
    """A abreviacao mais longa casa antes da mais curta."""
    assert preprocessar("qnto custa") == "quanto custa"


def test_oq_vira_duas_palavras():
    """"oq" vira "o que"."""
    assert preprocessar("oq tem de sobremesa") == "o que tem de sobremesa"


def test_numero_simples():
    """Um numero isolado vira o token "num"."""
    assert preprocessar("somos 4 pessoas") == "somos num pessoas"


def test_numero_com_varios_digitos():
    """Numero de varios digitos vira um unico "num"."""
    assert preprocessar("mesa para 12") == "mesa para num"


def test_horario_com_dois_pontos():
    """"19:30" vira um unico "num"."""
    assert preprocessar("às 19:30") == "as num"


def test_horario_com_h():
    """"20h" vira "num h"."""
    assert preprocessar("às 20h") == "as num h"


def test_numero_decimal():
    """Decimais com virgula ou ponto viram um unico "num"."""
    assert preprocessar("custa 2,5 ou 3.5") == "custa num ou num"


def test_exemplo_completo():
    """Exemplo do README: abreviacao, numeros e horario juntos."""
    assert preprocessar("mesa p/ 4 as 20h") == "mesa para num as num h"


def test_remove_emojis():
    """Emojis sao removidos."""
    assert preprocessar("oi 😀🦐 tudo bem? 🌊") == "oi tudo bem"


def test_remove_pontuacao():
    """Pontuacao e parenteses sao removidos."""
    assert preprocessar("Olá!!! Tem moqueca?? (sem coco), ok...") == "ola tem moqueca sem coco ok"


def test_colapsa_espacos():
    """Espacos, tabulacoes e quebras de linha viram um espaco so, sem pontas."""
    assert preprocessar("  quero \t reservar \n  mesa  ") == "quero reservar mesa"


def test_texto_vazio():
    """Texto vazio continua vazio."""
    assert preprocessar("") == ""


def test_so_simbolos_vira_vazio():
    """Mensagem so com simbolos vira texto vazio."""
    assert preprocessar("?!... 😀") == ""


def test_mantem_stopwords():
    """Stopwords sao mantidas (decisao empirica documentada no modulo)."""
    resultado = preprocessar("a moqueca de peixe o camarao").split()
    assert "a" in resultado
    assert "de" in resultado
    assert "o" in resultado
