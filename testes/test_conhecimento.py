"""Testes das respostas de horario e localizacao (chatbot/conhecimento.py).

Responsabilidade na arquitetura: conferem que cada subtema (aberto agora,
endereco, como chegar, estacionamento, horario da semana) e respondido so
com dados da base, e que o gancho no GerenciadorDialogo usa esse modulo.
Aqui a funcao e chamada direto, sem o classificador; o caminho completo,
com o modelo real, fica em test_integracao.py.

Convencao: as funcoes de teste nao retornam valor; falham por assert.
"""

import random
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from chatbot.config import FUSO_HORARIO
from chatbot.conhecimento import responder_horario_localizacao
from chatbot.dialogo import EstadoConversa, GerenciadorDialogo, carregar_base

BASE = carregar_base()
FUSO = ZoneInfo(FUSO_HORARIO)

# Instantes de referencia (semana de 16 a 22/11/2026) para "aberto agora".
QUARTA_MEIO_DIA = datetime(2026, 11, 18, 12, 0, tzinfo=FUSO)
QUARTA_TARDE = datetime(2026, 11, 18, 16, 0, tzinfo=FUSO)
QUARTA_FIM_JANTAR = datetime(2026, 11, 18, 22, 10, tzinfo=FUSO)
DOMINGO_NOITE = datetime(2026, 11, 22, 20, 0, tzinfo=FUSO)
SEGUNDA_MEIO_DIA = datetime(2026, 11, 23, 12, 0, tzinfo=FUSO)
SEXTA_MANHA = datetime(2026, 11, 20, 9, 0, tzinfo=FUSO)


def responder(mensagem, agora=QUARTA_MEIO_DIA):
    """Atalho para responder_horario_localizacao com a base real.

    Args:
        mensagem (str): mensagem do cliente.
        agora (datetime): instante de referencia. Padrao: quarta ao meio-dia.

    Returns:
        str | None: resposta do modulo de conhecimento.
    """
    return responder_horario_localizacao(mensagem, BASE, agora)


# --- Aberto agora ---------------------------------------------------------------


def test_aberto_diz_ate_que_horas():
    """Dentro do turno: aberto, com horario de fechamento e do ultimo pedido."""
    texto = responder("vocês estão abertos agora?", QUARTA_MEIO_DIA)
    assert "abertos agora" in texto
    assert "15:00" in texto
    assert "14:30" in texto  # ultimo pedido, 30 min antes


def test_aberto_depois_do_ultimo_pedido():
    """Depois do ultimo pedido: aberto, mas a cozinha nao recebe pedidos."""
    texto = responder("ainda dá tempo de jantar?", QUARTA_FIM_JANTAR)
    assert "22:30" in texto
    assert "22:00" in texto
    assert "não recebe pedidos" in texto


def test_entre_turnos_diz_quando_reabre():
    """Entre almoco e jantar: fechado, reabre no jantar."""
    texto = responder("funciona agora?", QUARTA_TARDE)
    assert "fechados" in texto
    assert "18:30" in texto
    assert "jantar" in texto


def test_antes_de_abrir_diz_horario_de_hoje():
    """Antes de abrir: informa o horario do almoco de hoje."""
    texto = responder("ta aberto agora?", SEXTA_MANHA)
    assert "11:30" in texto
    assert "almoço" in texto


def test_segunda_fechado_indica_terca():
    """Segunda (fechado): indica o horario de terca."""
    texto = responder("estão funcionando agora?", SEGUNDA_MEIO_DIA)
    assert texto.startswith("Agora estamos fechados.")
    assert "terça-feira (24/11)" in texto
    assert "11:30" in texto


def test_domingo_a_noite_pula_a_segunda():
    """Domingo a noite: o proximo dia aberto e terca, nao segunda."""
    texto = responder("ainda está aberto?", DOMINGO_NOITE)
    assert "fechados" in texto
    assert "terça-feira (24/11)" in texto
    assert "segunda" not in texto


# --- Endereco, como chegar, estacionamento --------------------------------------


def test_endereco_usa_a_base():
    """Endereco e ponto de referencia vem da base."""
    texto = responder("Me passa a localização de vocês")
    assert "Rua das Rendeiras Açorianas, 120" in texto
    assert "Santo Antônio de Lisboa" in texto
    assert "Igreja Nossa Senhora das Necessidades" in texto


def test_como_chegar_meio_citado():
    """Meio de transporte citado: so o trecho dele."""
    texto = responder("vou de bike, como faço?")
    assert texto == "De bicicleta: " + BASE["restaurante"]["como_chegar"]["bicicleta"]


def test_como_chegar_sem_meio_lista_todos():
    """Sem meio citado: lista os meios padrao."""
    texto = responder("como chego aí?")
    # Percorre os meios padrao conferindo que cada um aparece na resposta.
    for meio in ("De carro", "De aplicativo", "De bicicleta", "A pé"):
        assert meio in texto


def test_estacionamento():
    """Estacionamento: vagas, gratuidade e observacao da base."""
    texto = responder("dá pra estacionar perto?")
    assert "20 vagas" in texto
    assert "gratuito" in texto
    assert "costuma lotar" in texto


@pytest.mark.parametrize("mensagem", ["é pago?", "cobra alguma coisa?", "é grátis?"])
def test_custo_do_estacionamento_usa_o_campo_gratuito(mensagem):
    """Pergunta de custo responde pelo campo "gratuito" da base.

    Args:
        mensagem (str): pergunta sobre o custo.
    """
    assert BASE["restaurante"]["estacionamento"]["gratuito"] is True
    assert responder(mensagem).startswith("O estacionamento é gratuito, com 20 vagas.")


def test_estacionamento_pago_se_a_base_mudar():
    """Se a base disser que e pago, a resposta acompanha."""
    base = {**BASE, "restaurante": {**BASE["restaurante"]}}
    base["restaurante"]["estacionamento"] = {**BASE["restaurante"]["estacionamento"], "gratuito": False}
    assert responder_horario_localizacao("é pago?", base, QUARTA_MEIO_DIA).startswith(
        "O estacionamento é pago."
    )


def test_pergunta_completa_de_estacionamento_nao_repete_o_custo():
    """Com "estacionamento" na mensagem, o custo nao e repetido em outro trecho."""
    texto = responder("o estacionamento é gratuito?")
    assert texto.startswith("Temos estacionamento próprio e gratuito")
    assert texto.count("gratuito") == 1


def test_dialogo_e_pago_depois_de_estacionamento_herda(gerenciador):
    """No dialogo, "e e pago?" com assunto de horario responde o custo.

    Args:
        gerenciador (GerenciadorDialogo): gerenciador sem modelo.
    """
    from chatbot.dialogo import EstadoConversa as Estado

    estado = Estado()
    estado.assunto_anterior = "horario_localizacao"
    texto = gerenciador._responder_intencao("horario_localizacao", estado, "e é pago?")
    assert texto.startswith("O estacionamento é gratuito")


def test_estacionar_perto_nao_puxa_endereco():
    """"perto" de estacionar nao aciona o subtema endereco."""
    assert "Rendeiras" not in responder("dá pra estacionar perto?")


@pytest.mark.parametrize(
    "mensagem", ["qual o cep de vcs", "fica perto da praia?", "fica longe de jurerê?"]
)
def test_cep_e_distancia_respondem_o_endereco(mensagem):
    """CEP e perguntas de distancia respondem com o endereco.

    Args:
        mensagem (str): pergunta sobre CEP ou distancia.
    """
    texto = responder(mensagem)
    assert "Rendeiras" in texto
    assert "CEP" in texto


@pytest.mark.parametrize("mensagem", ["tá aberto?", "vocês estão abertos?", "estão funcionando?"])
def test_ta_aberto_sem_agora_e_aberto_agora(mensagem):
    """"ta aberto?" sem "agora" tambem e o subtema aberto agora.

    Args:
        mensagem (str): pergunta se esta aberto.
    """
    assert responder(mensagem, QUARTA_MEIO_DIA).startswith("Sim, estamos abertos agora!")


def test_respostas_fixas_de_horario_nao_afirmam_um_assunto():
    """As respostas fixas (sem subtema) nao afirmam endereco nem horario."""
    # Sorteadas quando nenhum subtema casa: nao podem trazer endereco ou horario.
    # O next percorre as intencoes da base ate achar horario_localizacao.
    fixas = next(
        i["respostas_fixas"] for i in BASE["intencoes"] if i["intencao"] == "horario_localizacao"
    )
    # Percorre cada resposta fixa conferindo que nenhuma traz dado factual.
    for texto in fixas:
        assert "Rendeiras" not in texto
        assert "Abrimos" not in texto


# --- Horario geral ----------------------------------------------------------------


@pytest.mark.parametrize(
    "mensagem",
    [
        "qual o horário de funcionamento?",
        "qual o horario de atendimento?",
        "qual o horário de vocês?",
        "abre quando?",
        "que dias vcs abrem",
    ],
)
def test_horario_geral_lista_a_semana(mensagem):
    """Pergunta geral de horario lista a semana inteira, agrupada.

    Args:
        mensagem (str): pergunta geral de horario.
    """
    texto = responder(mensagem)
    assert texto.startswith("Nosso horário de funcionamento:")
    assert "Segunda, fechado" in texto
    assert "Terça a quinta, almoço das 11:30 às 15:00 e jantar das 18:30 às 22:30" in texto
    assert "Sexta e sábado, almoço das 11:30 às 15:30 e jantar das 18:30 às 23:30" in texto
    assert "Domingo, almoço das 11:30 às 16:00" in texto
    assert "30 minutos antes" in texto


def test_horario_geral_com_feriado_traz_observacao():
    """Pergunta sobre feriado acrescenta a observacao de feriados."""
    texto = responder("vocês abrem em feriado?")
    assert "Segunda, fechado" in texto
    assert "Em feriados seguimos o horário do dia da semana." in texto


def test_horario_geral_sem_feriado_nao_traz_observacao():
    """Sem feriado na pergunta, a observacao nao aparece."""
    assert "feriados" not in responder("qual o horário de funcionamento?")


def test_aberto_agora_tem_prioridade_sobre_horario_geral():
    """"funciona agora?" responde so se esta aberto, sem a semana inteira."""
    texto = responder("funciona agora?", QUARTA_MEIO_DIA)
    assert texto.startswith("Sim, estamos abertos agora!")
    assert "Nosso horário de funcionamento" not in texto


def test_horario_geral_junto_com_endereco():
    """Endereco e horario na mesma mensagem: os dois, na ordem da pergunta."""
    texto = responder("onde fica e que horas abrem?")
    assert texto.index("Rendeiras") < texto.index("Nosso horário de funcionamento")


def test_dialogo_horario_de_funcionamento_responde_a_semana(gerenciador):
    """No dialogo, a intencao aceita com a pergunta geral responde a semana.

    Args:
        gerenciador (GerenciadorDialogo): gerenciador sem modelo.
    """
    estado = EstadoConversa()
    resposta = gerenciador._responder_intencao(
        "horario_localizacao", estado, "qual o horário de funcionamento?"
    )
    assert resposta.startswith("Nosso horário de funcionamento:")


# --- Varios subtemas e nenhum ----------------------------------------------------


def test_dois_subtemas_na_ordem_da_mensagem():
    """Dois subtemas aparecem na ordem em que foram perguntados."""
    texto = responder("onde fica o restaurante e tem estacionamento?")
    assert texto.index("Rendeiras") < texto.index("20 vagas")

    texto = responder("tem estacionamento? e onde fica?")
    assert texto.index("20 vagas") < texto.index("Rendeiras")


@pytest.mark.parametrize("mensagem", ["tem manobrista?", "", "o acesso é tranquilo?"])
def test_sem_subtema_devolve_none(mensagem):
    """Sem subtema reconhecido, devolve None (o dialogo decide o que fazer).

    Args:
        mensagem (str): mensagem sem subtema conhecido.
    """
    assert responder(mensagem) is None


# --- Gancho no GerenciadorDialogo ------------------------------------------------


@pytest.fixture
def gerenciador():
    """Gerenciador sem modelo, com relogio fixo na quarta ao meio-dia.

    Returns:
        GerenciadorDialogo: gerenciador para chamar _responder_intencao direto.
    """
    return GerenciadorDialogo(None, BASE, random.Random(0), agora=lambda: QUARTA_MEIO_DIA)


def test_dialogo_sem_data_com_subtema_usa_conhecimento(gerenciador):
    """Sem data e com subtema, o dialogo usa o modulo de conhecimento.

    Args:
        gerenciador (GerenciadorDialogo): gerenciador sem modelo.
    """
    texto = gerenciador._responder_intencao(
        "horario_localizacao", EstadoConversa(), "tem estacionamento?"
    )
    assert "20 vagas" in texto


def test_dialogo_sem_data_sem_subtema_mantem_respostas_fixas(gerenciador):
    """Sem data e sem subtema, o dialogo usa uma resposta fixa.

    Args:
        gerenciador (GerenciadorDialogo): gerenciador sem modelo.
    """
    texto = gerenciador._responder_intencao(
        "horario_localizacao", EstadoConversa(), "tem manobrista?"
    )
    assert texto in gerenciador.respostas_fixas["horario_localizacao"]


def test_dialogo_com_data_mantem_horario_do_dia(gerenciador):
    """Com data, o dialogo responde o horario daquele dia e guarda a data.

    Args:
        gerenciador (GerenciadorDialogo): gerenciador sem modelo.
    """
    estado = EstadoConversa()
    texto = gerenciador._responder_intencao("horario_localizacao", estado, "e no sábado?")
    assert texto.startswith("No sábado (21/11)")
    assert estado.ultima_data == "2026-11-21"
