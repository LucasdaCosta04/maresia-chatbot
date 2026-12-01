"""Testes de ponta a ponta: mensagem -> classificador real -> dialogo -> resposta.

Diferente de test_conhecimento.py, que chama responder_horario_localizacao
direto, aqui nada e simulado: o modelo e treinado com dados/intencoes_treino.csv
e a mensagem passa por todo o GerenciadorDialogo (e pela API Flask). Assim, uma
pergunta que o classificador manda para fora_escopo ou fallback faz o teste
falhar, mesmo que a consulta a base funcione isoladamente.
"""

import random
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from app import create_app
from chatbot.config import FUSO_HORARIO
from chatbot.dialogo import EstadoConversa, GerenciadorDialogo, carregar_base
from chatbot.modelo import carregar_dataset, treinar_modelo

BASE = carregar_base()
# Quarta-feira, 18/11/2026, 18:00 (mesmo "agora" da avaliacao cega).
AGORA = datetime(2026, 11, 18, 18, 0, tzinfo=ZoneInfo(FUSO_HORARIO))
INICIO_HORARIO_GERAL = "Nosso horário de funcionamento:"


@pytest.fixture(scope="module")
def modelo():
    return treinar_modelo(*carregar_dataset())


@pytest.fixture
def gerente(modelo):
    return GerenciadorDialogo(modelo, BASE, random.Random(0), agora=lambda: AGORA)


@pytest.fixture
def cliente(modelo):
    app = create_app(modelo=modelo, agora=lambda: AGORA)
    app.testing = True
    return app.test_client()


def _responder(gerente, mensagem):
    return gerente.responder(mensagem, EstadoConversa())


# --- Horario geral em perguntas curtas ----------------------------------------


@pytest.mark.parametrize(
    "mensagem",
    [
        "qual o horário?",
        "qual o expediente?",
        "Qual horário?",
        # Formas que nao estao no treino: medem generalizacao, nao memoria.
        "qual seria o horário de vocês?",
        "e o expediente?",
    ],
)
def test_pergunta_curta_de_horario_responde_a_semana(gerente, mensagem):
    r = _responder(gerente, mensagem)
    assert (r.tipo, r.intencao) == ("aceita", "horario_localizacao")
    assert r.texto.startswith(INICIO_HORARIO_GERAL)
    assert "Segunda, fechado" in r.texto
    # Nao pode cair nas respostas fixas vagas ("o que você quer saber?").
    fixas = next(i for i in BASE["intencoes"] if i["intencao"] == "horario_localizacao")
    assert r.texto not in fixas["respostas_fixas"]


@pytest.mark.parametrize(
    "mensagem", ["qual o horário do banco hoje?", "qual o horário de visita do hospital?"]
)
def test_horario_de_outro_lugar_continua_fora_do_escopo(gerente, mensagem):
    r = _responder(gerente, mensagem)
    assert (r.tipo, r.intencao) == ("abstencao", "fora_escopo")


# --- Onibus ate o restaurante -------------------------------------------------


@pytest.mark.parametrize(
    "mensagem",
    ["como faço pra chegar de ônibus?", "tem ônibus pra aí?", "qual ônibus vai até o restaurante?"],
)
def test_onibus_ate_o_restaurante_usa_o_roteiro_da_base(gerente, mensagem):
    r = _responder(gerente, mensagem)
    assert (r.tipo, r.intencao) == ("aceita", "horario_localizacao")
    assert r.texto == "De ônibus: " + BASE["restaurante"]["como_chegar"]["onibus"]
    assert "TICEN" in r.texto and "TISAN" in r.texto


def test_onibus_entre_outros_pontos_da_cidade_e_fora_do_escopo(gerente):
    # Mesmo texto do caso cego T22: trajeto que nao envolve o restaurante.
    r = _responder(gerente, "qual linha de ônibus vai do TICEN até a UFSC?")
    assert (r.tipo, r.intencao) == ("abstencao", "fora_escopo")


def test_onibus_zera_falhas_e_vira_assunto_da_conversa(gerente):
    estado = EstadoConversa(falhas_seguidas=1)
    gerente.responder("como faço pra chegar de ônibus?", estado)
    assert estado.falhas_seguidas == 0
    assert estado.assunto_anterior == "horario_localizacao"


def test_como_chegar_sem_meio_nao_inclui_onibus(gerente):
    r = _responder(gerente, "como chego aí?")
    assert "De carro" in r.texto
    assert "De ônibus" not in r.texto


# --- Pela API -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("mensagem", "trecho"),
    [
        ("qual o horário?", INICIO_HORARIO_GERAL),
        ("qual o expediente?", INICIO_HORARIO_GERAL),
        ("como faço pra chegar de ônibus?", "TISAN"),
    ],
)
def test_api_responde_horario_e_onibus(cliente, mensagem, trecho):
    resposta = cliente.post("/api/chat", json={"mensagem": mensagem})
    assert resposta.status_code == 200
    dados = resposta.get_json()
    assert dados["intencao"] == "horario_localizacao"
    assert dados["tipo"] == "aceita"
    assert trecho in dados["resposta"]
