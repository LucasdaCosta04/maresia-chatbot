"""Testes do script de treino (treinar.py)."""

import csv

from chatbot.config import CAMINHO_DATASET
from chatbot.modelo import carregar_modelo, classificar
from treinar import treinar


def test_treinar_salva_modelo_e_devolve_metricas(tmp_path):
    saida = tmp_path / "modelos" / "classificador.joblib"
    metricas = treinar(caminho_saida=saida, verbose=False)

    assert saida.exists()
    assert metricas["caminho_modelo"] == saida
    assert 0.0 <= metricas["acuracia_media"] <= 1.0
    assert metricas["acuracia_desvio"] >= 0.0
    assert 0.0 <= metricas["f1_macro"] <= 1.0

    with open(CAMINHO_DATASET, encoding="utf-8", newline="") as arquivo:
        n_linhas = sum(1 for _ in csv.DictReader(arquivo))
    assert metricas["n_frases"] == n_linhas

    modelo = carregar_modelo(saida)
    assert classificar(modelo, "quero reservar uma mesa").intencao == "reserva"


def test_treinar_devolve_metricas_por_intencao(tmp_path):
    metricas = treinar(caminho_saida=tmp_path / "m.joblib", verbose=False)
    por_intencao = metricas["por_intencao"]
    assert set(por_intencao) == {
        "cardapio_alergenicos", "reserva", "horario_localizacao", "fora_escopo",
    }
    assert sum(m["suporte"] for m in por_intencao.values()) == metricas["n_frases"]
    assert all(0 <= m[k] <= 1 for m in por_intencao.values() for k in ("precisao", "recall", "f1"))
    assert sum(map(sum, metricas["matriz_confusao"]["valores"])) == metricas["n_frases"]


def test_treinar_silencioso_nao_imprime(tmp_path, capsys):
    treinar(caminho_saida=tmp_path / "m.joblib", verbose=False)
    assert capsys.readouterr().out == ""
