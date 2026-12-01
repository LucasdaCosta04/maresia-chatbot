"""Testes do avaliador (avaliar.py): estrutura das saidas, nao o numero de acertos.

Responsabilidade na arquitetura: garantem que as evidencias de validacao e
analise de resultados sao geradas de forma completa, consistente entre si
e deterministica (duas execucoes dao arquivos identicos). Os testes gravam
numa pasta temporaria: a pasta resultados/ do repositorio nao e tocada.

Convencao: as funcoes de teste nao retornam valor; falham por assert.
"""

import csv
import json

import pytest

import avaliar
import chatbot.modelo as modelo_mod
from chatbot.config import LIMIAR_CONFIANCA
from chatbot.modelo import carregar_dataset, salvar_modelo, treinar_modelo
from treinar import treinar

# Arquivos que gerar_resultados() precisa produzir.
ARQUIVOS = [
    "resultados_casos.csv",
    "matriz_testes.md",
    "resumo_metricas.json",
    "metricas_completas.json",
    "matriz_confusao.png",
    "limiar_confianca.csv",
    "limiar_confianca.png",
    "comparacao_abordagens.csv",
    "comparacao_abordagens.png",
    "verificacao_vazamento.csv",
]


@pytest.fixture(scope="session")
def caminho_modelo(tmp_path_factory):
    """Treina e salva um modelo numa pasta temporaria (uma vez por sessao).

    Args:
        tmp_path_factory (pytest.TempPathFactory): fabrica de pastas temporarias.

    Returns:
        Path: caminho do .joblib salvo.
    """
    caminho = tmp_path_factory.mktemp("modelos") / "classificador.joblib"
    return salvar_modelo(treinar_modelo(*carregar_dataset()), caminho)


@pytest.fixture(scope="session")
def saida(caminho_modelo, tmp_path_factory):
    """Roda a avaliacao completa numa pasta temporaria (uma vez por sessao).

    Args:
        caminho_modelo (Path): modelo treinado.
        tmp_path_factory (pytest.TempPathFactory): fabrica de pastas temporarias.

    Returns:
        tuple[Path, dict]: pasta das saidas e o resumo devolvido.
    """
    pasta = tmp_path_factory.mktemp("resultados")
    resumo = avaliar.gerar_resultados(caminho_modelo, pasta)
    return pasta, resumo


def _ler_csv(caminho):
    """Le um CSV gerado pelo avaliador.

    Args:
        caminho (Path): arquivo CSV.

    Returns:
        tuple[list[str], list[dict]]: cabecalho e linhas.
    """
    with open(caminho, encoding="utf-8", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        return leitor.fieldnames, list(leitor)


def test_gera_todos_os_arquivos(saida):
    """Todos os arquivos existem, nao estao vazios e os PNG sao imagens validas.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, _ = saida
    # Percorre os arquivos esperados conferindo que nenhum esta vazio.
    for nome in ARQUIVOS:
        assert (pasta / nome).stat().st_size > 0, nome
    # Percorre os arquivos de novo conferindo a assinatura dos PNG.
    for nome in ARQUIVOS:
        if nome.endswith(".png"):
            assert (pasta / nome).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_resultados_casos_tem_34_linhas_e_colunas(saida):
    """O CSV dos casos tem as colunas oficiais, T01..T34 e motivo so nas falhas.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, _ = saida
    colunas, linhas = _ler_csv(pasta / "resultados_casos.csv")
    assert colunas == avaliar.COLUNAS_CASOS
    assert len(linhas) == 34
    # Percorre as linhas pegando os ids, que devem seguir T01..T34.
    assert [l["id"] for l in linhas] == [f"T{n:02d}" for n in range(1, 35)]
    # Percorre cada caso conferindo o formato do resultado.
    for linha in linhas:
        assert linha["passou"] in ("sim", "nao")
        assert (linha["passou"] == "nao") == bool(linha["motivo_falha"])
        assert linha["resposta"]


def test_resumo_json_valido_e_consistente(saida):
    """O resumo gravado bate com o devolvido e as somas por categoria fecham.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, resumo = saida
    dados = json.loads((pasta / "resumo_metricas.json").read_text(encoding="utf-8"))
    assert dados == resumo
    assert dados["casos"]["total"] == 34
    assert 0 <= dados["casos"]["acertos"] <= 34
    categorias = dados["por_categoria"]
    assert set(categorias) == set(avaliar.checar.DISTRIBUICAO)
    # Percorre as categorias somando acertos e totais.
    assert sum(c["acertos"] for c in categorias.values()) == dados["casos"]["acertos"]
    assert sum(c["total"] for c in categorias.values()) == 34
    vc = dados["validacao_cruzada"]
    assert 0 <= vc["acuracia_media"] <= 1 and 0 <= vc["f1_macro_media"] <= 1
    assert dados["data_referencia"] == "2026-11-18T18:00:00-03:00"
    assert dados["dataset"]["n_frases"] == len(carregar_dataset()[0])


def test_matriz_testes_lista_as_falhas(saida):
    """A matriz em Markdown traz o placar total e uma linha por falha.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, resumo = saida
    texto = (pasta / "matriz_testes.md").read_text(encoding="utf-8")
    _, linhas = _ler_csv(pasta / "resultados_casos.csv")
    total = resumo["casos"]
    assert f"**{total['acertos']}/{total['total']}**" in texto
    # Percorre os casos e confere que cada falha aparece na tabela.
    for linha in linhas:
        if linha["passou"] == "nao":
            assert f"| {linha['id']} |" in texto


def test_limiar_varre_de_030_a_070_e_restaura(saida):
    """A varredura cobre 0,30 a 0,70 e devolve o limiar original ao fim.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, _ = saida
    colunas, linhas = _ler_csv(pasta / "limiar_confianca.csv")
    assert colunas == ["limiar", "acertos", "total", "fallbacks", "abstencoes"]
    # Percorre as linhas convertendo o limiar de cada uma.
    assert [float(l["limiar"]) for l in linhas] == pytest.approx(
        [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    )
    # Percorre as linhas conferindo que todas avaliaram os 34 casos.
    assert all(int(l["total"]) == 34 for l in linhas)
    assert modelo_mod.LIMIAR_CONFIANCA == LIMIAR_CONFIANCA


def test_varrer_limiar_restaura_mesmo_com_erro(caminho_modelo, monkeypatch):
    """Mesmo se a avaliacao falhar no meio, o limiar original volta.

    Args:
        caminho_modelo (Path): modelo treinado.
        monkeypatch (pytest.MonkeyPatch): faz avaliar_casos lancar um erro.
    """
    original = modelo_mod.LIMIAR_CONFIANCA
    monkeypatch.setattr(avaliar, "avaliar_casos", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        avaliar.varrer_limiar(modelo_mod.carregar_modelo(caminho_modelo), [], base={})
    assert modelo_mod.LIMIAR_CONFIANCA == original


def test_comparacao_tem_4_abordagens_e_atual_bate_com_treinar(saida, tmp_path):
    """A comparacao tem 4 abordagens e a atual repete os numeros de treinar.py.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
        tmp_path (Path): pasta temporaria para o modelo do treino.
    """
    pasta, resumo = saida
    colunas, linhas = _ler_csv(pasta / "comparacao_abordagens.csv")
    assert colunas == [
        "abordagem", "acuracia_media", "acuracia_desvio", "f1_macro_media", "f1_macro_desvio",
    ]
    assert len(linhas) == 4
    metricas = treinar(caminho_saida=tmp_path / "m.joblib", verbose=False)
    vc = resumo["validacao_cruzada"]
    assert vc["acuracia_media"] == pytest.approx(metricas["acuracia_media"], abs=1e-4)
    assert vc["acuracia_desvio"] == pytest.approx(metricas["acuracia_desvio"], abs=1e-4)
    assert vc["f1_macro_media"] == pytest.approx(metricas["f1_macro"], abs=1e-4)


def test_verificacao_vazamento(saida):
    """A verificacao de vazamento tem uma linha por caso e similaridade em [0, 1].

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, _ = saida
    colunas, linhas = _ler_csv(pasta / "verificacao_vazamento.csv")
    assert colunas == [
        "id", "mensagem", "frase_treino_mais_parecida", "similaridade", "acima_do_limite",
    ]
    assert len(linhas) == 34
    # Percorre os casos conferindo o intervalo da similaridade.
    assert all(0 <= float(l["similaridade"]) <= 1 for l in linhas)


def test_duas_execucoes_geram_arquivos_identicos(saida, caminho_modelo, tmp_path):
    """Rodar de novo gera exatamente os mesmos bytes (saida deterministica).

    Args:
        saida (tuple): pasta e resumo da primeira avaliacao.
        caminho_modelo (Path): modelo treinado.
        tmp_path (Path): pasta da segunda execucao.
    """
    pasta, _ = saida
    avaliar.gerar_resultados(caminho_modelo, tmp_path)
    # Percorre os arquivos comparando byte a byte as duas execucoes.
    for nome in ARQUIVOS:
        assert (tmp_path / nome).read_bytes() == (pasta / nome).read_bytes(), nome


def test_sem_modelo_sai_com_codigo_1(tmp_path, capsys):
    """Sem modelo, main() sai com codigo 1, orienta a treinar e nao grava nada.

    Args:
        tmp_path (Path): pasta temporaria.
        capsys (pytest.CaptureFixture): captura da saida padrao.
    """
    codigo = avaliar.main(tmp_path / "nao_existe.joblib", tmp_path / "saida")
    assert codigo == 1
    assert "python treinar.py" in capsys.readouterr().out
    assert not (tmp_path / "saida").exists()


def _completas(saida):
    """Le metricas_completas.json da pasta da avaliacao.

    Args:
        saida (tuple): pasta e resumo da avaliacao.

    Returns:
        dict: conteudo do JSON.
    """
    pasta, _ = saida
    return json.loads((pasta / "metricas_completas.json").read_text(encoding="utf-8"))


def test_metricas_completas_por_intencao(saida):
    """Metricas por intencao validas, suportes e matriz somando o dataset.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    dados = _completas(saida)
    n_frases = len(carregar_dataset()[0])
    vc = dados["validacao_cruzada"]
    assert set(vc["por_intencao"]) == {
        "cardapio_alergenicos", "reserva", "horario_localizacao", "fora_escopo",
    }
    # Percorre cada intencao e cada metrica conferindo o intervalo [0, 1].
    for metricas in vc["por_intencao"].values():
        for chave in ("precisao", "recall", "f1"):
            assert 0 <= metricas[chave] <= 1
    # Percorre as intencoes somando o suporte.
    assert sum(m["suporte"] for m in vc["por_intencao"].values()) == n_frases
    matriz = vc["matriz_confusao"]
    assert matriz["rotulos"] == sorted(vc["por_intencao"])
    # Percorre as linhas da matriz somando todas as celulas.
    assert sum(map(sum, matriz["valores"])) == n_frases
    # A diagonal dividida pelo total e a acuracia das previsoes fora do fold.
    # O laco percorre os indices da diagonal somando os acertos.
    acertos = sum(matriz["valores"][i][i] for i in range(len(matriz["rotulos"])))
    assert acertos / n_frases == pytest.approx(vc["acuracia_media"], abs=0.02)


def test_metricas_completas_bate_com_resumo(saida):
    """metricas_completas.json repete os numeros de resumo_metricas.json.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    _, resumo = saida
    dados = _completas(saida)
    assert dados["casos"]["acertos"] == resumo["casos"]["acertos"]
    assert dados["dataset"] == resumo["dataset"]
    # Percorre as quatro metricas da validacao cruzada comparando os dois arquivos.
    for chave in ("acuracia_media", "acuracia_desvio", "f1_macro_media", "f1_macro_desvio"):
        assert dados["validacao_cruzada"][chave] == resumo["validacao_cruzada"][chave]


def test_taxas_de_decisao_somam_com_os_casos(saida):
    """As taxas batem com os tipos e com a coluna "encaminhado" do CSV.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, _ = saida
    taxas = _completas(saida)["taxas_casos"]
    _, linhas = _ler_csv(pasta / "resultados_casos.csv")
    assert taxas["total_casos"] == len(linhas) == 34
    assert sum(taxas["por_tipo"].values()) == 34
    assert taxas["recusa"]["quantidade"] == taxas["por_tipo"].get("abstencao", 0)
    assert taxas["nao_entendi"]["quantidade"] == taxas["por_tipo"].get("fallback", 0)
    # Percorre os casos contando os marcados como encaminhados.
    assert taxas["encaminhamento_humano"]["quantidade"] == sum(
        l["encaminhado"] == "sim" for l in linhas
    )


def test_taxas_de_decisao_conta_encaminhamento_pelo_estado():
    """O encaminhamento conta pelo estado, inclusive quando o tipo e "aceita"."""
    resultados = [
        {"tipo_obtido": "aceita", "encaminhado": True},  # grupo grande
        {"tipo_obtido": "encaminhamento", "encaminhado": True},
        {"tipo_obtido": "abstencao", "encaminhado": False},
        {"tipo_obtido": "fallback", "encaminhado": False},
    ]
    taxas = avaliar.taxas_de_decisao(resultados)
    assert taxas["encaminhamento_humano"] == {"quantidade": 2, "percentual": 50.0}
    assert taxas["recusa"] == {"quantidade": 1, "percentual": 25.0}
    assert taxas["nao_entendi"] == {"quantidade": 1, "percentual": 25.0}


def test_toda_falha_tem_causa_e_melhoria(saida):
    """Toda falha dos casos tem causa raiz e melhoria registradas.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    # Falha nova sem entrada em avaliar.ANALISE_FALHAS quebra este teste.
    dados = _completas(saida)
    # Percorre as falhas conferindo que cada uma tem analise registrada.
    for falha in dados["analise_falhas"]:
        assert falha["id"] in avaliar.ANALISE_FALHAS, falha["id"]
        assert falha["causa"] and falha["melhoria"]
    assert len(dados["melhorias_aplicadas"]) >= 1


def test_matriz_testes_tem_analise_e_metricas(saida):
    """A matriz em Markdown traz as secoes de taxas, metricas e analise.

    Args:
        saida (tuple): pasta e resumo da avaliacao.
    """
    pasta, _ = saida
    texto = (pasta / "matriz_testes.md").read_text(encoding="utf-8")
    # Percorre os titulos obrigatorios conferindo cada um no texto.
    for titulo in (
        "## Taxas de decisão nos casos",
        "## Métricas por intenção",
        "## Análise das falhas",
        "## Melhorias aplicadas fora dos casos cegos",
    ):
        assert titulo in texto
    # Percorre as falhas conferindo que cada uma tem a sua subsecao.
    for falha in _completas(saida)["analise_falhas"]:
        assert f"### {falha['id']} " in texto


def test_formatar_tabela_usa_virgula_decimal():
    """A tabela do terminal usa virgula decimal nos percentuais."""
    resumo = {
        "por_categoria": {"esperada": {"acertos": 5, "total": 6}},
        "casos": {"acertos": 26, "total": 34},
    }
    tabela = avaliar.formatar_tabela(resumo)
    assert "26/34 = 76,5%" in tabela
    assert "5/6 = 83,3%" in tabela
