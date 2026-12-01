"""Testes do arquivo dados/casos_teste.csv via scripts/checar_casos_teste.py.

Responsabilidade na arquitetura: garantem que a avaliação cega continue
válida. Os 34 casos precisam ter o formato e a distribuição combinados e
não podem ser cópias (ou quase cópias) das frases de treino; senão a taxa de
acerto deixaria de medir generalização.

Convenção: as funções de teste não retornam valor; falham por assert.
"""

import importlib.util
from pathlib import Path

import pytest

# scripts/ não é um pacote: o checador é carregado pelo caminho do arquivo.
_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "checar_casos_teste.py"
_spec = importlib.util.spec_from_file_location("checar_casos_teste", _SCRIPT)
checar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checar)


@pytest.fixture(scope="module")
def casos():
    """Lê o CSV de casos uma vez para o módulo.

    Returns:
        tuple[list[str], list[dict]]: cabeçalho e linhas dos casos.
    """
    return checar.ler_casos()


def test_estrutura_e_distribuicao_validas(casos):
    """O arquivo real passa em todas as validações de formato e distribuição.

    Args:
        casos (tuple): cabeçalho e linhas lidos pela fixture.
    """
    cabecalho, linhas = casos
    assert checar.validar(cabecalho, linhas) == []


def test_sem_copias_nem_quase_copias_do_treino(casos):
    """Nenhum caso é cópia normalizada nem passa do limite de similaridade com o treino.

    Args:
        casos (tuple): cabeçalho e linhas lidos pela fixture.
    """
    _, linhas = casos
    # Percorre os casos separando ids e mensagens em listas paralelas.
    ids = [caso["id"] for caso in linhas]
    mensagens = [caso["mensagem"] for caso in linhas]
    erros, similares = checar.checar_copias(ids, mensagens, checar.ler_frases_treino())
    assert erros == []
    assert len(similares) == checar.TOTAL_CASOS


def test_validar_detecta_categoria_tipo_e_intencao_invalidas(casos):
    """Categoria, tipo esperado e intenção inventados geram um erro cada.

    Args:
        casos (tuple): cabeçalho e linhas lidos pela fixture.
    """
    cabecalho, linhas = casos
    # Percorre os casos copiando cada um, para alterar sem afetar a fixture.
    alterados = [dict(caso) for caso in linhas]
    alterados[0].update(
        categoria="inventada", tipo_esperado="aceita|chute", intencao_esperada="pagamento"
    )
    erros = checar.validar(cabecalho, alterados)
    # Cada any percorre os erros procurando a mensagem esperada.
    assert any("categoria invalida" in e for e in erros)
    assert any("tipo_esperado invalido" in e for e in erros)
    assert any("intencao_esperada invalida" in e for e in erros)


def test_validar_detecta_id_repetido_e_total_errado(casos):
    """Id duplicado e um caso a menos são reportados.

    Args:
        casos (tuple): cabeçalho e linhas lidos pela fixture.
    """
    cabecalho, linhas = casos
    # Percorre todos os casos menos o último, copiando cada um.
    alterados = [dict(caso) for caso in linhas[:-1]]
    alterados[1]["id"] = alterados[0]["id"]
    erros = checar.validar(cabecalho, alterados)
    # Cada any percorre os erros procurando a mensagem esperada.
    assert any("ids repetidos" in e for e in erros)
    assert any(f"esperado {checar.TOTAL_CASOS} casos" in e for e in erros)


def test_checar_copias_detecta_copia_normalizada():
    """Mudar só maiúsculas, acentos e pontuação ainda conta como cópia do treino."""
    treino = ["Vocês abrem no domingo?", "qual o endereço"]
    erros, _ = checar.checar_copias(["T01"], ["voces abrem no DOMINGO"], treino)
    assert erros and "copia normalizada" in erros[0]
