"""Treina o classificador de intenções da Maresia e salva o modelo em modelos/.

Responsabilidade na arquitetura: é a etapa offline do mecanismo de IA. Lê o
dataset rotulado, mede o desempenho do classificador com validação cruzada
(sem vazamento entre treino e teste), mostra o relatório por intenção e grava
o modelo final que o servidor (app.py) e a avaliação (avaliar.py) carregam.

Uso:
    python treinar.py

Etapas:
1. carrega o dataset (dados/intencoes_treino.csv) e mostra a contagem por intenção;
2. faz validação cruzada estratificada para estimar o desempenho;
3. treina o modelo final com o dataset inteiro e salva o .joblib.
"""

from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from chatbot.config import ARQUIVO_MODELO, CAMINHO_DATASET, FOLDS_VALIDACAO, SEMENTE
from chatbot.modelo import (
    carregar_dataset,
    construir_pipeline,
    salvar_modelo,
    treinar_modelo,
)


def _formatar_matriz(matriz, rotulos: list[str]) -> str:
    """Monta a matriz de confusão como texto, com os nomes das intenções.

    Linhas = intenção real; colunas = intenção prevista.

    Args:
        matriz (numpy.ndarray): matriz quadrada de contagens.
        rotulos (list[str]): nomes das intenções, na ordem das linhas/colunas.

    Returns:
        str: tabela alinhada, pronta para imprimir no terminal.
    """
    largura_rotulo = max(len(r) for r in rotulos)
    largura_celula = max(largura_rotulo, max(len(str(v)) for v in matriz.flat))
    # Percorre os rótulos montando o cabeçalho das colunas, alinhado à direita.
    cabecalho = " " * largura_rotulo + " | " + " ".join(
        r.rjust(largura_celula) for r in rotulos
    )
    linhas = [cabecalho, "-" * len(cabecalho)]
    # Percorre cada intenção real junto com a sua linha de contagens.
    for rotulo, valores in zip(rotulos, matriz):
        linhas.append(
            rotulo.ljust(largura_rotulo) + " | "
            + " ".join(str(v).rjust(largura_celula) for v in valores)
        )
    return "\n".join(linhas)


def metricas_por_intencao(intencoes: list[str], previstas, rotulos: list[str]) -> dict:
    """Precisão, recall, F1 e suporte de cada intenção, mais a matriz de confusão.

    intencoes: rótulos reais; previstas: previsões fora do fold de treino
    (cross_val_predict); rotulos: ordem das intenções na saída e nas linhas e
    colunas da matriz. Valores arredondados em 4 casas para a saída ser estável.

    Args:
        intencoes (list[str]): rótulos reais de cada frase.
        previstas (Sequence[str]): rótulo previsto para cada frase.
        rotulos (list[str]): ordem das intenções na saída.

    Returns:
        {"por_intencao": {intencao: {"precisao", "recall", "f1", "suporte"}},
         "matriz_confusao": {"rotulos": [...], "valores": [[...], ...]}}
        A matriz tem linhas = intenção real e colunas = intenção prevista.
    """
    precisao, recall, f1, suporte = precision_recall_fscore_support(
        intencoes, previstas, labels=rotulos, zero_division=0
    )
    # Percorre cada intenção junto com as suas quatro métricas.
    por_intencao = {
        rotulo: {
            "precisao": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "suporte": int(s),
        }
        for rotulo, p, r, f, s in zip(rotulos, precisao, recall, f1, suporte)
    }
    matriz = confusion_matrix(intencoes, previstas, labels=rotulos)
    return {
        "por_intencao": por_intencao,
        "matriz_confusao": {"rotulos": list(rotulos), "valores": matriz.tolist()},
    }


def treinar(
    caminho_dataset=CAMINHO_DATASET,
    caminho_saida=ARQUIVO_MODELO,
    verbose: bool = True,
) -> dict:
    """Valida, treina e salva o classificador. Devolve um dict de métricas.

    Args:
        caminho_dataset (str | Path): CSV de treino. Padrão: CAMINHO_DATASET.
        caminho_saida (str | Path): arquivo .joblib de saída. Padrão: ARQUIVO_MODELO.
        verbose (bool): se True, imprime o relatório no terminal.

    Returns:
        dict: "acuracia_media", "acuracia_desvio", "f1_macro",
        "por_intencao", "matriz_confusao", "n_frases" e "caminho_modelo".
    """

    def mostrar(texto: str = "") -> None:
        """Imprime o texto só quando verbose é True.

        Args:
            texto (str): linha a imprimir.
        """
        if verbose:
            print(texto)

    # a) Dataset
    frases, intencoes = carregar_dataset(caminho_dataset)
    contagem = Counter(intencoes)
    mostrar(f"Dataset: {caminho_dataset}")
    mostrar(f"Total de frases: {len(frases)}")
    # Percorre as intenções em ordem alfabética mostrando quantas frases cada uma tem.
    for intencao, quantidade in sorted(contagem.items()):
        mostrar(f"  {intencao}: {quantidade}")

    # b) Validação cruzada estratificada: cada fold mantém a proporção das
    # intenções. construir_pipeline() é passado ainda sem treino, e o
    # scikit-learn clona e treina um pipeline novo em cada fold. Assim o
    # TF-IDF só aprende o vocabulário das frases de treino daquele fold
    # (sem vazamento de dados para o fold de teste).
    folds = StratifiedKFold(n_splits=FOLDS_VALIDACAO, shuffle=True, random_state=SEMENTE)
    resultados = cross_validate(
        construir_pipeline(), frases, intencoes,
        cv=folds, scoring=["accuracy", "f1_macro"],
    )
    acuracias = resultados["test_accuracy"]
    acuracia_media = float(np.mean(acuracias))
    acuracia_desvio = float(np.std(acuracias))
    f1_macro = float(np.mean(resultados["test_f1_macro"]))

    # c) Relatório. cross_val_predict usa os mesmos folds (mesma semente),
    # então cada frase é prevista por um modelo que não a viu no treino.
    previstas = cross_val_predict(construir_pipeline(), frases, intencoes, cv=folds)
    rotulos = sorted(contagem)

    mostrar()
    mostrar(f"Validação cruzada estratificada ({FOLDS_VALIDACAO} folds)")
    # Percorre a acurácia de cada fold, formatando com 3 casas.
    mostrar(
        "  Acurácia por fold: "
        + ", ".join(f"{a:.3f}" for a in acuracias)
    )
    mostrar(f"  Acurácia: {acuracia_media:.3f} ± {acuracia_desvio:.3f}")
    mostrar(f"  F1-macro: {f1_macro:.3f}")
    mostrar()
    mostrar("Relatório por intenção (previsões fora do fold de treino):")
    mostrar(classification_report(intencoes, previstas, labels=rotulos, digits=3))
    detalhes = metricas_por_intencao(intencoes, previstas, rotulos)
    mostrar("Matriz de confusão (linhas = real, colunas = prevista):")
    mostrar(_formatar_matriz(np.array(detalhes["matriz_confusao"]["valores"]), rotulos))

    # d) Modelo final com o dataset inteiro.
    modelo = treinar_modelo(frases, intencoes)
    caminho = salvar_modelo(modelo, caminho_saida)

    # e) Métricas
    return {
        "acuracia_media": acuracia_media,
        "acuracia_desvio": acuracia_desvio,
        "f1_macro": f1_macro,
        "por_intencao": detalhes["por_intencao"],
        "matriz_confusao": detalhes["matriz_confusao"],
        "n_frases": len(frases),
        "caminho_modelo": Path(caminho),
    }


# Execução direta: treina com os caminhos padrão e informa onde o modelo ficou.
if __name__ == "__main__":
    metricas = treinar()
    print()
    print(f"Modelo treinado com {metricas['n_frases']} frases e salvo em: {metricas['caminho_modelo']}")
