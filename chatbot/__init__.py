"""Pacote principal da Maresia, a assistente virtual do Tempero Acoriano.

Arquitetura (do texto recebido ate a resposta):

- config.py: parametros ajustaveis (limiares, caminhos, fuso horario);
- preprocessamento.py: normalizacao do texto para o classificador;
- modelo.py: classificador TF-IDF + Regressao Logistica e politica de decisao;
- entidades.py: extracao por regras de pratos, alergenicos, datas, horarios etc.;
- conhecimento.py: respostas de horario e localizacao montadas a partir da base;
- dialogo.py: gerenciador de dialogo (regras, reserva, contexto, fallback).

O servidor web (app.py), o treino (treinar.py) e a avaliacao (avaliar.py)
ficam na raiz do repositorio e usam os modulos deste pacote.
"""
