# Matriz de testes — avaliação cega da Maresia

Data de referência: quarta-feira, 18/11/2026 18:00 (America/Sao_Paulo). Dataset de treino: 277 frases.

| Categoria | Acertos/Total | % |
|---|---|---|
| esperada | 6/6 | 100,0% |
| reformulacao | 6/6 | 100,0% |
| ambigua | 3/4 | 75,0% |
| fora_escopo | 5/6 | 83,3% |
| limite | 5/5 | 100,0% |
| contexto | 3/3 | 100,0% |
| regra_negocio | 1/2 | 50,0% |
| encaminhamento | 1/2 | 50,0% |
| **total** | **30/34** | **88,2%** |

## Casos que falharam

| Id | Categoria | Mensagem | Motivo |
|---|---|---|---|
| T13 | ambigua | quero dar uma olhada no cardápio e já deixar uma mesa garantida pra sexta | tipo: esperado esclarecimento, obtido aceita |
| T18 | fora_escopo | vocês fazem delivery pro Campeche? | tipo: esperado abstencao\|fallback, obtido aceita; intencao: esperada fora_escopo, obtida horario_localizacao |
| T32 | regra_negocio | preciso de mesa pra 14 pessoas no sábado às 20h | tipo: esperado reserva\|encaminhamento, obtido aceita |
| T34 | encaminhamento | asdf qwer tyu | tipo: esperado encaminhamento, obtido fallback; texto: falta 'whatsapp' |

## Taxas de decisão nos casos

| Desfecho | Casos | % |
|---|---|---|
| Recusa (`abstencao`, fora do escopo) | 5/34 | 14,7% |
| Não entendi (`fallback`) | 1/34 | 2,9% |
| Esclarecimento | 3/34 | 8,8% |
| Encaminhamento humano | 3/34 | 8,8% |

## Métricas por intenção — validação cruzada (5 folds, 277 frases)

Acurácia 0,827 ± 0,053; F1-macro 0,815 ± 0,054.

| Intenção | Precisão | Recall | F1 | Suporte |
|---|---|---|---|---|
| cardapio_alergenicos | 0,859 | 0,873 | 0,866 | 63 |
| fora_escopo | 0,708 | 0,576 | 0,635 | 59 |
| horario_localizacao | 0,826 | 0,845 | 0,835 | 84 |
| reserva | 0,873 | 0,972 | 0,920 | 71 |

Matriz de confusão (linhas = intenção real, colunas = prevista):

| real \ prevista | cardapio_alergenicos | fora_escopo | horario_localizacao | reserva |
|---|---|---|---|---|
| cardapio_alergenicos | 55 | 5 | 3 | 0 |
| fora_escopo | 7 | 34 | 11 | 7 |
| horario_localizacao | 2 | 8 | 71 | 3 |
| reserva | 0 | 1 | 1 | 69 |

## Análise das falhas

### T13 (ambigua) — melhoria proposta

- **Mensagem:** quero dar uma olhada no cardápio e já deixar uma mesa garantida pra sexta
- **Resultado:** tipo: esperado esclarecimento, obtido aceita
- **Causa raiz:** detectar_pedidos_multiplos só conta trechos aceitos pela política normal. "quero dar uma olhada no cardápio" fica com 0,44 em cardapio_alergenicos, logo abaixo do limiar de 0,45, e vira fallback. Sobra uma única intenção aceita (reserva, 0,81), a mensagem inteira é aceita como reserva e o pedido do cardápio se perde.
- **Melhoria:** Na detecção de pedidos múltiplos, contar também trechos cuja intenção de domínio mais provável difere da do outro trecho com margem mínima, mesmo abaixo do limiar; ou ampliar o treino com formas de "ver/dar uma olhada no cardápio" sem copiar o caso.

### T18 (fora_escopo) — melhoria proposta

- **Mensagem:** vocês fazem delivery pro Campeche?
- **Resultado:** tipo: esperado abstencao|fallback, obtido aceita; intencao: esperada fora_escopo, obtida horario_localizacao
- **Causa raiz:** "delivery" é tema reservado e nunca aparece no treino. Sem a palavra decisiva, o modelo se apoia em "vocês" e no bairro "Campeche" e dá 0,59 para horario_localizacao (fora_escopo 0,13). A intenção é aceita, nenhum subtema da base casa e sai uma resposta fixa genérica.
- **Melhoria:** Quando horario_localizacao for aceita sem nenhum subtema reconhecido, pedir esclarecimento (ou tratar como fallback) em vez de sortear a resposta fixa; se a equipe liberar o tema, registrar na base que o restaurante não faz delivery.

### T32 (regra_negocio) — melhoria proposta

- **Mensagem:** preciso de mesa pra 14 pessoas no sábado às 20h
- **Resultado:** tipo: esperado reserva|encaminhamento, obtido aceita
- **Causa raiz:** A regra de negócio funciona: a resposta cita o limite de 10 pessoas, passa o contato e marca a conversa como encaminhada. Mas o primeiro turno do fluxo de reserva é embrulhado por _tratar_decisao com tipo "aceita", então o tipo não mostra o encaminhamento.
- **Melhoria:** _iniciar_reserva devolver o tipo "encaminhamento" quando a validação encaminha, e _tratar_decisao repassá-lo. Enquanto isso, a taxa de encaminhamento em metricas_completas.json é medida pelo estado da conversa, não pelo tipo.

### T34 (encaminhamento) — melhoria proposta

- **Mensagem:** asdf qwer tyu
- **Resultado:** tipo: esperado encaminhamento, obtido fallback; texto: falta 'whatsapp'
- **Causa raiz:** Com MAX_FALHAS_SEGUIDAS = 2, a segunda mensagem incompreensível do contexto já encaminha para um atendente e zera o contador. A mensagem do caso é a terceira falha e recomeça a contagem (fallback). O caso esperava o encaminhamento justamente nela: a expectativa diverge da regra documentada.
- **Melhoria:** Depois de um encaminhamento, novas falhas na mesma conversa repetirem o contato do atendente em vez de recomeçar do zero. O caso cego não foi alterado para não ajustar o teste ao resultado.

## Melhorias aplicadas fora dos casos cegos

### A1 — "qual o horário? / qual o expediente?"

- **Causa raiz:** O treino tinha várias frases fora_escopo do tipo "qual o horário do banco/cartório/detran…". Sem o complemento, "qual o horário?" ficava mais perto delas (fora_escopo 0,59 contra horario_localizacao 0,40) e a Maresia recusava a pergunta mais comum do domínio.
- **Melhoria aplicada:** Dataset v1.6: +12 frases curtas de horario_localizacao. Testes de ponta a ponta em testes/test_integracao.py passam pelo classificador real. "qual o horário do banco hoje?" continua em fora_escopo.

### A2 — "como faço pra chegar de ônibus?"

- **Causa raiz:** "ônibus" é tema reservado no treino e a base não tinha transporte público: a mensagem caía em fallback.
- **Melhoria aplicada:** como_chegar.onibus na base (TICEN → TISAN pela SC-401) e regra _consultar_onibus no diálogo (ônibus + destino no restaurante), sem frases de ônibus no treino. O caso T22 (ônibus TICEN–UFSC) continua recusado.
