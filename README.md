# Maresia — a assistente virtual do Tempero Açoriano

[![Testes](https://github.com/LucasdaCosta04/maresia-chatbot/actions/workflows/testes.yml/badge.svg)](https://github.com/LucasdaCosta04/maresia-chatbot/actions/workflows/testes.yml)
![Versão](https://img.shields.io/badge/vers%C3%A3o-v1.1-0a7ea4)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

A **Maresia** é a assistente virtual do **Tempero Açoriano**, um restaurante fictício de frutos do mar em
Santo Antônio de Lisboa, Florianópolis/SC. Ela responde dúvidas sobre o cardápio e os alergênicos, conduz
uma reserva simulada e informa horário e localização. Para isso, usa um classificador de intenções treinado
com scikit-learn, um extrator de entidades baseado em regras e uma base de conhecimento em JSON.

Projeto desenvolvido para a **A3 | Projeto Integrador de Inteligência Artificial**.

![Conversa com herança de contexto e o painel "Como a Maresia entendeu"](docs/tela_contexto.png)

---

## O que a Maresia faz

### Intenções

O classificador reconhece quatro intenções. Elas estão em `dados/intencoes_treino.csv`, com 277 frases
(dataset v1.6: 63 de cardápio, 71 de reserva, 84 de horário e localização e 59 fora do escopo).

| Intenção | O que cobre | Exemplos de mensagem |
|---|---|---|
| `cardapio_alergenicos` | Pratos, preços, restrições (sem glúten, sem lactose, vegetariano, vegano) e alergênicos de cada prato | "A moqueca leva camarão?", "Vocês têm opção sem glúten?" |
| `reserva` | Reserva guiada: coleta pessoas, data, horário e nome, valida as regras e pede confirmação | "Quero reservar uma mesa", "Mesa p/ 4 no sábado às 20h" |
| `horario_localizacao` | Horário de funcionamento (inclusive de um dia específico), endereço, estacionamento e como chegar (de carro, aplicativo, bicicleta, a pé ou ônibus) | "Qual o horário?", "Onde fica o restaurante?", "Como chego de ônibus?" |
| `fora_escopo` | Assuntos sem relação com o restaurante | "Qual a previsão do tempo?" |

### Comportamentos de diálogo

- **Regras prioritárias:** pedido de atendente, cancelar, contato, ajuda, saudação e despedida são
  reconhecidos antes do classificador e recebem uma resposta fixa.
- **Consultas diretas à base:** porções ("prato para 2 pessoas?"), faixas de preço ("algo até 50 reais?")
  e ônibus até o restaurante ("como chego de ônibus?") são respondidos com os dados da base, antes do
  classificador. "Ônibus" fica fora do treino de propósito (veja `dados/LEIAME_dados.md`), então uma regra
  só responde quando a mensagem aponta para o restaurante. Um trajeto qualquer pela cidade continua fora do
  escopo.
- **Herança de contexto:** depois de "Que horas vocês abrem no sábado?", a mensagem "E no domingo?" é
  respondida com o horário de domingo (veja a captura acima).
- **Pedidos múltiplos:** "Quero reservar uma mesa e também saber se a moqueca tem camarão" vira
  "Você pediu mais de uma coisa: 1) reservas; 2) cardápio e alergênicos. Por qual começamos?".
- **Data solta:** uma mensagem só com a data ("sábado") leva a Maresia a perguntar se a pessoa quer
  reservar ou saber o horário daquele dia.
- **Esclarecimento:** quando a mensagem é do domínio, mas o modelo hesita entre duas intenções, a Maresia
  pergunta em vez de chutar.
- **Abstenção:** se a intenção mais provável é `fora_escopo`, a Maresia recusa com educação.
- **Fallback e encaminhamento humano:** quando nada se destaca, a Maresia diz que não entendeu e sugere os
  assuntos que conhece. Depois de **2 falhas seguidas**, ou se a pessoa pedir, encaminha a conversa para um
  atendente. O contador de falhas volta a zero quando uma mensagem é entendida.

![Dois pedidos na mesma mensagem e o pedido de esclarecimento](docs/tela_dois_pedidos.png)

---

## Como a IA funciona

```mermaid
flowchart LR
    A([Mensagem]) --> C{Regras<br/>prioritárias}
    C -- casou --> Z([Resposta])
    C -- não --> D{Reserva em<br/>andamento?}
    D -- sim --> R[Preenche slots<br/>e confirma] --> Z
    D -- não --> M{Pedidos<br/>múltiplos?}
    M -- sim --> Q[Por qual<br/>começamos?] --> Z
    M -- não --> S{Só uma data?}
    S -- sim --> Q2[Reserva ou<br/>horário?] --> Z
    S -- não --> P[Pré-processamento] --> T[TF-IDF palavras<br/>+ caracteres] --> L[Regressão<br/>Logística]
    L --> G{Política de decisão}
    G -- aceita --> H[Herança de contexto<br/>+ entidades + base] --> Z
    G -- esclarecimento --> Z
    G -- abstenção --> Z
    G -- fallback --> F[Falhas seguidas] --> Z
```

1. **Pré-processamento** (`chatbot/preprocessamento.py`): minúsculas, remoção de acentos, expansão de
   abreviações de chat (`vc`, `p/`, `hj`, `pra`…), números trocados pelo token `num` e pontuação e emojis
   removidos. Assim, "Mesa p/ 4 às 20h!!" vira `mesa para num as num h`. As stopwords são mantidas: na
   validação cruzada, removê-las piorou a acurácia.
2. **Classificador** (`chatbot/modelo.py`): um TF-IDF de palavras (1–2-gramas) e um de caracteres
   (2–5-gramas, que tolera erros de digitação) alimentam uma Regressão Logística com classes balanceadas.
3. **Política de decisão:**
   - **aceita** quando a confiança é ≥ **0,45** e a margem para a 2ª intenção é ≥ **0,15**;
   - **abstenção** quando a mais provável é `fora_escopo`;
   - **esclarecimento** quando as duas primeiras intenções de domínio somam ≥ 0,70 e a 2ª tem ≥ 0,20;
   - **fallback** nos demais casos.
4. **Entidades** (`chatbot/entidades.py`): pratos, alergênicos, restrições, número de pessoas, data (inclusive
   relativa: "amanhã", "sábado"), horário, período do dia e nome. Elas detalham as respostas e preenchem a
   reserva.
5. **Resposta** (`chatbot/dialogo.py`): monta o texto a partir da base `dados/base_conhecimento.json`
   (cardápio, funcionamento, regras de reserva e respostas fixas de cada intenção).

### Onde está cada parte no código

| Parte | Arquivo | Responsabilidade |
|---|---|---|
| Configuração | `chatbot/config.py` | Limiares, parâmetros do modelo, caminhos e fuso horário |
| Pré-processamento | `chatbot/preprocessamento.py` | Normalização do texto para o classificador |
| Classificador | `chatbot/modelo.py` | Pipeline TF-IDF + Regressão Logística, política de decisão e pedidos múltiplos |
| Entidades | `chatbot/entidades.py` | Extração de pratos, alergênicos, restrições, pessoas, data, horário e nome |
| Diálogo | `chatbot/dialogo.py` | Regras, reserva, contexto, esclarecimento, fallback e encaminhamento |
| Conhecimento | `chatbot/conhecimento.py` | Respostas de horário e localização por subtema (endereço, como chegar, estacionamento, aberto agora, horário da semana) |
| Treino | `treinar.py` | Validação cruzada, precisão/recall/F1 por intenção, matriz de confusão e gravação do modelo |
| Avaliação | `avaliar.py` | Avaliação cega dos 34 casos, taxas de decisão, análise de falhas e gráficos em `resultados/` |
| API e interface | `app.py`, `templates/`, `static/` | Servidor Flask, página do chat e painel de explicabilidade |
| Dados de treino | `dados/intencoes_treino.csv` | Frases rotuladas (`frase,intencao`) |
| Base de conhecimento | `dados/base_conhecimento.json` | Restaurante, funcionamento, reserva, cardápio, alergênicos e respostas |
| Casos de teste | `dados/casos_teste.csv` | 34 casos inéditos com tipo, intenção e trecho de resposta esperados |

---

## Como executar

### Pré-requisitos

- **Python 3.10+** (o CI testa 3.10 e 3.13)
- Git

### Instalação

**Windows (PowerShell)**

```powershell
git clone https://github.com/LucasdaCosta04/maresia-chatbot.git
cd maresia-chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS**

```bash
git clone https://github.com/LucasdaCosta04/maresia-chatbot.git
cd maresia-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Treinar o modelo

```bash
python treinar.py
```

O script mostra a contagem por intenção, a validação cruzada estratificada (5 folds), o relatório por
intenção e a matriz de confusão. Depois, treina com o dataset inteiro e salva
`modelos/classificador.joblib`. O modelo não é versionado, então rode este passo antes do primeiro uso.

### 2. Rodar a API e a interface

```bash
python app.py                  # http://127.0.0.1:5000
```

Para ligar o modo debug, use `FLASK_DEBUG=1 python app.py` (no PowerShell: `$env:FLASK_DEBUG=1; python app.py`).
Se o modelo ainda não foi treinado, o servidor sobe mesmo assim e as rotas de mensagem respondem **503**.

### 3. Rodar os testes

```bash
python -m pytest -q
```

São 505 testes em `testes/`, cobrindo pré-processamento, entidades, modelo, diálogo, conhecimento, treino,
avaliação, API e interface web. `testes/test_integracao.py` passa pelo classificador real de ponta a ponta
(mensagem → modelo → diálogo → resposta, também pela API). Os testes treinam um modelo próprio em memória e
não dependem de `modelos/`.

### 4. Rodar a avaliação cega

```bash
python avaliar.py
```

Precisa do modelo do passo 1. Regrava `resultados/` com os 34 casos, as métricas e os gráficos. Veja
[Avaliação e métricas](#avaliação-e-métricas).

### 5. Capturar as telas (opcional)

```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
python docs/capturar_telas.py
```

O script sobe um servidor próprio com data fixa (18/11/2026) e respostas com semente fixa, então as
imagens saem sempre iguais. Ele abre o Chromium headless e grava `docs/tela_contexto.png`,
`docs/tela_dois_pedidos.png` e `docs/tela_celular.png`. Antes de cada captura, confere que a página não tem
rolagem horizontal nem vertical. Para usar um servidor que já está rodando, passe `--conectar` (e `--url`,
se não for `http://127.0.0.1:5000`). Nesse caso as respostas seguem o relógio real.

### Scripts de checagem dos dados

```bash
python scripts/checar_dataset.py      # valida dados/intencoes_treino.csv
python scripts/checar_base.py         # valida dados/base_conhecimento.json
python scripts/checar_casos_teste.py  # valida dados/casos_teste.csv e mede o vazamento contra o treino
```

No Windows, se o terminal mostrar erro de codificação ao imprimir acentos, rode antes `$env:PYTHONUTF8=1`
(PowerShell).

---

## Interface web

A página tem o chat com sugestões de mensagem e o painel **"Como a Maresia entendeu"**, que mostra, para a
última mensagem:

1. **Pré-processamento:** texto original, normalizado e tokens;
2. **Probabilidade por intenção:** barras com a linha do limiar de confiança;
3. **Entidades extraídas;**
4. **Decisão:** emblema, camada que respondeu, intenção e confiança;
5. **Contexto da conversa:** assunto atual, etapa e dados da reserva, falhas seguidas e outros dados da sessão.

No desktop, o painel fica ao lado do chat. Em telas de até 1080px, vira uma gaveta aberta pelo botão
"Análise da IA". O layout ocupa a altura da tela (`100dvh`): só a lista de mensagens e o painel rolam.

![Layout no celular (390×844): conversa e gaveta do painel](docs/tela_celular.png)

---

## API

| Rota | Corpo | Descrição |
|---|---|---|
| `POST /api/chat` (alias `POST /api/mensagem`) | `{"mensagem": "...", "sessao": "..."}` | Responde à mensagem. Sem `sessao`, ou com um id desconhecido, cria uma sessão nova e devolve o id |
| `POST /api/reiniciar` | `{"sessao": "..."}` | Limpa o estado da sessão e devolve a saudação |
| `GET /api/saude` | — | `status`, `modelo_carregado`, `sessoes_ativas`, `limiar`, `margem_minima` e `modelo` (metadados) |

A mensagem pode ter no máximo 500 caracteres. Erros vêm em JSON, como `{"erro": "...", "status": 400}`.

Exemplo de `POST /api/chat` com `{"mensagem": "Vocês abrem domingo?"}`, feito numa quarta-feira,
18/11/2026. Os campos `entidades`, `contexto` e `modelo` foram encurtados:

```json
{
  "resposta": "No domingo (22/11) abrimos no almoço das 11:30 às 16:00.",
  "intencao": "horario_localizacao",
  "tipo": "aceita",
  "decisao": "aceita",
  "confianca": 0.9709,
  "margem": 0.9584,
  "alternativas": [
    {"intencao": "horario_localizacao", "probabilidade": 0.9709},
    {"intencao": "cardapio_alergenicos", "probabilidade": 0.0125},
    {"intencao": "reserva", "probabilidade": 0.0113}
  ],
  "herdou_contexto": false,
  "encaminhado": false,
  "encaminhar_humano": false,
  "falhas_seguidas": 0,
  "sessao": "3f2a…",

  "texto_original": "Vocês abrem domingo?",
  "texto_normalizado": "voces abrem domingo",
  "tokens": ["voces", "abrem", "domingo"],
  "entidades": {"data": "2026-11-22", "dia_semana": "domingo", "pessoas": null, "horario": null},
  "limiar": 0.45,
  "margem_minima": 0.15,
  "probabilidades": {
    "cardapio_alergenicos": 0.0125, "fora_escopo": 0.0053,
    "horario_localizacao": 0.9709, "reserva": 0.0113
  },
  "contexto": {"assunto": "horario_localizacao", "etapa_reserva": null, "slots": {}, "falhas_seguidas": 0},
  "modelo": {"tipo": "TF-IDF (palavras + caracteres) + Regressão Logística", "intencoes": ["..."]}
}
```

`tipo` (e o alias `decisao`) pode ser `aceita`, `esclarecimento`, `abstencao`, `fallback`, `regra`,
`reserva` ou `encaminhamento`. As sessões ficam em memória e se perdem quando o servidor reinicia.

---

## Avaliação e métricas

A Maresia é avaliada em duas camadas:

1. **Classificador** (`python treinar.py`): validação cruzada estratificada com 5 folds e semente fixa
   sobre as 277 frases do dataset. Cada frase é prevista por um modelo que não a viu no treino.
2. **Chatbot inteiro** (`python avaliar.py`): avaliação cega dos 34 casos inéditos de
   `dados/casos_teste.csv` (esperadas, reformulações, ambíguas, fora do escopo, limite, contexto, regras de
   negócio e encaminhamento). Cada caso roda numa conversa nova, com o relógio fixo em quarta-feira,
   18/11/2026, 18:00, e passa por regras, classificador, entidades, base e diálogo. Um caso só passa se o
   tipo de resposta, a intenção e o trecho esperado da resposta baterem.

```bash
python treinar.py   # treina e mostra a validação cruzada
python avaliar.py   # avalia os 34 casos e regrava resultados/
```

### Resumo

| Métrica | Valor |
|---|---|
| Acerto nos casos cegos | **30/34 = 88,2%** |
| Acurácia (validação cruzada) | **0,827 ± 0,053** |
| F1-macro (validação cruzada) | **0,815 ± 0,054** |
| Taxa de recusa (fora do escopo) | 5/34 = 14,7% |
| Taxa de "não entendi" (fallback) | 1/34 = 2,9% |
| Taxa de esclarecimento | 3/34 = 8,8% |
| Taxa de encaminhamento humano | 3/34 = 8,8% |

| Intenção | Precisão | Recall | F1 |
|---|---|---|---|
| `cardapio_alergenicos` | 0,859 | 0,873 | 0,866 |
| `reserva` | 0,873 | 0,972 | 0,920 |
| `horario_localizacao` | 0,826 | 0,845 | 0,835 |
| `fora_escopo` | 0,708 | 0,576 | 0,635 |

| Categoria dos casos | Acertos |
|---|---|
| esperada | 6/6 |
| reformulação | 6/6 |
| ambígua | 3/4 |
| fora do escopo | 5/6 |
| limite | 5/5 |
| contexto | 3/3 |
| regra de negócio | 1/2 |
| encaminhamento | 1/2 |

### Leitura dos resultados

- **`fora_escopo` é a classe mais difícil** (recall de 0,576): 11 de 59 frases fora do escopo foram
  previstas como horário e localização, porque muitas usam de propósito palavras do domínio em outro
  sentido ("horário do banco", "localização do celular").
- **Limiar de confiança:** entre 0,30 e 0,50 o acerto nos casos fica em 30/34. A partir de 0,55 os
  fallbacks crescem e o acerto cai, até 27/34 em 0,70. O valor 0,45 fica na faixa estável, com folga
  antes da queda.
- **Comparação de abordagens:** com o dataset v1.6, o TF-IDF só de caracteres (0,845) superou a
  combinação de palavras e caracteres (0,827) na validação cruzada, dentro do desvio entre folds. Os dois
  empatam nos casos cegos. A combinação foi mantida, e a escolha deve ser revista se a diferença se
  repetir com mais dados. A linha de base MultinomialNB fica em 0,744.
- **As 4 falhas dos casos cegos** (T13, T18, T32, T34) têm causa raiz e melhoria proposta em
  `resultados/matriz_testes.md`. Duas não são do classificador: T32 encaminha corretamente o grupo de 14
  pessoas, mas devolve o tipo errado, e T34 espera um encaminhamento que a regra de 2 falhas seguidas já
  fez no turno anterior.
- **Melhorias aplicadas** depois de uma sondagem manual (fora dos casos cegos): "qual o horário?" e
  "qual o expediente?" eram recusadas como fora do escopo e "como chego de ônibus?" caía no fallback.
  As correções e as causas estão no mesmo arquivo.

### Arquivos em `resultados/`

| Arquivo | Conteúdo |
|---|---|
| `resultados_casos.csv` | Os 34 casos: entrada, tipo/intenção/trecho esperados, tipo/intenção obtidos, confiança, margem, encaminhamento, resultado, motivo da falha e resposta gerada |
| `matriz_testes.md` | Acerto por categoria, taxas de decisão, métricas por intenção, matriz de confusão e análise de cada falha |
| `metricas_completas.json` | Todas as métricas em JSON: validação cruzada por intenção, casos, taxas, falhas e melhorias aplicadas |
| `resumo_metricas.json` | Resumo curto: acerto por categoria e validação cruzada |
| `matriz_confusao.png` | Intenção esperada × obtida nos 34 casos |
| `limiar_confianca.csv` / `.png` | Acertos, fallbacks e recusas para limiares de 0,30 a 0,70 |
| `comparacao_abordagens.csv` / `.png` | Validação cruzada de 4 abordagens, incluindo a linha de base Naive Bayes |
| `verificacao_vazamento.csv` | Frase de treino mais parecida com cada caso (todas abaixo do limite de 0,85) |

---

## Estrutura do projeto

```
maresia-chatbot/
├── .github/
│   ├── ISSUE_TEMPLATE/          # modelos de issue (erro, tarefa)
│   ├── pull_request_template.md
│   └── workflows/testes.yml     # CI: pytest em Python 3.10 e 3.13
├── chatbot/
│   ├── __init__.py
│   ├── config.py                # limiares e parâmetros
│   ├── conhecimento.py          # respostas de horário e localização por subtema
│   ├── dialogo.py               # gerenciador de diálogo
│   ├── entidades.py             # extração de entidades
│   ├── modelo.py                # TF-IDF + Regressão Logística e política de decisão
│   └── preprocessamento.py      # normalização do texto
├── dados/
│   ├── base_conhecimento.json   # restaurante, cardápio, reserva e respostas
│   ├── casos_teste.csv          # 34 casos inéditos da avaliação cega
│   ├── intencoes_treino.csv     # frases de treino (frase,intencao)
│   └── LEIAME_dados.md          # origem, critérios e evolução dos dados
├── docs/
│   ├── capturar_telas.py        # gera as capturas com Playwright
│   ├── tela_contexto.png
│   ├── tela_dois_pedidos.png
│   └── tela_celular.png
├── modelos/                     # modelo treinado (.joblib, não versionado)
├── resultados/                  # saídas de avaliar.py (ver "Avaliação e métricas")
│   ├── comparacao_abordagens.csv / .png
│   ├── limiar_confianca.csv / .png
│   ├── matriz_confusao.png
│   ├── matriz_testes.md
│   ├── metricas_completas.json
│   ├── resultados_casos.csv
│   ├── resumo_metricas.json
│   └── verificacao_vazamento.csv
├── scripts/
│   ├── checar_base.py           # valida a base de conhecimento
│   ├── checar_casos_teste.py    # valida os casos de teste e mede o vazamento
│   └── checar_dataset.py        # valida o dataset
├── static/                      # styles.css e script.js da interface
├── templates/index.html         # página do chat
├── testes/                      # testes automatizados (pytest)
│   ├── test_app.py              # API Flask e interface web
│   ├── test_avaliacao.py        # avaliar.py e arquivos de resultados
│   ├── test_casos_teste.py      # formato e vazamento dos casos de teste
│   ├── test_conhecimento.py     # subtemas de horário e localização
│   ├── test_dialogo.py          # regras, reserva, contexto e encaminhamento
│   ├── test_entidades.py        # extração de entidades
│   ├── test_integracao.py       # ponta a ponta com o classificador real
│   ├── test_modelo.py           # classificador e política de decisão
│   ├── test_preprocessamento.py # normalização do texto
│   └── test_treinar.py          # treino e métricas por intenção
├── app.py                       # servidor Flask (API + interface)
├── avaliar.py                   # avaliação cega e métricas
├── treinar.py                   # treino e validação do modelo
├── pytest.ini
├── requirements.txt             # dependências do projeto
├── requirements-dev.txt         # pytest e Playwright
├── .editorconfig / .gitattributes / .gitignore
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

---

## Desafio ao vivo: adicionar uma intenção nova sem mexer no código

As frases de treino ficam em `dados/intencoes_treino.csv` e as respostas em `dados/base_conhecimento.json`.
Para ensinar a Maresia a responder sobre **formas de pagamento**:

**1. Adicione as frases ao CSV** com o rótulo novo (use pelo menos 15 frases variadas):

```csv
vocês aceitam pix,pagamento
posso pagar com pix,pagamento
qual a chave pix,pagamento
formas de pagamento,pagamento
aceitam cartão de crédito,pagamento
posso pagar em dinheiro,pagamento
```

**2. Adicione a intenção à lista `intencoes` da base**, com as respostas:

```json
{
  "intencao": "pagamento",
  "frases": [],
  "respostas_fixas": [
    "Aceitamos PIX, cartões de crédito e débito e dinheiro. 🌊"
  ]
}
```

**3. Treine de novo e suba o servidor:**

```bash
python treinar.py
python app.py
```

Mensagens como "aceita pix?" passam a ser respondidas pela intenção nova, sem nenhum `.py` alterado. O
painel mostra a nova barra de probabilidade.

> Os temas de pagamento estão reservados para este desafio. Por isso, `scripts/checar_dataset.py` e
> `scripts/checar_base.py` apontam esse conteúdo como erro, e o rótulo novo não está na lista de rótulos
> permitidos do checador.

---

## Parâmetros (`chatbot/config.py`)

| Parâmetro | Valor | Efeito |
|---|---|---|
| `LIMIAR_CONFIANCA` | `0.45` | Probabilidade mínima para aceitar uma intenção |
| `MARGEM_MINIMA` | `0.15` | Diferença mínima entre a 1ª e a 2ª intenção para aceitar |
| `SOMA_ESCLARECIMENTO` | `0.70` | Soma mínima das duas primeiras intenções de domínio para pedir esclarecimento |
| `MIN_SEGUNDA_ESCLARECIMENTO` | `0.20` | Probabilidade mínima da 2ª intenção no esclarecimento |
| `MAX_FALHAS_SEGUIDAS` | `2` | Falhas seguidas antes de encaminhar para um atendente |
| `MIN_PALAVRAS_PEDIDO` | `2` | Tamanho mínimo de um trecho para contar como pedido separado |
| `NGRAM_PALAVRAS` / `NGRAM_CARACTERES` | `(1, 2)` / `(2, 5)` | Faixas de n-gramas do TF-IDF |
| `C_REGULARIZACAO` | `10` | Inverso da regularização da Regressão Logística |
| `FOLDS_VALIDACAO` | `5` | Folds da validação cruzada em `treinar.py` |
| `MAX_CARACTERES_MENSAGEM` | `500` | Tamanho máximo de uma mensagem na API |
| `FUSO_HORARIO` | `America/Sao_Paulo` | Fuso usado para datas relativas e para as regras de reserva |

Um limiar maior deixa a Maresia mais cautelosa: mais esclarecimentos e fallbacks, menos respostas erradas.
Um limiar menor faz o contrário.

---

## Limitações conhecidas

- **Dataset pequeno:** 277 frases, com classes levemente desbalanceadas (59 a 84 por intenção). A acurácia
  de validação cruzada fica em torno de 83%, e frases muito diferentes das de treino podem cair em
  esclarecimento ou fallback.
- **Falhas conhecidas:** as 4 falhas dos casos cegos (pedido duplo com cardápio de baixa confiança,
  delivery, tipo da resposta de grupo grande e contagem de falhas depois do encaminhamento) estão
  analisadas em `resultados/matriz_testes.md`.
- **Reserva simulada:** a reserva é validada e confirmada, mas não é gravada em banco de dados nem enviada a
  uma agenda.
- **Sessões em memória:** cada sessão tem estado próprio, mas tudo se perde quando o servidor reinicia, e não
  há limpeza automática de sessões antigas.
- **Entidades por regras:** datas, horários e nomes são reconhecidos por padrões fixos. Formas pouco comuns
  podem não ser entendidas.
- **Dados fictícios:** restaurante, endereço, cardápio, preços e horários foram inventados para fins acadêmicos.
- **Só português:** o pré-processamento, as entidades e os dados são em português do Brasil.

---

## Equipe e contribuições

As entregas abaixo podem ser conferidas no histórico de commits e nos pull requests do repositório.

| Integrante | Frente principal | Entregas verificáveis |
|---|---|---|
| **Carlos Henrique Lohn** | Dados, base de conhecimento e avaliação | Dataset de intenções (138 → 224 frases e v1.3) e `dados/LEIAME_dados.md`; base de conhecimento do Tempero Açoriano; `scripts/checar_dataset.py` e `scripts/checar_base.py`; extração de entidades (`chatbot/entidades.py`) e seus testes; os 34 casos de teste inéditos e `scripts/checar_casos_teste.py`; avaliação cega (`avaliar.py`), matriz de confusão, curva de limiar e comparação de abordagens; módulo de conhecimento (`chatbot/conhecimento.py`) e seus testes. |
| **Lucas da Costa** | Interface, documentação e infraestrutura | Estrutura inicial do repositório (licença, dependências, `.editorconfig`, `.gitattributes`); README, `CONTRIBUTING.md`, `CHANGELOG.md` e modelos de issue e pull request; CI com GitHub Actions; interface web (`templates/index.html`, `static/styles.css`, `static/script.js`) com o painel "Como a Maresia entendeu" e o layout responsivo; testes da rota web e dos campos da API; capturas de tela com Playwright (`docs/capturar_telas.py`). |
| **Murilo Ferreira** | Modelo, diálogo e API | Pré-processamento (`chatbot/preprocessamento.py`); classificador TF-IDF + Regressão Logística e política de decisão (`chatbot/modelo.py`); `treinar.py` com validação cruzada; regras prioritárias, esclarecimento e contador de falhas; fluxo de reserva com slots e regras de negócio; herança de contexto; pedidos múltiplos e data solta; API Flask (`app.py`); filtros do cardápio por categoria, alergênico, restrição e preço; frases de treino v1.4 e v1.5; testes do diálogo. |

---

## Licença

- **Código:** [MIT](LICENSE). © 2026 Equipe Maresia: Carlos, Lucas e Murilo.
- **Dados** (pasta `dados/`): [Creative Commons Atribuição 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.pt_BR).
