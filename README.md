# 📊 Data Pilot — Painel de Vendas + Chat com os Dados

Projeto final do bootcamp da **DIO**: uma aplicação em Python com **Streamlit**, **Plotly**, **Pandas** e **OpenRouter** (sem framework de agentes), construída em camadas.

> **A regra que segura tudo:** **o Python calcula, a IA só explica.**
> O modelo de linguagem nunca recebe a planilha inteira nem inventa números: ele escolhe qual função de métrica chamar (*function calling*), o código executa a função pelo nome e devolve os valores exatos.

---

## 1. O que o Data Pilot faz e de onde vêm os dados

A aplicação tem **dois menus**:

1. **Painel** ([`src/app.py`](src/app.py)):
   - Cards de **Receita total**, **Pedidos**, **Ticket médio**, **Clientes únicos**, **Receita média por cliente** e **Taxa de cancelamento**;
   - Filtros na barra lateral por **categoria** e **período de datas**;
   - Gráfico interativo de **Receita por mês** (Plotly) e **Top 5 cidades por receita**.
2. **Converse com os dados** ([`src/llm.py`](src/llm.py)):
   - Chat em português conectado ao **OpenRouter** (`openrouter/free`);
   - O modelo decide sozinho qual ferramenta chamar, o Python calcula e a resposta mostra quais ferramentas e argumentos foram usados.

### Origem e preparação dos dados

Os dados vêm de uma base sintética de vendas de uma loja em [`data/sales.csv`](data/sales.csv) (**225 linhas** no arquivo bruto, cobrindo o ano de **2025**), gerada pelo script reproduzível [`scripts/gerar_sales.py`](scripts/gerar_sales.py). Ela simula problemas reais de uma planilha exportada: status com maiúsculas/espaços variados (`CONCLUIDO`, ` concluido`, `Cancelado `), linhas duplicadas (15) e datas inválidas (3).

A camada [`src/preprocess.py`](src/preprocess.py) limpa os dados e exporta [`data_processed/sales_clean.csv`](data_processed/sales_clean.csv) (**207 linhas válidas**) no padrão brasileiro (`;` como separador e `,` como decimal), lido da mesma forma pelo painel e pelo chat:

- Converte `data` com `pd.to_datetime(..., errors="coerce")` e remove datas inválidas;
- Cria a coluna `mes` (`AAAA-MM`);
- Padroniza `status` (`strip().lower()`);
- Remove linhas duplicadas (`drop_duplicates()`);
- Calcula `receita = quantidade * preco_unitario`.

### Regra de negócio das métricas ([`src/metrics.py`](src/metrics.py))

- **Pedidos concluídos (`status == "concluido"`):** Receita total (`R$ 243.359,70`), Pedidos (`163`), Ticket médio (`R$ 1.493,00`), Produtos vendidos (`363`), Clientes únicos (`80`), Receita média por cliente (`R$ 3.042,00`), Receita por mês e Top 5 cidades;
- **Todos os pedidos:** Taxa de cancelamento (`21,26%`).

---

## 2. Prints do aplicativo em funcionamento

### Painel principal (todas as categorias e período completo)

![Painel principal do Data Pilot](docs/images/painel_principal.png)

### Painel com filtro por categoria (`Eletrônicos`)

![Painel filtrado por Eletrônicos](docs/images/painel_filtrado.png)

### Converse com os dados (com escolha automática de ferramentas)

Repare que os números respondidos pelo chat (`R$ 243.359,70`, `163` pedidos, ticket médio `R$ 1.493,00`, `80` clientes únicos e receita média por cliente de `R$ 3.042,00`) batem exatamente com os cards do painel, porque ambos chamam as mesmas funções de [`src/metrics.py`](src/metrics.py):

![Conversa respondida no Data Pilot](docs/images/chat_conversa.png)

*(O print do chat foi capturado simulando localmente apenas a resposta do OpenRouter enquanto o código executava as ferramentas reais de `src/metrics.py`.)*

---

## 3. Como instalar, configurar o `.env` e rodar

### Pré-requisitos
- Python **3.12+** e [`uv`](https://docs.astral.sh/uv/) instalados;
- Uma conta gratuita no [OpenRouter](https://openrouter.ai/) para gerar sua chave de API (`OPENROUTER_API_KEY`).

### Passo a passo

1. **Instale as dependências:**
   ```bash
   uv sync
   ```

2. **Configure as variáveis de ambiente:**
   ```bash
   cp .env.example .env
   ```
   Abra o `.env` e cole a sua chave:
   ```env
   OPENROUTER_API_KEY=sk-or-v1-sua-chave-aqui
   OPENROUTER_MODEL=openrouter/free
   ```
   > O `.env` está no [`.gitignore`](.gitignore) e **nunca vai para o repositório** — apenas o [`.env.example`](.env.example) é versionado.
   > Se trocar `OPENROUTER_MODEL`, confira no OpenRouter se o modelo escolhido suporta **chamada de ferramentas (`tools`)**. Modelos gratuitos têm limite de uso e podem variar de velocidade.

3. **(Opcional) Reprocesse os dados limpos:**
   ```bash
   uv run python src/preprocess.py
   ```

4. **Inicie o aplicativo Streamlit** *(não execute como script Python comum)*:
   ```bash
   uv run streamlit run main.py
   ```

5. **Rode os testes automatizados:**
   ```bash
   uv run pytest
   ```

---

## 4. Ferramentas que o modelo pode chamar e melhorias escolhidas

Em [`src/llm.py`](src/llm.py), o agente segue a arquitetura em 3 passos sem framework:
1. Define a lista `TOOLS` com `name`, `description` e `parameters` (JSON Schema);
2. Envia `tools=TOOLS` e `tool_choice="auto"` para o OpenRouter;
3. Recebe o nome e os argumentos pedidos pelo modelo e executa a função correspondente em `execute_tool`.

| Ferramenta | O que calcula | Parâmetros |
|---|---|---|
| `sales_summary` | Receita total, pedidos, ticket médio, produtos, clientes únicos e receita média por cliente | `categorias` (opcional) |
| `monthly_revenue` | Receita de pedidos concluídos agrupada por mês (`AAAA-MM`) | `categorias` (opcional) |
| `cancellation_rate` | Percentual de cancelamento sobre todos os pedidos + contagens | `categorias` (opcional) |
| `average_revenue_per_client` | Receita média por cliente (`receita / clientes únicos`) | `categorias` (opcional) |
| `top_cities` | Ranking das cidades com maior receita e número de pedidos | `n` (padrão `5`), `categorias` (opcional) |
| `period_summary` | Todos os indicadores dentro de um intervalo de datas | `start_date`, `end_date` (`AAAA-MM-DD`), `categorias` (opcional) |
| `sales_ranking` | Ranking de receita por categoria e produtos mais vendidos | `n` (padrão `5`), `categorias` (opcional) |

### Melhorias implementadas (Desafio Final)

Implementei os quatro caminhos de evolução sugeridos no desafio:

1. **Nova métrica:** `average_revenue_per_client` (receita média por cliente = `R$ 3.042,00`), exibida em card no painel e exposta como ferramenta no chat.
2. **Novo gráfico:** **Top 5 cidades por receita** no painel (São Paulo lidera com `R$ 57.629,16`, seguida por Rio de Janeiro e Belo Horizonte), respondendo ao filtro de categoria e período.
3. **Nova intenção com parâmetros:** `period_summary(start_date, end_date)` — perguntas como *"Como foram as vendas no 3º trimestre de 2025?"* passam as datas para o Python filtrar e calcular os indicadores do período (`R$ 44.380,71` em `29` pedidos). Também adicionei filtro de `categorias` nas ferramentas.
4. **Portfólio e qualidade:** este `README.md`, prints reais do painel e do chat em [`docs/images/`](docs/images/) e suíte de **10 testes** em [`tests/test_datapilot.py`](tests/test_datapilot.py) cobrindo limpeza, padrão `;`/`,`, consistência entre chat e painel e o loop de *function calling*.

---

## 5. Estrutura do repositório

```
├── main.py                        # Ponto de entrada do Streamlit (chama src.app.main)
├── pyproject.toml                 # Dependências e configuração do projeto (uv)
├── uv.lock                        # Versões travadas das dependências
├── .env.example                   # Modelo das variáveis de ambiente (sem segredos)
├── .gitignore                     # Bloqueia .env, .venv e caches
├── .streamlit/config.toml         # Tema escuro do Data Pilot
├── data/
│   └── sales.csv                  # Base bruta de vendas (225 linhas)
├── data_processed/
│   └── sales_clean.csv            # Base limpa (sep=";", decimal=",")
├── scripts/
│   └── gerar_sales.py             # Script que gera data/sales.csv (reproduzível)
├── src/
│   ├── preprocess.py              # Camada 1: ETL / limpeza e leitura CSV BR
│   ├── metrics.py                 # Camada 2: funções de métricas e regras de negócio
│   ├── app.py                     # Camada 3: interface Streamlit + gráficos Plotly
│   └── llm.py                     # Camada 4: OpenRouter + function calling
├── tests/
│   └── test_datapilot.py          # Testes automatizados das camadas e ferramentas
└── docs/images/                   # Prints do painel e do chat
```

---
Projeto desenvolvido por **Iago Mendonça Bernini** para o bootcamp da [DIO](https://www.dio.me/).
