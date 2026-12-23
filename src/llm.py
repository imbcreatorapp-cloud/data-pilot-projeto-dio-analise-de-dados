"""Camada 4 - Conversa com os dados (LLM + function calling via OpenRouter).

A regra que segura tudo: **o Python calcula, a IA só explica**.

Em vez de mandar todos os números no prompt (contexto), descrevemos cada função
de métrica como uma *ferramenta* (nome, descrição e parâmetros). O modelo lê a
pergunta, escolhe sozinho qual ferramenta precisa, o nosso código executa a
função pelo nome e devolve o resultado. Só então o modelo escreve a resposta.

Edição em 3 passos (como nas aulas):
1. Descrever as ferramentas (TOOLS) com nome, descrição e parâmetros;
2. Passar as ferramentas na chamada ao modelo (tools=..., tool_choice="auto");
3. Executar a ferramenta pelo nome que o modelo devolveu (execute_tool).
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, cast

import pandas as pd
from dotenv import load_dotenv
from openrouter import OpenRouter
from openrouter.components import ChatFunctionToolFunctionTypedDict, ChatMessagesTypedDict

from src.metrics import (
    average_revenue_per_client,
    average_ticket_value,
    cancellation_rate,
    completed_orders,
    monthly_revenue,
    period_summary,
    products_sold,
    revenue_by_category,
    top_cities,
    top_products,
    total_orders,
    total_revenue,
    unique_clients,
)

DEFAULT_MODEL = "openrouter/free"  # Free Models Router do OpenRouter
MAX_TOOL_ROUNDS = 4
HISTORY_TURNS = 6  # quantas mensagens anteriores o modelo enxerga

CATEGORIAS = ["Acessórios", "Casa Inteligente", "Eletrônicos", "Móveis", "Utilidades"]

# Parâmetro opcional reutilizado por várias ferramentas: o mesmo filtro do painel.
_CATEGORIAS_PARAM = {
    "type": "array",
    "items": {"type": "string", "enum": CATEGORIAS},
    "description": (
        "Opcional. Restringe o cálculo a estas categorias (o mesmo filtro do painel). "
        "Omita para considerar todas as categorias."
    ),
}


def _params(extra: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    properties = {"categorias": _CATEGORIAS_PARAM, **(extra or {})}
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


# ---------------------------------------------------------------------------
# 1º passo - descrição das ferramentas
# A descrição é o que o modelo lê para decidir qual função chamar:
# quanto mais clara (o que retorna + exemplos de pergunta), melhor a escolha.
# ---------------------------------------------------------------------------
TOOLS: list[ChatFunctionToolFunctionTypedDict] = [
    {
        "type": "function",
        "function": {
            "name": "sales_summary",
            "description": (
                "Retorna os principais indicadores consolidados das vendas (pedidos concluídos): "
                "receita total, número de pedidos, ticket médio, produtos vendidos, clientes únicos "
                "e receita média por cliente. Use para perguntas gerais como 'qual a receita total?', "
                "'quantos pedidos?', 'qual o ticket médio?' ou 'resuma os resultados'."
            ),
            "parameters": _params(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "monthly_revenue",
            "description": (
                "Retorna a receita de pedidos concluídos agrupada por mês (AAAA-MM). "
                "Use para tendência, sazonalidade, melhor ou pior mês."
            ),
            "parameters": _params(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancellation_rate",
            "description": (
                "Retorna a taxa de cancelamento dos pedidos, em percentual, calculada sobre todos os "
                "pedidos (concluídos + cancelados), junto com as contagens usadas no cálculo."
            ),
            "parameters": _params(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "average_revenue_per_client",
            "description": (
                "Retorna a receita média por cliente: receita total dos pedidos concluídos dividida "
                "pelo número de clientes únicos. Use para 'quanto cada cliente gasta em média?'."
            ),
            "parameters": _params(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_cities",
            "description": (
                "Retorna o ranking das cidades que mais vendem (maior receita em pedidos concluídos), "
                "com receita e número de pedidos de cada cidade."
            ),
            "parameters": _params(
                {
                    "n": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Quantas cidades retornar. Padrão: 5.",
                    }
                }
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "period_summary",
            "description": (
                "Retorna os indicadores (receita, pedidos, ticket médio, produtos, clientes e taxa de "
                "cancelamento) de um PERÍODO DE DATAS específico. Use sempre que a pergunta citar um "
                "intervalo: mês, trimestre, semestre ou datas ('no primeiro trimestre', 'entre março e "
                "junho', 'em julho de 2025'). Converta o período para datas AAAA-MM-DD."
            ),
            "parameters": _params(
                {
                    "start_date": {
                        "type": "string",
                        "description": "Data inicial (inclusive), no formato AAAA-MM-DD. Ex.: 2025-01-01.",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Data final (inclusive), no formato AAAA-MM-DD. Ex.: 2025-03-31.",
                    },
                },
                required=["start_date", "end_date"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sales_ranking",
            "description": (
                "Retorna o ranking de receita por categoria e os produtos que mais geraram receita. "
                "Use para 'qual produto vendeu mais?', 'qual categoria gera mais receita?'."
            ),
            "parameters": _params(
                {
                    "n": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Quantos produtos retornar no ranking. Padrão: 5.",
                    }
                }
            ),
        },
    },
]


# ---------------------------------------------------------------------------
# 3º passo - executar a ferramenta pelo nome
# ---------------------------------------------------------------------------
def filter_categories(df: pd.DataFrame, categorias: list[str] | None) -> pd.DataFrame:
    """Mesmo filtro aplicado no painel (src/app.py)."""
    return df[df["categoria"].isin(categorias)] if categorias else df


def _records(table: pd.DataFrame) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], table.to_dict(orient="records"))


def _summary(df: pd.DataFrame) -> dict[str, object]:
    return {
        "completed_orders_rows": len(completed_orders(df)),
        "total_revenue": total_revenue(df),
        "total_orders": total_orders(df),
        "average_ticket_value": average_ticket_value(df),
        "products_sold": products_sold(df),
        "unique_clients": unique_clients(df),
        "average_revenue_per_client": average_revenue_per_client(df),
    }


def _cancellation(df: pd.DataFrame) -> dict[str, object]:
    return {
        "cancellation_rate_percent": cancellation_rate(df),
        "total_orders_all_status": int(df["pedido_id"].nunique()),
        "cancelled_orders": int(df.loc[df["status"] == "cancelado", "pedido_id"].nunique()),
    }


def _to_int(value: Any, default: int) -> int:
    try:
        return max(1, min(20, int(value)))
    except (TypeError, ValueError):
        return default


def execute_tool(name: str, arguments: dict[str, Any], df: pd.DataFrame) -> dict[str, object]:
    categorias = arguments.get("categorias") or None
    if categorias is not None and not isinstance(categorias, list):
        categorias = [categorias]
    data = filter_categories(df, categorias)
    n = _to_int(arguments.get("n", 5), 5)

    tools: dict[str, Callable[[], dict[str, object]]] = {
        "sales_summary": lambda: _summary(data),
        "monthly_revenue": lambda: {"monthly_revenue": _records(monthly_revenue(data))},
        "cancellation_rate": lambda: _cancellation(data),
        "average_revenue_per_client": lambda: {
            "average_revenue_per_client": average_revenue_per_client(data),
            "total_revenue": total_revenue(data),
            "unique_clients": unique_clients(data),
        },
        "top_cities": lambda: {"top_cities": _records(top_cities(data, n))},
        "period_summary": lambda: period_summary(
            data, arguments.get("start_date"), arguments.get("end_date")
        ),
        "sales_ranking": lambda: {
            "revenue_by_category": _records(revenue_by_category(data)),
            "top_products": _records(top_products(data, n)),
        },
    }
    tool = tools.get(name)
    if tool is None:
        return {"error": f"Ferramenta desconhecida: {name}"}
    try:
        result = tool()
    except (ValueError, TypeError) as exc:  # ex.: data em formato inválido
        return {"error": f"Não foi possível executar {name}: {exc}"}
    result["filtro_categorias"] = categorias or "todas"
    return result


def _json_default(value: object) -> object:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    raise TypeError(f"Unsupported value: {type(value).__name__}")


# ---------------------------------------------------------------------------
# Loop do agente
# ---------------------------------------------------------------------------
@dataclass
class AgentAnswer:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # o que foi chamado (para exibir)
    ok: bool = True


def _system_prompt(df: pd.DataFrame) -> str:
    inicio = df["data"].min().strftime("%Y-%m-%d")
    fim = df["data"].max().strftime("%Y-%m-%d")
    return (
        "Você é o Data Pilot, um agente de análise de vendas. Responda em português do Brasil, "
        "de forma clara e objetiva, sem inventar dados. Use as ferramentas sempre que precisar de "
        "números; elas são a única fonte permitida. Nunca estime, arredonde de forma diferente nem "
        "calcule valores novos por conta própria: repita os números exatamente como as ferramentas "
        "retornarem, formatando dinheiro como R$ 1.234,56. Se as ferramentas não tiverem a "
        "informação, diga que não sabe com base nos dados disponíveis.\n"
        f"A base cobre vendas de {inicio} a {fim}. Categorias: {', '.join(CATEGORIAS)}."
    )


def _history_messages(history: list[dict[str, Any]] | None) -> list[ChatMessagesTypedDict]:
    msgs: list[ChatMessagesTypedDict] = []
    for item in (history or [])[-HISTORY_TURNS:]:
        if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
            msgs.append(cast(ChatMessagesTypedDict, {"role": item["role"], "content": item["content"]}))
    return msgs


def run_agent(
    client: OpenRouter,
    question: str,
    df: pd.DataFrame,
    history: list[dict[str, Any]] | None = None,
    model: str | None = None,
) -> AgentAnswer:
    messages: list[ChatMessagesTypedDict] = [
        cast(ChatMessagesTypedDict, {"role": "system", "content": _system_prompt(df)}),
        *_history_messages(history),
        cast(ChatMessagesTypedDict, {"role": "user", "content": question}),
    ]
    log: list[dict[str, Any]] = []

    for _ in range(MAX_TOOL_ROUNDS):
        # 2º passo - passar as ferramentas e deixar o modelo escolher (tool_choice="auto")
        response = client.chat.send(
            model=model or os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            content = message.content if isinstance(message.content, str) else ""
            if content.strip():
                return AgentAnswer(content, log)
            return AgentAnswer("O modelo não retornou uma resposta válida. Tente novamente.", log, ok=False)

        messages.append(cast(ChatMessagesTypedDict, message.model_dump(exclude_none=True)))
        for tool_call in tool_calls:
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise json.JSONDecodeError("argumentos não são um objeto", "", 0)
            except json.JSONDecodeError:
                arguments = {}
                result: dict[str, object] = {"error": "Argumentos inválidos para a ferramenta."}
            else:
                result = execute_tool(tool_call.function.name, arguments, df)
            log.append({"name": tool_call.function.name, "arguments": arguments, "result": result})
            messages.append(
                cast(
                    ChatMessagesTypedDict,
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False, default=_json_default),
                    },
                )
            )

    return AgentAnswer("Não foi possível concluir a análise no número permitido de consultas.", log, ok=False)


def ask_openrouter(
    question: str, df: pd.DataFrame, history: list[dict[str, Any]] | None = None
) -> AgentAnswer:
    _ = load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return AgentAnswer(
            "Defina OPENROUTER_API_KEY no arquivo .env para conversar com os dados "
            "(copie o .env.example para .env e cole a sua chave).",
            ok=False,
        )
    try:
        with OpenRouter(api_key=api_key, x_open_router_title="Data Pilot", timeout_ms=90_000) as client:
            return run_agent(client, question, df, history)
    except Exception as exc:  # noqa: BLE001 - qualquer falha de rede/limite vira mensagem amigável
        print(f"[OpenRouter] {type(exc).__name__}: {exc}")
        detalhe = str(exc).lower()
        if "429" in detalhe or "rate" in detalhe:
            return AgentAnswer(
                "O modelo gratuito atingiu o limite de uso no momento. Aguarde alguns segundos e tente de novo.",
                ok=False,
            )
        if "401" in detalhe or "auth" in detalhe or "key" in detalhe:
            return AgentAnswer("A chave do OpenRouter é inválida ou expirou. Confira o arquivo .env.", ok=False)
        return AgentAnswer("Não foi possível conectar ao OpenRouter. Tente novamente.", ok=False)
