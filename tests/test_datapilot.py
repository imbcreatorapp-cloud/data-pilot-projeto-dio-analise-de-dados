"""Testes das camadas de dados, métricas e ferramentas do chat.

Rode com:  uv run pytest
"""

import json
from decimal import Decimal

import httpx
import pandas as pd
import pytest
from openrouter import OpenRouter

from src import llm
from src.metrics import (
    average_revenue_per_client,
    average_ticket_value,
    cancellation_rate,
    monthly_revenue,
    period_summary,
    products_sold,
    top_cities,
    total_orders,
    total_revenue,
    unique_clients,
)
from src.preprocess import load_clean_data, preprocess, save_clean_data


@pytest.fixture
def raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pedido_id": ["P1", "P2", "P3", "P4", "P4", "P5"],
            "data": ["2025-01-10", "2025-01-20", "2025-02-05", "2025-03-01", "2025-03-01", "data ruim"],
            "produto": ["A", "B", "A", "C", "C", "A"],
            "categoria": ["X", "Y", "X", "Y", "Y", "X"],
            "cliente_id": ["C1", "C2", "C1", "C3", "C3", "C4"],
            "cidade": ["Recife", "Salvador", "Recife", "Curitiba", "Curitiba", "Recife"],
            "canal": ["site"] * 6,
            "quantidade": [2, 1, 1, 3, 3, 1],
            "preco_unitario": [10.0, 100.0, 10.0, 5.5, 5.5, 50.0],
            "status": [" CONCLUIDO", "cancelado ", "Concluido", "concluido", "concluido", "concluido"],
        }
    )


@pytest.fixture
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    return preprocess(raw)


def test_preprocess_limpa_o_dado(clean: pd.DataFrame) -> None:
    assert len(clean) == 4  # 1 duplicada + 1 data inválida removidas
    assert set(clean["status"]) == {"concluido", "cancelado"}
    assert list(clean["mes"]) == ["2025-01", "2025-01", "2025-02", "2025-03"]
    assert clean.loc[clean["pedido_id"] == "P4", "receita"].item() == 16.5


def test_salvar_e_ler_com_padrao_brasileiro(clean: pd.DataFrame, tmp_path) -> None:
    caminho = tmp_path / "sales_clean.csv"
    save_clean_data(clean, str(caminho))
    conteudo = caminho.read_text(encoding="utf-8")
    assert "pedido_id;data;" in conteudo and "16,5" in conteudo
    lido = load_clean_data(str(caminho))
    assert lido["receita"].sum() == pytest.approx(clean["receita"].sum())
    assert str(lido["data"].dtype).startswith("datetime64")


def test_metricas_consideram_apenas_concluidos(clean: pd.DataFrame) -> None:
    assert total_revenue(clean) == Decimal("46.5")  # 20 + 10 + 16.5 (P2 cancelado fica fora)
    assert total_orders(clean) == 3
    assert products_sold(clean) == 6
    assert unique_clients(clean) == 2
    assert average_ticket_value(clean) == Decimal("15.50")
    assert average_revenue_per_client(clean) == Decimal("23.25")
    assert cancellation_rate(clean) == 25.0  # 1 de 4 pedidos (sobre todos)


def test_metricas_com_dataframe_vazio(clean: pd.DataFrame) -> None:
    vazio = clean.iloc[0:0]
    assert average_ticket_value(vazio) == Decimal("0")
    assert average_revenue_per_client(vazio) == Decimal("0")
    assert cancellation_rate(vazio) == 0.0


def test_receita_mensal_e_top_cidades(clean: pd.DataFrame) -> None:
    mensal = monthly_revenue(clean)
    assert mensal.to_dict(orient="records") == [
        {"mes": "2025-01", "receita": 20.0},
        {"mes": "2025-02", "receita": 10.0},
        {"mes": "2025-03", "receita": 16.5},
    ]
    cidades = top_cities(clean, 5)
    assert list(cidades["cidade"]) == ["Recife", "Curitiba"]


def test_resumo_por_periodo(clean: pd.DataFrame) -> None:
    resumo = period_summary(clean, "2025-01-01", "2025-01-31")
    assert resumo["total_revenue"] == Decimal("20")
    assert resumo["total_orders"] == 1
    assert resumo["cancellation_rate"] == 50.0


# ---------------------------------------------------------------------------
# Ferramentas do chat: os números precisam bater com os do painel
# ---------------------------------------------------------------------------
@pytest.fixture
def base_real() -> pd.DataFrame:
    return load_clean_data()


def test_ferramentas_batem_com_o_painel(base_real: pd.DataFrame) -> None:
    resumo = llm.execute_tool("sales_summary", {}, base_real)
    assert resumo["total_revenue"] == total_revenue(base_real)
    assert resumo["total_orders"] == total_orders(base_real)
    assert resumo["average_ticket_value"] == average_ticket_value(base_real)

    eletronicos = base_real[base_real["categoria"] == "Eletrônicos"]
    filtrado = llm.execute_tool("sales_summary", {"categorias": ["Eletrônicos"]}, base_real)
    assert filtrado["total_revenue"] == total_revenue(eletronicos)

    cancel = llm.execute_tool("cancellation_rate", {}, base_real)
    assert cancel["cancellation_rate_percent"] == cancellation_rate(base_real)


def test_todas_as_ferramentas_declaradas_executam(base_real: pd.DataFrame) -> None:
    args = {"period_summary": {"start_date": "2025-07-01", "end_date": "2025-09-30"}}
    for tool in llm.TOOLS:
        nome = tool["function"]["name"]
        resultado = llm.execute_tool(nome, args.get(nome, {}), base_real)
        assert "error" not in resultado, nome
        json.dumps(resultado, default=llm._json_default)  # precisa ser serializável


def test_ferramenta_desconhecida(base_real: pd.DataFrame) -> None:
    assert "error" in llm.execute_tool("nao_existe", {}, base_real)


# ---------------------------------------------------------------------------
# Loop do agente com o OpenRouter simulado (sem rede, sem chave)
# ---------------------------------------------------------------------------
def _completion(message: dict) -> dict:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1,
        "model": "openrouter/free",
        "system_fingerprint": None,
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
    }


def test_agente_chama_a_ferramenta_pelo_nome(base_real: pd.DataFrame) -> None:
    pedidos: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        pedidos.append(body)
        if len(pedidos) == 1:  # 1ª rodada: o modelo pede a ferramenta
            return httpx.Response(
                200,
                json=_completion(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "top_cities", "arguments": '{"n": 3}'},
                            }
                        ],
                    }
                ),
            )
        # 2ª rodada: o modelo recebe o resultado e responde em texto
        return httpx.Response(200, json=_completion({"role": "assistant", "content": "São Paulo lidera."}))

    with OpenRouter(api_key="teste", client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
        resposta = llm.run_agent(client, "Quais as 3 cidades que mais vendem?", base_real)

    assert resposta.ok and resposta.text == "São Paulo lidera."
    assert pedidos[0]["tools"][0]["function"]["name"] == "sales_summary"
    assert pedidos[0]["tool_choice"] == "auto"
    assert [c["name"] for c in resposta.tool_calls] == ["top_cities"]
    retorno = json.loads(pedidos[1]["messages"][-1]["content"])
    esperado = top_cities(base_real, 3)
    assert [c["cidade"] for c in retorno["top_cities"]] == list(esperado["cidade"])
    assert pedidos[1]["messages"][-1]["role"] == "tool"
