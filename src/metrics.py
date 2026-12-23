"""Camada 2 - Métricas de negócio.

Uma função por pergunta de negócio. A regra que vale para todas:
"Receita, ticket, produtos e clientes consideram apenas pedidos concluídos."
A taxa de cancelamento é a exceção: ela é calculada sobre TODOS os pedidos.

Estas funções são a única fonte de números do projeto: o painel e o chat
chamam exatamente as mesmas funções, por isso os valores sempre batem.
"""

from decimal import Decimal

import pandas as pd


def completed_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Filtro reutilizável: apenas pedidos com status 'concluido'."""
    return df[df["status"] == "concluido"].copy()


def total_revenue(df: pd.DataFrame) -> Decimal:
    """Quanto foi vendido? Soma da receita dos pedidos concluídos."""
    validos = completed_orders(df)
    return Decimal(str(round(float(validos["receita"].sum()), 2)))


def total_orders(df: pd.DataFrame) -> int:
    """Quantas compras concluídas? (contar pedidos, não somar linhas)"""
    return int(completed_orders(df)["pedido_id"].nunique())


def products_sold(df: pd.DataFrame) -> int:
    """Quantas unidades saíram?"""
    return int(completed_orders(df)["quantidade"].sum())


def unique_clients(df: pd.DataFrame) -> int:
    """Quantos compradores únicos?"""
    return int(completed_orders(df)["cliente_id"].nunique())


def average_ticket_value(df: pd.DataFrame) -> Decimal:
    """Quanto cada pedido gerou, em média? (com proteção contra divisão por zero)"""
    orders = total_orders(df)
    if orders == 0:
        return Decimal("0")
    return (total_revenue(df) / orders).quantize(Decimal("0.01"))


def cancellation_rate(df: pd.DataFrame) -> float:
    """Qual percentual dos pedidos foi cancelado? (sobre todos os pedidos)"""
    total = df["pedido_id"].nunique()
    cancelled = df.loc[df["status"] == "cancelado", "pedido_id"].nunique()
    return round(cancelled / total * 100, 2) if total else 0.0


def monthly_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Receita dos pedidos concluídos agrupada por mês (para o gráfico)."""
    valid = completed_orders(df)
    return (
        valid.groupby("mes", as_index=False)[["receita"]]
        .sum()
        .round(2)
        .sort_values(by="mes")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Melhorias (Desafio final)
# ---------------------------------------------------------------------------

def average_revenue_per_client(df: pd.DataFrame) -> Decimal:
    """Nova métrica: receita média por cliente (receita total / clientes únicos)."""
    clients = unique_clients(df)
    if clients == 0:
        return Decimal("0")
    return (total_revenue(df) / clients).quantize(Decimal("0.01"))


def top_cities(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Novo gráfico: as N cidades com maior receita em pedidos concluídos."""
    valid = completed_orders(df)
    return (
        valid.groupby("cidade", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("pedido_id", "nunique"))
        .round({"receita": 2})
        .sort_values(["receita", "cidade"], ascending=[False, True])
        .head(n)
        .reset_index(drop=True)
    )


def filter_by_period(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Recorta o DataFrame por um período de datas (inclusive), no formato AAAA-MM-DD."""
    result = df
    if start:
        result = result[result["data"] >= pd.Timestamp(start)]
    if end:
        result = result[result["data"] <= pd.Timestamp(end)]
    return result


def period_summary(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> dict[str, object]:
    """Nova intenção: indicadores de um período de datas escolhido na pergunta."""
    recorte = filter_by_period(df, start, end)
    return {
        "periodo_inicio": start or str(df["data"].min().date()),
        "periodo_fim": end or str(df["data"].max().date()),
        "total_revenue": total_revenue(recorte),
        "total_orders": total_orders(recorte),
        "average_ticket_value": average_ticket_value(recorte),
        "products_sold": products_sold(recorte),
        "unique_clients": unique_clients(recorte),
        "cancellation_rate": cancellation_rate(recorte),
    }


def revenue_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Receita e pedidos concluídos por categoria (usado no ranking do chat)."""
    valid = completed_orders(df)
    return (
        valid.groupby("categoria", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("pedido_id", "nunique"))
        .round({"receita": 2})
        .sort_values("receita", ascending=False)
        .reset_index(drop=True)
    )


def top_products(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Produtos que mais geraram receita em pedidos concluídos."""
    valid = completed_orders(df)
    return (
        valid.groupby(["produto", "categoria"], as_index=False)
        .agg(receita=("receita", "sum"), unidades=("quantidade", "sum"))
        .round({"receita": 2})
        .sort_values("receita", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
