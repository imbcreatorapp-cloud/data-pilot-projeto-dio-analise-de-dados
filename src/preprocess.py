"""Camada 1 - Preparação dos dados (ETL simples).

Lê a planilha crua de vendas (data/sales.csv), limpa e salva a versão pronta
para análise em data_processed/sales_clean.csv.

Uso:
    uv run python src/preprocess.py
"""

import os

import pandas as pd

ARQUIVO_BRUTO = "data/sales.csv"
PASTA_SAIDA = "data_processed"
ARQUIVO_LIMPO = f"{PASTA_SAIDA}/sales_clean.csv"

# Padrão brasileiro: ";" separa colunas e "," separa decimais.
# Quem salva e quem lê precisam usar o MESMO padrão (ver load_clean_data).
SEPARADOR = ";"
DECIMAL = ","


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica as regras de limpeza e devolve um novo DataFrame."""
    df = df.copy()

    # O argumento errors="coerce" transforma datas inválidas em nulo (NaT)
    df["data"] = pd.to_datetime(df["data"], errors="coerce", format="%Y-%m-%d")
    # Sem data não dá para colocar a venda em um mês: descartamos essas linhas
    df = df.dropna(subset=["data"])

    # Criação de feature: extrai o período ano-mês (ex: 2025-07)
    df["mes"] = df["data"].dt.to_period("M").astype(str)

    # Padronização de texto: remove espaços extras e deixa tudo em minúsculas
    df["status"] = df["status"].str.strip().str.lower()

    # Limpeza: remove linhas idênticas duplicadas (mesma venda lançada 2x)
    df = df.drop_duplicates()

    # Engenharia de atributos: faturamento de cada linha de venda
    df["receita"] = (df["quantidade"] * df["preco_unitario"]).round(2)

    return df.reset_index(drop=True)


def save_clean_data(df: pd.DataFrame, caminho: str = ARQUIVO_LIMPO) -> None:
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    # index=False evita que o pandas crie uma coluna extra de números sem nome
    df.to_csv(caminho, index=False, sep=SEPARADOR, decimal=DECIMAL, date_format="%Y-%m-%d")


def load_clean_data(caminho: str = ARQUIVO_LIMPO) -> pd.DataFrame:
    """Lê o arquivo limpo com o MESMO separador e decimal usados para salvar."""
    df = pd.read_csv(caminho, sep=SEPARADOR, decimal=DECIMAL, parse_dates=["data"])
    df["mes"] = df["mes"].astype(str)
    return df


def main() -> None:
    # 1. Extração
    df = pd.read_csv(ARQUIVO_BRUTO)

    print("--- Diagnóstico Inicial ---")
    print(df.head())
    print("Formato:", df.shape)
    print(df.dtypes)
    print("Status encontrados:", sorted(df["status"].unique()))
    print("Linhas duplicadas:", df.duplicated().sum())
    print("-" * 30)

    # 2. Transformação
    limpo = preprocess(df)
    print(f"Linhas: {len(df)} (bruto) -> {len(limpo)} (limpo)")
    print("Status após padronização:", sorted(limpo["status"].unique()))

    # 3. Carregamento
    save_clean_data(limpo)
    print(f"\n[Sucesso] O dado limpo foi salvo em '{ARQUIVO_LIMPO}'")


if __name__ == "__main__":
    main()
