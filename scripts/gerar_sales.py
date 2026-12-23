"""Gera a base sintética de vendas (data/sales.csv) usada no Data Pilot.

A base imita uma planilha "crua" exportada de um sistema de loja:
- status escrito de vários jeitos ("CONCLUIDO", " concluido", "Concluido", "Cancelado " ...);
- algumas linhas duplicadas (a mesma venda lançada duas vezes);
- algumas datas inválidas.

Assim a etapa de preparação (src/preprocess.py) tem trabalho de verdade a fazer.
O arquivo gerado já está versionado em data/sales.csv; este script só documenta
como ele foi criado e permite recriá-lo (a semente fixa garante o mesmo resultado).

Uso:
    uv run python scripts/gerar_sales.py
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
TOTAL_PEDIDOS = 210
DUPLICADOS = 15
DATAS_INVALIDAS = 3

PRODUTOS = [
    # produto, categoria, preço base
    ("Luminária Smart", "Casa Inteligente", 189.90),
    ("Smart Speaker Mini", "Casa Inteligente", 399.90),
    ("Tomada Inteligente Wi-Fi", "Casa Inteligente", 89.90),
    ("Mochila Urban", "Utilidades", 237.41),
    ("Suporte para Notebook", "Utilidades", 146.90),
    ("Garrafa Térmica 1L", "Utilidades", 119.90),
    ("Cadeira Ergo", "Móveis", 1259.90),
    ("Mesa Office Compact", "Móveis", 899.90),
    ("Headset Cloud", "Acessórios", 265.90),
    ("Mouse Precision", "Acessórios", 151.91),
    ("Teclado Mecânico TKL", "Acessórios", 349.90),
    ("Notebook Pulse 14", "Eletrônicos", 3324.90),
    ("Monitor Vision 27", "Eletrônicos", 1499.90),
    ("Tablet Nova 10", "Eletrônicos", 1899.90),
]

CIDADES = [
    ("São Paulo", 0.24), ("Rio de Janeiro", 0.15), ("Belo Horizonte", 0.11),
    ("Curitiba", 0.10), ("Recife", 0.09), ("Salvador", 0.09),
    ("Brasília", 0.08), ("Fortaleza", 0.07), ("Porto Alegre", 0.07),
]
CANAIS = [("site", 0.35), ("marketplace", 0.30), ("aplicativo", 0.20), ("loja física", 0.15)]

STATUS_CONCLUIDO = ["concluido", "Concluido", "CONCLUIDO", " concluido", "concluido "]
STATUS_CANCELADO = ["cancelado", "Cancelado", "CANCELADO", " cancelado "]
TAXA_CANCELAMENTO = 0.20


def escolher(opcoes_com_peso, rng):
    itens, pesos = zip(*opcoes_com_peso)
    return rng.choices(itens, weights=pesos, k=1)[0]


def gerar_linhas(rng: random.Random) -> list[dict]:
    inicio = date(2025, 1, 1)
    linhas = []
    for i in range(1, TOTAL_PEDIDOS + 1):
        produto, categoria, preco_base = rng.choice(PRODUTOS)
        # pequena variação de preço (promoções / reajustes)
        preco = round(preco_base * rng.choice([1, 1, 1, 0.95, 0.9, 1.05]), 2)
        quantidade = rng.choices([1, 2, 3, 4, 5], weights=[35, 28, 18, 12, 7])[0]
        if categoria in ("Eletrônicos", "Móveis"):
            quantidade = min(quantidade, 3)
        cancelado = rng.random() < TAXA_CANCELAMENTO
        linhas.append({
            "pedido_id": f"PED-{i:04d}",
            "data": (inicio + timedelta(days=rng.randint(0, 364))).isoformat(),
            "produto": produto,
            "categoria": categoria,
            "cliente_id": f"CLI-{rng.randint(1, 90):03d}",
            "cidade": escolher(CIDADES, rng),
            "canal": escolher(CANAIS, rng),
            "quantidade": quantidade,
            "preco_unitario": preco,
            "status": rng.choice(STATUS_CANCELADO if cancelado else STATUS_CONCLUIDO),
        })

    # datas inválidas (erro de digitação no sistema de origem)
    for linha in rng.sample(linhas, DATAS_INVALIDAS):
        linha["data"] = rng.choice(["2025-13-01", "sem data", "31/02/2025"])

    # linhas duplicadas: a mesma venda exportada duas vezes
    duplicadas = [dict(l) for l in rng.sample(linhas, DUPLICADOS)]
    linhas.extend(duplicadas)
    rng.shuffle(linhas)
    linhas.sort(key=lambda l: l["pedido_id"])
    return linhas


def main() -> None:
    rng = random.Random(SEED)
    linhas = gerar_linhas(rng)
    destino = Path("data/sales.csv")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas)
    print(f"{len(linhas)} linhas salvas em {destino}")


if __name__ == "__main__":
    main()
