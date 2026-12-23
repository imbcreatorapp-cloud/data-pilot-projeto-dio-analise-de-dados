"""Camada 3 - Interface (Streamlit + Plotly).

Dois menus:
- Painel: cards, filtro por categoria/período e gráficos;
- Converse com os dados: chat em que o modelo escolhe sozinho a ferramenta.

Rode SEMPRE com:  uv run streamlit run main.py   (não como script Python comum)
"""

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from src.llm import DEFAULT_MODEL, ask_openrouter, filter_categories
from src.metrics import (
    average_revenue_per_client,
    average_ticket_value,
    cancellation_rate,
    filter_by_period,
    monthly_revenue,
    top_cities,
    total_orders,
    total_revenue,
    unique_clients,
)
from src.preprocess import load_clean_data

VIOLETA = "#cba6f7"
AZUL = "#89b4fa"

EXEMPLOS = [
    "Resuma os principais resultados",
    "Qual foi o melhor mês?",
    "Quais as 5 cidades que mais vendem?",
    "Qual a receita média por cliente?",
    "Como foram as vendas no 3º trimestre de 2025?",
    "A taxa de cancelamento preocupa?",
]


def brl(valor: object) -> str:
    """Formata no padrão brasileiro: R$ 1.234,56."""
    texto = f"{float(valor):,.2f}"  # type: ignore[arg-type]
    return "R$ " + texto.replace(",", "X").replace(".", ",").replace("X", ".")


@st.cache_data
def load_data() -> pd.DataFrame:
    return load_clean_data()


# ---------------------------------------------------------------------------
# Menu 1 - Painel
# ---------------------------------------------------------------------------
def dashboard() -> None:
    df = load_data()
    data_min, data_max = df["data"].min().date(), df["data"].max().date()

    with st.sidebar:
        st.subheader(":material/tune: Controle")
        st.caption("Filtre a visualização")
        categories = st.pills(
            "Categorias",
            sorted(df["categoria"].unique()),
            selection_mode="multi",
            width="stretch",
            key="categories",
        )
        periodo = st.date_input(
            "Período",
            value=(data_min, data_max),
            min_value=data_min,
            max_value=data_max,
            format="DD/MM/YYYY",
            key="periodo",
        )

    # Toda métrica e gráfico usa o MESMO DataFrame filtrado
    filtered_df = filter_categories(df, categories)
    if isinstance(periodo, tuple) and len(periodo) == 2:
        inicio, fim = periodo
        filtered_df = filter_by_period(filtered_df, str(inicio), str(fim))
    else:
        inicio, fim = data_min, data_max

    data = monthly_revenue(filtered_df)

    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        with st.container(gap="xxsmall"):
            st.title(":material/space_dashboard: :violet[Data Pilot]", anchor=False)
            st.caption("Visão consolidada das vendas por categoria e período.")
        st.badge("Painel de vendas", icon=":material/space_dashboard:", color="violet")

    filtro_txt = ", ".join(categories) if categories else "todas as categorias"
    periodo_txt = f"{inicio:%d/%m/%Y} a {fim:%d/%m/%Y}" if isinstance(inicio, date) else ""
    st.caption(f":material/filter_alt: Filtro ativo: **{filtro_txt}** · {periodo_txt}")

    if filtered_df.empty:
        st.warning("Nenhuma venda encontrada para o filtro selecionado.")
        return

    st.space("small")

    revenue_panel, secondary_panel = st.columns([1.65, 1])
    revenue_panel.metric(
        ":violet-badge[:material/paid: Receita total]",
        brl(total_revenue(filtered_df)),
        border=True,
        height=280,
        chart_data=data["receita"],
        chart_type="area",
        help="Soma da receita dos pedidos concluídos.",
    )
    with secondary_panel:
        st.metric(
            ":blue-badge[:material/receipt_long: Pedidos]",
            total_orders(filtered_df),
            border=True,
            height=132,
            help="Pedidos concluídos (pedido_id únicos).",
        )
        st.metric(
            ":green-badge[:material/analytics: Ticket médio]",
            brl(average_ticket_value(filtered_df)),
            border=True,
            height=132,
            help="Receita total ÷ pedidos concluídos.",
        )

    col1, col2, col3 = st.columns(3)
    col1.metric(
        ":orange-badge[:material/group: Clientes únicos]",
        unique_clients(filtered_df),
        border=True,
    )
    col2.metric(
        ":violet-badge[:material/person_raised_hand: Receita média por cliente]",
        brl(average_revenue_per_client(filtered_df)),
        border=True,
        help="Nova métrica: receita total ÷ clientes únicos.",
    )
    col3.metric(
        ":red-badge[:material/block: Taxa de cancelamento]",
        f"{cancellation_rate(filtered_df):.2f}%".replace(".", ","),
        border=True,
        help="Pedidos cancelados ÷ todos os pedidos.",
    )

    st.space("small")

    fig = px.line(data, x="mes", y="receita", markers=True)
    fig.update_traces(
        line={"color": VIOLETA, "width": 3},
        marker={"color": "#b4befe", "size": 7},
        fill="tozeroy",
        fillcolor="rgba(203, 166, 247, 0.08)",
        hovertemplate="%{x}<br>R$ %{y:,.2f}<extra></extra>",
    )
    fig.update_layout(
        height=380,
        margin={"l": 20, "r": 20, "t": 20, "b": 16},
        hovermode="x unified",
        xaxis_title=None,
        yaxis_title=None,
    )
    fig.update_yaxes(tickprefix="R$ ", tickformat="~s")

    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(":material/show_chart: Receita por mês", anchor=False)
            st.badge("Mensal", color="blue")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "scrollZoom": False})

    # Novo gráfico (Desafio final): as 5 cidades que mais vendem
    cidades = top_cities(filtered_df, 5).sort_values("receita").copy()
    cidades["rotulo"] = cidades["receita"].map(brl)
    fig_cidades = px.bar(cidades, x="receita", y="cidade", orientation="h", text="rotulo")
    fig_cidades.update_traces(
        marker_color=AZUL,
        textposition="inside",
        hovertemplate="%{y}<br>R$ %{x:,.2f}<extra></extra>",
    )
    fig_cidades.update_layout(
        height=320,
        margin={"l": 20, "r": 20, "t": 10, "b": 10},
        xaxis_title=None,
        yaxis_title=None,
    )
    fig_cidades.update_xaxes(tickprefix="R$ ", tickformat="~s")

    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(":material/location_city: Top 5 cidades por receita", anchor=False)
            st.badge("Novo", color="green")
        st.plotly_chart(fig_cidades, width="stretch", config={"displayModeBar": False, "scrollZoom": False})


# ---------------------------------------------------------------------------
# Menu 2 - Converse com os dados
# ---------------------------------------------------------------------------
def _show_tool_calls(tool_calls: list[dict]) -> None:
    if not tool_calls:
        return
    nomes = ", ".join(f"`{c['name']}`" for c in tool_calls)
    with st.expander(f":material/build: Ferramentas usadas: {nomes}"):
        for call in tool_calls:
            st.markdown(f"**{call['name']}** · argumentos: `{call['arguments'] or {}}`")
            st.json(call["result"], expanded=False)


def data_chat() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stChatMessage"] p { font-size: 1.05rem; line-height: 1.7; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title(":material/forum: :violet[Converse com os dados]", anchor=False)
    st.caption(
        "O agente escolhe sozinho qual função de métrica chamar. O Python calcula, a IA só explica."
    )

    with st.sidebar:
        st.subheader(":material/smart_toy: Agente")
        st.caption(f"Modelo: `{st.session_state.get('modelo', DEFAULT_MODEL)}` via OpenRouter")
        if st.button("Limpar conversa", icon=":material/delete:", width="stretch"):
            st.session_state["data_chat_messages"] = []
            st.rerun()

    messages = st.session_state.setdefault("data_chat_messages", [])

    if not messages:
        st.write("Experimente uma pergunta:")
        with st.container(horizontal=True, gap="small"):
            for exemplo in EXEMPLOS:
                if st.button(exemplo, key=f"ex-{exemplo}"):
                    st.session_state["pending_question"] = exemplo
                    st.rerun()

    for message in messages:
        with st.chat_message(message["role"], avatar=message.get("avatar")):
            st.write(message["content"])
            _show_tool_calls(message.get("tool_calls", []))

    typed = st.chat_input("Faça uma pergunta sobre os dados", submit_mode="disable")
    question = typed or st.session_state.pop("pending_question", None)
    if question:
        history = list(messages)
        messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant", avatar=":material/robot_2:"):
            with st.spinner("Consultando os dados..."):
                answer = ask_openrouter(question, load_data(), history)
            if answer.ok:
                st.write(answer.text)
            else:
                st.warning(answer.text, icon=":material/warning:")
            _show_tool_calls(answer.tool_calls)
        messages.append(
            {
                "role": "assistant",
                "content": answer.text,
                "avatar": ":material/robot_2:",
                "tool_calls": answer.tool_calls,
            }
        )


def main() -> None:
    st.set_page_config(page_title="Data Pilot", page_icon=":material/analytics:", layout="wide")
    page = st.navigation(
        [
            st.Page(dashboard, title="Painel", icon=":material/space_dashboard:", url_path="painel", default=True),
            st.Page(data_chat, title="Converse com os dados", icon=":material/forum:", url_path="data_chat"),
        ]
    )
    page.run()


if __name__ == "__main__":
    main()
