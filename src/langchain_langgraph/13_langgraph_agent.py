from pprint import pprint
from typing import TypedDict

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

MAX_TOOL_CALLS = 10


class State(TypedDict):
    messages: list
    performed_calls: int


@tool
def get_gdp(country: str) -> str:
    """Return the GDP of a country"""
    gdp_map = {
        "Brazil": "2 trillion USD",
        "Brasil": "2 trillion USD",
        "EUA": "20 trillion USD",
        "Argentina": "1 trillion USD",
    }

    return gdp_map.get(country, "GDP not found")


@tool
def get_population(country: str) -> str:
    """Return the population of a country"""
    population_map = {
        "Brazil": "215 million",
        "Brasil": "215 million",
        "EUA": "300 million",
        "Argentina": "150 million",
    }

    return population_map.get(country, "Country population not found")


tools_map = {"get_gdp": get_gdp, "get_population": get_population}

llm = ChatOllama(model="llama3.2")

llm_with_tools = llm.bind_tools([get_gdp, get_population])


def call_llm(state: State) -> dict:
    result = llm_with_tools.invoke(state["messages"])
    return {"messages": state["messages"] + [result]}


def call_tools(state: State) -> dict:
    last_message = state["messages"][-1]
    new_messages = []
    for tool_call in last_message.tool_calls:
        func = tools_map[tool_call["name"]]
        output = func.invoke(tool_call["args"])
        tool_message = ToolMessage(content=str(output), tool_call_id=tool_call["id"])
        new_messages.append(tool_message)

    return {
        "messages": state["messages"] + new_messages,
        "performed_calls": int(state["performed_calls"]) + 1,
    }


def router(state: State) -> str:
    last_message = state["messages"][-1]
    if last_message.tool_calls and state["performed_calls"] < MAX_TOOL_CALLS:
        return "has_tools"
    return "finish"


graph = StateGraph(State)
graph.add_node("call_llm", call_llm)
graph.add_node("call_tools", call_tools)
graph.add_edge(START, "call_llm")
graph.add_conditional_edges(
    "call_llm", router, {"has_tools": "call_tools", "finish": END}
)
graph.add_edge("call_tools", "call_llm")
app = graph.compile()

result = app.invoke(
    {
        "messages": [HumanMessage(content="Qual o PIB per capita do Brasil?")],
        "performed_calls": 0,
    }
)

pprint(result["messages"])
