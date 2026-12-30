from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph


@tool
def get_weather(city: str) -> str:
    """Return the current weather of a city"""
    fake_data = {
        "São Paulo": "27ºC",
        "Nova York": "25ºC",
        "Santos": "30ºC",
        "Lisboa": "28ºC",
    }

    return fake_data.get(city, "City not found")


@tool
def get_flight_price(origin: str, destination: str) -> str:
    """Return the flight price between a city origin and a city destination"""
    fake_data = {
        ("São Paulo", "Lisboa"): 250.5,
        ("Viena", "Lisboa"): 2550.5,
        ("Tokio", "Lisboa"): 2150.5,
        ("Santos", "Orlando"): 1000,
    }

    price = fake_data.get((origin, destination))

    if price:
        return f"R$ {price}"
    return "There is no flight price between these two cities"


@tool
def get_hotel_price(city: str, stars: int) -> str:
    """Return the hotel price, based on a city and the number of stars"""
    fake_data = {
        ("Lisboa", 3): 250.5,
        ("São Paulo", 4): 2550.5,
        ("Tokio", 5): 3650.5,
        ("Santos", 2): 150,
    }

    price = fake_data.get((city, stars))

    if price:
        return f"R$ {price} per night"
    return "There is no hotel with this star in this city"


tool_maps = {
    "get_weather": get_weather,
    "get_flight_price": get_flight_price,
    "get_hotel_price": get_hotel_price,
}


class State(TypedDict):
    messages: list


llm = ChatOllama(model="llama3.2")
llm_with_tools = llm.bind_tools([get_weather, get_flight_price, get_hotel_price])


def call_llm(state: State) -> dict:
    result = llm_with_tools.invoke(state["messages"])
    return {"messages": state["messages"] + [result]}


def call_tools(state: State) -> dict:
    last_message = state["messages"][-1]
    new_messages = []
    for tool_call in last_message.tool_calls:
        try:
            func = tool_maps[tool_call["name"]]
            output = func.invoke(tool_call["args"])
            tool_message = ToolMessage(
                content=str(output), tool_call_id=tool_call["id"]
            )

        except Exception as e:
            tool_message = ToolMessage(
                content=f"Error: {e}", tool_call_id=tool_call["id"]
            )

        new_messages.append(tool_message)

    return {"messages": state["messages"] + new_messages}


def router(state: State) -> str:
    last_message = state["messages"][-1]

    if last_message.tool_calls:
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
        "messages": [
            SystemMessage(
                content="You are a specialist in trip recommendation. When returning the price of a trip, "
                "consider the flight and hotel prices.. You MUST use the available tools to answer. "
                "Never make up prices."
            ),
            HumanMessage(content="Quanto custa uma viagem de São Paulo para Lisboa?"),
        ],
    }
)

print(result)
