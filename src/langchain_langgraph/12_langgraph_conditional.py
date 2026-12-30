from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    name: str
    greeting: str
    genre: str


def add_reference(state: State) -> dict:
    if state["genre"] == "female":
        return {"name": f"Miss. {state['name']}"}
    else:
        return {"name": f"Sr. {state['name']}"}


def greet_formal(state: State) -> dict:
    return {"greeting": f"Hello, {state['name']}"}


def greet_casual(state: State) -> dict:
    return {"greeting": f"What's up, {state['name']}"}


def shout(state: State) -> dict:
    return {"greeting": state["greeting"].upper()}


def router(state: State) -> str:
    if state["genre"] == "female":
        return "greet_formal"
    else:
        return "greet_casual"


graph = StateGraph(State)
graph.add_node("greet_formal", greet_formal)
graph.add_node("greet_casual", greet_casual)
graph.add_node("shout", shout)
graph.add_node("add_reference", add_reference)
graph.add_edge(START, "add_reference")
graph.add_conditional_edges(
    "add_reference",
    router,
    {"greet_formal": "greet_formal", "greet_casual": "greet_casual"},
)
graph.add_edge("greet_formal", "shout")
graph.add_edge("greet_casual", "shout")
graph.add_edge("shout", END)
app = graph.compile()

result = app.invoke({"name": "Fernando", "genre": "male"})
print(result)
