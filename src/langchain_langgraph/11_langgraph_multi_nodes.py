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


def greet(state: State) -> dict:
    return {"greeting": f"Hello, {state['name']}"}


def shout(state: State) -> dict:
    return {"greeting": state["greeting"].upper()}


graph = StateGraph(State)
graph.add_node("greet", greet)
graph.add_node("shout", shout)
graph.add_node("add_reference", add_reference)
graph.add_edge(START, "add_reference")
graph.add_edge("add_reference", "greet")
graph.add_edge("greet", "shout")
graph.add_edge("shout", END)
app = graph.compile()

result = app.invoke({"name": "Fernando", "genre": "male"})
print(result)
