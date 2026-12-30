from pprint import pprint

from langchain_core.tools import tool
from langchain_ollama import ChatOllama


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b


llm = ChatOllama(model="llama3.2")

llm_with_tools = llm.bind_tools([multiply])

result = llm_with_tools.invoke("Quanto é 7 vezes 8?")

pprint(vars(result))
