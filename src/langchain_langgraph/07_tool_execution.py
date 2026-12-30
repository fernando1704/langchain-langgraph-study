from pprint import pprint

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b


tools_map = {"multiply": multiply}

llm = ChatOllama(model="llama3.2")

llm_with_tools = llm.bind_tools([multiply])
result = llm_with_tools.invoke("Quanto é 7 vezes 8?")

if result.tool_calls:
    tool_call = result.tool_calls[0]
    func = tools_map[tool_call["name"]]
    output = func.invoke(tool_call["args"])

    tool_message = ToolMessage(content=str(output), tool_call_id=tool_call["id"])

    final_result = llm_with_tools.invoke([result, tool_message])

    pprint(vars(final_result))
