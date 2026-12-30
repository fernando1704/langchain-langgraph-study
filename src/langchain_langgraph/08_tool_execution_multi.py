from pprint import pprint

from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_ollama import ChatOllama


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b


@tool
def country_capitals(country: str) -> str:
    """Return the country capital"""
    capitals_map = {
        "Brazil": "Brasília",
        "Estados Unidos": "Washington",
        "Portugal": "Lisboa",
        "Argentina": "Buenos Aires",
        "Colômbia": "Bogotá",
        "Itália": "Roma",
        "Japão": "Tókio",
    }

    return capitals_map.get(country, "Capital not found")


tools_map = {"multiply": multiply, "add": add, "country_capitals": country_capitals}

llm = ChatOllama(model="llama3.2")

llm_with_tools = llm.bind_tools([multiply, add, country_capitals])

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a specialist. Answer it concisely",
        ),
        ("human", "{question}"),
    ]
)

chain = prompt | llm_with_tools

result = chain.invoke({"question": "Quanto é 10 vezes 5?"})

if result.tool_calls:
    tool_call = result.tool_calls[0]
    func = tools_map[tool_call["name"]]
    output = func.invoke(tool_call["args"])

    tool_message = ToolMessage(content=str(output), tool_call_id=tool_call["id"])
    final_result = llm_with_tools.invoke([result, tool_message])
    pprint(vars(final_result))
