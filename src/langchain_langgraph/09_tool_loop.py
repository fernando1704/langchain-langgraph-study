from pprint import pprint

from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

MAX_TOOL_CALLS = 10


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

prompt = ChatPromptTemplate(
    [
        (
            "system",
            """
                You are an economy specialist. To calculate GDP per capita, you MUST first get the GDP and 
                then get the population. Use the available tools for both.
            """,
        ),
        ("human", "{question}"),
    ]
)

chain = prompt | llm_with_tools

result = chain.invoke({"question": "Qual o PIB per capita do Brasil?"})

messages = [result]
total_calls = 0

while result.tool_calls and total_calls < MAX_TOOL_CALLS:
    for tool_call in result.tool_calls:
        print(f"Calling {tool_call['name']} with {tool_call['args']}")
        func = tools_map[tool_call["name"]]
        output = func.invoke(tool_call["args"])
        tool_message = ToolMessage(content=str(output), tool_call_id=tool_call["id"])

        messages.append(tool_message)

    result = llm_with_tools.invoke(messages)
    messages.append(result)

    total_calls += 1


pprint(vars(result))
