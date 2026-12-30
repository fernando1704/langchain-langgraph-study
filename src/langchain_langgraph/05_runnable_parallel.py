from pprint import pprint

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")

prompt1 = ChatPromptTemplate(
    [
        (
            "system",
            "You are a specialist. Explain the theme a simple way, as if it was for a child.",
        ),
        ("human", "{theme}"),
    ]
)


chain1 = prompt1 | llm | StrOutputParser()

prompt2 = ChatPromptTemplate(
    [
        (
            "system",
            "You are a specialist. Explain the theme for a technician.",
        ),
        ("human", "{theme}"),
    ]
)


chain2 = prompt2 | llm | StrOutputParser()

parallel = RunnableParallel(simple=chain1, technical=chain2)

result = parallel.invoke({"theme": "inflation"})

pprint(result)
