from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")

prompt_gerador = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a specialist in {subject}. Answer in simple way."),
        ("human", "Generate a simple question about {subject}"),
    ]
)

prompt_respondedor = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a specialist. Answer the question in a simple way.",
        ),
        ("human", "{question}"),
    ]
)

chain1 = prompt_gerador | llm | StrOutputParser()
chain2 = prompt_respondedor | llm | StrOutputParser()

chain_completa = chain1 | {"question": RunnablePassthrough()} | chain2

final_result = chain_completa.invoke({"subject": "finance"})

print(final_result)
