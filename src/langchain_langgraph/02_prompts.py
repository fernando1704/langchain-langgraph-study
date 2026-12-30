from pprint import pprint

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a specialist in {subject}. Answer in a simple way."),
        ("human", "{question}"),
    ]
)

pprint(vars(prompt.invoke({"subject": "finances", "question": "O que é inflação?"})))

chain = prompt | llm

result = chain.invoke({"subject": "finances", "question": "O que é inflação?"})

pprint(vars(result))
