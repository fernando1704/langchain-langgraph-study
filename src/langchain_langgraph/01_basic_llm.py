from pprint import pprint

from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")

result = llm.invoke("Qual a capital do Brasil?")
pprint(vars(result))
