from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")

template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a specialist in {subject}. Answer in a simple way."),
        ("user", "{question}"),
    ]
)

chain = template | llm | StrOutputParser()

result = chain.invoke({"subject": "finances", "question": "O que é inflação?"})

print(result)

template_json = ChatPromptTemplate(
    [
        (
            "system",
            "You are a specialist in {subject}. Responda sempre em JSON com os campos: resposta, confianca (0 a 100)",
        ),
        ("user", "{question}"),
    ]
)
chain = template_json | llm | JsonOutputParser()

result = chain.invoke({"subject": "finances", "question": "O que é inflação?"})

print(result)
