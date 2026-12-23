from langchain_ollama import ChatOllama

run_llm = ChatOllama(
    model="qwen3:0.6b",
    temperature=0.2
)

# response = llm.invoke("What is Gen AI?")

# print(response)