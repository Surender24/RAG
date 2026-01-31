from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI

embeddings = OpenAIEmbeddings()
db = FAISS.load_local("vector_store", embeddings)
llm = OpenAI()

while True:
    q = input("Question: ")
    if q.lower() == "exit":
        break
    docs = db.similarity_search(q, k=3)
    context = " ".join([d.page_content for d in docs])
    prompt = context + "\n\nQuestion: " + q
    print(llm(prompt))