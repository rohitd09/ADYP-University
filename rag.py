from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from llm import run_llm
from langchain_classic.chains import RetrievalQA

embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2"
    )

vector_store = Chroma(
        embedding_function=embeddings,
        persist_directory="./vector_db",
        collection_name="resume_collection"
    )

def process_pdf(file_path="resume.pdf"):
    loader = PyPDFLoader(file_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 150
    )

    chunks = splitter.split_documents(document)

    vector_store.add_documents(chunks)

def ask_query(query):
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    chain = RetrievalQA.from_chain_type(
        llm=run_llm,
        retriever=retriever
    )
    print(chain.invoke(query))

# query = input("Enter Your Query: ")
# ask_query(query)