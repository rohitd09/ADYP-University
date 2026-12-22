from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("resume.pdf")
document = loader.load()
# print(document)

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 150
)

chunks = splitter.split_documents(document)

# for i, chunk in enumerate(chunks):
#     print("\n-------------------------------")
#     print(f"Chunk {i}: {chunk}")
#     print("\n-------------------------------")

from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)

from langchain_chroma import Chroma

vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory="./vector_db",
    collection_name="resume_collection"
)

vector_store.add_documents(chunks)