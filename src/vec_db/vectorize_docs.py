import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Load the .txt documents
docs = []
DOCS_DIR = "docs"

for filename in os.listdir(DOCS_DIR):
    if filename.endswith(".txt"):
        loader = TextLoader(os.path.join(DOCS_DIR, filename), encoding="utf-8")
        docs.extend(loader.load())

# Step 2: Chunk the documents
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
final_documents = text_splitter.split_documents(docs)

# Step 3: Create Embeddings using HuggingFace
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# Step 4: Create FAISS vector store
vector_store = FAISS.from_documents(
    final_documents,  # list of LangChain Document objects
    embeddings,
)

# Step 5: Save FAISS index to disk
VECTOR_STORE_DIR = "faiss_index"
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
vector_store.save_local(VECTOR_STORE_DIR)
