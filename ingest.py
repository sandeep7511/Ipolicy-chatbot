import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import time

load_dotenv()

POLICIES_DIR = "policies"
CHROMA_DIR = "./apple_policies_chroma"

# Explicitly use Torch backend (no ONNX)
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={
        'device': 'cpu',                    # force CPU / Torch
        'trust_remote_code': False
    },
    encode_kwargs={
        'normalize_embeddings': True,
        'batch_size': 32                    # helps with memory
    }
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=250,
    length_function=len,           # default (character length)
    # You can also try:
    # separators=["\n\n", "\n", ". ", " ", ""],   # ← controls where it prefers to split
    keep_separator=True,           # whether to include the separator in the chunk
    add_start_index=True,          # adds metadata["start_index"]
    strip_whitespace=True,
)

all_docs = []
for root, _, files in os.walk(POLICIES_DIR):
    for file in files:
        if file.lower().endswith(".pdf"):
            filepath = os.path.join(root, file)
            print(f"Loading: {filepath}")
            loader = PyPDFLoader(filepath)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = file
                doc.metadata["company"] = os.path.basename(root)
            all_docs.extend(docs)
            time.sleep(0.1)

if not all_docs:
    print("No PDFs found!")
    exit(1)

print(f"Total pages loaded: {len(all_docs)}")

chunks = text_splitter.split_documents(all_docs)
print(f"Created {len(chunks)} chunks")

# Create new collection with explicit embedding
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR,
    collection_name="apple_policies",
    collection_metadata={"hnsw:space": "cosine"}
)

print("✅ Chroma index created successfully using Torch backend")