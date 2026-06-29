import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from rich.console import Console

console = Console()
DATA_DIR = "data"
OUTPUT_DIR = "output/faiss_index"

def build_database():
    console.print("[bold cyan]--- Starting Vector DB Build ---[/bold cyan]")
    
    # Load raw text documents from the data directory
    console.print(f"Loading text documents from {DATA_DIR}...")
    loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()

    # Split documents into chunks for RAG processing
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    console.print(f"Split documents into {len(chunks)} chunks.")

    # Create and save FAISS vector index
    console.print("Generating embeddings with Ollama...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    vectorstore.save_local(OUTPUT_DIR)
    console.print("[bold green]Success! Vector Database saved.[/bold green]")

if __name__ == "__main__":
    build_database()