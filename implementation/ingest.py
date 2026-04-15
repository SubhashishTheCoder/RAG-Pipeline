from pathlib import Path
import os
import glob
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / "knowledge-base")
load_dotenv(override=True)

def create_document():
    folder = glob.glob(str(Path(KNOWLEDGE_BASE) / "*"))
    documents = []
    for files in folder:
        doc_type = os.path.basename(folder)
        print(doc_type)
        loader = DirectoryLoader(folder,glob = "**/*.md",loader_cls = TextLoader,
                                 loader_kwargs={'encoding': 'utf-8'})
        folder_docs = loader.load()
        for doc in folder_docs:
            doc.metadata["doc_type"] = doc_type
            documents.append(doc)
    return documents

def create_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    chunks = text_splitter.split_documents(documents)
    return chunks
    

def create_vector_db(chunks):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    if os.path.exists(DB_NAME):
        Chroma(persist_directory=DB_NAME,embedding_function= embeddings).delete_collection
    
    vectorstore = Chroma.from_documents(documents=chunks,embedding=embeddings,persist_directory=DB_NAME)
    print(f"Vectorstore created with {vectorstore._collection.count()} documents")
    return vectorstore

if __name__ == "__main__":
    create_document()