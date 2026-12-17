import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Variável de ambiente obrigatória não definida: {name}")
    return value


def ingest_pdf() -> None:
    pdf_path = required_env("PDF_PATH")
    database_url = required_env("DATABASE_URL")
    collection_name = required_env("PG_VECTOR_COLLECTION_NAME")
    embedding_model = required_env("OPENAI_EMBEDDING_MODEL")
    required_env("OPENAI_API_KEY")

    if not Path(pdf_path).is_file():
        raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")

    documents = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model=embedding_model)
    vector_store = PGVector(
        embeddings=embeddings,
        connection=database_url,
        collection_name=collection_name,
        pre_delete_collection=True,
    )
    vector_store.add_documents(chunks)

    print(f"Páginas lidas: {len(documents)}")
    print(f"Chunks gerados e salvos: {len(chunks)}")
    print(f"Collection: {collection_name}")


if __name__ == "__main__":
    try:
        ingest_pdf()
    except Exception as error:
        print(f"Erro na ingestão: {error}")
        raise SystemExit(1)
