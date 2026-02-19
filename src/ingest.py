import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_postgres import PGVector


# Carrega as variáveis de ambiente
load_dotenv()
PDF_PATH = os.getenv("PDF_PATH")
EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL")
DATABASE_URL = os.getenv("DATABASE_URL")
PG_VECTOR_COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")



def clean_metadata(doc: Document) -> Document:
    """Remove metadados nulos ou vazios para evitar erros no Postgres"""
    clean_meta = {
        k: v for k, v in doc.metadata.items() 
        if v not in ("", None)
    }
    doc.metadata = clean_meta
    return doc



def ingest_pdf():
    # Verifica se o arquivo existe
    if not PDF_PATH or not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"O arquivo {PDF_PATH} não existe.")

    # Carrega o PDF
    docs = PyPDFLoader(PDF_PATH).load()
    
    # Separa o PDF em chunks
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150, 
        add_start_index=False
    ).split_documents(docs)

    # Verifica se deu certo a geração dos chunks
    if not chunks:
        raise ValueError("Nenhum chunk foi gerado.")
    
    # Preparação dos dados
    enriched_docs = [clean_metadata(d) for d in chunks]
    doc_ids = [f"doc-{i}" for i in range(len(enriched_docs))]

    # Cria embeddings para os chunks
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    # Salva os embeddings no banco de dados
    store = PGVector(
        embeddings=embeddings,
        collection_name=PG_VECTOR_COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True
    )

    store.add_documents(documents=enriched_docs, ids=doc_ids)



if __name__ == "__main__":
    ingest_pdf()