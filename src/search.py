
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# Carrega as variáveis de ambiente
load_dotenv()
PDF_PATH = os.getenv("PDF_PATH")
EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL")
DATABASE_URL = os.getenv("DATABASE_URL")
PG_VECTOR_COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")


PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

# retirei "question=None" porque a função retorna o chain e não precisa do parâmetro
def search_prompt():
    # Cria embeddings para a pergunta
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    # Cria a conexão com banco de dados
    store = PGVector(
        embeddings=embeddings,
        collection_name=PG_VECTOR_COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )

    # Configura o template do prompt
    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

    # Configura o LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0
    )

    # Função wrapper para fazer a busca com scores
    def retrieve_with_scores(query):
        results = store.similarity_search_with_score(query, k=10)
        return [(doc, score) for doc, score in results if score <= 0.5] # 0.5 é o score máximo para considerar relevante

    # Cria a chain
    chain = (
        {
            "contexto": RunnablePassthrough() | retrieve_with_scores | format_docs,
            "pergunta": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# Função para formatar os documentos
def format_docs(docs_list):
    return "\n\n".join(doc.page_content for doc, score in docs_list)