# Desafio MBA Engenharia de Software com IA - Full Cycle

Pipeline de ingestão e busca semântica sobre documentos PDF usando RAG (Retrieval-Augmented Generation) com PostgreSQL + pgvector e Google Gemini.

## Visão geral

1. **Ingestão (`ingest.py`):** carrega um PDF, divide em chunks, gera embeddings via Google Gemini e armazena no PostgreSQL com a extensão pgvector.
2. **Chat (`chat.py`):** recebe perguntas do usuário, busca os chunks mais relevantes por similaridade vetorial e responde usando o modelo `gemini-2.5-flash-lite` restrito ao contexto do documento.

## Pré-requisitos

- Python 3.12+
- Docker e Docker Compose

## Configuração

### 1. Variáveis de ambiente

Copie o arquivo `.env` e preencha a chave da API do Google:

```bash
cp .env .env.local
```

Edite o `.env` com sua `GOOGLE_API_KEY`:

```env
GOOGLE_API_KEY=sua_chave_aqui
GOOGLE_EMBEDDING_MODEL=gemini-embedding-001
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/rag
PG_VECTOR_COLLECTION_NAME=ingestao_collection
PDF_PATH=./document.pdf
```

> A chave pode ser obtida em [Google AI Studio](https://aistudio.google.com/app/apikey).

### 2. Documento PDF

Coloque o arquivo PDF que deseja indexar na raiz do projeto com o nome `document.pdf` (ou ajuste `PDF_PATH` no `.env`).

### 3. Banco de dados

Suba o PostgreSQL com a extensão pgvector via Docker Compose:

```bash
docker compose up -d
```

Isso cria um container PostgreSQL na porta `5432` e já habilita a extensão `vector` automaticamente.

### 4. Dependências Python

Crie e ative um ambiente virtual e instale as dependências:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

## Execução

### Passo 1 — Ingestão do PDF

Execute o script de ingestão para processar o PDF e armazenar os embeddings no banco:

```bash
python src/ingest.py
```

O script irá:
- Carregar o PDF definido em `PDF_PATH`
- Dividir o conteúdo em chunks de 1000 caracteres (overlap de 150)
- Gerar embeddings usando o modelo `gemini-embedding-001`
- Persistir os vetores na coleção `ingestao_collection` no PostgreSQL

> Este passo precisa ser executado apenas uma vez (ou novamente se o documento mudar).

### Passo 2 — Chat com o documento

Inicie o chat interativo para fazer perguntas sobre o conteúdo do PDF:

```bash
python src/chat.py
```

O sistema responde apenas com base no conteúdo do documento. Para perguntas sem resposta no contexto, retorna a mensagem:
> "Não tenho informações necessárias para responder sua pergunta."

Para encerrar o chat, digite `sair`, `exit` ou `quit`, ou pressione `Ctrl+C`.

## Estrutura do projeto

```
.
├── docker-compose.yml   # PostgreSQL + pgvector
├── document.pdf         # PDF a ser indexado
├── requirements.txt     # Dependências Python
├── .env                 # Variáveis de ambiente
└── src/
    ├── ingest.py        # Ingestão do PDF e geração de embeddings
    ├── search.py        # Chain de busca semântica e RAG
    └── chat.py          # Interface de chat interativo
```
