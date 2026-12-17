import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

SEARCH_K = 10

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


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Variável de ambiente obrigatória não definida: {name}")
    return value


def build_vector_store() -> PGVector:
    embeddings = OpenAIEmbeddings(model=required_env("OPENAI_EMBEDDING_MODEL"))
    return PGVector(
        embeddings=embeddings,
        connection=required_env("DATABASE_URL"),
        collection_name=required_env("PG_VECTOR_COLLECTION_NAME"),
    )


def search_prompt(question=None):
    try:
        required_env("OPENAI_API_KEY")
        vector_store = build_vector_store()
        llm = ChatOpenAI(model=required_env("OPENAI_LLM_MODEL"), temperature=0)
        prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

        def retrieve_context(query: str) -> dict:
            results = vector_store.similarity_search_with_score(query, k=SEARCH_K)
            context = "\n\n---\n\n".join(
                document.page_content for document, _ in results
            )
            return {"contexto": context, "pergunta": query}

        chain = RunnableLambda(retrieve_context) | prompt | llm | StrOutputParser()
    except Exception as error:
        print(f"Erro ao inicializar a busca: {error}")
        return None

    if question is None:
        return chain
    return chain.invoke(question)
