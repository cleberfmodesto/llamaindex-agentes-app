from pathlib import Path
import asyncio
import os
import time
import arxiv
import requests
import gradio as gr
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import LlamaIndexTool
from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.agent import ReActAgent
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.tools import FunctionTool, QueryEngineTool, ToolMetadata
from llama_index.llms.groq import Groq
from llama_index.tools.tavily_research import TavilyToolSpec
from pydantic import PrivateAttr

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

groq_key = os.environ.get("GROQ_API_KEY")
tavily_key = os.environ.get("TAVILY_API_KEY")
nvidia_key = os.environ.get("NVIDIA_API_KEY")
gemini_key = os.environ.get("GEMINI_API_KEY")


class GeminiAPIEmbedding(BaseEmbedding):
    """Embedding leve via API REST do Gemini (evita carregar PyTorch/Transformers na RAM)."""

    model_name: str = "gemini-embedding-001"
    output_dimensionality: int = 768
    _api_key: str = PrivateAttr()

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        **kwargs,
    ):
        super().__init__(
            model_name=model_name,
            output_dimensionality=output_dimensionality,
            **kwargs,
        )
        self._api_key = api_key

    def _embed_single(self, text: str, task_type: str) -> list[float]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:embedContent?key={self._api_key}"
        )
        payload = {
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
            "outputDimensionality": self.output_dimensionality,
        }
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["embedding"]["values"]

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:batchEmbedContents?key={self._api_key}"
        )
        embeddings: list[list[float]] = []
        batch_size = 50
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.model_name}",
                        "content": {"parts": [{"text": t}]},
                        "taskType": task_type,
                        "outputDimensionality": self.output_dimensionality,
                    }
                    for t in chunk
                ]
            }
            for attempt in range(3):
                resp = requests.post(url, json=payload, timeout=60)
                if resp.status_code == 429 and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                resp.raise_for_status()
                break
            embeddings.extend(item["values"] for item in resp.json()["embeddings"])
        return embeddings

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed_single(query, "RETRIEVAL_QUERY")

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed_single(text, "RETRIEVAL_DOCUMENT")

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts, "RETRIEVAL_DOCUMENT")

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await asyncio.to_thread(self._get_query_embedding, query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._get_text_embedding, text)


# Configuração dos modelos LlamaIndex (Groq + Embeddings via API Gemini)
llm_groq = Groq(model="openai/gpt-oss-120b", api_key=groq_key)
llm_rapido = Groq(model="openai/gpt-oss-20b", api_key=groq_key)
Settings.llm = llm_groq
Settings.embed_model = GeminiAPIEmbedding(api_key=gemini_key)

# Configuração do modelo CrewAI (NVIDIA)
llm_crew = LLM(
    model="openai/nvidia/nemotron-3-ultra-550b-a55b",
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=nvidia_key,
)


def consulta_artigos(titulo: str) -> str:
    """
    Consulta os artigos na base de dados arXiv e retorna resultados formatados.
    """
    busca = arxiv.Search(
        query=titulo,
        max_results=5,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    resultados = []
    client = arxiv.Client()
    for resultado in client.results(busca):
        resultados.append(
            f"Título: {resultado.title}\n"
            f"Resumo: {resultado.summary}\n"
            f"Categoria: {resultado.primary_category}\n"
            f"Link: {resultado.entry_id}\n"
        )

    return "\n\n".join(resultados)


def baixar_pdf_arxiv(link: str) -> str:
    """
    Baixa o PDF de um artigo do arXiv dado o link do artigo.

    Args:
        link (str): O link para o artigo no arXiv.

    Returns:
        str: O caminho do arquivo salvo ou uma mensagem de erro.
    """
    try:
        if "arxiv.org" not in link:
            return "O link fornecido não é um link válido do arXiv."

        artigo_id = link.rstrip("/").split("/")[-1].removesuffix(".pdf")
        pdf_url = f"https://arxiv.org/pdf/{artigo_id}.pdf"

        response = requests.get(pdf_url, stream=True)
        if response.status_code == 200:
            nome_arquivo = f"artigo_{artigo_id}.pdf"
            with open(nome_arquivo, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024):
                    f.write(chunk)
            return f"PDF salvo como {nome_arquivo}"
        return f"Erro ao baixar o PDF. Código de status: {response.status_code}"
    except Exception as e:
        return f"Ocorreu um erro: {e}"


ferramenta_artigos = FunctionTool.from_defaults(
    fn=consulta_artigos,
    name="consulta_artigos",
    description="Consulta os artigos na base de dados arXiv e retorna resultados formatados.",
)
tool = LlamaIndexTool.from_tool(ferramenta_artigos)

ferramenta_baixar = FunctionTool.from_defaults(
    fn=baixar_pdf_arxiv,
    name="baixa_artigos",
    description="Baixa o PDF de um artigo do arXiv dado o link do artigo.",
)
tool_baixar = LlamaIndexTool.from_tool(ferramenta_baixar)

tavily_tool = TavilyToolSpec(api_key=tavily_key)
tavily_tools = tavily_tool.to_tool_list()
tools = [LlamaIndexTool.from_tool(t) for t in tavily_tools]

# Carregamento dos índices vetoriais compatíveis com GeminiAPIEmbedding (768 dims)
storage_context_artigo = StorageContext.from_defaults(
    persist_dir=str(BASE_DIR / "dados_gemini" / "artigo")
)
artigo_index = load_index_from_storage(storage_context_artigo)

storage_context_livro = StorageContext.from_defaults(
    persist_dir=str(BASE_DIR / "dados_gemini" / "livro")
)
livro_index = load_index_from_storage(storage_context_livro)

artigo_engine = artigo_index.as_query_engine(similarity_top_k=3, llm=llm_rapido)
livro_engine = livro_index.as_query_engine(similarity_top_k=3, llm=llm_rapido)

query_engine_tools = [
    QueryEngineTool(
        query_engine=artigo_engine,
        metadata=ToolMetadata(
            name="artigo_engine",
            description=(
                "Fornece informações sobre algoritmos de inteligência artificial nas redes sociais. "
                "Use uma pergunta detalhada em texto simples como entrada para a ferramenta."
            ),
        ),
    ),
    QueryEngineTool(
        query_engine=livro_engine,
        metadata=ToolMetadata(
            name="livro_engine",
            description=(
                "Fornece informações sobre avanços e tendências sobre inteligência artificial. "
                "Use uma pergunta detalhada em texto simples como entrada para a ferramenta."
            ),
        ),
    ),
]


async def pesquisar_artigos(tema):
    agent = Agent(
        role="Agente de pesquisa",
        goal="Fornece artigos científicos sobre um assunto de interesse.",
        backstory="Um agente expert em pesquisa científica que possui a habilidade de acessar e baixar artigos no arxiv",
        tools=[tool, tool_baixar],
        llm=llm_crew,
    )

    agent_web = Agent(
        role="Agente de pesquisa por documentos na web",
        goal="Fornece artigos científicos encontrados na web sobre um assunto de interesse.",
        backstory="Um agente expert em pesquisa científica que possui a habilidade de buscar artigos na web",
        tools=[*tools],
        llm=llm_crew,
    )

    agente_verificacao = Agent(
        role="Agente de pesquisa que verifica documentos",
        goal="Fornece como saída apenas artigos científicos válidos",
        backstory="Um agente expert em pesquisa científica",
        tools=[*tools],
        llm=llm_crew,
    )

    manager = Agent(
        role="Gerente do projeto",
        goal="Gerenciar a equipe com eficiência",
        backstory="Gerente de projeto experiente que coordena os esforços da equipe",
        allow_delegation=True,
        llm=llm_crew,
    )

    task = Task(
        description=f"Busque artigos científicos no arxiv sobre {tema}.",
        expected_output="5 artigos e seus respectivos links",
        agent=agent,
    )

    task1 = Task(
        description=f"Busque artigos científicos sobre {tema}.",
        expected_output="5 artigos e seus respectivos links",
        agent=agent_web,
    )

    task2 = Task(
        description="Verifique se os artigos encontrados na web realmente são artigos científicos.",
        expected_output="5 artigos e seus respectivos links",
        agent=agente_verificacao,
    )

    crew_hierarquica = Crew(
        agents=[agent, agent_web, agente_verificacao],
        tasks=[task, task1, task2],
        manager_agent=manager,
        process=Process.hierarchical,
        verbose=False,
    )

    result = await crew_hierarquica.kickoff_async()
    return str(result)


async def pergunta(query):
    agente = ReActAgent(
        tools=query_engine_tools,
        system_prompt=(
            "Você é um assistente de pesquisa científica. SEMPRE consulte as ferramentas disponíveis antes de responder. "
            "Nunca responda com base apenas no seu conhecimento interno. Ao listar ou enumerar itens, coloque cada item "
            "em um parágrafo separado (com linha em branco entre eles), sem agrupar vários itens em uma única linha ou tabela."
        ),
        verbose=True,
    )
    response = await agente.run(query)
    return str(response)


pesquisa_interface = gr.Interface(
    fn=pesquisar_artigos,
    inputs=gr.Textbox(label="Digite o tema para pesquisa"),
    outputs=gr.Textbox(label="Resultados"),
    title="👨‍🔬👩‍🔬 Pesquisador de Artigos Científicos",
    description="Digite um tema para encontrar artigos científicos relacionados.",
)

hello_interface = gr.Interface(
    fn=pergunta,
    inputs=gr.Textbox(label="Faça sua pergunta"),
    outputs=gr.Textbox(label="Saída"),
    title="Perguntas sobre IA nas redes sociais",
    description="Faça perguntas para o artigo e o livro de consulta.",
)

app = gr.TabbedInterface(
    [pesquisa_interface, hello_interface],
    ["Pesquisa de Artigos", "Pesquisa em documentos"],
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.launch(server_name="0.0.0.0", server_port=port, theme=gr.themes.Glass())
