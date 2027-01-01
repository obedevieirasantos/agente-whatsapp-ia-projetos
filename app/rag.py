import os
import glob
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger("agente_ia")

class BaseConhecimentoRAG:
    def __init__(self, docs_dir: str = "docs", index_dir: str = "faiss_index"):
        self.docs_dir = docs_dir
        self.index_dir = index_dir
        self.vectorstore = None
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def carregar_documentos(self, forcar_reindexacao: bool = False):
        os.makedirs(self.docs_dir, exist_ok=True)
        arquivos_pdf = glob.glob(os.path.join(self.docs_dir, "*.pdf"))

        if not arquivos_pdf:
            self.vectorstore = None
            return 0, 0

        if not forcar_reindexacao and os.path.exists(self.index_dir):
            try:
                self.vectorstore = FAISS.load_local(
                    self.index_dir, self.embeddings, allow_dangerous_deserialization=True
                )
                return len(arquivos_pdf), self.vectorstore.index.ntotal
            except Exception as e:
                logger.warning(f"Cache FAISS inválido, recriando índice: {e}")

        documentos = []
        for caminho in arquivos_pdf:
            try:
                loader = PyPDFLoader(caminho)
                docs_pdf = loader.load()
                nome_arquivo = os.path.basename(caminho)
                for d in docs_pdf:
                    d.metadata["arquivo"] = nome_arquivo
                documentos.extend(docs_pdf)
            except Exception as e:
                logger.error(f"Falha ao ler PDF {caminho}: {e}")

        if not documentos:
            return 0, 0

        splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=150)
        chunks = splitter.split_documents(documentos)

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.vectorstore.save_local(self.index_dir)
        return len(arquivos_pdf), len(chunks)

    def buscar_contexto(self, consulta_otimizada: str, k: int = 4) -> str:
        if not self.vectorstore:
            return "Nenhuma documentação interna carregada. Responda apenas com base no fluxo padrão de atendimento."

        resultados = self.vectorstore.similarity_search_with_score(consulta_otimizada, k=k)
        trechos_validos = []
        for doc, score in resultados:
            if score < 1.65:
                fonte = doc.metadata.get("arquivo", "Documento")
                pag = doc.metadata.get("page", 0) + 1
                trechos_validos.append(f"[Fonte: {fonte} | Pág. {pag}]\n{doc.page_content}")

        if not trechos_validos:
            return "Nenhuma informação específica encontrada nos documentos para esta pergunta."
        return "\n---\n".join(trechos_validos)

rag_engine = BaseConhecimentoRAG()
