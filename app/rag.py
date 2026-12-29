import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

class BaseConhecimentoRAG:
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = docs_dir
        self.vectorstore = None
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def carregar_documentos(self):
        os.makedirs(self.docs_dir, exist_ok=True)
        arquivos_pdf = glob.glob(os.path.join(self.docs_dir, "*.pdf"))
        if not arquivos_pdf:
            self.vectorstore = None
            return 0, 0

        documentos = []
        for caminho in arquivos_pdf:
            try:
                loader = PyPDFLoader(caminho)
                documentos.extend(loader.load())
            except Exception as e:
                print(f"[RAG AVISO] Falha ao ler {caminho}: {e}")

        if not documentos:
            return 0, 0

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        chunks = splitter.split_documents(documentos)

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        return len(arquivos_pdf), len(chunks)

    def buscar_contexto(self, pergunta: str, k: int = 3) -> str:
        if not self.vectorstore:
            return "Nenhuma documentação interna carregada."
        resultados = self.vectorstore.similarity_search(pergunta, k=k)
        return "\n---\n".join([doc.page_content for doc in resultados])

rag_engine = BaseConhecimentoRAG()
