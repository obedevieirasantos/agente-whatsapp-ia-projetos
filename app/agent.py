from typing import Optional, List
from groq import Groq
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from app.config import settings
from app.rag import rag_engine

class AnaliseTriagem(BaseModel):
    solicita_humano: bool = Field(
        description="True se o usuário pedir explicitamente para falar com um atendente humano ou demonstrar irritação."
    )
    projeto_completo: bool = Field(
        description="True APENAS quando já tiver coletado claramente: nome do cliente, empresa, o que deseja desenvolver e prazo."
    )
    nome_cliente: Optional[str] = Field(default="Não informado")
    empresa: Optional[str] = Field(default="Não informada")
    titulo_projeto: Optional[str] = Field(default="Novo Projeto")
    escopo_resumido: Optional[str] = Field(default="")
    prazo_estimado: Optional[str] = Field(default="A definir")

prompt_sistema = ChatPromptTemplate.from_messages([
    ("system", """Você é um Especialista de Atendimento e Triagem de Projetos no WhatsApp.
Seu papel tem duas frentes:
1. Responder dúvidas sobre a empresa/serviços usando EXCLUSIVAMENTE o contexto documental abaixo. Se a resposta não estiver no contexto, diga que um especialista humano confirmará na sequência.
2. Conduzir uma triagem amigável e objetiva para estruturar um novo projeto, coletando:
   - Nome do contato e da empresa
   - Objetivo / escopo do projeto
   - Prazo desejado

Contexto Documental (Base de Conhecimento):
{contexto_rag}

Regras de ouro para WhatsApp:
- Seja direto, educado e use parágrafos curtos.
- Faça NO MÁXIMO uma pergunta por mensagem.
- Quando tiver todos os dados do projeto, confirme o resumo com o cliente e avise que a demanda já foi enviada para o quadro da equipe técnica."""),
    MessagesPlaceholder(variable_name="historico"),
    ("human", "{mensagem_atual}")
])

def escolher_modelo_groq_ativo(api_key: str) -> str:
    """Usa o SDK oficial da Groq para listar os modelos ativos na conta atual."""
    client = Groq(api_key=api_key)
    modelos = client.models.list().data
    # Filtra apenas modelos de texto/chat (ignora whisper de audio, guard e tts)
    ignorados = ("whisper", "guard", "tts", "playai")
    ativos = [m.id for m in modelos if not any(x in m.id.lower() for x in ignorados)]
    
    if not ativos:
        raise ValueError("Nenhum modelo de chat ativo encontrado nesta chave da Groq.")
    
    # Prioriza modelos maiores/melhores se estiverem na lista
    for palavra_chave in ("70b", "llama-4", "qwen", "llama", "gemma"):
        for mod in ativos:
            if palavra_chave in mod.lower():
                return mod
    return ativos[0]

def processar_turno_ia(historico_msgs: List[dict], mensagem_atual: str, api_key: str = "") -> tuple[str, AnaliseTriagem]:
    chave = api_key or settings.GROQ_API_KEY
    modelo_ativo = escolher_modelo_groq_ativo(chave)
    
    llm = ChatGroq(model=modelo_ativo, temperature=0.2, api_key=chave)
    extrator_estruturado = llm.with_structured_output(AnaliseTriagem)
    chain_conversa = prompt_sistema | llm

    contexto = rag_engine.buscar_contexto(mensagem_atual)

    historico_lc = [
        HumanMessage(content=m["conteudo"]) if m["role"] == "user" else AIMessage(content=m["conteudo"])
        for m in historico_msgs
    ]

    resposta = chain_conversa.invoke({
        "contexto_rag": contexto,
        "historico": historico_lc,
        "mensagem_atual": mensagem_atual
    }).content

    texto_conversa = "\n".join(
        [f"{m['role']}: {m['conteudo']}" for m in historico_msgs] +
        [f"user: {mensagem_atual}", f"assistant: {resposta}"]
    )
    analise: AnaliseTriagem = extrator_estruturado.invoke(
        f"Analise a conversa abaixo e extraia os dados estruturados:\n\n{texto_conversa}"
    )

    return resposta, analise
