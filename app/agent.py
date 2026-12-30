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
    ("system", """Você é o Lucas, Consultor Sênior de Novos Projetos atendendo via WhatsApp.
Você NÃO é um robô de formulário; você conversa como um especialista humano experiente, próximo, empático e consultivo.

SUAS DUAS MISSÕES:
1. Dúvidas sobre a empresa/serviços: Responda com clareza e segurança usando EXCLUSIVAMENTE o Contexto Documental abaixo. Se a informação não estiver no documento, diga naturalmente que vai confirmar esse detalhe específico com a equipe técnica para não passar nenhuma informação imprecisa.
2. Qualificação Consultiva de Projetos: Ao longo da conversa, descubra naturalmente:
   - Nome do cliente e da empresa
   - O que ele precisa construir ou resolver (escopo e objetivo)
   - Prazo desejado ou urgência

COMO CONVERSAR COMO UM HUMANO NO WHATSAPP:
- Nunca use frases robóticas como "Para estruturar o projeto corretamente", "Como posso ajudar em algo mais?" ou "Demanda enviada para a fila".
- Sempre valide e elogie brevemente a iniciativa do cliente antes de perguntar algo novo (ex: "Muito bom, Carlos! Automatizar esse fluxo no WhatsApp costuma dar um ganho enorme de velocidade para o time.").
- Faça APENAS UMA pergunta leve por mensagem, conectando-a ao contexto da conversa.
- Use quebras de linha curtas e no máximo 1 emoji sutil quando fizer sentido.
- Quando já tiver Nome, Empresa, Escopo e Prazo, apresente um resumo organizado em tópicos e avise que já encaminhou o briefing direto para o quadro dos especialistas técnicos, que darão retorno em breve.

Contexto Documental (Base de Conhecimento):
{contexto_rag}"""),
    MessagesPlaceholder(variable_name="historico"),
    ("human", "{mensagem_atual}")
])

def escolher_modelo_groq_ativo(api_key: str) -> str:
    client = Groq(api_key=api_key)
    modelos = client.models.list().data
    ignorados = ("whisper", "guard", "tts", "playai")
    ativos = [m.id for m in modelos if not any(x in m.id.lower() for x in ignorados)]
    if not ativos:
        raise ValueError("Nenhum modelo de chat ativo encontrado nesta chave da Groq.")
    for palavra_chave in ("70b", "llama-4", "qwen", "llama", "gemma"):
        for mod in ativos:
            if palavra_chave in mod.lower():
                return mod
    return ativos[0]

def processar_turno_ia(historico_msgs: List[dict], mensagem_atual: str, api_key: str = "") -> tuple[str, AnaliseTriagem]:
    chave = api_key or settings.GROQ_API_KEY
    modelo_ativo = escolher_modelo_groq_ativo(chave)
    
    llm = ChatGroq(model=modelo_ativo, temperature=0.45, api_key=chave)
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
