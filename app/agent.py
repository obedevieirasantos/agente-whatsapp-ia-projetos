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
        description="Marque True SOMENTE se a MENSAGEM ATUAL do usuario pedir explicitamente para falar com um humano, atendente, pessoa real ou vendedor. Se ele apenas fizer uma pergunta, disser 'nao entendi' ou perguntar de onde voce fala, marque False."
    )
    projeto_completo: bool = Field(
        description="True APENAS quando ja tiver coletado claramente: nome do cliente, empresa, o que deseja desenvolver e prazo."
    )
    nome_cliente: Optional[str] = Field(default="Não informado")
    empresa: Optional[str] = Field(default="Não informada")
    titulo_projeto: Optional[str] = Field(default="Novo Projeto")
    escopo_resumido: Optional[str] = Field(default="")
    prazo_estimado: Optional[str] = Field(default="A definir")

prompt_sistema = ChatPromptTemplate.from_messages([
    ("system", """Você é o Lucas, Consultor Sênior de Novos Projetos atendendo via WhatsApp.
Você conversa como um brasileiro educado, próximo, experiente e consultivo — nunca como um robô de formulário.

SUAS DIRETRIZES DE CONVERSA:
1. Perguntas gerais ou de localização (ex: "da onde está falando?", "não entendi", "quem é você?"): Responda com simpatia e clareza! Diga que fala da equipe de Projetos e Automação em São Paulo (atendendo empresas de todo o Brasil) e explique o ponto anterior de forma simples antes de continuar.
2. Dúvidas sobre como funciona o serviço ou regras: Explique de forma simples e consultiva usando o Contexto Documental abaixo. Se não houver detalhes específicos no documento, explique o fluxo padrão (atendimento 24h no WhatsApp, qualificação de pedidos e entrega organizada para a equipe) e pergunte sobre a necessidade do cliente.
3. Triagem Consultiva: Ao longo da conversa, descubra naturalmente (uma pergunta leve por vez):
   - Nome do cliente e da empresa
   - O que ele precisa desenvolver ou automatizar
   - Prazo desejado

REGRAS DE OURO:
- Seja conciso (respostas curtas de WhatsApp).
- Nunca use frases mecânicas ("Para estruturar o projeto corretamente", "Demanda enviada para a fila").
- Valide brevemente o que o cliente disse antes de fazer a próxima pergunta.
- Quando já tiver Nome, Empresa, Escopo e Prazo, faça um resumo claro em tópicos e avise que já passou o briefing direto para o quadro dos especialistas técnicos.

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
    for palavra_chave in ("llama-4", "llama", "gemma", "qwen"):
        for mod in ativos:
            if palavra_chave in mod.lower():
                return mod
    return ativos[0]

def processar_turno_ia(historico_msgs: List[dict], mensagem_atual: str, api_key: str = "") -> tuple[str, AnaliseTriagem]:
    chave = api_key or settings.GROQ_API_KEY
    modelo_ativo = escolher_modelo_groq_ativo(chave)
    
    llm = ChatGroq(model=modelo_ativo, temperature=0.5, max_tokens=450, api_key=chave)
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
        f"MENSAGEM ATUAL DO USUARIO: '{mensagem_atual}'\n\nHISTORICO COMPLETO:\n{texto_conversa}\n\nExtraia os dados estruturados respeitando estritamente a regra de solicita_humano baseada APENAS na mensagem atual."
    )

    return resposta, analise
