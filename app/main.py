import asyncio
from contextlib import asynccontextmanager
from typing import Dict, List
from fastapi import FastAPI
from pydantic import BaseModel
from app.config import settings
from app.database import SessionLocal, init_db, ContatoDB, MensagemDB, ProjetoDB
from app.rag import rag_engine
from app.agent import processar_turno_ia
from app.integrations import enviar_mensagem_whatsapp, criar_card_gestao_projetos

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    pdfs, chunks = rag_engine.carregar_documentos()
    print(f"[STARTUP] Banco SQL pronto | RAG: {pdfs} PDF(s), {chunks} trechos indexados.")
    yield

app = FastAPI(title="Agente IA WhatsApp - Produção", lifespan=lifespan)

buffer_mensagens: Dict[str, List[str]] = {}
tarefas_debounce: Dict[str, asyncio.Task] = {}

class MensagemEntrada(BaseModel):
    telefone: str
    mensagem: str

async def executar_apos_debounce(telefone: str):
    await asyncio.sleep(settings.DEBOUNCE_SECONDS)

    mensagens_agrupadas = buffer_mensagens.pop(telefone, [])
    tarefas_debounce.pop(telefone, None)

    if not mensagens_agrupadas:
        return

    texto_unificado = "\n".join(mensagens_agrupadas)
    print(f"\n⚡ [DEBOUNCE CONCLUÍDO - {telefone}]:\n{texto_unificado}")

    db = SessionLocal()
    try:
        contato = db.query(ContatoDB).filter(ContatoDB.telefone == telefone).first()
        if not contato:
            contato = ContatoDB(telefone=telefone, ia_ativa=True)
            db.add(contato)
            db.commit()

        if not contato.ia_ativa:
            db.add(MensagemDB(telefone=telefone, role="user", conteudo=texto_unificado))
            db.commit()
            print(f"⏸️ [IA PAUSADA] Atendimento humano ativo para {telefone}.")
            return

        hist_db = (
            db.query(MensagemDB)
            .filter(MensagemDB.telefone == telefone)
            .order_by(MensagemDB.id.desc())
            .limit(12)
            .all()
        )[::-1]
        historico_fmt = [{"role": m.role, "conteudo": m.conteudo} for m in hist_db]

        resposta_ia, analise = processar_turno_ia(historico_fmt, texto_unificado)

        if analise.solicita_humano:
            contato.ia_ativa = False
            resposta_ia = "Entendido! Estou transferindo seu atendimento agora mesmo para um de nossos especialistas humanos. Aguarde um instante."

        db.add(MensagemDB(telefone=telefone, role="user", conteudo=texto_unificado))
        db.add(MensagemDB(telefone=telefone, role="assistant", conteudo=resposta_ia))

        if analise.projeto_completo:
            duplicado = (
                db.query(ProjetoDB)
                .filter(
                    ProjetoDB.telefone_cliente == telefone,
                    ProjetoDB.titulo_projeto == analise.titulo_projeto
                )
                .first()
            )
            if not duplicado:
                dados_card = {
                    "telefone_cliente": telefone,
                    "nome_cliente": analise.nome_cliente,
                    "empresa": analise.empresa,
                    "titulo_projeto": analise.titulo_projeto,
                    "escopo_resumido": analise.escopo_resumido,
                    "prazo_estimado": analise.prazo_estimado
                }
                status_ext = criar_card_gestao_projetos(dados_card)
                db.add(ProjetoDB(**dados_card, status_integracao=status_ext))

        db.commit()
        enviar_mensagem_whatsapp(telefone, resposta_ia)
    finally:
        db.close()

@app.post("/webhook/whatsapp")
async def receber_webhook(payload: MensagemEntrada):
    tel = payload.telefone.strip()
    buffer_mensagens.setdefault(tel, []).append(payload.mensagem.strip())

    if tel in tarefas_debounce:
        tarefas_debounce[tel].cancel()

    tarefas_debounce[tel] = asyncio.create_task(executar_apos_debounce(tel))
    return {"status": "enfileirado", "mensagens_no_buffer": len(buffer_mensagens[tel])}

@app.get("/projetos")
def listar_projetos():
    db = SessionLocal()
    dados = db.query(ProjetoDB).order_by(ProjetoDB.id.desc()).all()
    db.close()
    return dados

@app.post("/contatos/{telefone}/reativar-ia")
def reativar_ia(telefone: str):
    db = SessionLocal()
    contato = db.query(ContatoDB).filter(ContatoDB.telefone == telefone).first()
    if contato:
        contato.ia_ativa = True
        db.commit()
    db.close()
    return {"telefone": telefone, "ia_ativa": True}
