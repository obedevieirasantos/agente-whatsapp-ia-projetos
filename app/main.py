import re
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Any
from fastapi import FastAPI, Request, Header, HTTPException, Depends
from app.config import settings
from app.database import SessionLocal, init_db, ContatoDB, MensagemDB, ProjetoDB
from app.rag import rag_engine
from app.agent import processar_turno_ia
from app.integrations import enviar_mensagem_whatsapp, criar_card_gestao_projetos

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("agente_ia")

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    pdfs, chunks = rag_engine.carregar_documentos()
    logger.info(f"Startup concluído | RAG: {pdfs} PDF(s), {chunks} trechos.")
    yield

app = FastAPI(title="Agente IA WhatsApp - Produção", lifespan=lifespan)

buffer_mensagens: Dict[str, List[str]] = {}
tarefas_debounce: Dict[str, asyncio.Task] = {}
locks_telefone: Dict[str, asyncio.Lock] = {}

def obter_lock_telefone(telefone: str) -> asyncio.Lock:
    if telefone not in locks_telefone:
        locks_telefone[telefone] = asyncio.Lock()
    return locks_telefone[telefone]

def verificar_autenticacao(x_api_key: Optional[str] = Header(None), apikey: Optional[str] = Header(None)):
    chave_recebida = x_api_key or apikey
    if chave_recebida != settings.APP_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Não autorizado")

def extrair_dados_webhook(payload: Dict[str, Any]) -> tuple[Optional[str], Optional[str], bool]:
    if "telefone" in payload and "mensagem" in payload:
        tel = re.sub(r"\D", "", str(payload["telefone"]))
        return tel, str(payload["mensagem"]).strip(), False

    evento = payload.get("event")
    if evento and evento != "messages.upsert":
        return None, None, False

    data = payload.get("data", {})
    key = data.get("key", {})

    if key.get("fromMe") is True:
        return None, None, False
    remote_jid = key.get("remoteJid", "")
    if "@g.us" in remote_jid or not remote_jid:
        return None, None, False

    telefone = re.sub(r"\D", "", remote_jid.split("@")[0])
    msg_obj = data.get("message", {})

    if any(k in msg_obj for k in ("audioMessage", "imageMessage", "documentMessage")):
        return telefone, "", True

    texto = (
        msg_obj.get("conversation")
        or msg_obj.get("extendedTextMessage", {}).get("text")
        or ""
    ).strip()

    return telefone, texto, False

def processar_fluxo_sincrono(telefone: str, texto_unificado: str):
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
            logger.info(f"IA pausada (transbordo humano ativo) para {telefone}.")
            return

        hist_db = (
            db.query(MensagemDB)
            .filter(MensagemDB.telefone == telefone)
            .order_by(MensagemDB.id.desc())
            .limit(settings.MAX_HISTORY_MESSAGES)
            .all()
        )[::-1]
        historico_fmt = [{"role": m.role, "conteudo": m.conteudo} for m in hist_db]

        try:
            resposta_ia, analise = processar_turno_ia(historico_fmt, texto_unificado)
        except Exception as e:
            logger.error(f"Erro na Groq/LangChain para {telefone}: {e}")
            enviar_mensagem_whatsapp(
                telefone,
                "Recebi sua mensagem! Estou transferindo seu atendimento para um especialista confirmar os detalhes."
            )
            return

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
    except Exception as e:
        db.rollback()
        logger.exception(f"Falha crítica ao processar turno de {telefone}: {e}")
    finally:
        db.close()

async def executar_apos_debounce(telefone: str):
    await asyncio.sleep(settings.DEBOUNCE_SECONDS)

    mensagens_agrupadas = buffer_mensagens.pop(telefone, [])
    tarefas_debounce.pop(telefone, None)

    if not mensagens_agrupadas:
        return

    texto_unificado = "\n".join(mensagens_agrupadas)
    lock = obter_lock_telefone(telefone)
    async with lock:
        logger.info(f"Processando turno ({telefone}): {len(mensagens_agrupadas)} msg(s).")
        await asyncio.to_thread(processar_fluxo_sincrono, telefone, texto_unificado)

    if not lock.locked() and telefone not in buffer_mensagens:
        locks_telefone.pop(telefone, None)

@app.get("/health")
def healthcheck():
    return {"status": "online"}

@app.post("/webhook/whatsapp", dependencies=[Depends(verificar_autenticacao)])
async def receber_webhook(request: Request):
    payload = await request.json()
    tel, msg, is_midia = extrair_dados_webhook(payload)

    if not tel:
        return {"status": "ignorado"}

    if is_midia:
        await asyncio.to_thread(
            enviar_mensagem_whatsapp,
            tel,
            "Por aqui eu consigo ler apenas mensagens de texto no momento. Pode me escrever por favor?"
        )
        return {"status": "aviso_midia_enviado"}

    if not msg:
        return {"status": "ignorado"}

    buffer_mensagens.setdefault(tel, []).append(msg)

    if tel in tarefas_debounce:
        tarefas_debounce[tel].cancel()

    tarefas_debounce[tel] = asyncio.create_task(executar_apos_debounce(tel))
    return {"status": "enfileirado", "mensagens_no_buffer": len(buffer_mensagens[tel])}

@app.get("/projetos", dependencies=[Depends(verificar_autenticacao)])
def listar_projetos():
    db = SessionLocal()
    try:
        return db.query(ProjetoDB).order_by(ProjetoDB.id.desc()).all()
    finally:
        db.close()

@app.post("/contatos/{telefone}/reativar-ia", dependencies=[Depends(verificar_autenticacao)])
def reativar_ia(telefone: str):
    tel_limpo = re.sub(r"\D", "", telefone)
    db = SessionLocal()
    try:
        contato = db.query(ContatoDB).filter(ContatoDB.telefone == tel_limpo).first()
        if contato:
            contato.ia_ativa = True
            db.commit()
        return {"telefone": tel_limpo, "ia_ativa": True}
    finally:
        db.close()
