import re
import logging
import requests
from app.config import settings

logger = logging.getLogger("agente_ia")
TRELLO_API_BASE = "https://api." + "trello.com"

def _limpar_telefone(telefone: str) -> str:
    return re.sub(r"\D", "", str(telefone))

def enviar_mensagem_whatsapp(telefone: str, texto: str) -> dict:
    tel_limpo = _limpar_telefone(telefone)
    if not settings.WHATSAPP_API_URL or not settings.WHATSAPP_API_KEY or not settings.WHATSAPP_INSTANCE:
        logger.info(f"[SIMULAÇÃO WHATSAPP -> {tel_limpo}]: {texto}")
        return {"status": "simulado"}

    url = f"{settings.WHATSAPP_API_URL.rstrip('/')}/message/sendText/{settings.WHATSAPP_INSTANCE}"
    headers = {"apikey": settings.WHATSAPP_API_KEY, "Content-Type": "application/json"}
    payload = {"number": tel_limpo, "text": texto}

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=12)
        resp.raise_for_status()
        try:
            return resp.json()
        except ValueError:
            return {"status": "enviado", "http_status": resp.status_code}
    except Exception as e:
        logger.error(f"Erro ao enviar mensagem WhatsApp para {tel_limpo}: {e}")
        return {"status": "erro", "detalhe": str(e)}

def criar_card_gestao_projetos(dados_projeto: dict) -> str:
    if settings.TRELLO_KEY and settings.TRELLO_TOKEN and settings.TRELLO_LIST_ID:
        endpoint_cards = f"{TRELLO_API_BASE}/1/cards"
        query = {
            "key": settings.TRELLO_KEY,
            "token": settings.TRELLO_TOKEN,
            "idList": settings.TRELLO_LIST_ID,
            "name": f"[{dados_projeto['empresa']}] {dados_projeto['titulo_projeto']}",
            "desc": (
                f"**Cliente:** {dados_projeto['nome_cliente']}\n"
                f"**WhatsApp:** {dados_projeto['telefone_cliente']}\n"
                f"**Prazo:** {dados_projeto['prazo_estimado']}\n\n"
                f"**Escopo:**\n{dados_projeto['escopo_resumido']}"
            )
        }
        try:
            resp = requests.post(endpoint_cards, params=query, timeout=12)
            if resp.status_code == 200:
                return "Sincronizado (Trello)"
            logger.error(f"Erro Trello ({resp.status_code}): {resp.text[:200]}")
            return f"Erro Trello ({resp.status_code})"
        except Exception as e:
            logger.error(f"Falha de conexão com Trello: {e}")
            return "Falha Conexão Trello"

    if settings.PROJECT_WEBHOOK_URL:
        try:
            resp = requests.post(settings.PROJECT_WEBHOOK_URL, json=dados_projeto, timeout=12)
            if resp.status_code in (200, 201):
                return "Sincronizado (Webhook)"
            return f"Erro Webhook ({resp.status_code})"
        except Exception as e:
            logger.error(f"Falha no Webhook de projetos: {e}")
            return "Falha Webhook"

    logger.info(f"[CARD LOCAL SQL]: {dados_projeto['titulo_projeto']} - {dados_projeto['empresa']}")
    return "Salvo no SQL (Local)"
