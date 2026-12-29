import requests
from app.config import settings

TRELLO_API_BASE = "https://api." + "trello.com"

def enviar_mensagem_whatsapp(telefone: str, texto: str) -> dict:
    if not settings.WHATSAPP_API_URL or not settings.WHATSAPP_API_KEY:
        print(f"\n📲 [SIMULAÇÃO WHATSAPP -> {telefone}]:\n{texto}\n" + "-" * 50)
        return {"status": "simulado"}

    url = f"{settings.WHATSAPP_API_URL.rstrip('/')}/message/sendText/{settings.WHATSAPP_INSTANCE}"
    headers = {"apikey": settings.WHATSAPP_API_KEY, "Content-Type": "application/json"}
    payload = {"number": telefone, "text": texto}

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=10)
        return resp.json()
    except Exception as e:
        print(f"[ERRO WHATSAPP API]: {e}")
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
            resp = requests.post(endpoint_cards, params=query, timeout=10)
            return "Sincronizado (Trello)" if resp.status_code == 200 else f"Erro Trello ({resp.status_code})"
        except Exception as e:
            return f"Falha Conexão Trello: {e}"

    if settings.PROJECT_WEBHOOK_URL:
        try:
            resp = requests.post(settings.PROJECT_WEBHOOK_URL, json=dados_projeto, timeout=10)
            return "Sincronizado (Webhook)" if resp.status_code in (200, 201) else f"Erro Webhook ({resp.status_code})"
        except Exception as e:
            return f"Falha Webhook: {e}"

    print(f"\n📋 [CARD DE PROJETO CRIADO LOCALMENTE]:\n{dados_projeto}\n" + "=" * 50)
    return "Salvo no SQL (Local)"
