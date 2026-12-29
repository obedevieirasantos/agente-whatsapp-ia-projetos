import os
import streamlit as st
from app.config import settings
from app.database import SessionLocal, init_db, ContatoDB, MensagemDB, ProjetoDB
from app.rag import rag_engine
from app.agent import processar_turno_ia
from app.integrations import criar_card_gestao_projetos

st.set_page_config(page_title="Agente IA WhatsApp & Projetos", page_icon="🤖", layout="wide")
init_db()

with st.sidebar:
    st.header("⚙️ Painel de Controle")
    api_key_input = st.text_input(
        "Groq API Key",
        value=settings.GROQ_API_KEY,
        type="password",
        help="Insira sua chave gsk_... gratuita da Groq para ativar o agente."
    )
    telefone_ativo = st.text_input("Número Simulado (WhatsApp)", value="5511988887777")

    st.divider()
    st.subheader("📚 Base de Conhecimento (RAG)")
    uploaded_pdf = st.file_uploader("Subir PDF da Empresa (Regras/Catálogo)", type=["pdf"])

    if uploaded_pdf:
        os.makedirs("docs", exist_ok=True)
        caminho_pdf = os.path.join("docs", uploaded_pdf.name)
        with open(caminho_pdf, "wb") as f:
            f.write(uploaded_pdf.getbuffer())
        pdfs, chunks = rag_engine.carregar_documentos()
        st.success(f"Indexado: {pdfs} PDF(s) ({chunks} trechos)")

    if st.button("🔄 Recarregar PDFs da pasta docs/"):
        pdfs, chunks = rag_engine.carregar_documentos()
        st.info(f"Base atualizada: {pdfs} PDF(s) | {chunks} trechos.")

    st.divider()
    if st.button("🗑️ Limpar Conversa deste Número"):
        db = SessionLocal()
        db.query(MensagemDB).filter(MensagemDB.telefone == telefone_ativo).delete()
        db.query(ContatoDB).filter(ContatoDB.telefone == telefone_ativo).delete()
        db.commit()
        db.close()
        st.rerun()

if not api_key_input:
    st.warning("👈 Cole sua **Groq API Key (gsk_...)** na barra lateral esquerda para ativar o agente.")
    st.stop()

if rag_engine.vectorstore is None:
    rag_engine.carregar_documentos()

st.title("🤖 Agente IA WhatsApp — Triagem & Gestão de Projetos")
st.caption("Arquitetura Modular: LangChain + Groq (Llama 3.3) + RAG (FAISS) + SQLite + Trello/Webhook")

col_chat, col_painel = st.columns([1.1, 1])

with col_chat:
    st.subheader("📲 Simulador WhatsApp (Cliente)")

    db = SessionLocal()
    contato = db.query(ContatoDB).filter(ContatoDB.telefone == telefone_ativo).first()
    if not contato:
        contato = ContatoDB(telefone=telefone_ativo, ia_ativa=True)
        db.add(contato)
        db.commit()

    if contato.ia_ativa:
        st.success("🟢 IA Ativa respondendo automaticamente")
    else:
        st.error("🔴 IA Pausada (Transbordo Humano ativo)")
        if st.button("▶️ Reativar IA neste número"):
            contato.ia_ativa = True
            db.commit()
            st.rerun()

    mensagens_db = db.query(MensagemDB).filter(MensagemDB.telefone == telefone_ativo).all()
    chat_container = st.container(height=420)
    with chat_container:
        for m in mensagens_db:
            with st.chat_message("user" if m.role == "user" else "assistant"):
                st.markdown(m.conteudo)

    nova_msg = st.chat_input("Digite a mensagem do cliente...")
    if nova_msg:
        with chat_container:
            with st.chat_message("user"):
                st.markdown(nova_msg)

        if not contato.ia_ativa:
            db.add(MensagemDB(telefone=telefone_ativo, role="user", conteudo=nova_msg))
            db.commit()
            db.close()
            st.rerun()

        with st.spinner("Agente consultando base e processando..."):
            historico_fmt = [{"role": m.role, "conteudo": m.conteudo} for m in mensagens_db[-12:]]
            resposta_ia, analise = processar_turno_ia(historico_fmt, nova_msg, api_key=api_key_input)

            if analise.solicita_humano:
                contato.ia_ativa = False
                resposta_ia = "Entendido! Estou transferindo seu atendimento agora mesmo para um de nossos especialistas humanos."

            db.add(MensagemDB(telefone=telefone_ativo, role="user", conteudo=nova_msg))
            db.add(MensagemDB(telefone=telefone_ativo, role="assistant", conteudo=resposta_ia))

            if analise.projeto_completo:
                duplicado = (
                    db.query(ProjetoDB)
                    .filter(
                        ProjetoDB.telefone_cliente == telefone_ativo,
                        ProjetoDB.titulo_projeto == analise.titulo_projeto
                    )
                    .first()
                )
                if not duplicado:
                    dados_card = {
                        "telefone_cliente": telefone_ativo,
                        "nome_cliente": analise.nome_cliente,
                        "empresa": analise.empresa,
                        "titulo_projeto": analise.titulo_projeto,
                        "escopo_resumido": analise.escopo_resumido,
                        "prazo_estimado": analise.prazo_estimado
                    }
                    status_ext = criar_card_gestao_projetos(dados_card)
                    db.add(ProjetoDB(**dados_card, status_integracao=status_ext))

            db.commit()
        db.close()
        st.rerun()
    else:
        db.close()

with col_painel:
    st.subheader("📋 Projetos Estruturados Automaticamente")

    db_p = SessionLocal()
    projetos = db_p.query(ProjetoDB).order_by(ProjetoDB.id.desc()).all()
    db_p.close()

    if not projetos:
        st.info("Nenhum projeto finalizado ainda. Converse no simulador ao lado informando **Nome, Empresa, Escopo e Prazo** para ver o card surgir aqui automaticamente.")
    else:
        for p in projetos:
            with st.container(border=True):
                st.markdown(f"### 📌 {p.titulo_projeto}")
                st.caption(f"🏢 **Empresa:** {p.empresa} | 👤 **Cliente:** {p.nome_cliente} | 📱 {p.telefone_cliente}")
                st.write(f"**Escopo:** {p.escopo_resumido}")
                st.markdown(f"⏳ **Prazo:** {p.prazo_estimado} &nbsp;&nbsp; ✅ **Status:** {p.status_integracao}")
