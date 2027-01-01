import os
import io
import csv
import streamlit as st
from app.config import settings
from app.database import SessionLocal, init_db, ContatoDB, MensagemDB, ProjetoDB
from app.rag import rag_engine
from app.agent import processar_turno_ia
from app.integrations import criar_card_gestao_projetos

st.set_page_config(page_title="Central IA — Triagem & Projetos", page_icon="🚀", layout="wide")
init_db()

if rag_engine.vectorstore is None:
    rag_engine.carregar_documentos()

def _gerar_csv_projetos(projetos_lista) -> bytes:
    output = io.StringIO()
    writer = csv.writer(output, delimiter=";")
    writer.writerow(["Cliente", "Empresa", "Telefone", "Projeto", "Escopo", "Prazo", "Status"])
    for p in projetos_lista:
        writer.writerow([
            p.nome_cliente, p.empresa, p.telefone_cliente,
            p.titulo_projeto, p.escopo_resumido, p.prazo_estimado, p.status_integracao
        ])
    return output.getvalue().encode("utf-8-sig")

with st.sidebar:
    st.header("⚙️ Configuração do Agente")
    api_key_input = st.text_input(
        "Groq API Key",
        value=settings.GROQ_API_KEY,
        type="password",
        help="Chave gsk_... da Groq."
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
        pdfs, chunks = rag_engine.carregar_documentos(forcar_reindexacao=True)
        st.success(f"Indexado: {pdfs} PDF(s) ({chunks} trechos)")

    if st.button("🔄 Reindexar Documentos"):
        pdfs, chunks = rag_engine.carregar_documentos(forcar_reindexacao=True)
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

st.title("🚀 Central de Triagem Comercial & Projetos")

db_kpi = SessionLocal()
total_contatos = db_kpi.query(ContatoDB).count()
total_projetos = db_kpi.query(ProjetoDB).count()
transbordos = db_kpi.query(ContatoDB).filter(ContatoDB.ia_ativa == False).count()
db_kpi.close()

k1, k2, k3 = st.columns(3)
k1.metric("Leads Atendidos", total_contatos)
k2.metric("Briefings Qualificados (Trello/SQL)", total_projetos)
k3.metric("Em Atendimento Humano", transbordos)
st.divider()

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

        with st.spinner("Consultando base e estruturando atendimento..."):
            historico_fmt = [{"role": m.role, "conteudo": m.conteudo} for m in mensagens_db[-settings.MAX_HISTORY_MESSAGES:]]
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
    st.subheader("📋 Projetos Qualificados")

    db_p = SessionLocal()
    projetos = db_p.query(ProjetoDB).order_by(ProjetoDB.id.desc()).all()
    db_p.close()

    if not projetos:
        st.info("Nenhum briefing finalizado ainda. Informe **Nome, Empresa, Escopo e Prazo** no chat ao lado para gerar o card.")
    else:
        st.download_button(
            "📥 Exportar Leads Qualificados (CSV)",
            data=_gerar_csv_projetos(projetos),
            file_name="leads_qualificados_ia.csv",
            mime="text/csv"
        )

        for p in projetos:
            with st.container(border=True):
                st.markdown(f"### 📌 {p.titulo_projeto}")
                st.caption(f"🏢 **Empresa:** {p.empresa} | 👤 **Cliente:** {p.nome_cliente} | 📱 {p.telefone_cliente}")
                st.write(f"**Escopo:** {p.escopo_resumido}")
                st.markdown(f"⏳ **Prazo:** {p.prazo_estimado} &nbsp;&nbsp; ✅ **Status:** {p.status_integracao}")
