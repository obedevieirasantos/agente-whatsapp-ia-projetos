# Agente de IA para WhatsApp - Triagem e Gestao de Projetos

Sistema inteligente de atendimento automatizado para WhatsApp desenvolvido em Python, LangChain, FastAPI e Streamlit, focado em qualificacao de leads, consulta a documentos internos (RAG) e abertura automatica de cards de projetos.

## Principais Funcionalidades
- Debounce Assincrono: Agrupa mensagens picadas enviadas em sequencia pelo usuario no WhatsApp antes de acionar a IA.
- Base de Conhecimento (RAG): Consulta documentos PDF da empresa usando FAISS e Embeddings locais sem alucinacao.
- Extracao Estruturada (Pydantic): Identifica e estrutura automaticamente Nome do Cliente, Empresa, Escopo e Prazo.
- Gestao de Projetos e Persistencia: Salva o historico em banco SQLite/SQL e integra via API com Trello ou Webhooks (n8n, Make, Notion).
- Transbordo Humano (Handoff): Pausa a IA automaticamente quando o cliente solicita atendimento humano.

## Como Executar Localmente
1. Crie o ambiente virtual e instale as dependencias:
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt

2. Copie o arquivo .env.example para .env e adicione sua chave (GROQ_API_KEY).

3. Execute a interface visual:
   streamlit run streamlit_app.py
