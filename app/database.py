from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, Text, Boolean, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from app.config import settings

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

def agora_utc():
    return datetime.now(timezone.utc)

class ContatoDB(Base):
    __tablename__ = "contatos"
    telefone = Column(String, primary_key=True, index=True)
    ia_ativa = Column(Boolean, default=True)
    atualizado_em = Column(DateTime, default=agora_utc, onupdate=agora_utc)

class MensagemDB(Base):
    __tablename__ = "mensagens"
    id = Column(Integer, primary_key=True, index=True)
    telefone = Column(String, index=True)
    role = Column(String)
    conteudo = Column(Text)
    criado_em = Column(DateTime, default=agora_utc)

class ProjetoDB(Base):
    __tablename__ = "projetos"
    id = Column(Integer, primary_key=True, index=True)
    telefone_cliente = Column(String, index=True)
    nome_cliente = Column(String)
    empresa = Column(String)
    titulo_projeto = Column(String)
    escopo_resumido = Column(Text)
    prazo_estimado = Column(String)
    status_integracao = Column(String, default="Criado")
    criado_em = Column(DateTime, default=agora_utc)

def init_db():
    Base.metadata.create_all(bind=engine)
