from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = ""
    GROQ_FAST_MODEL: str = ""
    DEBOUNCE_SECONDS: int = 6
    MAX_INPUT_CHARS: int = 1500
    MAX_HISTORY_MESSAGES: int = 14

    APP_SECRET_KEY: str = "mude-esta-chave-secreta-em-producao"
    DATABASE_URL: str = "sqlite:///./operacao_ia.db"

    WHATSAPP_API_URL: str = ""
    WHATSAPP_API_KEY: str = ""
    WHATSAPP_INSTANCE: str = ""

    TRELLO_KEY: str = ""
    TRELLO_TOKEN: str = ""
    TRELLO_LIST_ID: str = ""
    PROJECT_WEBHOOK_URL: str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
