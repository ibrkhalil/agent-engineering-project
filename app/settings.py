from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# 1. Put every line of .env into os.environ, for LangChain and LangSmith
load_dotenv()


# 2. Read the values our own code needs, typed and validated
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model: str   # required: set MODEL in .env
    request_timeout: int = 30
    fallback_model: str | None = None   # used in Step 12
    credit_limit_egp: float = 200       # credits above this need a team lead
    embedding_model: str = "openai:text-embedding-3-small"   # Step 3b
    min_relevance: float = 0.3          # Step 3b: weaker matches are dropped


settings = Settings()
