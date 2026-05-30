from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "all-MiniLM-L6-v2"
    max_correction_iterations: int = 3
    retrieval_top_k: int = 4
    chroma_persist_dir: str = "./data/vectors"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

# Dynamic state to track if OpenAI is actually functional or exhausted
openai_status = {
    "active": True,
    "error_reason": ""
}
