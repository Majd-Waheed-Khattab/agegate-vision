import os
from pathlib import Path
from pydantic import BaseModel


def _load_dotenv(env_path: str = ".env") -> None:
    """قراءة متغيرات ملف .env بدون الحاجة لمكتبات خارجية."""
    path = Path(env_path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


class Settings(BaseModel):
    mivolo_model_path: str = os.getenv(
        "MIVOLO_MODEL_PATH", "/home/majd/Desktop/ai_models/mivolo_v2"
    )
    local_files_only: bool = os.getenv("LOCAL_FILES_ONLY", "true").lower() == "true"
    insightface_model: str = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    execution_provider: str = os.getenv("EXECUTION_PROVIDER", "CPUExecutionProvider")

    age_limit: int = int(os.getenv("AGE_LIMIT", "18"))
    borderline_buffer: int = int(os.getenv("BORDERLINE_BUFFER", "2"))
    max_image_width: int = int(os.getenv("MAX_IMAGE_WIDTH", "1600"))
    default_privacy_mode: str = os.getenv("DEFAULT_PRIVACY_MODE", "minors_only")
    database_path: str = os.getenv("DATABASE_PATH", "agegate.db")


settings = Settings()
