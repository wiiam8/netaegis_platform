"""Configuration par variables d'environnement (voir .env.example)."""

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    env: str = field(default_factory=lambda: _env("NETAEGIS_ENV", "development"))
    data_dir: Path = field(default_factory=lambda: Path(_env("NETAEGIS_DATA_DIR", str(ROOT / "data" / "platform"))))
    model_dir: Path = field(default_factory=lambda: Path(_env("NETAEGIS_MODEL_DIR", str(ROOT / "models" / "netaegis"))))
    secret: str = field(default_factory=lambda: _env("NETAEGIS_SECRET", ""))
    admin_user: str = field(default_factory=lambda: _env("NETAEGIS_ADMIN_USER", "admin"))
    admin_password: str = field(default_factory=lambda: _env("NETAEGIS_ADMIN_PASSWORD", ""))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", ""))
    token_minutes: int = field(default_factory=lambda: int(_env("NETAEGIS_TOKEN_MINUTES", "720")))
    max_upload_mb: int = field(default_factory=lambda: int(_env("NETAEGIS_MAX_UPLOAD_MB", "500")))
    webhook_url: str = field(default_factory=lambda: _env("NETAEGIS_WEBHOOK_URL", ""))
    webhook_min_severity: str = field(default_factory=lambda: _env("NETAEGIS_WEBHOOK_MIN_SEVERITY", "high"))
    cors_origins: list = field(default_factory=lambda: [o for o in _env("NETAEGIS_CORS", "").split(",") if o])
    profile: str = field(default_factory=lambda: _env("NETAEGIS_PROFILE", "balanced"))
    auto_train: bool = field(default_factory=lambda: _env("NETAEGIS_AUTO_TRAIN", "0" if _env("NETAEGIS_ENV", "development") == "production" else "1") == "1")
    use_gnn: bool = field(default_factory=lambda: _env("NETAEGIS_USE_GNN", "1") == "1")
    generated_password: bool = False

    def __post_init__(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "scans").mkdir(exist_ok=True)
        (self.data_dir / "uploads").mkdir(exist_ok=True)
        if not self.database_url:
            self.database_url = f"sqlite:///{self.data_dir / 'netaegis.db'}"
        if self.production:
            if len(self.secret) < 32:
                raise RuntimeError("NETAEGIS_SECRET (32 caractères minimum) est obligatoire en production.")
            if len(self.admin_password) < 12:
                raise RuntimeError("NETAEGIS_ADMIN_PASSWORD (12 caractères minimum) est obligatoire en production.")
        else:
            if not self.secret:
                key = self.data_dir / ".secret"
                self.secret = key.read_text().strip() if key.exists() else secrets.token_urlsafe(48)
                key.write_text(self.secret)
            if not self.admin_password:
                self.admin_password, self.generated_password = "netaegis-demo", True

    @property
    def production(self) -> bool:
        return self.env.lower() == "production"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
