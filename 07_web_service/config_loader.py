"""
config_loader.py
================
Loads layered YAML configuration for the given APP_ENV.

Load order (later files override earlier):
  1. base.yaml       — shared defaults
  2. {env}.yaml      — environment-specific overrides

Environment variable substitution:
  Any value matching ${VAR_NAME} is replaced with
  the value of that environment variable at load time.

  If the env var is not set:
    - In dev: uses the placeholder string (warning logged)
    - In test/prod: raises ConfigurationError (deployment fails fast)

Usage:
    config = load_config()   # reads APP_ENV, defaults to 'dev'
    db_url = config.database_url
    port   = config.api.port
"""

import os
import re
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List

CONFIG_DIR   = Path(__file__).parent / 'config'
DEFAULT_ENV  = 'dev'
STRICT_ENVS  = {'test', 'prod'}   # missing env vars = fatal error here


class ConfigurationError(Exception):
    """Raised when required configuration is missing or invalid."""
    pass


def _substitute_env_vars(obj, env: str):
    """
    Recursively walk the config dict and replace ${VAR} with
    the corresponding environment variable value.

    Strict mode (test/prod): missing var raises ConfigurationError.
    Lenient mode (dev):       missing var logs a warning, keeps placeholder.
    """
    if isinstance(obj, dict):
        return {k: _substitute_env_vars(v, env) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_substitute_env_vars(i, env) for i in obj]
    elif isinstance(obj, str):
        pattern = re.compile(r'\$\{([^}]+)\}')
        def replace(match):
            var_name = match.group(1)
            value    = os.environ.get(var_name)
            if value is None:
                if env in STRICT_ENVS:
                    raise ConfigurationError(
                        f"Required environment variable '{var_name}' is not set. "
                        f"This is required for APP_ENV={env}."
                    )
                else:
                    print(f"WARNING: env var '{var_name}' not set — "
                          f"using placeholder (dev mode)")
                    return match.group(0)   # return ${VAR_NAME} unchanged
            return value
        return pattern.sub(replace, obj)
    return obj


def _deep_merge(base: dict, override: dict) -> dict:
    """
    Deep merge two dicts. Override values take precedence.
    Nested dicts are merged recursively.
    Override values that are None preserve the base value.
    """
    result = base.copy()
    for key, value in override.items():
        if (key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)):
            result[key] = _deep_merge(result[key], value)
        elif value is not None:
            result[key] = value
    return result


def _load_yaml(path: Path) -> dict:
    """Load a YAML file and return as dict. Returns {} if file missing."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


class Config:
    """
    Typed configuration accessor.
    Wraps raw dict and provides nested attribute access
    plus helper properties for common connection strings.
    """
    def __init__(self, data: dict):
        self._data = data
        # Bind top-level sections as nested Config objects
        for key, val in data.items():
            if isinstance(val, dict):
                setattr(self, key, Config(val))
            else:
                setattr(self, key, val)

    def get(self, key, default=None):
        return self._data.get(key, default)

    def to_dict(self) -> dict:
        return self._data

    @property
    def database_url(self) -> str:
        """
        Assembles the PostgreSQL connection URL.
        Format: postgresql://user:password@host:port/dbname
        Used by SQLAlchemy's create_engine().
        """
        db = self._data.get('database', {})
        user     = db.get('user',     'seg_user')
        password = db.get('password', 'devpassword')
        host     = db.get('host',     'localhost')
        port     = db.get('port',     5432)
        name     = db.get('name',     'segmentation_db')
        return f"postgresql://{user}:{password}@{host}:{port}/{name}"

    @property
    def redis_url(self) -> str:
        """
        Assembles the Redis connection URL.
        Format: redis://:password@host:port/db
        """
        r        = self._data.get('redis', {})
        password = r.get('password', '')
        host     = r.get('host', 'localhost')
        port     = r.get('port', 6379)
        db       = r.get('db',   0)
        if password:
            return f"redis://:{password}@{host}:{port}/{db}"
        return f"redis://{host}:{port}/{db}"

    @property
    def environment(self) -> str:
        return os.environ.get('APP_ENV', DEFAULT_ENV)


def load_config() -> Config:
    """
    Load and merge configuration for current APP_ENV.

    Priority (highest to lowest):
      Environment variables  (substituted into yaml values)
      {env}.yaml             (environment overrides)
      base.yaml              (shared defaults)

    Returns a Config object with typed attribute access.
    """
    env = os.environ.get('APP_ENV', DEFAULT_ENV).lower()

    base     = _load_yaml(CONFIG_DIR / 'base.yaml')
    override = _load_yaml(CONFIG_DIR / f'{env}.yaml')
    merged   = _deep_merge(base, override)
    resolved = _substitute_env_vars(merged, env)

    config = Config(resolved)
    print(f"[config_loader] Loaded config for APP_ENV={env}")
    return config


# Singleton — loaded once at import time
_config: Optional[Config] = None

def get_config() -> Config:
    """Return cached config singleton. Thread-safe for read-only use."""
    global _config
    if _config is None:
        _config = load_config()
    return _config
