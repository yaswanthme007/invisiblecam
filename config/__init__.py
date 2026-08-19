from .settings import *  # noqa: F401,F403
from . import settings as _settings

# Preserve `config.settings` attribute access too, and give tooling a
# concrete list instead of relying on star-import's implicit __all__.
__all__ = [name for name in dir(_settings) if not name.startswith("_")]
