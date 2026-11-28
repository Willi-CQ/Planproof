"""Process-local switch shared by every hosted inference boundary."""
import os


class ProvidersDisabled(RuntimeError):
    pass


def offline_enabled():
    return os.getenv('PLANPROOF_SCENE_OFFLINE','').strip().lower() in {'true','1','yes'}


def require_online():
    if offline_enabled():
        raise ProvidersDisabled('Hosted inference is disabled in local-only mode')
