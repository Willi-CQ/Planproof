"""No-generation provider metadata probe. Never prints keys, URLs or response bodies."""
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
sys.path.insert(0,'/app/backend')
sys.path.insert(0,str(Path.cwd()/'backend'))
from question_agent import settings
from agent_pipeline import specialist_service
from planproof_feedback.client import ProviderError

receipt={'observed_at':datetime.now(timezone.utc).isoformat(),'generation_requests':0,'incremental_hosted_spend_eur':0}
try:
    _,model=settings()
    receipt['gemini']={'configured':True,'model':model,'inference_verified':False}
except Exception as exc:
    receipt['gemini']={'configured':False,'error_code':type(exc).__name__}
try:
    backend=specialist_service().service.backends['feedback']
    receipt['nemotron']={'configured':True,'model':backend.settings['model'],'inference_verified':False}
    backend.settings={**backend.settings,'timeout_seconds':15,'retries':0}
    try:
        backend._request('/models')
        receipt['nemotron']['metadata_http_status']=200
    except ProviderError as exc:
        receipt['nemotron']['metadata_http_status']=exc.status_code
except Exception as exc:
    receipt['nemotron']={'configured':False,'error_code':type(exc).__name__}
print(json.dumps(receipt))
