"""Read configured model metadata; no generation, prompt, usage charge or key echo."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path.cwd()/'backend'))
from question_agent import settings
from google import genai
from google.genai import types

key,model=settings()
receipt={'model':model,'generation_requests':0}
try:
    with genai.Client(api_key=key,http_options=types.HttpOptions(timeout=15000,retry_options=types.HttpRetryOptions(attempts=1))) as client:
        response=client.models.get(model=model)
    receipt.update(status='ok',input_limit=response.input_token_limit,output_limit=response.output_token_limit)
except Exception as exc:
    message=str(getattr(exc,'message','')).replace(key,'[REDACTED]')
    receipt.update(status='unavailable',error_code=type(exc).__name__,http_status=getattr(exc,'code',None),message=message[:500])
print(json.dumps(receipt))
