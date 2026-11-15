"""One paid synthetic JSON compiler probe, governed by the shared cost ledger."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from question_agent import AgentRequest
from scene_agent import HostedCompiler
from scene_budget import SpendLedger
from scene_query import QueryPlan

root=Path('/experiment')
receipt={'observed_at':datetime.now(timezone.utc).isoformat(),'synthetic_only':True,'requests':0}
try:
    compiler=HostedCompiler(AgentRequest(question='synthetic compiler check',allow_gemini=True),root)
    receipt['requests']=1
    result=compiler('Return only a JSON object matching this schema. The request is to count doors; category must be door. Never return a numerical answer. Schema: '+json.dumps(QueryPlan.model_json_schema()),
                    'Question: How many door openings are shown? Inventory has category door. Return a count query, unit count.',None)
    plan=QueryPlan.model_validate(result)
    receipt.update(status='ok',schema_valid=True,plan=plan.model_dump(),charges=compiler.charges)
except Exception as exc:
    receipt.update(status='unavailable',error_code=type(exc).__name__)
receipt['spend']=SpendLedger(Path(os.environ['PLANPROOF_SCENE_SPEND_LEDGER'])).summary()
(root/'provider-live-probe.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
