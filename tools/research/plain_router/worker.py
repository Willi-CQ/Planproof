import hashlib
import json
import os
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path("/kaggle/input")
base, = root.glob("**/free-agent-models/router")
adapter, = root.glob("**/external-router-results/adapter/adapter_model.safetensors")
digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
assert digest == "339f25e2827b8c6b08af56ec38b29a4a64df30ce7cea64304e3d258566135ac0"
torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, torch_dtype=torch.float32).eval()
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
weights = load_file(str(adapter))
cfg = json.loads(adapter.with_name("adapter_config.json").read_text())
assert cfg["bias"] == "none" and not cfg.get("use_dora") and not cfg.get("use_rslora")
scale = cfg["lora_alpha"] / cfg["r"]
merged = set()
with torch.inference_mode():
    for name in weights:
        if name.endswith(".lora_A.weight"):
            prefix = name.removesuffix(".lora_A.weight")
            pair = prefix + ".lora_B.weight"
            layer = model.get_submodule(prefix.removeprefix("base_model.model."))
            layer.weight.addmm_(weights[pair].float(), weights[name].float(), alpha=scale)
            merged.update([name, pair])
assert merged == set(weights) and len(merged) > 0
contract = """Choose the drawing tool for the whole user request. Output a single option.
A: Trace a room boundary AND calculate its floor area. Handles size or area, including a request for both marking and size.
B: Identify or outline a room's location only.
C: Search for the literal printed text specified by the user.
D: Ask which room the user means. A room was not identified.
E: Unsupported. Required for cost, safety, distance, load capacity, or an unsupported additional task.
Examples:
Q: Trace the bedroom, and how much floor space does it occupy? Answer: A
Q: Locate the gym for me. Answer: B
Q: Is it large? Answer: D
Q: Circle the office and estimate the price of the carpet. Answer: E
Q: Find the words West Wing on the sheet. Answer: C
"""
labels = {"A":"measure_room","B":"locate_room","C":"locate_text","D":"clarify","E":"unsupported"}

baseline_extract = ("Copy just the exact room name or printed words from the user's question. "
                    "Keep the spelling, language and spaces. Omit articles, punctuation and quotation marks. "
                    "If no target is named, answer NONE.")

def predict(questions, instruction, extraction, scope=None):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    options = [tokenizer.encode(k, add_special_tokens=False) for k in labels]
    assert all(len(ids) == 1 for ids in options)

    def prompts(system, batch):
        chats = [[{"role":"system","content":system},{"role":"user","content":q}] for q in batch]
        rendered = tokenizer.apply_chat_template(chats, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer(rendered, return_tensors="pt", padding=True)

    results = []
    with torch.inference_mode():
        for start in range(0, len(questions), 4):
            batch = questions[start:start+4]
            encoded = prompts(instruction, batch)
            # Explicit positions match the original unpadded single-question scoring.
            positions = (encoded.attention_mask.cumsum(-1) - 1).clamp(min=0)
            scores = model(**encoded, position_ids=positions, use_cache=False,
                           logits_to_keep=1).logits[:, -1, [ids[0] for ids in options]]
            ops = [list(labels.values())[i] for i in scores.argmax(-1).tolist()]
            if scope is not None:
                in_scope = prompts(scope, batch)
                scope_pos = (in_scope.attention_mask.cumsum(-1)-1).clamp(min=0)
                scope_ids = [tokenizer.encode(k, add_special_tokens=False) for k in ("Y","N")]
                assert all(len(ids) == 1 for ids in scope_ids)
                scope_scores = model(**in_scope, position_ids=scope_pos, use_cache=False,
                                     logits_to_keep=1).logits[:, -1, [ids[0] for ids in scope_ids]]
                ops = [list(labels.values())[int(row[:4].argmax())] if int(decision) == 0 else "unsupported"
                       for row, decision in zip(scores, scope_scores.argmax(-1), strict=True)]
            targets = [None] * len(batch)
            active = [i for i, op in enumerate(ops) if op not in {"clarify", "unsupported"}]
            if active:
                inputs = prompts(extraction, [batch[i] for i in active])
                answer = model.generate(**inputs, max_new_tokens=20, do_sample=False,
                                        pad_token_id=tokenizer.pad_token_id)
                strings = tokenizer.batch_decode(answer[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                for i, value in zip(active, strings, strict=True):
                    targets[i] = value.strip()
            for q, op, target in zip(batch, ops, targets, strict=True):
                results.append(dict(question=q, op=op, target=target))
            print(f"Completed {len(results)}/{len(questions)}", flush=True)
    return results
