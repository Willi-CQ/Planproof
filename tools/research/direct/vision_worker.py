"""Generate an answer and its visual citations jointly on each full public sheet."""
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path("/kaggle/input")
RESULT = Path("/kaggle/working/vision.json")
BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ADAPTER_SHA = "0f17a4c6a25314ac6aa23243f1232d1801162fa2a3b7854d0935a47f70144434"
CPU_FALLBACK = os.environ.get("PLANPROOF_REMOTE_CPU")=="1"
DEVICE = "cpu" if CPU_FALLBACK else "cuda:0"
MAX_PIXELS = 1048576 if CPU_FALLBACK else 2097152
MAX_NEW = 480 if CPU_FALLBACK else 640
MAX_SECONDS = 240 if CPU_FALLBACK else 80
SYSTEM = """Read the full architectural drawing. Answer the user's question in their language using one compact JSON object. Every factual claim needs its own visual sources on this sheet.
Use exactly these keys and types:
{"status":"answered","answer":"<short answer>","claims":[{"claim":"<same words as in answer>","observation":"<visible detail that supports the claim>","kind":"location","sources":[{"label":"<what you see>","role":"target","box":[x1,y1,x2,y2]}]}]}
box is your estimated tight rectangle on the entire image, using INTEGER coordinates 0..1000. Origin is top left. x increases to the right, y down; x1<x2 and y1<y2. Look at the image to choose coordinates. Never copy a placeholder. Numbered marks will be drawn exactly where you indicate.
For answered, write one short factual clause per claim. The answer is those exact clauses joined by a space. kind is location, count, relation, measure, area, attribute, compare, or calculate. Each source has label, role and box. role is target, item, dimension, scale, value or candidate.
For a location cite the room boundary or object. For a count include integer count on the claim and cite a separate item box for EACH object counted. For a relation or comparison mark both targets; show a relevant door/passage for a connection. For measure/area mark the target AND the printed dimension/value or applicable scale. For calculations cite the target and the visible operands. Cite the user's provided rate as given, without inventing a mark for it. For an attribute mark the object and the visible evidence of the attribute.
In observation, describe the visible feature linking the cited places to the answer in one sentence in the user's language. For a door describe the opening in the shared wall if visible. For a quantity write the operands, units and calculation or describe the distinct counted objects. Retain printed names. If a necessary detail is unreadable, say which one. Use ft and in for dimensions in JSON strings.
If several objects are plausible use status clarify, ask a concise question and cite the visible alternatives as candidate sources. If evidence is missing use status unavailable and explain what is missing; claims may be empty. Output JSON only. Never fill the sheet with a generic source box."""


def one(pattern):
    result, = ROOT.glob(pattern)
    return result


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def flush(report):
    tmp = RESULT.with_suffix(".pending")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(RESULT)


def load_model():
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    base = one("**/free-agent-models/vision/model-receipt.json")
    receipt = json.loads(base.read_bytes())
    assert receipt["model_id"]=="Qwen/Qwen3.5-4B" and receipt["revision"]==BASE_REVISION
    folder = base.parent
    for name in ("config.json","chat_template.jinja","tokenizer.json","preprocessor_config.json","model.safetensors.index.json"):
        assert sha(folder/name)==receipt["files"][name], name
    adapter = one("**/external-vision-results/adapter/adapter_model.safetensors")
    assert sha(adapter)==ADAPTER_SHA
    config = json.loads(adapter.with_name("adapter_config.json").read_bytes())
    assert config["bias"]=="none" and not config.get("use_dora") and not config.get("use_rslora")
    processor = AutoProcessor.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    dtype=torch.float16
    if CPU_FALLBACK:
        capabilities=Path("/proc/cpuinfo").read_text().lower()
        dtype=torch.bfloat16 if "avx512_bf16" in capabilities or "amx_bf16" in capabilities else torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(folder,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,dtype=dtype,attn_implementation="sdpa").to(DEVICE).eval()
    state = load_file(str(adapter))
    scale = config["lora_alpha"]/config["r"]
    merged = set()
    with torch.inference_mode():
        for name,tensor in state.items():
            if name.endswith(".lora_A.weight"):
                prefix = name.removesuffix(".lora_A.weight")
                pair = prefix+".lora_B.weight"
                layer = model.get_submodule(prefix.removeprefix("base_model.model."))
                # Sum in FP32, then cast back to the base decoder dtype.
                layer.weight.copy_(torch.addmm(layer.weight.float(),state[pair].to(DEVICE).float(),
                                                tensor.to(DEVICE).float(),alpha=scale))
                merged.update((name,pair))
    assert merged==set(state) and len(merged)==496
    return model,processor,len(merged)


def selected_crop(original, context, sheet_sha256):
    if not context or "selection_point_px" not in context:
        return None
    w, h = original.size
    p = context["selection_point_px"]
    if (context.get("sheet_sha256") != sheet_sha256 or context.get("original_size") != [w,h]
            or not isinstance(p,list) or len(p)!=2 or any(type(v) is not int for v in p)
            or not (0 <= p[0] < w and 0 <= p[1] < h)):
        raise ValueError("Selection does not belong to this original drawing")
    x,y = p
    box = [max(0,x-384),max(0,y-384),min(w,x+385),min(h,y+385)]
    convert = lambda v,n: round(1000*v/n)
    coords = [convert(v,[w,h][i%2]) for i,v in enumerate(box)]
    note = (f"User selected the point ({convert(x,w)}, {convert(y,h)}) on the full 0..1000 sheet. "
            f"The second image is the original detail from full-sheet box {coords}. "
            "Give every source box in the full-sheet frame of the first image.")
    return original.crop(box).convert("RGB"), note


def predict(model,processor,row,image,feedback=None,detail=None):
    import torch

    tokenizer = processor.tokenizer
    text = row["question"]
    contents = [{"type":"image","image":image}]
    if row["context"] is not None:
        contents.append({"type":"text","text":"Previously selected: "+row["context"]["selection_text"]})
    if detail:
        contents.extend([{"type":"image","image":detail[0]},{"type":"text","text":detail[1]}])
    contents.append({"type":"text","text":text})
    if feedback:
        contents.append({"type":"text","text":"Response format reminder: "+feedback})
    messages=[{"role":"system","content":[{"type":"text","text":SYSTEM}]},{"role":"user","content":contents}]
    batch=processor.apply_chat_template(messages,tokenize=True,enable_thinking=False,add_generation_prompt=True,
                                        return_tensors="pt",return_dict=True)
    grid=batch["image_grid_thw"].tolist()
    batch={k:v.to(DEVICE) for k,v in batch.items()}
    count=batch["input_ids"].shape[1]
    t=time.monotonic()
    amp_dtype=torch.bfloat16 if CPU_FALLBACK else torch.float16
    with torch.inference_mode(), torch.autocast("cpu" if CPU_FALLBACK else "cuda",dtype=amp_dtype,
                                               enabled=not CPU_FALLBACK or model.dtype==torch.bfloat16):
        generated=model.generate(**batch,do_sample=False,max_new_tokens=MAX_NEW,max_time=MAX_SECONDS,use_cache=True,
            eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    tokens=generated[0,count:].tolist()
    elapsed=time.monotonic()-t
    ended=bool(tokens) and tokens[-1]==tokenizer.eos_token_id
    answer=tokenizer.decode(tokens,skip_special_tokens=True)
    reason="eos" if ended else ("token_limit" if len(tokens)>=MAX_NEW else "time_limit_or_other_stop")
    return {"status":"generated" if ended and answer.strip() else "truncated" if answer.strip() else "empty",
            "answer":answer,"raw_decoded":tokenizer.decode(tokens,skip_special_tokens=False),
            "token_ids":tokens,"stop_reason":reason,"seconds":round(elapsed,3),
            "input_tokens":count,"image_grid_thw":grid,"image_supplied_px":list(image.size)}


def decoded_answer(response):
    def reject_duplicates(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate field")
        return dict(pairs)

    try:
        return json.loads(response["answer"],object_pairs_hook=reject_duplicates)
    except ValueError:
        return None


def format_issue(response):
    """Retry a broken envelope once; semantic validation runs again at collection."""
    if response["stop_reason"] != "eos":
        return "Use one short complete JSON object. Abbreviate wording while retaining all required boxes."
    obj=decoded_answer(response)
    if obj is None:
        return "Return one valid JSON object. Write claims only once. Use ft and in for dimensions."
    if not isinstance(obj,dict) or obj.get("status") not in ("answered","clarify","unavailable"):
        return "Use the exact top-level keys status, answer, claims."
    claims=obj.get("claims")
    if not isinstance(obj.get("answer"),str) or not obj["answer"].strip() or not isinstance(claims,list):
        return "answer must be nonempty text and claims must be a JSON array."
    if obj["status"]=="answered" and not claims:
        return "For answered, each factual clause must have a claim and its own visible source box."
    for claim in claims:
        if not isinstance(claim,dict) or not isinstance(claim.get("sources"),list) or not claim["sources"]:
            return "Use claim, kind and a nonempty sources array for every claim."
        if not isinstance(claim.get("observation"),str) or not claim["observation"].strip():
            return "Add an observation to each claim describing what can be seen inside its cited boxes."
        for source in claim["sources"]:
            box=source.get("box") if isinstance(source,dict) else None
            if not (isinstance(box,list) and len(box)==4 and all(type(x) is int and 0<=x<=1000 for x in box)
                    and box[0]<box[2] and box[1]<box[3]):
                return "Every source needs a tight box of four ordered integers on the full 0..1000 frame."
    return None


def generate_with_sources(model,processor,row,image,detail=None):
    first = predict(model,processor,row,image,detail=detail)
    issue = format_issue(first)
    if not issue:
        return first
    original = decoded_answer(first) if first["stop_reason"] == "eos" else None
    answer = original.get("answer") if isinstance(original,dict) else None
    preserve_answer = isinstance(answer,str) and bool(answer.strip())
    if preserve_answer:
        issue += " Keep this short answer verbatim: " + json.dumps(answer,ensure_ascii=False)
    try:
        retry = predict(model,processor,row,image,feedback=issue,detail=detail)
    except Exception as exc:
        return {**first,"retry_instruction":issue,"retry_error":str(exc)}
    candidate = decoded_answer(retry)
    if preserve_answer and (format_issue(retry) or candidate.get("answer") != answer
                            or candidate.get("status") != original.get("status")):
        return {**first,"retry_instruction":issue,"retry_attempt":retry}
    return {**retry,"retry_instruction":issue,"first_attempt":first}


def get_inputs():
    # Kaggle can expose the dataset ZIP verbatim or auto-extract it.
    files=list(ROOT.glob("**/planproof-direct-public-inputs-20261124/**/input.json"))
    if files:
        manifest,=files
        return json.loads(manifest.read_bytes()),lambda name: (manifest.parent/name).read_bytes()
    archive=zipfile.ZipFile(one("**/planproof-direct-public-inputs-20261124/**/direct-public.zip"))
    return json.loads(archive.read("input.json")),archive.read


def main(follow_up=None, drawing=None, out=None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    from PIL import Image

    print("Starting",torch.__version__,transformers.__version__,flush=True)
    if CPU_FALLBACK:
        torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    elif not torch.cuda.is_available():
        raise RuntimeError("Free remote accelerator unavailable")
    if follow_up:
        row = json.loads(follow_up.read_bytes())
        raw = drawing.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as original:
            detail = selected_crop(original,row.get("context"),sha)
            if not detail:
                raise ValueError("The follow-up requires a point selected on the original drawing")
            w,h = original.size
            scale=min(1,(MAX_PIXELS/(w*h))**.5)
            overview=original.convert("RGB").resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS)
        model,processor,_=load_model()
        response=generate_with_sources(model,processor,row,overview,detail=detail)
        record = {k:row[k] for k in ("id","sheet_id","lang","question","context")}
        record.update(sheet_sha256=sha,original_size=[w,h],response=response)
        out.write_text(json.dumps(record,ensure_ascii=False),encoding="utf-8")
        return
    payload,read_image=get_inputs()
    cases=payload["questions"]
    assert len(cases)==40 and len({r["id"] for r in cases})==40
    model,processor,merged=load_model()
    report={"system_id":"planproof-qwen3.5-4b-external-vision-lora-visual-sources-v2",
        "label":"PlanProof Vision · Qwen3.5-4B mit Bildquellen",
        "evidence_contract":"joint-visual-sources-v2","model_coordinate_frame":"full_sheet_xyxy_0_1000",
        "packet_sha256":payload["packet_sha256"],"base_revision":BASE_REVISION,"adapter_sha256":ADAPTER_SHA,
        "adapter_tensors":merged,"system_prompt":SYSTEM,"max_input_image_pixels":MAX_PIXELS,
        "max_new_tokens":MAX_NEW,"case_generation_seconds":MAX_SECONDS,"device":DEVICE,
        "gpu":None if CPU_FALLBACK else torch.cuda.get_device_name(0),"model_dtype":str(model.dtype),
        "transformers":transformers.__version__,"torch":torch.__version__,"python":sys.version,
        "selection_context":"text supplied in original packet","rows":[]}
    sheets={s["id"]:s for s in payload["sheets"]}
    for row in cases:
        sheet=sheets[row["sheet_id"]]
        raw=read_image(sheet["file"])
        assert hashlib.sha256(raw).hexdigest()==sheet["sha256"]
        with Image.open(io.BytesIO(raw)) as orig:
            original_size=list(orig.size)
            factor=min(1,(MAX_PIXELS/(orig.width*orig.height))**.5)
            image=orig.convert("RGB").resize((round(orig.width*factor),round(orig.height*factor)),Image.Resampling.LANCZOS)
            detail=selected_crop(orig,row.get("context"),sheet["sha256"])
        try:
            response=generate_with_sources(model,processor,row,image,detail=detail)
        except Exception as exc:
            response={"status":"error","answer":"","stop_reason":"runtime_error","error":str(exc)}
            gc.collect()
            torch.cuda.empty_cache()
        report["rows"].append({**row,"sheet_sha256":sheet["sha256"],"original_size":original_size,"response":response})
        flush(report)
        print(row["id"],response["status"],response.get("stop_reason"),flush=True)
        if len(report["rows"])==1 and response["status"]=="error":
            raise RuntimeError("First model invocation failed: "+response["error"])


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--follow-up",type=Path)
    cli.add_argument("--drawing",type=Path)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    if any((args.follow_up,args.drawing,args.out)) and not all((args.follow_up,args.drawing,args.out)):
        cli.error("A single follow-up requires --follow-up, --drawing and --out")
    main(args.follow_up,args.drawing,args.out)
