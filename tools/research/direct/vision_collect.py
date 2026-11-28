"""Bind a joint model output to its sheet and retain both raw and validated reports."""
import hashlib
import json
from pathlib import Path

from vision_prepare import OUT, PILOT, PROJECT
from visual_evidence import validate_response
from drawing_grounding import archived_searches, assess_run


def main(source, destination=None, *, junction=None, previous=None, room_pixels=False):
    raw=source.read_bytes()
    report=json.loads(raw)
    questions_path=PILOT/"questions.json"
    sheets_path=PILOT/"sheets.json"
    packet=hashlib.sha256(sheets_path.read_bytes()+questions_path.read_bytes()).hexdigest()
    expected=json.loads(questions_path.read_bytes())["questions"]
    sheets={s["id"]:s for s in json.loads(sheets_path.read_bytes())}
    assert report["packet_sha256"]==packet
    assert report["evidence_contract"] in {"joint-visual-sources-v1","joint-visual-sources-v2"}
    with_observations = report["evidence_contract"] == "joint-visual-sources-v2"
    destination = destination or (OUT / "with-observations" if with_observations else OUT)
    assert report["model_coordinate_frame"]=="full_sheet_xyxy_0_1000"
    assert report["base_revision"]=="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert report["adapter_sha256"]=="0f17a4c6a25314ac6aa23243f1232d1801162fa2a3b7854d0935a47f70144434"
    assert len(report["rows"])==len(expected)==40
    budget=report["max_input_image_pixels"]
    assert budget in (1048576,2097152)
    supplied_sizes={}
    for sheet in sheets.values():
        with (PROJECT/sheet["path"]).open("rb") as image:
            assert hashlib.file_digest(image,"sha256").hexdigest()==sheet["sha256"]
        width,height=sheet["width"],sheet["height"]
        factor=min(1,(budget/(width*height))**.5)
        supplied_sizes[sheet["id"]]=[round(width*factor),round(height*factor)]
    counts={}
    for actual,ref in zip(report["rows"],expected,strict=True):
        assert all(actual[k]==ref[k] for k in ("id","sheet_id","question","context","lang"))
        sheet=sheets[actual["sheet_id"]]
        assert sheet["sha256"]==actual["sheet_sha256"]
        assert actual["original_size"]==[sheet["width"],sheet["height"]]
        response=actual["response"]
        assert isinstance(response["answer"],str)
        if response["status"]!="error":
            assert response["token_ids"] and response["image_grid_thw"] and response["input_tokens"]>0
            assert isinstance(response["raw_decoded"],str)
            assert response["image_supplied_px"]==supplied_sizes[sheet["id"]]
        checked=validate_response(response,sheet_sha256=sheet["sha256"],
                                  original_size=actual["original_size"],question=actual["question"],
                                  require_observation=with_observations)
        actual["response"]=checked
        state=checked["evidence_state"]
        counts[state]=counts.get(state,0)+1
    source_hash=hashlib.sha256(raw).hexdigest()
    rows = {row["id"]:row for row in report["rows"]}
    captures = archived_searches(packet, source_hash)
    if previous:
        prior = json.loads(previous.read_bytes())
        if prior.get("raw_report_sha256")!=source_hash or prior.get("packet_sha256")!=packet:
            raise ValueError("The previous review belongs to another raw inference run")
        for row in prior["rows"]:
            current = rows[row["id"]]
            if row["sheet_sha256"]!=current["sheet_sha256"]:
                raise ValueError("The previous review refers to another drawing")
            current["grounding"] = row["grounding"]
    model = None
    if junction:
        from junction_room_ml import JunctionRoomML
        model = JunctionRoomML.from_workspace(PROJECT,None if junction=="auto" else Path(junction))
    inventories = {} if model else None
    checks = assess_run(expected, rows, list(sheets.values()), PROJECT, captures,
                        reuse=previous is not None,replay=False,junction_model=model,
                        room_pixels=room_pixels,inventories=inventories)
    for qid, checked in checks.items():
        rows[qid]["grounding"] = checked
    report["raw_report_sha256"]=source_hash
    report["source_provenance"]="joint_answer_and_claim_boxes"
    if inventories is not None:
        report["room_inventories"] = inventories
    destination.mkdir(exist_ok=True,parents=True)
    raw_copy=destination/"vision-raw.json"
    if raw_copy.exists():
        if raw_copy.read_bytes()!=raw:
            raise ValueError("This run already contains a different immutable raw report")
    else:
        raw_tmp=raw_copy.with_suffix(".pending")
        raw_tmp.write_bytes(raw)
        raw_tmp.replace(raw_copy)
    tmp=destination/"vision.validated.tmp"
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(destination/"vision.json")
    print(json.dumps({"raw_sha256":source_hash,"counts":counts},ensure_ascii=True))


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--junction-model", metavar="auto|CHECKPOINT", help="Add the original Junction room model")
    cli.add_argument("--native-rooms",action="store_true",help="Read room walls at native resolution independently of Junction")
    cli.add_argument("--previous-review", type=Path, help="Reuse the text and answer checks of the same immutable run")
    args = cli.parse_args()
    main(args.source,args.out,junction=args.junction_model,previous=args.previous_review,room_pixels=args.native_rooms)
