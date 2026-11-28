"""Prepare the private direct-review input and inference source, excluding review labels."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PILOT = HERE.parent
OUT = PROJECT / ".artifacts/evidence-review-20261124"
DATASET = "wishley12345/planproof-direct-public-inputs-20261124"
KERNEL = "wishley12345/planproof-visual-evidence-observations-v2"


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    input_dir = OUT / "vision-input"
    cpu = sys.argv[1:]==["--cpu"]
    assert not sys.argv[1:] or cpu
    job_dir = OUT / "with-observations" / ("vision-cpu-job" if cpu else "vision-job")
    for directory in (input_dir, job_dir):
        directory.mkdir(parents=True, exist_ok=True)
    assert not {p.name for p in input_dir.iterdir()} - {"direct-public.zip","dataset-metadata.json"}
    assert not {p.name for p in job_dir.iterdir()} - {"job.py","kernel-metadata.json"}
    sheets_file = PILOT/"sheets.json"
    questions_file = PILOT/"questions.json"
    packet = hashlib.sha256(sheets_file.read_bytes()+questions_file.read_bytes()).hexdigest()
    assert packet == "dbda8ae81f1b534e10cdacf777dffaee9aec6daefbebb5862e3ea88d5852a808"
    questions = [{key:r[key] for key in ("id","sheet_id","lang","question","context")}
                 for r in json.loads(questions_file.read_bytes())["questions"]]
    sheets = json.loads(sheets_file.read_bytes())
    assert len(questions)==40 and len(sheets)==8
    rows = []
    with zipfile.ZipFile(input_dir/"direct-public.zip","w",zipfile.ZIP_STORED) as archive:
        for sheet in sheets:
            image = (PROJECT/sheet["path"]).read_bytes()
            assert hashlib.sha256(image).hexdigest() == sheet["sha256"]
            filename = sheet["id"]+".jpg"
            rows.append({"id":sheet["id"],"file":filename,"sha256":sheet["sha256"]})
            archive.writestr(filename,image)
        archive.writestr("input.json",json.dumps({"packet_sha256":packet,"sheets":rows,"questions":questions},ensure_ascii=False))
    write_json(input_dir/"dataset-metadata.json",{"id":DATASET,"title":"PlanProof Direct Public Inputs 20261124",
            "licenses":[{"name":"other"}],"description":"Eight public Library of Congress HABS/HAER review images and 40 PlanProof questions. Private inference input."})
    shutil.copyfile(HERE/"vision_worker.py",job_dir/"job.py")
    if cpu:
        worker=(job_dir/"job.py").read_text(encoding="utf-8")
        (job_dir/"job.py").write_text('import os\nos.environ["PLANPROOF_REMOTE_CPU"]="1"\n'+worker,encoding="utf-8")
    write_json(job_dir/"kernel-metadata.json",{"id":KERNEL.replace("evidence-","evidence-cpu-") if cpu else KERNEL,
        "title":"PlanProof Visual Evidence CPU Observations V2" if cpu else "PlanProof Visual Evidence Observations V2",
        "code_file":"job.py","language":"python","kernel_type":"script","is_private":True,
        "enable_gpu":not cpu,"enable_internet":False,"dataset_sources":[DATASET],"competition_sources":[],
        "kernel_sources":["wishley12345/planproof-free-agent-models-20261117","wishley12345/planproof-external-vision-20261118"]})


if __name__=="__main__":
    main()
