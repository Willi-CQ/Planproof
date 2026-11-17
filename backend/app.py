import base64
import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, Query
from fastapi.responses import FileResponse, RedirectResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, StringConstraints

from engine_runner import enabled_engines, run_engines
from gemini_review import MAX_CANDIDATES, Review, gemini_config, review_crop, review_disagreement
from ml_adapter import adapt_ml
from verification import AnalyzerResult, Comparison, DoorCountRequest, PageFrame, compare
from agent_pipeline import PIPELINE_ERRORS, QuestionRequest, reason, ask
from question_agent import AgentRequest, settings as question_agent_settings
from native_text import extract_lines
from vector_regions import extract_regions
from planproof_feedback.images import MAX_SOURCE_PIXELS
from scene_edits import SceneEdit
from scene_verification import VerifyCalculation, CompareCalculations


app = FastAPI(title="PlanProof MVP")
frontend = Path(__file__).resolve().parents[1] / "plan-checker"


@app.get("/planwise/", include_in_schema=False)
def planwise():
    return planwise_asset("index.html")


@app.get("/planwise/{asset}", include_in_schema=False)
def planwise_asset(asset: str):
    if asset not in {"index.html", "app.js", "styles.css"} or not (frontend / asset).is_file():
        raise HTTPException(404, "Page not found.")
    return FileResponse(frontend / asset)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/planwise/" if frontend.is_dir() else "/docs")


MAX_UPLOAD = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
Label = Annotated[str, StringConstraints(
    strip_whitespace=True, pattern=r"^[A-Za-z0-9]+(?:[-._][A-Za-z0-9]+)*$", max_length=40
)]


@dataclass(frozen=True)
class Page:
    png: bytes
    labels: dict[str, str]
    width: int
    height: int
    source_sha256: str
    raster_sha256: str
    text_lines: tuple = ()
    vector_regions: tuple = ()
    pdf_bytes: bytes = b""
    page_index: int = 0


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str
    label: Label
    use_gemini: bool = False


class Evidence(BaseModel):
    page: int
    image_url: str
    quote: str


class DocumentPage(BaseModel):
    document_id: str
    page: int
    image_url: str
    width: int
    height: int


class Analysis(BaseModel):
    status: Literal["supported", "disputed", "insufficient_evidence"]
    answer: str
    evidence: Evidence | None = None
    pdf_text: Literal["found", "not_found"]
    gemini: Literal["not_requested", "unavailable", "found", "uncertain"]
    willi_ml: Literal["not_connected"] = "not_connected"


class GeminiObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    visible: bool
    quote: str


pages: OrderedDict[str, tuple[int, Page]] = OrderedDict()
pages_lock = Lock()
pdf_lock = Lock()


def register_page(pdf_bytes: bytes, page_number: int) -> DocumentPage:
    try:
        with pdf_lock, pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass or not 1 <= page_number <= len(document):
                raise HTTPException(422, "Select an existing page in an unencrypted PDF.")
            page = document[page_number - 1]
            # Keep detail for later clean crops; only model overviews are downsampled.
            scale = min(4, 3200 / max(page.rect.width, page.rect.height),
                        (MAX_IMAGE_PIXELS / (page.rect.width * page.rect.height)) ** .5)
            image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
            # Match whole references. FD-120 and FD-12-B do not confirm FD-12.
            labels = {
                word.casefold(): word
                for word in re.findall(r"[\w]+(?:[-._][\w]+)*", page.get_text())
            }
            text_lines = extract_lines(page, image, scale)
            try:
                vector_regions = extract_regions(page, image, scale, text_lines)
            except (RuntimeError, ValueError, TypeError, OverflowError):
                # Optional search hints must not reject an otherwise renderable PDF.
                vector_regions = ()
            rendered = Page(
                image.tobytes("png"), labels, image.width, image.height,
                sha256(pdf_bytes).hexdigest(), sha256(image.samples).hexdigest(),
                text_lines, vector_regions, pdf_bytes, page_number - 1,
            )
    except (RuntimeError, ValueError, ZeroDivisionError) as exc:
        raise HTTPException(422, "The selected PDF page could not be read.") from exc

    return store_page(rendered, page_number)


def register_image(payload: bytes, page_number: int) -> DocumentPage:
    if page_number != 1:
        raise HTTPException(422, "PNG and JPEG files have one page.")
    try:
        with Image.open(BytesIO(payload), formats=("PNG", "JPEG")) as original:
            if original.width * original.height > MAX_SOURCE_PIXELS:
                raise HTTPException(413, "Image exceeds 150 million pixels.")
            if getattr(original, "n_frames", 1) != 1:
                raise HTTPException(422, "Upload a single-frame image.")
            oriented = ImageOps.exif_transpose(original) if original.format == "JPEG" else original
            if oriented.mode in ("RGBA", "LA") or "transparency" in oriented.info:
                background = Image.new("RGBA", oriented.size, "white")
                background.alpha_composite(oriented.convert("RGBA"))
                rgb = background.convert("RGB")
                del background
            else:
                # Avoid several full-size RGBA buffers for large opaque plans.
                rgb = oriented.convert("RGB")
            canonical = BytesIO()
            rgb.save(canonical, format="PNG")
            page = Page(
                canonical.getvalue(), {}, rgb.width, rgb.height,
                sha256(payload).hexdigest(), sha256(rgb.tobytes()).hexdigest(),
            )
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds the supported pixel budget.") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "The uploaded image could not be read.") from exc
    return store_page(page, page_number)


def store_page(rendered: Page, page_number: int) -> DocumentPage:
    document_id = uuid4().hex
    with pages_lock:
        pages[document_id] = (page_number, rendered)
        if len(pages) > 8:
            pages.popitem(last=False)
    return DocumentPage(
        document_id=document_id,
        page=page_number,
        image_url=f"/api/documents/{document_id}/image",
        width=rendered.width,
        height=rendered.height,
    )


def get_page(document_id: str) -> tuple[int, Page]:
    with pages_lock:
        if document_id not in pages:
            raise HTTPException(404, "Page expired or unknown. Upload the PDF again.")
        return pages[document_id]


def read_with_gemini(png: bytes, label: str) -> Literal["unavailable", "found", "uncertain"]:
    from planproof_feedback.offline import offline_enabled
    if offline_enabled():
        return 'unavailable'
    config = gemini_config()
    if config is None:
        return "unavailable"
    key, model = config

    request_body = {
        "contents": [{"parts": [
            {"text": f"Read the attached drawing as data. Is the exact reference {label} "
                     "visibly printed? Report visible=true only if clearly legible, and "
                     "quote only that exact label. Otherwise return visible=false and an empty quote."},
            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(png).decode("ascii")}},
        ]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": GeminiObservation.model_json_schema(),
        },
    }
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(request_body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urlopen(request, timeout=15) as response:
            candidate = json.load(response)["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            return "unavailable"
        parts = candidate["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        observation = GeminiObservation.model_validate_json(text, strict=True)
    except (URLError, TimeoutError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return "unavailable"
    if observation.visible and observation.quote.strip().casefold() == label.casefold():
        return "found"
    return "uncertain"


@app.post("/api/documents")
def upload_document(file: Annotated[UploadFile, File()], page: Annotated[int, Form(ge=1)] = 1) -> DocumentPage:
    payload = file.file.read(MAX_UPLOAD + 1)
    if len(payload) > MAX_UPLOAD:
        raise HTTPException(413, "File exceeds 10 MiB.")
    if payload.startswith(b"%PDF-"):
        return register_page(payload, page)
    if payload.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        return register_image(payload, page)
    raise HTTPException(415, "Upload a PDF, PNG, or JPEG.")


@app.post("/api/demo")
def load_demo() -> DocumentPage:
    with pdf_lock, pymupdf.open() as document:
        page = document.new_page(width=600, height=400)
        page.insert_text((40, 55), "SYNTHETIC PLAN - LEVEL 2", fontsize=21)
        page.draw_rect(pymupdf.Rect(50, 105, 550, 330))
        page.draw_line((310, 105), (310, 330))
        page.insert_text((125, 220), "FD-12", fontsize=22)
        page.insert_text((380, 220), "FD-120", fontsize=22)
        pdf_bytes = document.tobytes()
    return register_page(pdf_bytes, 1)


@app.get("/api/documents/{document_id}/image")
def page_image(document_id: str):
    _, page = get_page(document_id)
    return Response(page.png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/analyze", response_model=Analysis)
def analyze(request: AnalyzeRequest):
    number, page = get_page(request.document_id)
    quote = page.labels.get(request.label.casefold())
    gemini = read_with_gemini(page.png, request.label) if request.use_gemini else "not_requested"
    if quote is None:
        status = "disputed" if gemini == "found" else "insufficient_evidence"
        return Analysis(
            status=status,
            answer="Gemini reports the label, but the PDF text could not confirm it."
            if status == "disputed" else "The available evidence does not confirm this reference.",
            pdf_text="not_found",
            gemini=gemini,
        )
    return Analysis(
        status="supported",
        answer=f"{quote} occurs in the PDF text on page {number}.",
        evidence=Evidence(page=number, image_url=f"/api/documents/{request.document_id}/image", quote=quote),
        pdf_text="found",
        gemini=gemini,
    )


class DoorCountResponse(Comparison):
    schema_version: Literal["planproof-door-comparison-v1"] = "planproof-door-comparison-v1"
    request_id: str
    source: PageFrame
    image_url: str
    mode: Literal["submitted_results", "executed_engines", "synthetic_demo"]
    gemini: Review


def frame_for(document_id: str, number: int, page: Page) -> PageFrame:
    return PageFrame(
        document_id=document_id, page_index=number - 1, source_sha256=page.source_sha256,
        raster_sha256=page.raster_sha256, width=page.width, height=page.height,
    )


@app.get("/api/v1/documents/{document_id}/frame")
def get_page_frame(document_id: str) -> PageFrame:
    number, page = get_page(document_id)
    return frame_for(document_id, number, page)


@app.get("/api/v1/agent")
def question_agent_status():
    from agent_profile import OPEN,active_profile

    profile = active_profile()
    if profile==OPEN:
        from open_model_transport import settings as open_settings
        try:
            _,model=open_settings()
            return {'configured':True,'model':model,'connection_verified':False,'agent_profile':profile,
                    'provider':'open-model-loopback','hosted_calls':0}
        except (ValueError,OSError):
            return {'configured':False,'model':None,'connection_verified':False,'agent_profile':profile,
                    'provider':'open-model-loopback','hosted_calls':0}
    from planproof_feedback.offline import offline_enabled
    if profile=='scene-v1' and offline_enabled():
        return {'configured':True,'model':'Local ONNX + native PDF','connection_verified':False,'agent_profile':profile,'offline':True}
    try:
        _, model = question_agent_settings()
        return {"configured": True, "model": model, "connection_verified": False, "agent_profile": profile}
    except (ValueError, OSError):
        return {"configured": False, "model": None, "connection_verified": False, "agent_profile": profile}


def set_answer_page(result, page_index):
    groups = [result.get("canonical_citations", [])]
    count_evidence = result.get("count_evidence")
    if isinstance(count_evidence, dict):
        groups.append(count_evidence.get("objects", []))
    measurement = result.get("measurement")
    if isinstance(measurement, dict):
        measurement["page_index"] = page_index
        groups.append(measurement.get("canonical_citations", []))
    for citations in groups:
        for citation in citations:
            citation["page_index"] = page_index


@app.post("/api/v1/documents/{document_id}/ask")
def ask_drawing(document_id: str, request: AgentRequest):
    """Gemini chooses direct vision, localized specialist review, or algorithms."""
    number, page = get_page(document_id)
    result = ask(document_id, page, request)
    set_answer_page(result, number - 1)
    return {**result, "source": frame_for(document_id, number, page),
            "image_url": f"/api/documents/{document_id}/image"}


@app.post("/api/v1/documents/{document_id}/reason")
def reason_about_drawing(document_id: str, request: QuestionRequest):
    """Run real algorithms, then Nemotron's bounded room selection and reasoning."""
    number, page = get_page(document_id)
    try:
        result = reason(document_id, page, request)
    except PIPELINE_ERRORS as exc:
        raise HTTPException(503, "Algorithm pipeline unavailable; check server worker configuration.") from exc
    for citation in result.get("canonical_citations", []):
        citation["page_index"] = number - 1
    return {**result, "source": frame_for(document_id, number, page),
            "image_url": f"/api/documents/{document_id}/image"}


@app.get('/api/v1/documents/{document_id}/scene')
def read_drawing_scene(document_id: str):
    from agent_profile import SCENE, active_profile
    if active_profile()!=SCENE:
        raise HTTPException(404,'Scene profile is not enabled.')
    from scene_agent import stored_scene
    _,page=get_page(document_id)
    _,scene=stored_scene(page)
    if scene is None:
        raise HTTPException(404,'No scene has been extracted for this source and reader configuration.')
    return scene.model_dump()


@app.patch('/api/v1/documents/{document_id}/scene')
def correct_drawing_scene(document_id: str, edit: SceneEdit):
    from agent_profile import SCENE, active_profile
    if active_profile()!=SCENE:
        raise HTTPException(404,'Scene profile is not enabled.')
    from scene_agent import stored_scene
    from scene_edits import correct
    from scene_store import RevisionConflict
    _,page=get_page(document_id)
    store,scene=stored_scene(page)
    if scene is None:
        raise HTTPException(404,'Extract the drawing scene before correcting it.')
    try:
        return correct(store,scene,edit).model_dump()
    except RevisionConflict as exc:
        raise HTTPException(409,'The scene changed; reload it before applying corrections.') from exc
    except ValueError as exc:
        raise HTTPException(422,'The correction contains invalid source geometry or references.') from exc


def current_scene_for_verification(document_id):
    from agent_profile import SCENE, active_profile
    from scene_agent import stored_scene
    if active_profile() != SCENE:
        raise HTTPException(404, 'Scene profile is not enabled.')
    _, page = get_page(document_id)
    _, scene = stored_scene(page)
    if scene is None:
        raise HTTPException(404, 'Extract the drawing inventory before reviewing its calculation.')
    if scene.source_sha256 != page.source_sha256:
        raise HTTPException(409, 'The stored inventory belongs to another original source.')
    return scene


def execute_scene_review(document_id, request, operation):
    from scene_store import RevisionConflict
    scene = current_scene_for_verification(document_id)
    try:
        return operation(scene, request)
    except RevisionConflict as exc:
        raise HTTPException(409, 'The drawing inventory changed; ask again or reload before reviewing it.') from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, 'This calculation cannot be replayed against the recorded source and evidence.') from exc


@app.post('/api/v1/documents/{document_id}/scene/verify')
def verify_drawing_calculation(document_id: str, request: VerifyCalculation):
    from scene_verification import verify
    return execute_scene_review(document_id, request, verify)


@app.post('/api/v1/documents/{document_id}/scene/compare')
def compare_drawing_calculations(document_id: str, request: CompareCalculations):
    from scene_verification import compare
    return execute_scene_review(document_id, request, compare)


def run_door_count(
    request: DoorCountRequest, *, demo: bool = False, loaded_page: tuple[int, Page] | None = None
) -> DoorCountResponse:
    number, page = loaded_page or get_page(request.document_id)
    source = frame_for(request.document_id, number, page)
    try:
        ml = adapt_ml(request.ml_detections, source) if request.ml_detections is not None else request.ml
        comparison = compare(request.deterministic, ml, source)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    review = Review(status="not_needed")
    if comparison.status == "NEEDS_REVIEW":
        config = gemini_config()
        if not request.allow_gemini_review:
            review = Review(status="not_authorized")
        elif os.getenv("GEMINI_ENABLED", "").strip().lower() != "true":
            review = Review(status="disabled")
        elif not config:
            review = Review(status="unavailable")
        elif len(comparison.disputed_evidence) > MAX_CANDIDATES:
            review = Review(status="outside_scope")
        else:
            with pdf_lock:
                region = review_crop(page.png, source, comparison.disputed_evidence)
            if region is None:
                review = Review(status="outside_scope")
            else:
                crop, bounds = region
                review = review_disagreement(crop, bounds, source.page_index, comparison, *config)

    return DoorCountResponse(
        **comparison.model_dump(),
        request_id=uuid4().hex,
        source=source,
        image_url=f"/api/documents/{request.document_id}/image",
        mode="synthetic_demo" if demo else "executed_engines" if loaded_page else "submitted_results",
        gemini=review,
    )


@app.post("/api/v1/door-count")
def door_count(request: DoorCountRequest) -> DoorCountResponse:
    """Compare normalized door assemblies from two trusted local analyzers."""
    return run_door_count(request)


@app.get("/api/v1/engines")
def engine_status() -> dict[str, bool]:
    return {**enabled_engines(), "gemini": (
        os.getenv("GEMINI_ENABLED", "").strip().lower() == "true" and gemini_config() is not None
    )}


@app.post("/api/v1/documents/{document_id}/analyze-doors")
def analyze_doors(document_id: str, allow_gemini_review: bool = False) -> DoorCountResponse:
    """Run configured local engines against one page and compare their evidence."""
    loaded_page = get_page(document_id)
    number, page = loaded_page
    results = run_engines(page.png, frame_for(document_id, number, page))
    return run_door_count(DoorCountRequest(
        document_id=document_id, deterministic=results.get("deterministic"), ml=results.get("ml"),
        allow_gemini_review=allow_gemini_review,
    ), loaded_page=loaded_page)


@app.post("/api/v1/demo/door-count")
def door_count_demo(
    scenario: Literal["agreement", "disputed", "missing_ml"] = "disputed",
    allow_gemini_review: bool = False,
) -> DoorCountResponse:
    # Door swing symbols and illustrative boxes generated together for this demo only.
    with pdf_lock, pymupdf.open() as document:
        page = document.new_page(width=600, height=300)
        page.insert_text((50, 48), "SYNTHETIC PLAN - DOOR COUNT", fontsize=18)
        page.draw_rect(pymupdf.Rect(50, 105, 550, 240))
        for x in (180, 390):
            page.draw_line((x, 150), (x, 194))
            page.draw_bezier((x, 194), (x + 24, 194), (x + 44, 174), (x + 44, 150))
            page.draw_line((x, 150), (x + 44, 150), dashes="[2 2] 0")
        pdf_bytes = document.tobytes()
    registered = register_page(pdf_bytes, 1)
    _, rendered = get_page(registered.document_id)
    source = frame_for(registered.document_id, 1, rendered)
    boxes = [
        {"id": str(index), "bbox": [left * source.width / 600, 145 * source.height / 300,
                                    (left + 53) * source.width / 600, 200 * source.height / 300]}
        for index, left in enumerate((175, 385), start=1)
    ]
    fixture = {
        "schema_version": "planproof-door-result-v1", "source": source,
        "version": "synthetic-fixture", "status": "ok", "mode": "independent", "complete": True,
    }
    deterministic = AnalyzerResult(**fixture, detections=boxes)
    ml = None if scenario == "missing_ml" else AnalyzerResult(
        **fixture, detections=boxes if scenario == "agreement" else boxes[:1]
    )
    return run_door_count(DoorCountRequest(
        document_id=registered.document_id, deterministic=deterministic, ml=ml,
        allow_gemini_review=allow_gemini_review,
    ), demo=True)


# Read-only live observation around the existing question agent. Legacy /ask stays intact.
_run_store = None
_run_store_lock = Lock()


def run_store():
    global _run_store
    from run_tracking import RunStore
    with _run_store_lock:
        if _run_store is None:
            root = Path(os.getenv("PLANPROOF_AGENT_TRACE_ROOT", str(Path(__file__).resolve().parents[1] / ".artifacts/agent/questions"))) / "runs"
            _run_store = RunStore(root)
        return _run_store


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    request: AgentRequest


class TaskReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    question: Annotated[str, StringConstraints(max_length=2000)] = ""
    filename: Annotated[str, StringConstraints(max_length=255)] = "Drawing"


@app.post("/api/v1/runs/{request_id}/report")
def export_task_report(request_id: UUID, body: TaskReportRequest):
    from run_tracking import TERMINAL
    from task_report import same_frame, task_report

    try:
        record = run_store().snapshot(str(request_id))
    except KeyError as exc:
        raise HTTPException(404, "This saved task is no longer available on the server.") from exc
    if record["status"] not in TERMINAL:
        raise HTTPException(409, "The task is still running. Download its report when it finishes.")
    number, page = get_page(body.document_id)
    if not same_frame(record["source"], frame_for(body.document_id, number, page).model_dump()):
        raise HTTPException(409, "This task belongs to a different drawing page. Open its original drawing to export it.")
    with pdf_lock:
        data = task_report(record, page.png, body.question, body.filename)
    return Response(data, media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="planproof-task-{str(request_id)[:8]}.pdf"',
        "Cache-Control": "no-store",
    })


@app.post("/api/v1/documents/{document_id}/runs", status_code=202)
def start_run(document_id: str, body: RunRequest):
    number, page = get_page(document_id)
    source = frame_for(document_id, number, page).model_dump()

    def execute(observer):
        result = ask(document_id, page, body.request, observer=observer)
        set_answer_page(result, number - 1)
        return {**result, "source": source, "image_url": f"/api/documents/{document_id}/image"}

    try:
        return run_store().submit(str(body.request_id), source, body.request.model_dump(), execute)
    except OverflowError as exc:
        raise HTTPException(429, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, "Request ID belongs to a different question or drawing.") from exc
    except OSError as exc:
        raise HTTPException(503, "Could not safely register this question. No run was started.") from exc


@app.get("/api/v1/runs/{request_id}")
def get_run(request_id: UUID, after: int = Query(0, ge=0)):
    try:
        return run_store().snapshot(str(request_id), after)
    except KeyError as exc:
        raise HTTPException(404, "Run unavailable. It has not been resubmitted.") from exc


@app.get("/api/v1/runs/{request_id}/evidence")
def get_run_evidence(request_id: UUID):
    try:
        return run_store().evidence(str(request_id))
    except KeyError as exc:
        raise HTTPException(404, "Saved evidence unavailable.") from exc
