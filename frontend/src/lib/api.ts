// Only the existing Python agent; no credentials, alternate agent or automatic retries.
import type { SourceFrame } from "./runs";
export interface Drawing {
  page_count?: number;
  original_url?: string;
  source?: SourceFrame;
  document_id: string;
  page: number;
  image_url: string;
  width: number;
  height: number;
}
export interface Citation {
  polygon?: number[][];
  point?: number[];
  line?: number[][];
  source_index?: number;
  canonical_bbox: number[];
  page_index: number;
  image_id?: string;
}
export interface AgentResult {
  status: string;
  reader_reason?: string;
  reader_input?: {representation: "original" | "page" | "image"; sha256: string; page: number;
    width: number; height: number; coordinates: string};
  agent_profile?: string;
  scene?: { key: string; revision: number; cached?: boolean };
  computation?: SceneCalculation;
  answer?: {
    status: string;
    answer: number | string | null;
    unit?: string | null;
    explanation: string;
    clarification_question?: string | null;
    coverage: string;
    uncertainties: string[];
    briefing?: { section: "answer" | "basis" | "limitation"; text: string; citations: number[] }[];
    citation_details?: { citation: number; kind: "text" | "detection" | "measurement"; label: string }[];
  } | null;
  source?: { width: number; height: number; page_index: number; raster_sha256?: string; source_sha256?: string };
  measurement?: { approximate: boolean; boundary_basis?: string; formula?: string };
  canonical_citations?: Citation[];
  completion_reason?: "inspection_incomplete" | "source_insufficient" | "clarification_needed" | "answered";
  count_evidence?: {
    unit: "door_opening" | "door_leaf";
    supported: number;
    uncertain: number;
    complete: boolean;
    objects: (Citation & { id: string; status: "supported" | "uncertain"; reason: string })[];
  } | null;
  algorithm_used?: boolean;
  nemotron_calls?: number;
  reflection_calls?: number;
  seconds?: number;
  stop_reason?: string;
  tool_trace?: { tool?: string; name?: string; result?: { status?: string } }[];
  reliability?: {
    recovery_used?: boolean;
    recovery_succeeded?: boolean;
    token_repair_used?: boolean;
    token_repair_succeeded?: boolean;
    retry_after_seconds?: number;
  };
}
export interface ScenePlan {
  queries: Record<string, { operation: string; selection: { category: string; ids?: string[]; exclude_ids?: string[]; [key: string]: unknown }; [key: string]: unknown }>;
  formula?: string | null;
  unit: string;
  assumptions?: Record<string, number>;
  assumption_units?: Record<string, string>;
  interpretation?: string;
}
export interface SceneCalculation {
  value: number | string;
  unit: string;
  object_ids: string[];
  steps: { query: string; operation: string; value: number | string; unit: string; object_ids: string[] }[];
  method: string;
  scene_key: string;
  scene_revision: number;
  plan: ScenePlan;
}
export interface SceneProof {
  matched: boolean;
  scene_revision: number;
  meaning: string;
  visual_grounding: string;
  objects: { id: string; category: string; label: string; number: string; method: string; canonical_bbox: number[]; polygon?: number[][]; page_index: number }[];
  measurement_replays?: { object_id: string; value_m2: number; denominator: number; polygon_area_px2: number; pdf_to_canonical_determinant: number; metres_per_pdf_point: number; paper_format: string; independently_calibrated: boolean }[];
  calculation: SceneCalculation;
}
export interface SceneComparison {
  original: SceneCalculation;
  proposed: SceneCalculation;
  removed_ids: string[];
  added_ids: string[];
  value_delta: number | null;
}
export async function reviewScene<T>(documentId: string, action: "verify" | "compare", body: unknown): Promise<T> {
  return readResponse<T>(await fetch(`/api/v1/documents/${encodeURIComponent(documentId)}/scene/${action}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  }));
}
export async function correctScene(documentId: string, revision: number, removeIds: string[], note: string): Promise<{ revision: number }> {
  return readResponse<{ revision: number }>(await fetch(`/api/v1/documents/${encodeURIComponent(documentId)}/scene`, {
    method: "PATCH", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expected_revision: revision, remove_ids: removeIds, note }),
  }));
}
export interface Permissions {
  allow_gemini: boolean;
  allow_nemotron: boolean;
}
export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
  }
}
async function readResponse<T>(response: Response): Promise<T> {
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : null;
    const message =
      response.status === 404
        ? "This uploaded page has expired. Re-upload it before asking again."
        : response.status === 413
          ? "This file is too large. The upload limit is 10 MiB."
          : detail ||
            `Request failed (${response.status}). Please try again explicitly.`;
    throw new ApiError(message, response.status);
  }
  if (!data || typeof data !== "object")
    throw new Error("The server returned an invalid response.");
  return data as T;
}
export function validateFile(file: Pick<File, "type" | "size">): string | null {
  if (!["application/pdf", "image/png", "image/jpeg"].includes(file.type))
    return "Choose a PDF, PNG or JPEG file.";
  if (file.size > 10 * 1024 * 1024)
    return "The upload limit is 10 MiB. Your original drawing will not be resized.";
  return null;
}
export async function uploadDrawing(
  file: File,
  page: number,
): Promise<Drawing> {
  const error = validateFile(file);
  if (error) throw new Error(error);
  const form = new FormData();
  form.append("file", file);
  form.append("page", String(page));
  const drawing = await readResponse<Drawing>(
    await fetch("/api/documents", { method: "POST", body: form }),
  );
  try {
    drawing.source = await readResponse<SourceFrame>(
      await fetch(
        `/api/v1/documents/${encodeURIComponent(drawing.document_id)}/frame`,
      ),
    );
  } catch {
    /* Older backends retain citations; activity overlays require a verified frame. */
  }
  return drawing;
}
export async function askDrawing(
  documentId: string,
  question: string,
  permissions: Permissions,
): Promise<AgentResult> {
  return readResponse<AgentResult>(
    await fetch(`/api/v1/documents/${encodeURIComponent(documentId)}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode: "auto", ...permissions }),
    }),
  );
}
export async function agentStatus(): Promise<{
  configured: boolean;
  model: string | null;
  connection_verified: boolean;
}> {
  return readResponse(await fetch("/api/v1/agent"));
}
export function isAnswered(result: AgentResult): boolean {
  return (
    result.status === "ok" &&
    result.answer?.status === "answered" &&
    result.answer.answer !== null
  );
}
export function resultText(result: AgentResult): string {
  if (result.answer?.status === "partial" && result.reader_reason === "incomplete_coverage"
      && typeof result.answer.answer === "number") return `At least ${result.answer.answer}`;
  if (result.answer?.status === "partial" && result.answer.answer !== null)
    return `${result.answer.answer}${result.answer.unit ? " " + result.answer.unit : ""}`;
  if (isAnswered(result))
    return `${result.answer!.answer}${result.answer!.unit ? " " + result.answer!.unit : ""}`;
  if (result.status === "not_configured")
    return "Planproof isn’t available right now.";
  if (result.status === "not_authorized")
    return "Planproof couldn’t start this question.";
  if (result.answer?.status === "abstain" && result.reader_reason) {
    const reasons: Record<string, string> = {
      unsupported_question: "This question needs a different reading method",
      visual_count_required: "This count needs visual verification",
      geometry_on_large_raster: "This question needs a geometric reading",
      text_not_found: "No matching label found in the text read",
      no_readable_text: "The reader could not extract legible text",
      scope_unverified: "The requested area could not be verified",
      ocr_budget_exhausted: "The scan stopped before it covered the sheet",
      room_target_ambiguous: "Which room do you mean?",
      room_target_not_found: "Select the room on the plan",
      room_boundary_unverified: "Floor outline could not be confirmed",
    };
    if (reasons[result.reader_reason]) return reasons[result.reader_reason];
  }
  if (result.answer?.status === "abstain")
    return result.completion_reason === "clarification_needed" ? "Which area do you mean?"
      : result.completion_reason === "inspection_incomplete" || result.reliability?.recovery_used
      ? "Inspection incomplete" : "Not enough evidence to answer";
  return "We couldn’t complete this question";
}
export function visibleCountObjects(result: AgentResult, drawing: Drawing) {
  const objects = result.count_evidence?.objects || [];
  const valid = new Set(visibleCitations({ ...result, canonical_citations: objects }, drawing)
    .map(c => `${c.image_id}:${c.canonical_bbox.join(",")}`));
  return objects.filter(o => valid.has(`${o.image_id}:${o.canonical_bbox.join(",")}`)
    && (o.status === "supported" || o.status === "uncertain"));
}
export function visibleCitations(
  result: AgentResult,
  drawing: Drawing,
): Citation[] {
  if (
    !result.source ||
    result.source.width !== drawing.width ||
    result.source.height !== drawing.height ||
    (result.source.raster_sha256 && drawing.source && result.source.raster_sha256 !== drawing.source.raster_sha256)
  )
    return [];
  return (result.canonical_citations || []).map((c, i) => ({...c, source_index: c.source_index ?? i + 1})).filter((c) => {
    const b = c.canonical_bbox;
    return (
      c.page_index === drawing.page - 1 &&
      Array.isArray(b) &&
      b.length === 4 &&
      b.every(Number.isFinite) &&
      b[0] >= 0 &&
      b[1] >= 0 &&
      b[2] > b[0] &&
      b[3] > b[1] &&
      b[2] <= drawing.width &&
      b[3] <= drawing.height
    );
  });
}
