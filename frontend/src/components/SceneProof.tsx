import { useEffect, useRef, useState } from "react";
import { correctScene, reviewScene, type AgentResult, type Drawing, type SceneComparison, type ScenePlan, type SceneProof as Proof } from "../lib/api";

/** A scene-only review surface; original automatic results remain immutable. */
export function SceneProof({ result, drawing }: { result: AgentResult; drawing: Drawing }) {
  const [proof, setProof] = useState<Proof | null>(null);
  const [comparison, setComparison] = useState<SceneComparison | null>(null);
  const [excluded, setExcluded] = useState<string[]>([]);
  const [focus, setFocus] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState<number | null>(null);
  const generation = useRef(0);
  useEffect(() => {
    generation.current++;
    setProof(null); setComparison(null); setExcluded([]); setFocus(null); setError(""); setSaved(null); setNote(""); setBusy(false);
    return () => { generation.current++; };
  }, [drawing.document_id, result]);
  const calculation = result.computation;
  const source = result.source?.source_sha256;
  const bound = !!source && source === drawing.source?.source_sha256 && result.source?.raster_sha256 === drawing.source?.raster_sha256;
  if (result.agent_profile !== "scene-v1" || !calculation || !bound) return null;
  const countQueries = Object.values(calculation.plan.queries);
  const canExclude = countQueries.length === 1 && countQueries[0].operation === "count" && !Object.keys(calculation.plan.assumptions || {}).length;
  const items = proof?.objects.filter(o => o.category !== "page") || [];
  const selectable = items.filter(o => o.category === countQueries[0]?.selection.category);
  const active = items.find(o => o.id === focus);
  const base = { expected_revision: calculation.scene_revision, source_sha256: source };
  async function perform(action: () => Promise<void>) {
    const current = generation.current;
    setBusy(true); setError("");
    try { await action(); }
    catch (cause) { if (current === generation.current) setError(cause instanceof Error ? cause.message : "Review could not finish."); }
    finally { if (current === generation.current) setBusy(false); }
  }
  async function load() {
    const current = generation.current;
    const next = await reviewScene<Proof>(drawing.document_id, "verify", { ...base, computation: calculation });
    if (current === generation.current) setProof(next);
  }
  async function preview() {
    const current = generation.current;
    const proposed: ScenePlan = JSON.parse(JSON.stringify(calculation!.plan));
    for (const query of Object.values(proposed.queries)) query.selection.exclude_ids = [...new Set([...(query.selection.exclude_ids || []), ...excluded])];
    const next = await reviewScene<SceneComparison>(drawing.document_id, "compare", { ...base, original: calculation!.plan, proposed });
    if (current === generation.current) setComparison(next);
  }
  async function record() {
    const current = generation.current;
    const next = await correctScene(drawing.document_id, calculation!.scene_revision, excluded, note.trim());
    if (current === generation.current) { setSaved(next.revision); setComparison(null); }
  }
  return <details className="scene-proof" data-testid="scene-proof">
    <summary>Review the calculation and its objects</summary>
    <p>The original answer is preserved. Replaying a calculation checks its references and arithmetic; detected objects still need visual review.</p>
    {!proof && <button className="inspect-button" disabled={busy} onClick={() => void perform(load)}>Load calculation evidence</button>}
    {proof && <>
      <p role="status">{proof.matched ? "Calculation replay matches the recorded answer." : "The recorded answer does not match its calculation. Ask again before using it."}</p>
      {proof.calculation.steps.map(step => <p key={step.query}>{step.operation}: {String(step.value)} {step.unit}</p>)}
      {proof.matched && <>
        {proof.measurement_replays?.map(measurement => <div key={measurement.object_id}>
          <p>Measured boundary at the drawing’s declared 1:{measurement.denominator} scale: {measurement.value_m2.toLocaleString(undefined, { maximumFractionDigits: 4 })} m².</p>
          <p>This scale comes from the source drawing and has not been independently calibrated.</p>
          <details><summary>Show measurement factors</summary>
            <p>Boundary area: {measurement.polygon_area_px2.toLocaleString()} image px². Source coordinate factor: {measurement.pdf_to_canonical_determinant.toPrecision(8)}.</p>
            <p>({measurement.polygon_area_px2.toLocaleString()} ÷ {measurement.pdf_to_canonical_determinant.toPrecision(8)}) × {measurement.metres_per_pdf_point.toPrecision(8)}² = {measurement.value_m2.toLocaleString(undefined, { maximumFractionDigits: 4 })} m². Source paper: {measurement.paper_format}.</p>
          </details>
        </div>)}
        {items.length === 0 && <p>No objects were selected. The answer cites the searched page; inspect coverage before accepting a zero.</p>}
        <div className="scene-proof-items">{items.map((item, index) => <div key={item.id}>
          <button className="inline-citation" onClick={() => setFocus(item.id)} aria-pressed={focus === item.id}>View {item.label || item.number || `${item.category} ${index + 1}`}</button>
          <span>{item.method === "detected" ? " Detected" : item.method === "user" ? " User corrected" : " Source-derived"}</span>
          {canExclude && selectable.some(o => o.id === item.id) && <label><input type="checkbox" disabled={busy || saved !== null}
            checked={excluded.includes(item.id)} onChange={event => { setComparison(null); setExcluded(event.target.checked ? [...excluded, item.id] : excluded.filter(id => id !== item.id)); }} /> Exclude from preview</label>}
        </div>)}</div>
        {active && <svg role="img" aria-label="Selected source object" viewBox={`${active.canonical_bbox[0]} ${active.canonical_bbox[1]} ${active.canonical_bbox[2] - active.canonical_bbox[0]} ${active.canonical_bbox[3] - active.canonical_bbox[1]}`}>
          <image href={drawing.image_url} width={drawing.width} height={drawing.height} />
          {!!active.polygon?.length && <polygon data-testid="scene-measurement-boundary" points={active.polygon.map(point => point.join(",")).join(" ")} fill="#18846425" stroke="#13765b" strokeWidth="2" vectorEffect="non-scaling-stroke" />}
        </svg>}
        {canExclude && selectable.length > 0 && <>
          <button className="inspect-button" disabled={busy || !excluded.length || saved !== null} onClick={() => void perform(preview)}>Preview without selected objects</button>
          {comparison && <p role="status">Original: {String(comparison.original.value)}. Preview: {String(comparison.proposed.value)} {comparison.proposed.unit}. {comparison.removed_ids.length} evidence references removed. This preview has not changed the drawing inventory.</p>}
          {comparison && <div><label>Reason for correction<input value={note} maxLength={500} disabled={busy || saved !== null} onChange={event => setNote(event.target.value)} /></label>
            <button className="inspect-button" disabled={busy || !note.trim() || saved !== null} onClick={() => void perform(record)}>Record correction</button></div>}
        </>}
      </>}
    </>}
    {saved !== null && <p role="status">Correction saved as revision {saved}. Ask again to calculate from the corrected inventory. The original answer above is unchanged.</p>}
    {error && <p role="alert">{error}</p>}
  </details>;
}
