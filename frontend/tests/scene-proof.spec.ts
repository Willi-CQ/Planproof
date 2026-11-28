// Explicit fixtures exercise review and revision UX, never model accuracy.
import { test, expect } from "@playwright/test";

const source = { source_sha256: "a".repeat(64), raster_sha256: "b".repeat(64), width: 1000, height: 600, page_index: 0 };
const plan = { queries: { q: { operation: "count", selection: { category: "door" } } }, unit: "count" };
const computation = { value: 2, unit: "count", object_ids: ["door1", "door2"], steps: [{ query: "q", operation: "count", value: 2, unit: "count", object_ids: ["door1", "door2"] }], method: "detected", scene_key: "fixture-scene", scene_revision: 1, plan };

test("source-bound calculation preview and explicit correction preserve automatic answer", async ({ page }, testInfo) => {
  const requests: string[] = [];
  await page.route("https://**/*", route => { requests.push(route.request().url()); return route.abort(); });
  await page.route("**/api/**", route => route.fulfill({ status: 404, json: { detail: "Unspecified fixture" } }));
  await page.route("**/api/v1/agent", route => route.fulfill({ json: { configured: true, model: "Fixture", connection_verified: false } }));
  await page.route("**/api/documents", route => route.fulfill({ json: { document_id: "scene-document", page: 1, image_url: "/api/documents/scene-document/image", width: 1000, height: 600 } }));
  await page.route("**/api/documents/*/image", route => route.fulfill({ contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="600"><rect width="1000" height="600" fill="white"/></svg>' }));
  await page.route("**/api/v1/documents/*/frame", route => route.fulfill({ json: source }));
  await page.route("**/api/v1/documents/*/runs", route => {
    const body = route.request().postDataJSON();
    return route.fulfill({ json: { request_id: body.request_id, status: "completed", source, events: [], last_sequence: 0,
      result: { status: "ok", agent_profile: "scene-v1", source, computation, answer: { status: "answered", answer: 2, unit: "count", explanation: "Fixture calculation.", coverage: "Fixture scope.", uncertainties: [] } } } });
  });
  await page.route("**/api/v1/documents/*/scene/verify", route => {
    expect(route.request().postDataJSON().source_sha256).toBe(source.source_sha256);
    return route.fulfill({ json: { matched: true, calculation: computation, objects: ["door1", "door2"].map((id, index) => ({ id, category: "door", label: "", number: "", method: "detected", canonical_bbox: [100 + index * 100, 100, 180 + index * 100, 200], page_index: 0 })) } });
  });
  await page.route("**/api/v1/documents/*/scene/compare", route => {
    const body = route.request().postDataJSON();
    expect(body.proposed.queries.q.selection.exclude_ids).toEqual(["door1"]);
    return route.fulfill({ json: { original: computation, proposed: { ...computation, value: 1 }, removed_ids: ["door1"], added_ids: [], value_delta: -1 } });
  });
  await page.route("**/api/v1/documents/*/scene", route => {
    const body = route.request().postDataJSON();
    expect(body.expected_revision).toBe(1);
    expect(body.note).toBe("Duplicate object reviewed against source");
    expect(body.remove_ids).toEqual(["door1"]);
    return route.fulfill({ json: { revision: 2 } });
  });
  await page.goto("/?workspace=agent");
  await page.getByLabel("Upload drawing", { exact: true }).setInputFiles({ name: "fixture.png", mimeType: "image/png", buffer: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0s8AAAAASUVORK5CYII=", "base64") });
  await page.getByLabel("Question about this drawing").fill("How many doors?");
  await page.getByRole("button", { name: "Ask Planproof", exact: true }).click();
  const proof = page.getByTestId("scene-proof");
  await proof.locator("summary").click();
  await proof.getByRole("button", { name: "Load calculation evidence" }).click();
  await expect(proof.getByText("Calculation replay matches the recorded answer.")).toBeVisible();
  await proof.getByRole("button", { name: "View door 1" }).click();
  await expect(proof.getByRole("img", { name: "Selected source object" })).toBeVisible();
  await proof.getByLabel("Exclude from preview").first().check();
  await proof.getByRole("button", { name: "Preview without selected objects" }).click();
  await expect(proof.getByText(/Original: 2. Preview: 1 count/)).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath("scene-proof-desktop.png") });
  await expect(proof.getByRole("button", { name: "Record correction" })).toBeDisabled();
  await proof.getByLabel("Reason for correction").fill("Duplicate object reviewed against source");
  await proof.getByRole("button", { name: "Record correction" }).click();
  await expect(proof.getByText(/Correction saved as revision 2/)).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(proof).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
  await page.screenshot({ path: testInfo.outputPath("scene-proof-mobile.png") });
  expect(requests).toEqual([]);
});
