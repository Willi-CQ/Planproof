// Explicit display fixtures; these do not measure recognition or source accuracy.
import { test, expect } from "@playwright/test";

for (const matched of [true, false]) {
  test(`declared-scale proof ${matched ? "shows boundary and factors" : "hides unmatched measurement"}`, async ({ page }, testInfo) => {
    const source = { source_sha256: "a".repeat(64), raster_sha256: "b".repeat(64), width: 1000, height: 600, page_index: 0 };
    const plan = { queries: { q: { operation: "sum", quantity: "m2", selection: { category: "room", number: "1.01" } } }, unit: "m2" };
    const computation = { value: 37.3356, unit: "m2", object_ids: ["room"], steps: [{ query: "q", operation: "sum", value: 37.3356, unit: "m2", object_ids: ["room"] }], method: "geometry", scene_key: "synthetic-scale", scene_revision: 1, plan };
    const external: string[] = [];
    page.on("pageerror", error => { throw error; });
    await page.route("https://**/*", route => { external.push(route.request().url()); return route.abort(); });
    await page.route("**/api/**", route => route.fulfill({ status: 404, json: { detail: "Unspecified synthetic fixture" } }));
    await page.route("**/api/v1/agent", route => route.fulfill({ json: { configured: true, model: "Synthetic", connection_verified: false } }));
    await page.route("**/api/documents", route => route.fulfill({ json: { document_id: "scale-fixture", page: 1, image_url: "/api/documents/scale-fixture/image", width: 1000, height: 600 } }));
    await page.route("**/api/documents/*/image", route => route.fulfill({ contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="600"><rect width="1000" height="600" fill="white"/><path d="M100 100H500V400H100Z" fill="none" stroke="black"/></svg>' }));
    await page.route("**/api/v1/documents/*/frame", route => route.fulfill({ json: source }));
    await page.route("**/api/v1/documents/*/runs", route => route.fulfill({ json: { request_id: route.request().postDataJSON().request_id, status: "completed", source, events: [], last_sequence: 0,
      result: { status: "ok", agent_profile: "scene-v1", source, computation, answer: { status: "answered", answer: 37.3356, unit: "m2", explanation: "Synthetic source scale fixture only", coverage: "Synthetic", uncertainties: [] } } } }));
    await page.route("**/api/v1/documents/*/scene/verify", route => route.fulfill({ json: { matched, calculation: computation,
      objects: [{ id: "room", category: "room", label: "Synthetic room", number: "1.01", method: "geometry", canonical_bbox: [100, 100, 500, 400], polygon: [[100, 100], [500, 100], [500, 400], [100, 400], [100, 100]], page_index: 0 }],
      measurement_replays: [{ object_id: "room", value_m2: 37.3356, denominator: 100, polygon_area_px2: 120000, pdf_to_canonical_determinant: 4, metres_per_pdf_point: 100 * .0254 / 72, paper_format: "A3", independently_calibrated: false }] } }));
    await page.goto("/?workspace=agent");
    await page.getByLabel("Upload drawing", { exact: true }).setInputFiles({ name: "synthetic-scale.png", mimeType: "image/png", buffer: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0s8AAAAASUVORK5CYII=", "base64") });
    await page.getByLabel("Question about this drawing").fill("What is the area of room 1.01?");
    await page.getByRole("button", { name: "Ask Planproof", exact: true }).click();
    const proof = page.getByTestId("scene-proof");
    await proof.locator("summary").click();
    await proof.getByRole("button", { name: "Load calculation evidence" }).click();
    if (matched) {
      await expect(proof.getByText(/declared 1:100 scale/)).toBeVisible();
      await expect(proof.getByText(/has not been independently calibrated/)).toBeVisible();
      await proof.getByText("Show measurement factors", { exact: true }).click();
      await expect(proof.getByText(/Source paper: A3/)).toBeVisible();
      await proof.getByRole("button", { name: "View Synthetic room" }).click();
      await expect(proof.getByTestId("scene-measurement-boundary")).toHaveAttribute("points", "100,100 500,100 500,400 100,400 100,100");
      await expect(proof.getByRole("button", { name: "Preview without selected objects" })).toHaveCount(0);
      await page.screenshot({ path: testInfo.outputPath("declared-scale-desktop.png") });
      await page.setViewportSize({ width: 390, height: 844 });
      expect(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)).toBe(false);
      await page.screenshot({ path: testInfo.outputPath("declared-scale-mobile.png") });
    } else {
      await expect(proof.getByText(/does not match its calculation/)).toBeVisible();
      await expect(proof.getByText(/declared 1:100 scale/)).toHaveCount(0);
      await expect(proof.getByTestId("scene-measurement-boundary")).toHaveCount(0);
    }
    expect(external).toEqual([]);
  });
}
