// Kiểm tra UI workspace bằng SSR của Vite: dữ liệu thiếu, chunked, readiness và hai ngôn ngữ.
// Không mở browser, không gọi API, GPU hoặc nhà cung cấp cloud.
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { readFile } from "node:fs/promises";

const frontend = new URL("../../../drive2sim/studio/frontend/", import.meta.url);
const require = createRequire(new URL("package.json", frontend));
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const { createServer } = await import(pathToFileURL(require.resolve("vite")));
let server;
let I18nProvider, ChunkedResults, ReadinessList, Tabs, DriveSource;
let AppearanceMenu, initializeAppearance;

before(async () => {
  globalThis.document = { documentElement: { lang: "vi" } };
  server = await createServer({
    root: fileURLToPath(frontend), server: { middlewareMode: true }, appType: "custom",
  });
  ({ I18nProvider } = await server.ssrLoadModule("/src/i18n.tsx"));
  ({ ChunkedResults } = await server.ssrLoadModule("/src/components/ChunkedResults.tsx"));
  ({ ReadinessList } = await server.ssrLoadModule("/src/components/ReadinessList.tsx"));
  ({ Tabs } = await server.ssrLoadModule("/src/components/ui.tsx"));
  ({ DriveSource } = await server.ssrLoadModule("/src/components/DriveSource.tsx"));
  ({ AppearanceMenu, initializeAppearance } = await server.ssrLoadModule("/src/components/AppearanceMenu.tsx"));
});
after(async () => {
  await server?.close();
  delete globalThis.document;
  delete globalThis.localStorage;
});

function render(component, props, locale = "vi") {
  globalThis.localStorage = { getItem: () => locale };
  return renderToStaticMarkup(React.createElement(I18nProvider, null,
    React.createElement(component, props)));
}

test("appearance preserves the existing mode independently of the design", () => {
  const element = globalThis.document.documentElement;
  element.dataset = {};
  let saved = { "d2s.theme": "dark", "d2s.appearance": "workspace" };
  globalThis.localStorage = { getItem: key => saved[key] ?? null };
  initializeAppearance();
  assert.deepEqual(element.dataset, { appearance: "workspace", theme: "dark" });
  saved = { "d2s.theme": "light" };
  initializeAppearance();
  assert.deepEqual(element.dataset, { appearance: "classic", theme: "light" });
  saved = { "d2s.theme": "invalid", "d2s.appearance": "invalid" };
  initializeAppearance();
  assert.deepEqual(element.dataset, { appearance: "classic" });
});

test("appearance works when browser storage is unavailable", () => {
  globalThis.localStorage = { getItem: () => { throw new Error("storage unavailable"); } };
  initializeAppearance();
  assert.deepEqual(globalThis.document.documentElement.dataset, { appearance: "classic" });
});

test("appearance trigger exposes its dialog in both languages", () => {
  for (const [locale, title] of [["vi", "Giao diện"], ["en", "Appearance"]]) {
    const html = render(AppearanceMenu, {}, locale);
    assert.ok(html.includes(`aria-label="${title}"`));
    assert.match(html, /aria-haspopup="dialog"/);
    assert.match(html, /aria-expanded="false"/);
  }
});

test("Google Drive intake keeps its own title while checking Colab prerequisites", () => {
  for (const [locale, title, checking] of [
    ["vi", "Lấy dữ liệu từ Google Drive", "đang kiểm tra…"],
    ["en", "Get data from Google Drive", "checking…"],
  ]) {
    const html = render(DriveSource, { onPulled: () => {} }, locale);
    assert.ok(html.includes(title));
    assert.ok(html.includes(checking));
    assert.match(html, /role="status"/);
    assert.doesNotMatch(html, /value="d2s-drive"/);
    assert.doesNotMatch(html, /CARLA|<details|<summary/);
  }
});

test("chunked results keep unknown metrics and missing poses explicit", () => {
  const group = {
    label: "Two chunks", bench_track: "B", scene_id: "scene_1", chunks: [],
    approach_ids: ["omnire"], frames_measured: 0, warnings: ["Missing ego pose"],
  };
  const html = render(ChunkedResults, { group });
  assert.match(html, /Chưa có metric để tổng hợp/);
  assert.match(html, /Missing ego pose/);
  assert.match(html, /Không xếp hạng cùng các nhóm thông thường/);
  assert.doesNotMatch(html, /NaN|undefined|Infinity/);
});

test("chunked results link to the actual runs and preserve positive seam drop", () => {
  const group = {
    label: "Overlapping chunks", bench_track: "B", scene_id: "scene_1",
    approach_ids: ["omnire"], frames_measured: 24, psnr: 28.5, avg_error: 0.04,
    chunks: [{ run_id: "run-a", split_id: "chunk_a", approach_id: "omnire", frame_range: [0, 12] },
      { run_id: "run-b", split_id: "chunk_b", approach_id: "omnire", frame_range: [8, 19] }],
    seams: [{ index: 1, overlap: [8, 12], at_m: null, psnr_near: 26, drop_db: 2.5, num_frames: 12 }],
  };
  const html = render(ChunkedResults, { group }, "en");
  assert.match(html, /#\/runs\/run-a/);
  assert.match(html, /#\/runs\/run-b/);
  assert.match(html, /8 – 12/);
  assert.match(html, /2\.50/);
  assert.match(html, /Quality around seams/);
  assert.doesNotMatch(html, /workspace\./);
});

test("readiness keeps reasons, warnings and camera subsets instead of hiding them", () => {
  const html = render(ReadinessList, { items: [{
    approach_id: "mcgs", name: "MCGS-SLAM", status: "ready_with_warnings",
    reasons: [], warnings: ["Only pinhole cameras"], recommended_options: { renderer: "3dgs" },
    camera_subset: ["left", "right"],
  }, {
    approach_id: "omnire", name: "OmniRe", status: "blocked",
    reasons: ["Missing cuboids"], warnings: [], recommended_options: {}, camera_subset: null,
  }] }, "en");
  assert.match(html, /Only pinhole cameras/);
  assert.match(html, /Missing cuboids/);
  assert.match(html, /left, right/);
  assert.match(html, /selected split before launch/);
});

test("tab list exposes one keyboard entry and the selected tab", () => {
  const html = render(Tabs, { value: "checks", onChange: () => {}, items: [
    { value: "frames", label: "Frames" }, { value: "checks", label: "Checks" },
  ] });
  assert.equal((html.match(/tabindex="0"/g) ?? []).length, 1);
  assert.equal((html.match(/aria-selected="true"/g) ?? []).length, 1);
});

test("workspace translations exist in both languages", async () => {
  const vi = JSON.parse(await readFile(new URL("src/locales/vi.json", frontend), "utf8"));
  const en = JSON.parse(await readFile(new URL("src/locales/en.json", frontend), "utf8"));
  for (const key of Object.keys(vi).filter(key => key.startsWith("workspace."))) {
    assert.ok(en[key], `Missing English translation: ${key}`);
  }
});
