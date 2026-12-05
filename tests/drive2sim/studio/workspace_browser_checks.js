// Chạy hàm này trong browser đang mở Studio với dữ liệu mẫu (Chrome DevTools evaluate_script).
// Chặn POST /api/runs ngay trong browser: cả khi hồi quy, test cũng không tạo run.
async function checkWorkspace() {
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const delay = (ms) => new Promise(resolve => setTimeout(resolve, ms));
  const until = async (condition) => {
    for (let index = 0; index < 100; index++) {
      if (condition()) return;
      await delay(100);
    }
    throw new Error("UI did not reach the expected state");
  };
  const studio = await (await fetch("/api/studio")).json();
  assert(studio.demo, "Browser checks require a demo workspace");
  const originalFetch = window.fetch;
  const results = [];
  let runPosts = 0;
  let delayedChecks = 0;
  let delayChecks = false;
  let hideValidation = false;
  window.fetch = async (...args) => {
    const path = String(args[0]);
    if (path.includes("/api/runs") && args[1]?.method === "POST") {
      runPosts++;
      throw new Error("Run creation is blocked by the UI regression test");
    }
    if (delayChecks && path.includes("/check")) {
      delayedChecks++;
      await delay(1200);
    }
    const response = await originalFetch(...args);
    if (hideValidation && /\/api\/scenes\/nuscenes_scene-0061(?:\?|$)/.test(path)) {
      const payload = await response.clone().json();
      payload.validation = null;
      return new Response(JSON.stringify(payload), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    return response;
  };
  try {
    location.hash = "#/new?scene=nuscenes_scene-0061&split=every4_allcams";
    const launch = () => document.querySelector(".new-experiment aside button.primary");
    await until(() => launch() && !launch().disabled);
    delayChecks = true;
    const quick = [...document.querySelectorAll(".new-experiment button")].find(button =>
      /Thử nhanh|Quick/.test(button.textContent));
    assert(quick, "Quick training option must remain available");
    const toggle = quick.getAttribute("aria-pressed") === "true"
      ? [...document.querySelectorAll(".new-experiment button")].find(button => /Đầy đủ|Full/.test(button.textContent)) : quick;
    toggle.click();
    await delay(80);
    assert(launch().disabled, "Launch must be disabled while the new configuration is being checked");
    launch().click();
    await until(() => launch() && !launch().disabled);
    assert(delayedChecks > 0, "The changed configuration must be checked");
    assert(runPosts === 0, "No run may be submitted with a stale check");
    delayChecks = false;
    results.push("configuration-check-race: passed");

    location.hash = "#/scenes";
    await until(() => document.querySelector(".cards .card"));
    const add = [...document.querySelectorAll("main button")].find(button =>
      /Nạp|Add|Import/.test(button.textContent));
    assert(add, "Scene intake action is available");
    add.focus(); add.click();
    await until(() => document.querySelector(".drawer"));
    const modal = document.querySelector(".drawer");
    const focusable = [...modal.querySelectorAll('button:not(:disabled), input:not(:disabled), select:not(:disabled), a[href], [tabindex="0"]')]
      .filter(element => element.getClientRects().length > 0);
    focusable[0].focus();
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", shiftKey: true, bubbles: true, cancelable: true }));
    assert(document.activeElement === focusable[focusable.length - 1], "Shift+Tab must wrap within the drawer");
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    await until(() => !document.querySelector(".drawer"));
    assert(document.activeElement === add, "Closing the drawer restores focus to the intake action");
    results.push("drawer-focus-and-escape: passed");

    hideValidation = true;
    location.hash = "#/scenes/nuscenes_scene-0061?tab=checks";
    await until(() => document.querySelector(".readiness-list"));
    assert(document.querySelectorAll(".readiness-item").length > 0, "Readiness remains visible without a validation report");
    assert(location.hash.includes("tab=checks"), "The selected scene tab is retained in the URL");
    hideValidation = false;
    results.push("readiness-without-validation: passed");

    const checksTab = document.querySelector('[role="tab"][aria-selected="true"]');
    checksTab.focus();
    checksTab.dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true, cancelable: true }));
    await until(() => !location.hash.includes("tab=checks"));
    await until(() => document.activeElement?.getAttribute("aria-selected") === "true");
    assert(document.activeElement?.getAttribute("aria-selected") === "true", "Keyboard tab selection retains focus");
    results.push("keyboard-tabs: passed");

    const { items: runs } = await (await originalFetch("/api/runs")).json();
    const failed = runs.find(run => run.status === "failed");
    assert(failed, "Demo includes a failed run");
    location.hash = `#/runs/${encodeURIComponent(failed.run_id)}?tab=metrics`;
    await until(() => /metrics|metric/i.test(document.querySelector('[role="tab"][aria-selected="true"]')?.textContent ?? ""));
    await delay(150);
    assert(location.hash.includes("tab=metrics"), "Failed runs preserve an explicitly selected tab");
    results.push("failed-run-shared-tab: passed");

    location.hash = "#/benchmark";
    await until(() => document.querySelector(".chunk-summary"));
    const main = document.querySelector("main");
    assert(main.textContent.includes("demo_chunk_1") && main.textContent.includes("demo_chunk_2"), "Both demo chunks are rendered");
    assert(!main.textContent.includes("NaN"), "Unknown metrics are never rendered as NaN");
    results.push("chunked-benchmark: passed");
    return { results, runPosts };
  } finally {
    window.fetch = originalFetch;
  }
}
