// Chạy trong Chrome đang mở Studio: chỉ bấm các lựa chọn trình bày, không gọi API ghi dữ liệu.
async function checkAppearance() {
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const delay = () => new Promise(resolve => setTimeout(resolve, 80));
  const trigger = () => document.querySelector(".appearance-trigger");
  const open = async () => {
    if (!document.querySelector(".appearance-panel")) { trigger().click(); await delay(); }
  };
  const select = async (value) => {
    await open();
    const radio = document.querySelector(`.appearance-panel input[value="${value}"]`);
    assert(radio, `Appearance option missing: ${value}`);
    radio.click();
    await delay();
  };
  const logo = () => {
    const brand = document.querySelector(".brand");
    const mark = getComputedStyle(brand.querySelector(".brand-mark"));
    const name = getComputedStyle(brand.querySelector(".brand-name"));
    return JSON.stringify({ html: brand.innerHTML, width: mark.width, height: mark.height,
      radius: mark.borderRadius, background: mark.backgroundColor, font: getComputedStyle(brand).fontFamily,
      fontSize: name.fontSize, weight: name.fontWeight,
      ink: getComputedStyle(brand.querySelector("b")).color });
  };
  const savedDesign = localStorage.getItem("d2s.appearance") ?? "classic";
  const savedMode = localStorage.getItem("d2s.theme") ?? "system";
  const results = [];
  try {
    const reference = {};
    for (const design of ["classic", "workspace"]) {
      await select(design);
      for (const mode of ["light", "dark"]) {
        await select(mode);
        const root = document.documentElement;
        assert(root.dataset.appearance === design && root.dataset.theme === mode, "Design and mode are independent");
        const accent = getComputedStyle(root).getPropertyValue("--accent").trim();
        const expected = design === "classic" ? (mode === "light" ? "#0f7a85" : "#3eb8c2")
          : (mode === "light" ? "#5558d9" : "#a09cfa");
        assert(accent === expected, `Unexpected palette: ${design}/${mode}: ${accent}`);
        if (design === "classic") reference[mode] = logo();
        else assert(logo() === reference[mode], `Logo changed in ${mode} mode`);
        const box = document.querySelector(".appearance-panel").getBoundingClientRect();
        assert(box.left >= 0 && box.right <= innerWidth, "Appearance panel exceeds viewport");
        assert(localStorage.getItem("d2s.appearance") === design && localStorage.getItem("d2s.theme") === mode, "Appearance is saved");
        results.push(`${design}/${mode}: passed`);
      }
      await select("system");
      assert(!document.documentElement.hasAttribute("data-theme"), "System mode follows the media query");
      results.push(`${design}/system: passed`);
    }
    document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    await delay();
    assert(!document.querySelector(".appearance-panel") && document.activeElement === trigger(), "Escape closes and restores focus");
    await open();
    document.querySelector("main").dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
    await delay();
    assert(!document.querySelector(".appearance-panel"), "Outside click closes the panel");
    results.push("logo, storage, Escape and outside click: passed");
    return results;
  } finally {
    await select(savedDesign);
    await select(savedMode);
    if (document.querySelector(".appearance-panel")) trigger().click();
  }
}
