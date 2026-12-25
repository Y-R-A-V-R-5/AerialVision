// Theme switch, section tabs and the upload preview.
const root = document.documentElement;
const themeSwitch = document.getElementById("theme");
const syncSwitch = () => themeSwitch?.setAttribute("aria-checked", root.dataset.theme === "dark");
themeSwitch?.addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  syncSwitch();
  try { localStorage.setItem("theme", root.dataset.theme); } catch {}
});
syncSwitch();

// Turn each .tabs link list into tabs, so only one section shows at a time.
document.querySelectorAll(".tabs").forEach((bar) => {
  const main = !bar.classList.contains("sub"); // only the main bar follows the address
  const links = [...bar.querySelectorAll("a")];
  const panels = links.map((a) => document.querySelector(a.getAttribute("href")));
  bar.setAttribute("role", "tablist");
  const buttons = links.map((a, i) => {
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: a.textContent });
    b.setAttribute("role", "tab");
    panels[i].setAttribute("role", "tabpanel");
    b.addEventListener("click", () => show(i, main));
    a.replaceWith(b);
    return b;
  });
  function show(index, remember) {
    panels.forEach((p, i) => { p.hidden = i !== index; buttons[i].setAttribute("aria-selected", i === index); });
    if (remember) history.replaceState(null, "", `#${panels[index].id}`);
  }
  bar.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = (buttons.indexOf(document.activeElement) + step + buttons.length) % buttons.length;
    show(next, main);
    buttons[next].focus();
  });
  const fromHash = () => (main ? Math.max(panels.findIndex((p) => `#${p.id}` === location.hash), 0) : 0);
  show(fromHash(), false);
  if (main) addEventListener("hashchange", () => show(fromHash(), false));
});

// Upload, then poll the job until the annotated video is ready.
const form = document.getElementById("track");
if (form) {
  const input = form.querySelector("input[type=file]");
  const drop = form.querySelector(".drop");
  const status = form.querySelector(".status");
  const bar = form.querySelector("progress");
  const button = form.querySelector(".primary");
  ["dragover", "dragleave", "drop"].forEach((type) => drop.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.toggle("over", type === "dragover");
    if (type === "drop") input.files = e.dataTransfer.files;
  }));
  const fail = (message) => { status.textContent = message; status.className = "status error"; bar.hidden = true; button.disabled = false; };
  const body = async (response) => {
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
    return data;
  };
  async function poll(job) {
    try {
      const info = await body(await fetch(`/api/v1/jobs/${job}`));
      if (info.status === "completed") { location.href = `/history/${job}`; return; }
      if (info.status === "failed") return fail(info.error || "Processing failed");
      status.textContent = info.status === "running" ? `Processing frame ${info.done || 0} of ${info.total || "?"}` : "Waiting in the queue";
      if (info.total) { bar.max = info.total; bar.value = info.done; }
      setTimeout(() => poll(job), 1000);
    } catch (error) { fail(error.message); }
  }
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const data = new FormData(form);
    [...data.entries()].forEach(([key, value]) => { if (value === "") data.delete(key); });
    button.disabled = true; bar.hidden = false; bar.removeAttribute("value");
    status.className = "status"; status.textContent = "Uploading";
    try { poll((await body(await fetch("/api/v1/track", { method: "POST", body: data }))).job_id); }
    catch (error) { fail(error.message); }
  });
}
