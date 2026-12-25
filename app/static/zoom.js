// Plot viewer: scales width only, so plots are never distorted; scroll to pan.
const dialog = document.getElementById("zoom");
if (dialog) {
  const stage = dialog.querySelector(".stage");
  let scale = 1;
  const apply = () => { stage.firstElementChild.style.width = `${scale * 100}%`; };
  document.querySelectorAll(".zoomable").forEach((card) => card.addEventListener("click", () => {
    dialog.querySelector("strong").textContent = card.dataset.title;
    stage.replaceChildren(card.firstElementChild.cloneNode(true));
    scale = 1;
    apply();
    dialog.showModal();
  }));
  dialog.querySelectorAll("[data-zoom]").forEach((button) => button.addEventListener("click", () => {
    const action = button.dataset.zoom;
    if (action === "close") return dialog.close();
    scale = action === "reset" ? 1 : Math.min(5, Math.max(0.5, scale + (action === "in" ? 0.25 : -0.25)));
    apply();
  }));
}
