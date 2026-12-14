// Menu: highlight the current page and toggle the phone menu.
const page = (location.pathname.split("/").pop() || "index.html").replace(".html", "");
document.querySelectorAll(".nav nav a").forEach(a => {
  if (a.getAttribute("href").replace(".html", "") === page) a.setAttribute("aria-current", "page");
});
const burger = document.querySelector(".burger");
burger.addEventListener("click", () => {
  const open = document.querySelector(".nav nav").classList.toggle("open");
  burger.setAttribute("aria-expanded", open);
});

// Tabs: in each [data-tabs] group, a button [data-tab="id"] shows the element with that id and hides the others.
document.querySelectorAll("[data-tabs]").forEach(group => {
  const buttons = [...group.querySelectorAll("[data-tab]")];
  const show = chosen => buttons.forEach(b => {
    const on = b === chosen;
    const panel = document.getElementById(b.dataset.tab);
    b.setAttribute("aria-selected", on);
    panel.hidden = !on;
    const video = panel.querySelector("video");
    if (video) on ? video.play().catch(() => {}) : video.pause();
  });
  buttons.forEach(b => b.addEventListener("click", () => show(b)));
  show(buttons.find(b => b.getAttribute("aria-selected") === "true") || buttons[0]);
});

// Step popovers: a button [data-pop="id"] opens that card next to it; a second click, a click outside or Esc closes it.
let openPop = null;
const placePop = (btn, card) => {
  const b = btn.getBoundingClientRect();
  const w = Math.min(380, innerWidth - 24);
  card.style.width = w + "px";
  const left = Math.max(12, Math.min(b.left + b.width / 2 - w / 2, innerWidth - w - 12));
  const up = b.bottom + card.offsetHeight + 16 > innerHeight && b.top > card.offsetHeight + 80;
  card.classList.toggle("up", up);
  card.style.left = left + scrollX + "px";
  card.style.top = (up ? b.top - card.offsetHeight - 12 : b.bottom + 12) + scrollY + "px";
  card.style.setProperty("--arrow", b.left + b.width / 2 - left + "px");
};
const closePop = (refocus) => {
  if (!openPop) return;
  openPop.card.hidden = true;
  openPop.btn.setAttribute("aria-expanded", "false");
  if (refocus) openPop.btn.focus();
  openPop = null;
};
document.querySelectorAll("[data-pop]").forEach(btn => {
  const card = document.getElementById(btn.dataset.pop);
  btn.setAttribute("aria-expanded", "false");
  btn.setAttribute("aria-controls", card.id);
  const x = document.createElement("button");
  x.className = "pop-x";
  x.setAttribute("aria-label", "Close");
  x.textContent = "×";
  x.addEventListener("click", () => closePop(true));
  card.prepend(x);
  btn.addEventListener("click", e => {
    e.stopPropagation();
    const same = openPop && openPop.btn === btn;
    closePop();
    if (same) return;
    card.hidden = false;
    placePop(btn, card);
    btn.setAttribute("aria-expanded", "true");
    openPop = { btn, card };
  });
});
document.addEventListener("click", e => { if (openPop && !openPop.card.contains(e.target)) closePop(); });
document.addEventListener("keydown", e => { if (e.key === "Escape") closePop(true); });
addEventListener("resize", () => openPop && placePop(openPop.btn, openPop.card));

// In-page links to a <details> open it.
document.querySelectorAll('a[href^="#"]').forEach(a => a.addEventListener("click", () => {
  const target = document.querySelector(a.hash);
  if (target && target.tagName === "DETAILS") target.open = true;
}));

// Videos below the fold: load from data-src when they come into view.
const lazy = new IntersectionObserver(entries => entries.forEach(e => {
  if (!e.isIntersecting) return;
  e.target.src = e.target.dataset.src;
  lazy.unobserve(e.target);
}), { rootMargin: "200px" });
document.querySelectorAll("video[data-src]").forEach(v => lazy.observe(v));

// Formulas: render with KaTeX when it loaded; otherwise the HTML fallback inside the element stays.
if (window.katex) {
  document.querySelectorAll("[data-tex]").forEach(el =>
    katex.render(el.dataset.tex, el, { displayMode: true, throwOnError: false }));
  document.querySelectorAll("[data-tex-inline]").forEach(el =>
    katex.render(el.dataset.texInline, el, { throwOnError: false }));
}
