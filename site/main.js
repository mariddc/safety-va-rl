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

// Videos below the fold: load from data-src when they come into view.
const lazy = new IntersectionObserver(entries => entries.forEach(e => {
  if (!e.isIntersecting) return;
  e.target.src = e.target.dataset.src;
  lazy.unobserve(e.target);
}), { rootMargin: "200px" });
document.querySelectorAll("video[data-src]").forEach(v => lazy.observe(v));

// Formulas: render with KaTeX when it loaded; otherwise the HTML fallback inside the element stays.
if (window.katex) document.querySelectorAll("[data-tex]").forEach(el =>
  katex.render(el.dataset.tex, el, { displayMode: true, throwOnError: false }));
