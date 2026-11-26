/* ==========================================================================
   WIRE DESK — AMBIENT & MOTION HELPERS
   --------------------------------------------------------------------------
   Subtle editorial polish: scroll reveals, pointer lighting on desktop, and
   tactile button magnetism. Zero network calls, zero intrusive overlays, and
   honours prefers-reduced-motion.
   ========================================================================== */

(() => {
  "use strict";

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const fine = window.matchMedia("(pointer: fine)");
  let still = reduced.matches;

  function reveals() {
    const nodes = document.querySelectorAll("[data-reveal]");
    if (!nodes.length) return;
    if (still || !("IntersectionObserver" in window)) {
      nodes.forEach((n) => n.classList.add("is-seen"));
      return;
    }
    document.documentElement.classList.add("has-reveal");
    const safety = setTimeout(
      () => nodes.forEach((n) => n.classList.add("is-seen")),
      1400
    );
    window.addEventListener("pagehide", () => clearTimeout(safety), { once: true });

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const el = entry.target;
          const delay = Math.min(200, Number(el.dataset.reveal) || 0);
          setTimeout(() => el.classList.add("is-seen"), delay);
          observer.unobserve(el);
        }
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.05 }
    );
    nodes.forEach((node) => observer.observe(node));
  }

  function pointerGlow() {
    if (still || !fine.matches) return;
    let raf = 0;
    document.addEventListener(
      "pointermove",
      (event) => {
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(() => {
          document.documentElement.style.setProperty("--mx", `${event.clientX}px`);
          document.documentElement.style.setProperty("--my", `${event.clientY}px`);
        });
      },
      { passive: true }
    );
  }

  function magnetics() {
    if (still || !fine.matches) return;
    for (const el of document.querySelectorAll("[data-magnetic]")) {
      el.addEventListener("pointermove", (event) => {
        const rect = el.getBoundingClientRect();
        const dx = ((event.clientX - rect.left) / rect.width - 0.5) * 4;
        const dy = ((event.clientY - rect.top) / rect.height - 0.5) * 4;
        el.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
      });
      el.addEventListener("pointerleave", () => {
        el.style.transform = "";
      });
    }
  }

  function dismissLegacyColdOpen() {
    const legacy = document.getElementById("gun-barrel");
    if (legacy) legacy.classList.add("is-done");
  }

  function init() {
    dismissLegacyColdOpen();
    reveals();
    pointerGlow();
    magnetics();

    reduced.addEventListener?.("change", (event) => {
      still = event.matches;
      if (still) {
        document
          .querySelectorAll("[data-reveal]")
          .forEach((n) => n.classList.add("is-seen"));
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
