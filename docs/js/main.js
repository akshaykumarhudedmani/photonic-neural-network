/**
 * Main Application Entrypoint: Loads all exported JSON bundles and boots
 * all interactive workbench modules.
 */

import { initHeroStack } from "./views/hero_stack.js";
import { initFdeExplorer } from "./views/fde_explorer.js";
import { initClementsLab } from "./views/clements_lab.js";
import { initThermalLab } from "./views/thermal_lab.js";
import { initMnistLab } from "./views/mnist_lab.js";

async function loadJson(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`Failed to fetch ${path}: ${res.status}`);
  return res.json();
}

function setupNavigation() {
  const navToggle = document.getElementById("nav-toggle");
  const nav = document.querySelector(".nav");
  navToggle.addEventListener("click", () => {
    const open = nav.classList.toggle("open");
    navToggle.setAttribute("aria-expanded", String(open));
  });
  nav.querySelectorAll(".nav__link").forEach((link) => {
    link.addEventListener("click", () => {
      nav.classList.remove("open");
      navToggle.setAttribute("aria-expanded", "false");
    });
  });

  // Scrollspy
  const sections = document.querySelectorAll("main > section[id]");
  const links = document.querySelectorAll(".nav__link");
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          links.forEach((l) =>
            l.classList.toggle(
              "active",
              l.getAttribute("href") === `#${entry.target.id}`
            )
          );
        }
      }
    },
    { rootMargin: "-30% 0px -55% 0px" }
  );
  sections.forEach((sec) => observer.observe(sec));
}

function setupLightbox() {
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-caption");
  const closeBtn = document.getElementById("lightbox-close");

  const close = () => {
    lb.hidden = true;
    lbImg.src = "";
  };
  closeBtn.addEventListener("click", close);
  lb.addEventListener("click", (e) => {
    if (e.target === lb) close();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lb.hidden) close();
  });

  return (src, caption) => {
    lbImg.src = src;
    lbCap.textContent = caption;
    lb.hidden = false;
  };
}

function setupBibtexCopy() {
  const btn = document.getElementById("copy-bibtex");
  const pre = document.getElementById("bibtex-code");
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent);
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = "Copy BibTeX"), 1800);
    } catch {
      btn.textContent = "Copy failed";
    }
  });
}

async function bootstrap() {
  setupNavigation();
  const openLightbox = setupLightbox();
  setupBibtexCopy();

  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
    });
  }

  const [hardwareDb, fdeData, sparamMeta, sparamSpectrum, pdeData, thermalBench, mnistDemo] =
    await Promise.all([
      loadJson("assets/data/hardware_database.json"),
      loadJson("assets/data/fde_fields.json"),
      loadJson("assets/data/interconnect_sparams.json"),
      loadJson("assets/data/sparams_spectrum.json"),
      loadJson("assets/data/pde_thermal_map.json"),
      loadJson("assets/data/thermal_crosstalk_benchmark_results.json"),
      loadJson("assets/data/mnist_demo.json"),
    ]);

  initHeroStack(thermalBench, sparamMeta);
  initFdeExplorer(fdeData, hardwareDb);
  initClementsLab(hardwareDb, sparamSpectrum);
  initThermalLab(pdeData);
  initMnistLab(mnistDemo, thermalBench, openLightbox);
}

bootstrap().catch((err) => {
  console.error("Workbench initialization error:", err);
});
