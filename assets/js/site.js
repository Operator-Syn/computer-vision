/* think outside the bounding box — the playgrounds.
   everything here re-implements the repository's method in the browser on the
   dataset's own images. no inference runs: the network's predictions are the
   recorded ones it actually made on these frames. */
(() => {
"use strict";

const $ = (id) => document.getElementById(id);
const POSES = ["standing", "sitting", "bending", "lying"];
const RAW_SRC = {
  standing: "assets/raw/standing.jpg",
  sitting: "assets/raw/sitting.jpg",
  bending: "assets/raw/bending.jpg",
  lying: "assets/raw/lying.jpg",
};

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

/* ---------------- hero: caption the real provenance ---------------- */
(() => {
  const img = $("hero-stage") && $("hero-stage").querySelector("img");
  if (img) {
    img.addEventListener("load", () => {
      const crop = $("hero-measure-crop");
      if (crop) crop.textContent = "replay frame · canonical 128² mask · held-out set";
    });
    if (img.complete && img.naturalWidth) img.dispatchEvent(new Event("load"));
  }
  requestAnimationFrame(() => document.body.classList.add("loaded"));
})();

/* ---------------- the normalisation room ---------------- */
let normRunId = 0;

function fitDraw(ctx, src, box) {
  const scale = Math.min(box / src.width, box / src.height);
  const w = Math.max(1, Math.round(src.width * scale));
  const h = Math.max(1, Math.round(src.height * scale));
  ctx.clearRect(0, 0, box, box);
  ctx.drawImage(src, Math.round((box - w) / 2), Math.round((box - h) / 2), w, h);
}

async function runNorm() {
  const runId = ++normRunId;
  const pose = $("norm-figure").value;
  const t = Number($("norm-threshold").value);
  $("norm-threshold-out").textContent = String(t);
  try {
    const img = await loadImage(RAW_SRC[pose]);
    if (runId !== normRunId) return;
    const raw = $("norm-raw").getContext("2d");
    raw.imageSmoothingEnabled = true;
    fitDraw(raw, img, 256);
    $("norm-measure-raw").textContent = `${img.naturalWidth} × ${img.naturalHeight} jpeg · ${pose}`;

    const off = document.createElement("canvas");
    off.width = img.naturalWidth; off.height = img.naturalHeight;
    const octx = off.getContext("2d");
    octx.drawImage(img, 0, 0);
    const data = octx.getImageData(0, 0, off.width, off.height);
    const px = data.data;
    let minX = off.width, minY = off.height, maxX = -1, maxY = -1, count = 0;
    for (let i = 0; i < px.length; i += 4) {
      const lum = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      const fg = lum < t;
      const v = fg ? 255 : 0;
      px[i] = v; px[i + 1] = v; px[i + 2] = v; px[i + 3] = 255;
      if (fg) {
        count += 1;
        const p = i >> 2, x = p % off.width, y = (p / off.width) | 0;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    octx.putImageData(data, 0, 0);
    fitDraw($("norm-binary").getContext("2d"), off, 256);
    const foregroundPct = (100 * count / (off.width * off.height)).toFixed(1);
    $("norm-measure-binary").textContent = `cutoff ${t} · ${foregroundPct}% figure`;
    $("norm-threshold-feedback").textContent = `${count.toLocaleString()} figure pixels · ${(off.width * off.height).toLocaleString()} total`;

    if (count === 0) {
      $("norm-measure-crop").textContent = "no foreground at this threshold";
      $("norm-measure-final").textContent = "—";
      return;
    }

    const w = maxX - minX + 1, h = maxY - minY + 1;
    const crop = document.createElement("canvas");
    crop.width = w; crop.height = h;
    crop.getContext("2d").drawImage(off, minX, minY, w, h, 0, 0, w, h);
    fitDraw($("norm-crop").getContext("2d"), crop, 256);
    $("norm-measure-crop").textContent = `crop — ${w} × ${h} at (${minX}, ${minY})`;

    const side = Math.max(w, h);
    const sq = document.createElement("canvas");
    sq.width = side; sq.height = side;
    const sctx = sq.getContext("2d");
    sctx.fillStyle = "#000";
    sctx.fillRect(0, 0, side, side);
    sctx.drawImage(crop, (side - w) >> 1, (side - h) >> 1);

    const fin = document.createElement("canvas");
    fin.width = 128; fin.height = 128;
    const fctx = fin.getContext("2d");
    const source = sctx.getImageData(0, 0, side, side).data;
    const target = fctx.createImageData(128, 128);
    const ratio = side / 128;
    for (let oy = 0; oy < 128; oy += 1) {
      const y0 = oy * ratio, y1 = (oy + 1) * ratio;
      for (let ox = 0; ox < 128; ox += 1) {
        const x0 = ox * ratio, x1 = (ox + 1) * ratio;
        let total = 0, weight = 0;
        for (let sy = Math.floor(y0); sy < Math.ceil(y1); sy += 1) {
          const wy = Math.max(0, Math.min(y1, sy + 1) - Math.max(y0, sy));
          for (let sx = Math.floor(x0); sx < Math.ceil(x1); sx += 1) {
            const wx = Math.max(0, Math.min(x1, sx + 1) - Math.max(x0, sx));
            const area = wx * wy;
            total += source[(sy * side + sx) * 4] * area;
            weight += area;
          }
        }
        const v = total / weight > 127 ? 255 : 0;
        const i = (oy * 128 + ox) * 4;
        target.data[i] = v; target.data[i + 1] = v; target.data[i + 2] = v; target.data[i + 3] = 255;
      }
    }
    fctx.putImageData(target, 0, 0);
    const fc = $("norm-final").getContext("2d");
    fc.imageSmoothingEnabled = false;
    fc.clearRect(0, 0, 256, 256);
    fc.drawImage(fin, 0, 0, 256, 256);
    $("norm-measure-final").textContent = `pad ${w}×${h} → ${side}² → 128² · area >127`;
  } catch {
    $("norm-measure-raw").textContent = "frame failed to load";
  }
}

if ($("norm-figure")) {
  $("norm-figure").addEventListener("change", runNorm);
  $("norm-threshold").addEventListener("input", runNorm);
  runNorm();
}

/* ---------------- the compare wall ---------------- */
let frames = null;

function maskOf(frame) {
  if (frame._mask) return frame._mask;
  const c = document.createElement("canvas");
  c.width = 128; c.height = 128;
  const x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(frame._img, 0, 0);
  const d = x.getImageData(0, 0, 128, 128).data;
  const m = new Uint8Array(128 * 128);
  for (let i = 0, j = 0; i < m.length; i += 1, j += 4) m[i] = d[j] >= 127 ? 1 : 0;
  frame._mask = m;
  return m;
}

function iou(a, b) {
  let inter = 0, union = 0;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] && b[i]) inter += 1;
    if (a[i] || b[i]) union += 1;
  }
  return union ? inter / union : 0;
}

function centroid(m) {
  let sx = 0, sy = 0, n = 0;
  for (let y = 0; y < 128; y += 1) {
    for (let x = 0; x < 128; x += 1) {
      if (m[y * 128 + x]) { sx += x; sy += y; n += 1; }
    }
  }
  return n ? [sx / n, sy / n] : [64, 64];
}

function shiftedCopy(b, dx, dy) {
  const s = new Uint8Array(b.length);
  for (let y = 0; y < 128; y += 1) {
    const ty = y + dy;
    if (ty < 0 || ty >= 128) continue;
    for (let x = 0; x < 128; x += 1) {
      const tx = x + dx;
      if (tx < 0 || tx >= 128) continue;
      s[ty * 128 + tx] = b[y * 128 + x];
    }
  }
  return s;
}

function drawMask(canvas, m) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(128, 128);
  for (let i = 0, j = 0; i < m.length; i += 1, j += 4) {
    const v = m[i] ? 17 : 255;
    img.data[j] = v; img.data[j + 1] = v; img.data[j + 2] = v; img.data[j + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

let cmpAligned = false;

async function runCompare(animate) {
  if (!frames) return;
  const ia = Number($("cmp-a").value);
  const ib = Number($("cmp-b").value);
  const fa = frames.frames[ia], fb = frames.frames[ib];
  const ma = maskOf(fa), mb = maskOf(fb);
  drawMask($("cmp-canvas-a"), ma);
  drawMask($("cmp-canvas-b"), mb);
  $("cmp-canvas-b").style.transform = "none";
  cmpAligned = false;
  $("cmp-edge-note").textContent = `raw — frame ${String(ib + 1).padStart(2, "0")} · ${fb.true} · sits where it is`;
  $("cmp-iou-raw").textContent = iou(ma, mb).toFixed(4);
  $("cmp-iou-aligned").textContent = "…";
  void $("cmp-canvas-b").offsetWidth;
  const [ax, ay] = centroid(ma);
  const [bx, by] = centroid(mb);
  const dx = Math.round(ax - bx), dy = Math.round(ay - by);
  const shifted = shiftedCopy(mb, dx, dy);
  const apply = () => {
    $("cmp-iou-aligned").textContent = iou(ma, shifted).toFixed(4);
    $("cmp-edge-note").textContent = `aligned — slid (${dx}, ${dy}) onto a's centroid · integer shift`;
  };
  if (animate && !window.matchMedia("(prefers-reduced-motion: reduce)").matches && (dx || dy)) {
    const scale = $("cmp-canvas-b").clientWidth / 128 || 2;
    $("cmp-canvas-b").style.transform = `translate(${dx * scale}px, ${dy * scale}px)`;
    cmpAligned = true;
    setTimeout(apply, 470);
  } else {
    $("cmp-canvas-b").style.transform = "none";
    apply();
  }
}

function buildCompareSelects() {
  for (const id of ["cmp-a", "cmp-b"]) {
    const sel = $(id);
    sel.innerHTML = "";
    frames.frames.forEach((f, i) => {
      const o = document.createElement("option");
      o.value = String(i);
      o.textContent = `${String(i + 1).padStart(2, "0")} · ${f.true}${f.correct ? "" : " (model said " + f.pred + ")"}`;
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => runCompare(true));
  }
  $("cmp-a").value = "0";
  const wrongIdx = frames.frames.findIndex((f) => !f.correct);
  $("cmp-b").value = String(wrongIdx >= 0 ? wrongIdx : 1);
  $("cmp-wrong").addEventListener("click", () => {
    const wrong = frames.frames.findIndex((f) => !f.correct);
    if (wrong < 0) return;
    const lying = frames.frames.findIndex((f) => f.true === "lying" && f.correct);
    $("cmp-a").value = String(wrong);
    $("cmp-b").value = String(lying >= 0 ? lying : (wrong + 1) % frames.frames.length);
    runCompare(true);
  });
  runCompare(false);
}

/* ---------------- the replay rail ---------------- */
let current = 0;
let cutoff = 0.5;
let timer = null;

function labelFor(f) {
  if (f.conf < cutoff) return "unsure";
  return f.correct ? "right" : "wrong";
}

function select(i) {
  current = Math.max(0, Math.min(frames.frames.length - 1, i));
  const f = frames.frames[current];
  $("replay-img").src = "assets/replay/" + f.file;
  $("rp-index").textContent = `${String(current + 1).padStart(2, "0")} / ${frames.frames.length}`;
  $("rp-true").textContent = f.true;
  $("rp-pred").textContent = `${f.pred} ${f.correct ? "" : "(wrong)"}`;
  $("rp-conf").textContent = f.conf.toFixed(4);
  const verdict = $("rp-verdict");
  const lab = labelFor(f);
  verdict.className = "rp-line verdict " + lab;
  verdict.textContent =
    lab === "right" ? `right — called ${f.pred} at ${f.conf.toFixed(3)}` :
    lab === "wrong" ? `wrong — called ${f.pred} at ${f.conf.toFixed(3)}` :
    `unsure — ${f.conf.toFixed(3)} below the cutoff of ${cutoff.toFixed(2)}`;
  f.probs.forEach((p, k) => {
    $("bar-" + k).style.width = (p * 100).toFixed(1) + "%";
    $("val-" + k).textContent = p.toFixed(3);
  });
  $("replay-scrub").value = String(current);
  [...$("replay-strip").children].forEach((cell, k) => {
    cell.classList.toggle("selected", k === current);
  });
}

function reclassStrip() {
  [...$("replay-strip").children].forEach((cell, i) => {
    const f = frames.frames[i];
    const lab = labelFor(f);
    cell.classList.toggle("wrong", lab === "wrong");
    cell.classList.toggle("unsure", lab === "unsure");
  });
}

function cutoffReport() {
  const kept = frames.frames.filter((f) => f.conf >= cutoff);
  const right = kept.filter((f) => f.correct).length;
  const unsure = frames.frames.length - kept.length;
  const acc = kept.length ? right / kept.length : 0;
  $("replay-cutoff-report").textContent =
    `cutoff ${cutoff.toFixed(2)} on these 48 frames: ${kept.length} kept, ${unsure} unsure, ` +
    `accuracy among kept ${(acc).toFixed(4)} — computed in your browser.`;
}

function buildStrip() {
  const strip = $("replay-strip");
  strip.innerHTML = "";
  frames.frames.forEach((f, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "replay-cell";
    b.setAttribute("aria-label", `frame ${i + 1}: ${f.true}, model said ${f.pred}`);
    const img = document.createElement("img");
    img.src = "assets/replay/" + f.file;
    img.alt = "";
    img.loading = "lazy";
    img.width = 128; img.height = 128;
    b.appendChild(img);
    b.addEventListener("click", () => { stopPlay(); select(i); });
    strip.appendChild(b);
  });
  reclassStrip();
}

function stopPlay() {
  if (timer) { clearInterval(timer); timer = null; $("replay-play").textContent = "play"; }
}

function initReplay() {
  buildStrip();
  $("replay-scrub").addEventListener("input", (e) => { stopPlay(); select(Number(e.target.value)); });
  $("replay-play").addEventListener("click", () => {
    if (timer) { stopPlay(); return; }
    $("replay-play").textContent = "stop";
    if (current >= frames.frames.length - 1) select(0);
    timer = setInterval(() => {
      if (current >= frames.frames.length - 1) { stopPlay(); return; }
      select(current + 1);
    }, 350);
  });
  $("replay-cutoff").addEventListener("input", (e) => {
    cutoff = Number(e.target.value);
    $("replay-cutoff-out").textContent = cutoff.toFixed(2);
    reclassStrip();
    select(current);
    cutoffReport();
  });
  select(0);
  cutoffReport();
}

/* ---------------- boot ---------------- */
(async () => {
  try {
    const res = await fetch("assets/replay/replay.json");
    frames = await res.json();
    // keep every loaded image on its frame — maskOf reads frame._img later
    await Promise.all(frames.frames.map(async (f) => {
      f._img = await loadImage("assets/replay/" + f.file);
    }));
    initReplay();
    buildCompareSelects();
  } catch {
    // constant fallback markup only — no untrusted data is ever interpolated into innerHTML
    for (const id of ["compare-app", "replay-app"]) {
      const el = $(id);
      if (el) el.innerHTML = '<p class="plane" style="padding:20px 26px;">the frame records failed to load — the playgrounds need <code>assets/replay/replay.json</code> alongside this page.</p>';
    }
  }
})();

})();
