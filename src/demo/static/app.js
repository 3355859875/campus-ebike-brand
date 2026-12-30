"use strict";
// 颜色跟着品牌走，固定不变（和报告的调色板一致）
const BRAND_COLORS = {
  YADEA: "#257de0", AIMA: "#f47230", XDAO: "#00a88a", TAILG: "#d99500", NineBot: "#e2508d", Luyuan: "#008a17",
  SUNRA: "#6a4ce2", LIMA: "#ec4647", NIU: "#8a5a2b", JINJIAN: "#2b8fa8", Other: "#59606b", Unknown: "#9a9a9a",
};
const MODEL_COLORS = ["#257de0", "#f47230", "#00a88a", "#6a4ce2", "#e2508d", "#d99500"];
const TIME_PARTS = [["读图", "#a9a9a9"], ["模型A", "#257de0"], ["裁剪", "#86b9f1"], ["模型B", "#d7263d"], ["投票与编码", "#d6d3cc"]];
const BACKEND_LABEL = { auto: "自动", openvino: "OpenVINO", onnx: "ONNX", pt: "PyTorch" };
const SVGNS = "http://www.w3.org/2000/svg";
const $ = (s) => document.querySelector(s);

let models = [];
let current = null;      // 当前图片（File）
let data = null;         // 最近一次识别结果
let view = "final";
let seq = 0;

function el(tag, attrs = {}, text) {
  const e = tag.startsWith("svg:") ? document.createElementNS(SVGNS, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.setAttribute("class", v);
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v);
  }
  if (text !== undefined) e.textContent = text;
  return e;
}
const color = (b) => BRAND_COLORS[b] || "#59606b";
const fmt = (x, n = 2) => (x == null ? "—" : Number(x).toFixed(n));
const swatch = (b) => el("i", { class: "sw" + (b === "Unknown" ? " unknown" : ""), style: `background:${color(b)}` });

async function init() {
  for (const b of Object.keys(BRAND_COLORS)) {
    const s = el("span");
    s.append(swatch(b), document.createTextNode(b));
    $("#legend").append(s);
  }
  try {
    models = await (await fetch("/api/models")).json();
  } catch {
    return showError("读不到模型列表，后端是不是没启动？");
  }
  const sel = $("#model");
  for (const m of models) {
    const n = m.detect > 1 || m.brand > 1 ? `${m.name}（A×${m.detect} + B×${m.brand}）` : m.name;
    sel.append(el("option", { value: m.id }, n));
  }
  sel.value = models.some((m) => m.id === "whole_int8") ? "whole_int8" : models[0]?.id;
  fillBackends();
  sel.addEventListener("change", () => { fillBackends(); run(); });
  $("#backend").addEventListener("change", run);

  const want = new URLSearchParams(location.search).get("sample");   // ?sample=ebike_0015 直接打开示例
  const samples = await (await fetch("/api/samples")).json();
  for (const n of samples) {
    const b = el("button", { type: "button", title: n, "aria-label": `示例 ${n}` });
    b.append(el("img", { src: `/api/samples/${n}?size=200`, alt: "", loading: "lazy" }));
    b.addEventListener("click", async () => {
      const blob = await (await fetch(`/api/samples/${n}`)).blob();
      useFile(new File([blob], `${n}.jpg`, { type: "image/jpeg" }), b);
    });
    $("#samples").append(b);
    if (n === want) setTimeout(() => b.click());
  }

  const file = $("#file"), drop = $("#drop");
  file.addEventListener("change", () => file.files[0] && useFile(file.files[0]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && useFile(e.dataTransfer.files[0]));
  document.addEventListener("paste", (e) => {
    const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
    if (f) useFile(f);
  });

  let timer;
  for (const [id, out] of [["#det", "#detv"], ["#vote", "#votev"]]) {
    $(id).addEventListener("input", () => {
      $(out).textContent = Number($(id).value).toFixed(2);
      clearTimeout(timer);
      timer = setTimeout(run, 350);
    });
  }
  $("#reset").addEventListener("click", () => {
    $("#det").value = $("#vote").value = "0.25";
    $("#detv").textContent = $("#votev").textContent = "0.25";
    run();
  });
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setView(t.dataset.view)));
  $("#labels").addEventListener("change", () => $(".stage").classList.toggle("no-labels", !$("#labels").checked));
  $("#download").addEventListener("click", download);
}

function fillBackends() {
  const m = models.find((x) => x.id === $("#model").value);
  const sel = $("#backend"), prev = sel.value;
  sel.replaceChildren(el("option", { value: "auto" }, "自动"));
  for (const b of m?.backends || []) sel.append(el("option", { value: b }, BACKEND_LABEL[b] || b));
  sel.value = [...sel.options].some((o) => o.value === prev) ? prev : "auto";
}

function setView(v) {
  view = v;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x.dataset.view === v));
  drawOverlay();
}

function useFile(f, sampleBtn) {
  document.querySelectorAll(".samples button").forEach((x) => x.classList.toggle("active", x === sampleBtn));
  current = f;
  const pv = $("#preview");
  if (pv.dataset.url) URL.revokeObjectURL(pv.dataset.url);
  pv.dataset.url = URL.createObjectURL(f);
  pv.src = pv.dataset.url;
  pv.hidden = false;
  $("#drop-main").textContent = f.name || "粘贴的图片";
  $("#drop-sub").textContent = `${(f.size / 1024 / 1024).toFixed(1)} MB · 点击或拖入换一张`;
  run();
}

async function run() {
  if (!current) return;
  const my = ++seq;
  $("#error").hidden = true;
  $("#busy").hidden = false;
  const m = $("#model").selectedOptions[0]?.textContent || "";
  $("#busy-text").textContent = `识别中…（${m}，${BACKEND_LABEL[$("#backend").value]}）`;
  const fd = new FormData();
  fd.append("file", current, current.name || "image.jpg");
  fd.append("model", $("#model").value);
  fd.append("backend", $("#backend").value);
  fd.append("det_conf", $("#det").value);
  fd.append("vote_conf", $("#vote").value);
  try {
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    const j = await r.json();
    if (my !== seq) return;            // 期间又发了新请求，丢掉旧结果
    if (!r.ok) throw new Error(j.detail || r.statusText);
    data = j;
    render();
  } catch (e) {
    if (my === seq) showError("识别失败：" + e.message);
  } finally {
    if (my === seq) $("#busy").hidden = true;
  }
}

function showError(msg) {
  const e = $("#error");
  e.textContent = msg;
  e.hidden = false;
}

function render() {
  $("#empty").hidden = true;
  $("#result").hidden = false;
  const v = data.vehicles, t = data.timing_ms;
  const wh = data.model.whole;
  $("#vote-box").hidden = wh;
  $("#sub").textContent = wh ? "模型 A 找车 → 裁剪 → 模型 B 看整辆车，给出每个品牌的概率" : "模型 A 找车 → 裁剪 → 模型 B 找品牌特征 → 投票";
  $("#cards-title").textContent = wh ? "模型 B 看整车：逐车查看" : "模型 B + 投票：逐车查看";
  $("#cards-hint").textContent = wh ? "条形是每个品牌的概率。点「它在看哪里」会依次挡住图上每个位置，越红表示挡住那里越认不出来。" : "黄框是模型 B 检出的品牌特征。鼠标移到卡片上，上图会高亮这辆车；点上图的框会跳到对应卡片。";
  $("#device").textContent = `${data.model.device} · ${data.model.backend}`;
  $("#s-cars").textContent = v.length;
  $("#s-known").textContent = v.filter((c) => c.brand !== "Unknown").length;
  $("#s-ms").textContent = Math.round(t["合计"]);
  $("#s-ms-lab").textContent = `毫秒 · ${data.model.backend}`;

  const tb = $("#s-time"), tl = $("#s-time-legend");
  tb.replaceChildren();
  tl.replaceChildren();
  for (const [k, c] of TIME_PARTS) {
    tb.append(el("div", { style: `flex:${Math.max(t[k], 0.1)};background:${c}`, title: `${k} ${t[k]} ms` }));
    const s = el("span");
    s.append(el("i", { class: "sw", style: `background:${c}` }), document.createTextNode(`${k} ${Math.round(t[k])}`));
    tl.append(s);
  }

  const chips = $("#s-brands");
  chips.replaceChildren();
  for (const [b, n] of Object.entries(data.summary)) {
    const c = el("span", { class: "chip" });
    c.append(swatch(b), document.createTextNode(b + " "), el("b", {}, n));
    chips.append(c);
  }
  if (!v.length) chips.append(el("span", { class: "none" }, "没有检出车——可以把模型 A 阈值调低试试。"));

  const ens = data.detect_per_model.length > 1;
  $("#tab-models").hidden = !ens;
  if (!ens && view === "models") view = "final";
  $("#photo").src = data.image.data;
  $("#overlay").setAttribute("viewBox", `0 0 ${data.image.w} ${data.image.h}`);
  setView(view);
  renderCards();
}

function tag(g, x, y, text, fill, fs) {
  const t = el("svg:g", { class: "tag" });
  const tx = el("svg:text", { x: x + fs * 0.35, y: y + fs * 0.65, "font-size": fs }, text);
  const r = el("svg:rect", { x, y, height: fs * 1.3, rx: fs * 0.2, width: fs * 0.62 * text.length, fill });
  t.append(r, tx);
  g.append(t);
  requestAnimationFrame(() => {
    try {
      const w = tx.getComputedTextLength() + fs * 0.7;
      const nx = Math.max(0, Math.min(x, data.image.w - w));      // 标签不要伸出图片右边
      r.setAttribute("width", w);
      r.setAttribute("x", nx);
      tx.setAttribute("x", nx + fs * 0.35);
    } catch {}
  });
}

const NOTES = {
  final: "框的颜色 = 判出的品牌（灰色虚线 = Unknown）。标签里的分数 = 模型 A 置信度 × 品牌得分。",
  a: "模型 A 只做一件事：找出每一辆车（单类 E-bike）。标签是框的置信度。",
  crop: "每个车框四周外扩 10% 裁出来（浅蓝虚线），再交给模型 B。",
  models: "集成里每个模型 A 各自的检出（颜色 = 模型）。同一辆车的框按置信度加权平均，置信度 = 各模型之和 ÷ 模型数，所以只有多数模型都看到的车才会留下来。",
};

function drawOverlay() {
  if (!data) return;
  const ov = $("#overlay");
  ov.replaceChildren();
  const W = data.image.w, fs = Math.max(13, W / 58);
  const nModels = data.detect_per_model.length;
  $("#view-note").textContent = NOTES[view] + (view === "a" && nModels > 1 ? `括号里是 ${nModels} 个模型中检出它的个数。` : "");

  if (view === "models") {
    data.detect_per_model.forEach((m, k) => m.boxes.forEach((b, i) => {
      ov.append(el("svg:rect", { class: "box", x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1],
        stroke: MODEL_COLORS[k % MODEL_COLORS.length], "stroke-dasharray": k ? `${6 + k * 2} 4` : "",
        opacity: 0.35 + 0.65 * m.confs[i] }));
    }));
    data.detect_per_model.forEach((m, k) =>
      tag(ov, 8, 8 + k * fs * 1.5, `模型 ${k + 1}：${m.boxes.length} 个框`, MODEL_COLORS[k % MODEL_COLORS.length], fs * 0.8));
    return;
  }
  for (const c of data.vehicles) {
    const [x1, y1, x2, y2] = c.box;
    const g = el("svg:g", { "data-id": c.id });
    if (view === "crop") {
      const w = c.crop_box;
      g.append(el("svg:rect", { class: "box cropwin", x: w[0], y: w[1], width: w[2] - w[0], height: w[3] - w[1], stroke: "#86b9f1" }));
    }
    const stroke = view === "final" ? color(c.brand) : "#257de0";
    g.append(el("svg:rect", { class: "box", x: x1, y: y1, width: x2 - x1, height: y2 - y1, stroke,
      "stroke-dasharray": view === "final" && c.brand === "Unknown" ? "10 6" : "" }));
    const label = view === "final" ? `${c.id} ${c.brand} ${fmt(c.score)}`
      : `${c.id} · ${fmt(c.det_conf)}` + (nModels > 1 ? `（${c.n_models}/${nModels}）` : "");
    tag(g, x1, Math.max(0, y1), label, stroke, fs * 0.8);
    const hit = el("svg:rect", { class: "hit", x: x1, y: y1, width: x2 - x1, height: y2 - y1 });
    hit.addEventListener("mouseenter", () => highlight(c.id));
    hit.addEventListener("mouseleave", () => highlight(null));
    hit.addEventListener("click", () => document.getElementById(`card-${c.id}`)?.scrollIntoView({ behavior: "smooth", block: "center" }));
    g.append(hit);
    ov.append(g);
  }
}

function highlight(id) {
  document.querySelectorAll("#overlay g[data-id]").forEach((g) => {
    const on = id != null && Number(g.dataset.id) === id;
    g.classList.toggle("dim", id != null && !on);
    g.querySelectorAll(".box").forEach((b) => b.classList.toggle("hot", on));
  });
  document.querySelectorAll(".card").forEach((c) => c.classList.toggle("hot", id != null && Number(c.dataset.id) === id));
}

function barRow({ name, desc, tagText, val, max, col, off, thr }) {
  const row = el("div", { class: "feat" + (off ? " off" : "") });
  const n = el("div", { class: "feat-name" });
  n.append(el("b", {}, name));
  if (tagText) n.append(el("span", { class: "tagline" }, tagText));
  if (desc) n.append(el("span", { class: "feat-desc" }, desc));
  const bar = el("div", { class: "bar" });
  bar.append(el("i", { style: `width:${Math.min(100, (val / max) * 100)}%;background:${off ? "#c9c6bf" : col}` }));
  if (thr != null) bar.append(el("span", { class: "th", style: `left:${(thr / max) * 100}%`, title: `投票阈值 ${thr}` }));
  row.append(n, bar, el("span", { class: "num" }, fmt(val)));
  return row;
}

function renderCards() {
  const box = $("#cards");
  box.replaceChildren();
  const thr = data.params.vote_conf, nB = data.model.brand, nA = data.detect_per_model.length;
  if (!data.vehicles.length) return box.append(el("p", { class: "none" }, "没有检出车。"));
  for (const c of data.vehicles) {
    const card = el("article", { class: "card", id: `card-${c.id}`, "data-id": c.id, style: `--c:${color(c.brand)}` });
    card.addEventListener("mouseenter", () => highlight(c.id));
    card.addEventListener("mouseleave", () => highlight(null));

    const cw = el("div", { class: "card-crop" });
    cw.append(el("img", { src: c.crop.data, alt: `车 ${c.id} 的裁剪图` }));
    const svg = el("svg:svg", { viewBox: `0 0 ${c.crop.w} ${c.crop.h}` });
    for (const f of c.features) {
      const [x1, y1, x2, y2] = f.box;
      const r = el("svg:rect", { class: "fbox" + (f.used ? "" : " off"), x: x1, y: y1, width: x2 - x1, height: y2 - y1 });
      r.append(el("svg:title", {}, `${f.f} ${fmt(f.conf)}`));
      svg.append(r);
    }
    cw.append(svg);

    const body = el("div");
    const head = el("div", { class: "card-head" });
    const left = el("div");
    left.append(el("span", { class: "card-id" }, `车 ${c.id}`), swatch(c.brand), document.createTextNode(" "),
      el("span", { class: "badge", style: `color:${color(c.brand)}` }, c.brand));
    head.append(left, el("span", { class: "score" }, `输出分数 ${fmt(c.score)}`));
    body.append(head);
    const meta = [`模型 A 置信度 ${fmt(c.det_conf)}`];
    if (nA > 1) meta.push(`${c.n_models}/${nA} 个模型检出`);
    meta.push(`裁剪图 ${c.crop.src_w}×${c.crop.src_h}`);
    body.append(el("div", { class: "card-meta" }, meta.join(" · ")));

    if (data.model.whole) {
      body.append(el("div", { class: "sec-lab" }, nB > 1 ? `各品牌的概率（${nB} 个模型平均）` : "各品牌的概率"));
      const vb = el("div", { class: "votes" });
      Object.entries(c.scores).slice(0, 5).forEach(([b, s], i) => vb.append(barRow({ name: b, val: s, max: 1, col: i ? "#c9c6bf" : color(b) })));
      body.append(vb);
      body.append(el("div", { class: "formula" }, `输出分数 = 模型 A ${fmt(c.det_conf)} × ${c.brand} ${fmt(c.scores[c.brand])} = ${fmt(c.score)}`));
      const bt = el("button", { class: "link-btn look", type: "button" }, "它在看哪里");
      const img = cw.querySelector("img");
      bt.addEventListener("click", async () => {
        if (bt.dataset.on) { img.src = c.crop.data; delete bt.dataset.on; bt.textContent = "它在看哪里"; return; }
        if (!bt.dataset.heat) {
          bt.disabled = true; bt.textContent = "逐块遮挡中…";
          try {
            const fd = new FormData();
            fd.append("file", await (await fetch(c.crop.data)).blob(), "crop.jpg");
            fd.append("model", data.model.id); fd.append("brand", c.brand); fd.append("backend", $("#backend").value);
            const r = await fetch("/api/heatmap", { method: "POST", body: fd }), j = await r.json();
            if (!r.ok) throw new Error(j.detail);
            bt.dataset.heat = j.data;
          } catch (e) { bt.disabled = false; bt.textContent = "没算出来，再试一次"; return; }
          bt.disabled = false;
        }
        img.src = bt.dataset.heat; bt.dataset.on = 1; bt.textContent = "看原图";
      });
      body.append(bt);
      card.append(cw, body);
      box.append(card);
      continue;
    }
    body.append(el("div", { class: "sec-lab" }, nB > 1 ? `模型 B 检出的品牌特征（${nB} 个模型的平均置信度）` : "模型 B 检出的品牌特征"));
    if (!c.features.length) body.append(el("div", { class: "none" }, "一个特征都没检到 → Unknown"));
    const seen = new Set();
    for (const f of c.features) {
      const dup = seen.has(f.f);
      seen.add(f.f);
      const tags = [];
      if (dup) tags.push("重复，只算一次");
      if (nB > 1) tags.push(`${f.n_models}/${nB} 模型`);
      body.append(barRow({ name: f.f, desc: f.desc, tagText: tags.join(" · "), val: f.conf, max: 1, col: color(f.brand),
        off: !f.used || dup, thr }));
    }
    if (c.features.length && !c.features.some((f) => f.used))
      body.append(el("div", { class: "none" }, `都低于投票阈值 ${fmt(thr)} → Unknown`));

    const scores = Object.entries(c.scores);
    if (scores.length) {
      body.append(el("div", { class: "sec-lab" }, "投票：按品牌汇总"));
      const vb = el("div", { class: "votes" });
      const max = Math.max(1, ...scores.map((s) => s[1]));
      for (const [b, s] of scores) vb.append(barRow({ name: b, val: s, max, col: color(b) }));
      body.append(vb);
      body.append(el("div", { class: "formula" },
        `输出分数 = 模型 A ${fmt(c.det_conf)} × ${c.brand} 占比 ${fmt(c.share)} = ${fmt(c.score)}`));
    }
    card.append(cw, body);
    box.append(card);
  }
}

function download() {
  if (!data) return;
  const strip = JSON.parse(JSON.stringify(data));
  delete strip.image.data;
  strip.vehicles.forEach((v) => delete v.crop.data);
  const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(strip, null, 1)], { type: "application/json" })),
    download: `${(current?.name || "result").replace(/\.[^.]+$/, "")}_识别结果.json` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

init();
