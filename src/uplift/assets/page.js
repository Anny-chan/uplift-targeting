(() => {
  "use strict";

  const payload = JSON.parse(document.getElementById("data").textContent);
  const S = payload.summary;
  const META = S.meta;
  const OUT = S.outcomes;
  const OUTCOMES = Object.keys(OUT);
  const METHODS = Object.keys(S.methods);
  const NS = "http://www.w3.org/2000/svg";
  const MINUS = "−";
  const state = { outcome: OUTCOMES[0], share: 20, price: 0, focus: null, pick: null };

  /* ---------- small helpers ---------- */
  const $ = (selector, root = document) => root.querySelector(selector);

  function setAttrs(node, attrs) {
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value == null || value === false) continue;
      if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
  }
  function add(node, kids) {
    for (const kid of kids.flat()) {
      if (kid == null || kid === false) continue;
      node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return node;
  }
  const h = (tag, attrs, ...kids) => {
    const node = document.createElement(tag);
    setAttrs(node, attrs);
    return add(node, kids);
  };
  const s = (tag, attrs, ...kids) => {
    const node = document.createElementNS(NS, tag);
    setAttrs(node, attrs);
    return add(node, kids);
  };

  // A number the data could not give arrives as null: show "n/a", never a made-up zero.
  const missing = (x) => x == null || Number.isNaN(x);
  const fixed = (x, d) =>
    Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const num = (x, d = 1) => (missing(x) ? "n/a" : (x < 0 && Number(fixed(x, d)) !== 0 ? MINUS : "") + fixed(x, d));
  const signed = (x, d = 1) => (missing(x) ? "n/a" : (x < 0 && Number(fixed(x, d)) !== 0 ? MINUS : "+") + fixed(x, d));
  const count = (x) => Math.round(x).toLocaleString("en-US");
  const pct = (x, d = 0) => (missing(x) ? "n/a" : `${x < 0 && Number((x * 100).toFixed(d)) !== 0 ? MINUS : ""}${Math.abs(x * 100).toFixed(d)}%`);
  const rangeText = (st, f) => (st && st.lo != null && st.hi != null ? `${f(st.lo)} to ${f(st.hi)}` : "");
  const colorOf = (key) => `var(--c-${key})`;
  const cur = () => OUT[state.outcome];
  const labelOf = (m) => (cur().labels && cur().labels[m]) || S.methods[m].label;

  function niceTicks(lo, hi, want) {
    const span = hi - lo || 1;
    const rough = span / want;
    const mag = Math.pow(10, Math.floor(Math.log10(rough)));
    const err = rough / mag;
    const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  /* ---------- the tooltip shared by the charts ---------- */
  function tipFor(host) {
    let tip = host.querySelector(".tip");
    if (!tip) {
      tip = h("div", { class: "tip", role: "status" });
      tip.hidden = true;
      host.append(tip);
    }
    return tip;
  }
  function showTip(host, tip, x, y, content) {
    tip.replaceChildren(...content);
    tip.hidden = false;
    const room = host.clientWidth - tip.offsetWidth - 4;
    tip.style.left = `${Math.max(0, x + 14 > room ? x - tip.offsetWidth - 14 : x + 14)}px`;
    tip.style.top = `${Math.max(0, y)}px`;
  }

  /* ---------- line chart: lines over "share of the audience", with an optional 95% band ---------- */
  function lineChart(host, o) {
    host.replaceChildren(h("div", { class: "ytitle", text: o.yTitle }));
    const W = Math.max(280, Math.floor(host.clientWidth || 640));
    const H = Math.round(Math.max(250, Math.min(400, W * 0.52)));
    const m = { t: 12, r: 14, b: 48, l: 52 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    let lo = 0;
    let hi = 0;
    for (const sr of o.series) {
      for (const list of [sr.values, sr.lo, sr.hi]) {
        for (const v of list || []) if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      }
    }
    const pad = (hi - lo) * 0.07 || 1;
    hi += pad;
    if (lo < 0) lo -= pad;
    const X = (i) => m.l + (i / 100) * pw;
    const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * ph;

    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria, tabindex: "0" });
    for (const t of niceTicks(lo, hi, 5)) {
      svg.append(s("line", { class: t === 0 ? "axisline" : "gridline", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
      svg.append(s("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end", text: o.yFmt(t) }));
    }
    for (const i of [0, 20, 40, 60, 80, 100]) {
      svg.append(s("text", { x: X(i), y: H - m.b + 18, "text-anchor": i === 0 ? "start" : i === 100 ? "end" : "middle", text: `${i}%` }));
    }
    svg.append(s("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", text: o.xTitle }));

    const dim = (sr) => (state.focus && state.focus !== sr.key && sr.key !== "random" ? 0.22 : 1);
    for (const sr of o.series) {
      if (sr.band && sr.lo && sr.hi) {
        const up = sr.hi.map((v, i) => `${X(i)},${Y(v)}`);
        const down = sr.lo.map((v, i) => `${X(i)},${Y(v)}`).reverse();
        svg.append(s("polygon", { points: [...up, ...down].join(" "), style: `fill:${sr.color};opacity:0.16` }));
      }
    }
    for (const sr of o.series) {
      const d = sr.values.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
      svg.append(s("path", { d, style: `fill:none;stroke:${sr.color};stroke-width:${sr.width};stroke-linejoin:round;stroke-linecap:round;opacity:${dim(sr)}${sr.dash ? `;stroke-dasharray:${sr.dash}` : ""}` }));
    }
    // Name the lines where they are far apart: the random line low on the right, the winner where it
    // is furthest from the random line. (At 100% every line ends on the same point.)
    const baseline = o.series.find((x) => x.key === "random");
    const labelSpot = (sr) => {
      if (sr.key === "random") return { i: 76, dy: 17 };
      let at = 30;
      let far = -Infinity;
      for (let i = 8; i <= 92; i++) {
        const gap = Math.abs(sr.values[i] - (baseline ? baseline.values[i] : 0));
        if (gap > far) { far = gap; at = i; }
      }
      return { i: at, dy: -10 };
    };
    for (const sr of o.series.filter((x) => x.direct)) {
      const spot = labelSpot(sr);
      const x = Math.min(Math.max(X(spot.i), m.l + 44), W - m.r - 44);
      svg.append(s("text", { class: "label-strong", x, y: Y(sr.values[spot.i]) + spot.dy, "text-anchor": "middle", text: sr.label }));
    }
    if (o.marker) {
      const right = o.marker.at > 70;
      svg.append(s("line", { x1: X(o.marker.at), x2: X(o.marker.at), y1: m.t, y2: m.t + ph, style: "stroke:var(--ink);stroke-width:1.5;stroke-dasharray:3 4" }));
      svg.append(s("text", { class: "label-strong", x: X(o.marker.at) + (right ? -6 : 6), y: m.t + ph - 8, "text-anchor": right ? "end" : "start", text: o.marker.label }));
    }

    const cross = s("line", { y1: m.t, y2: m.t + ph, style: "stroke:var(--ink);stroke-width:1;opacity:0" });
    svg.append(cross);
    const catcher = s("rect", { x: m.l, y: m.t, width: pw, height: ph, style: "fill:transparent" });
    svg.append(catcher);
    host.append(svg);

    const tip = tipFor(host);
    const show = (i) => {
      i = Math.max(0, Math.min(100, i));
      cross.setAttribute("x1", X(i));
      cross.setAttribute("x2", X(i));
      cross.style.opacity = 1;
      const rows = [...o.series].sort((a, b) => b.values[i] - a.values[i]);
      showTip(host, tip, X(i), m.t, [
        h("div", { text: `Top ${i}% of the audience` }),
        ...rows.map((sr) =>
          h("div", {}, h("span", { class: "dot", style: `--sw:${sr.color}` }), `${sr.label}: `, h("b", { text: o.yFmt(sr.values[i], true) }),
            sr.band && sr.lo ? ` (${o.yFmt(sr.lo[i], true)} to ${o.yFmt(sr.hi[i], true)})` : ""),
        ),
      ]);
      return i;
    };
    const at = (event) => {
      const box = svg.getBoundingClientRect();
      return Math.round(((event.clientX - box.left) / box.width * W - m.l) / pw * 100);
    };
    let idx = 50;
    catcher.addEventListener("pointermove", (e) => { idx = show(at(e)); });
    catcher.addEventListener("pointerdown", (e) => { idx = show(at(e)); });
    const leave = () => { tip.hidden = true; cross.style.opacity = 0; };
    catcher.addEventListener("pointerleave", leave);
    svg.addEventListener("blur", leave);
    svg.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { idx = show(idx + 1); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { idx = show(idx - 1); e.preventDefault(); }
      else if (e.key === "Escape") leave();
    });
  }

  function dataTable(host, series, fmt) {
    const steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
    host.replaceChildren(
      h("div", { class: "scroll" },
        h("table", {},
          h("thead", {}, h("tr", {}, h("th", { text: "Share of audience" }), ...series.map((sr) => h("th", { text: sr.label })))),
          h("tbody", {}, ...steps.map((i) =>
            h("tr", {}, h("td", { text: `${i}%` }), ...series.map((sr) => h("td", { text: fmt(sr.values[i]) + (sr.band && sr.lo ? ` (${fmt(sr.lo[i])} to ${fmt(sr.hi[i])})` : "") }))))))),
    );
  }

  /* ---------- 1. the hero: the slider, the strip and the two big numbers ---------- */
  function renderSwitch() {
    const host = $("#outcome-switch");
    host.querySelectorAll("label").forEach((n) => n.remove());
    for (const key of OUTCOMES) {
      host.append(h("label", {},
        h("input", { type: "radio", name: "outcome", value: key, checked: key === state.outcome, onchange: () => { state.outcome = key; state.pick = null; renderAll(); } }),
        h("span", { text: `${OUT[key].label}s` })));
    }
  }

  function renderHero() {
    const o = cur();
    const w = o.winner;
    const r = o.results[w];
    const i = state.share;
    const total = r.curve.value[100];
    const model = r.curve.value[i];
    const random = o.random.value[i];
    $("#share-out").textContent = `${i}%`;
    $("#who").textContent = `picked by "${labelOf(w)}", the method that did best on separate validation users.`;
    $(".strip-box").style.setProperty("--cut", `${i}%`);
    $("#model-num").textContent = num(model);
    const band = r.curve.lo && r.curve.hi ? ` (95% range ${num(r.curve.lo[i])} to ${num(r.curve.hi[i])})` : "";
    $("#model-cap").textContent = `extra ${o.noun} for every 1,000 people in the audience, if only the top ${i}% see the ad${band}`;
    $("#random-num").textContent = num(random);
    $("#random-cap").textContent = `extra ${o.noun} for every 1,000 people, if a random ${i}% see the ad instead`;
    let share = "";
    if (total > 0 && model / total > 1.0005) {
      share = ` The top ${i}% finds ${pct(model / total)} of the extra ${o.noun} the ad creates in total. That is possible because further down the list the ad does more harm than good.`;
    } else if (total > 0) {
      share = ` The top ${i}% holds ${pct(model / total)} of all the extra ${o.noun} the ad creates. Picking at random would find ${i}%.`;
    }
    $("#share-help").textContent = `"Extra" means caused by the ad: the rate among people who could see it minus the rate among people who could not. These numbers come from ${count(S.meta.split.test)} test users the models never saw.${share}`;

    const strip = $("#strip");
    const vals = r.tenths.value;
    const max = Math.max(1e-9, ...vals.filter((v) => v != null));
    const d = max < 10 ? 1 : 0;
    strip.replaceChildren(...vals.map((v, j) => {
      const u = v == null ? 0 : v / max;
      const cls = v == null ? "flat" : v < -0.04 * max ? "neg" : Math.abs(u) < 0.1 ? "flat" : u < 0.4 ? "pos0" : u < 0.75 ? "pos1" : "pos2";
      const range = r.tenths.lo ? ` (95% range ${num(r.tenths.lo[j], d)} to ${num(r.tenths.hi[j], d)})` : "";
      const text = v == null ? "n/a" : signed(v, d);
      return h("div", { class: `cell ${cls}`, title: `Tenth ${j + 1} of the ranking: the ad caused ${text} extra ${o.noun} per 1,000 people${range}`, text: v == null ? "–" : signed(v, d) });
    }));
  }

  /* ---------- 2. the gain curves ---------- */
  function renderCurve() {
    const o = cur();
    const series = METHODS.map((m) => ({
      key: m, label: labelOf(m), color: colorOf(m), values: o.results[m].curve.value,
      lo: o.results[m].curve.lo, hi: o.results[m].curve.hi, band: m === o.winner,
      width: m === o.winner ? 3.2 : 1.8, direct: m === o.winner,
    }));
    series.push({ key: "random", label: "Random order", color: colorOf("random"), values: o.random.value, lo: o.random.lo, hi: o.random.hi, width: 2, dash: "6 5", direct: true });
    $("#curve-note").textContent = `Each line sorts the test users from "the ad should change this person most" to "least" and shows what you get by showing the ad to the top part of the list. The straight dashed line is what random picking gives. The shaded band is the 95% range for the winner, "${labelOf(o.winner)}".`;
    const legend = $("#curve-legend");
    legend.replaceChildren(...series.map((sr) =>
      h("button", { type: "button", "aria-pressed": String(state.focus === sr.key), onclick: () => { state.focus = state.focus === sr.key ? null : sr.key; renderCurve(); } },
        h("span", { class: `swatch${sr.dash ? " dashed" : ""}`, style: `--sw:${sr.color}` }), sr.label)));
    const yFmt = (v, tip) => (tip ? num(v, 1) : num(v, Math.abs(v) < 10 && v !== 0 ? 1 : 0));
    lineChart($("#curve-chart"), {
      series, yFmt, aria: `Extra ${o.noun} per 1,000 people against the share of the audience shown the ad, for each method and for random order`,
      xTitle: "Share of the audience shown the ad", yTitle: `Extra ${o.noun} per 1,000 people`,
    });
    dataTable($("#curve-table"), series, (v) => num(v, 1));
  }

  /* ---------- 3. what is it worth ---------- */
  function renderMoney() {
    const o = cur();
    const w = o.winner;
    const c = o.results[w].curve;
    const total = c.value[100];
    const base = total > 0 ? 1000 / total : 100; // price at which showing everyone just breaks even
    const mult = Math.pow(4, state.price / 100);
    const price = base * mult;
    const digits = price < 10 ? 1 : 0;
    document.querySelectorAll(".noun-one").forEach((n) => { n.textContent = o.noun.replace(/s$/, ""); });
    $("#price-out").textContent = num(price, digits);
    const profit = (list) => list.map((v, i) => price * v - 10 * i);
    const win = profit(c.value);
    const rand = profit(o.random.value);
    let best = 0;
    win.forEach((v, i) => { if (v > win[best]) best = i; });
    const all = win[100];
    $("#price-help").textContent = Math.abs(state.price) < 2
      ? "At this price, showing the ad to everyone just breaks even."
      : `At this price, showing the ad to everyone gains ${signed(all, 0)} points per 1,000 people.`;
    const series = [
      { key: w, label: labelOf(w), color: colorOf(w), values: win, lo: c.lo ? profit(c.lo) : null, hi: c.hi ? profit(c.hi) : null, band: true, width: 3.2, direct: true },
      { key: "random", label: "Random order", color: colorOf("random"), values: rand, width: 2, dash: "6 5", direct: true },
    ];
    const pays = win[best] > 0.5;
    $("#money-note").textContent = pays
      ? `Best choice at this price: show the ad to the top ${best}% of the audience, picked by "${labelOf(w)}". That gains about ${num(win[best], 0)} points per 1,000 people, against ${signed(all, 0)} for showing it to everyone.`
      : "At this price no share of the audience pays for itself, so the best choice is not to show the ad.";
    lineChart($("#money-chart"), {
      series, yFmt: (v) => num(v, 0), marker: pays ? { at: best, label: `best: top ${best}%` } : null,
      aria: `Gain per 1,000 people, in points, against the share of the audience shown the ad`,
      xTitle: "Share of the audience shown the ad", yTitle: "Gain per 1,000 people (points)",
    });
    dataTable($("#money-table"), series, (v) => num(v, 0));
  }

  /* ---------- 4. the tenths ---------- */
  function renderTenths() {
    const o = cur();
    const pick = $("#method-pick");
    state.pick = state.pick && o.results[state.pick] ? state.pick : o.winner;
    pick.replaceChildren(...METHODS.map((m) => h("option", { value: m, selected: m === state.pick, text: labelOf(m) + (m === o.winner ? " (winner)" : "") })));
    pick.onchange = () => { state.pick = pick.value; renderTenths(); };
    const r = o.results[state.pick];
    const vals = r.tenths.value;
    const host = $("#tenths-chart");
    host.replaceChildren();
    const W = Math.max(280, Math.floor(host.clientWidth || 640));
    const H = Math.round(Math.max(240, Math.min(380, W * 0.5)));
    const m = { t: 14, r: 10, b: 50, l: 52 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    let lo = 0;
    let hi = 0;
    for (const list of [vals, r.tenths.lo, r.tenths.hi]) for (const v of list || []) if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const pad = (hi - lo) * 0.08 || 1;
    hi += pad;
    if (lo < 0) lo -= pad;
    const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * ph;
    const slot = pw / 10;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `The ad's measured effect in each tenth of the audience, for ${labelOf(state.pick)}` });
    for (const t of niceTicks(lo, hi, 5)) {
      svg.append(s("line", { class: t === 0 ? "axisline" : "gridline", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }));
      svg.append(s("text", { x: m.l - 8, y: Y(t) + 4, "text-anchor": "end", text: num(t, Math.abs(hi) < 10 ? 1 : 0) }));
    }
    const tip = tipFor(host);
    vals.forEach((v, j) => {
      if (v == null) return;
      const cx = m.l + slot * (j + 0.5);
      const bw = slot * 0.62;
      const g = s("g", {});
      g.append(s("rect", { x: cx - bw / 2, y: Math.min(Y(0), Y(v)), width: bw, height: Math.max(1, Math.abs(Y(v) - Y(0))), rx: 2, style: `fill:${v < 0 ? "var(--neg)" : "var(--pos-1)"}` }));
      if (r.tenths.lo) {
        g.append(s("line", { x1: cx, x2: cx, y1: Y(r.tenths.lo[j]), y2: Y(r.tenths.hi[j]), style: "stroke:var(--ink);stroke-width:1.5" }));
        for (const e of [r.tenths.lo[j], r.tenths.hi[j]]) g.append(s("line", { x1: cx - 4, x2: cx + 4, y1: Y(e), y2: Y(e), style: "stroke:var(--ink);stroke-width:1.5" }));
      }
      g.append(s("rect", { x: cx - slot / 2, y: m.t, width: slot, height: ph, style: "fill:transparent" }));
      const text = `${num(v, 1)} extra ${o.noun} per 1,000 people${r.tenths.lo ? ` (${num(r.tenths.lo[j], 1)} to ${num(r.tenths.hi[j], 1)})` : ""}`;
      const on = () => showTip(host, tip, cx, m.t, [h("div", { text: `Tenth ${j + 1} of the ranking` }), h("b", { text })]);
      g.addEventListener("pointerenter", on);
      g.addEventListener("pointermove", on);
      g.addEventListener("pointerleave", () => { tip.hidden = true; });
      g.append(s("title", { text: `Tenth ${j + 1}: ${text}` }));
      svg.append(g);
      svg.append(s("text", { x: cx, y: H - m.b + 18, "text-anchor": "middle", text: String(j + 1) }));
    });
    svg.append(s("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", text: "Tenth of the audience (1 = shown the ad first)" }));
    host.prepend(svg);
    host.prepend(h("div", { class: "ytitle", text: `The ad's effect: extra ${o.noun} per 1,000 people` }));
    const first = vals[0];
    const last = vals[9];
    $("#tenths-note").textContent = first != null && last != null
      ? `For "${labelOf(state.pick)}", the ad caused ${num(first, 1)} extra ${o.noun} per 1,000 people in the first tenth and ${num(last, 1)} in the last tenth. The lines are 95% ranges.`
      : "";
  }

  /* ---------- 5. all methods side by side ---------- */
  function renderMethods() {
    $("#methods-plain").replaceChildren(...METHODS.map((m) =>
      h("div", {},
        h("dt", {}, h("span", { class: "dot", style: `--sw:${colorOf(m)}` }), labelOf(m)),
        h("dd", { text: S.methods[m].plain }))));
  }

  function renderTable() {
    const o = cur();
    const ks = Object.keys(o.results[METHODS[0]].uplift_at);
    const show = ["0.1", "0.2", "0.3"].filter((k) => ks.includes(k));
    const mid = show.includes("0.2") ? "0.2" : show[0];
    const cell = (st, f) =>
      h("td", {}, h("span", { text: f(st.value) }), st.lo != null && st.hi != null ? h("small", { text: `${f(st.lo)} to ${f(st.hi)}` }) : null);
    const name = (key, text, winner) =>
      h("td", {}, h("span", { class: "nw" }, h("span", { class: "dot", style: `--sw:${colorOf(key)}` }), h("b", { text })), winner ? h("span", { class: "tag", text: "winner" }) : null);
    const rows = METHODS.map((m) => {
      const r = o.results[m];
      return h("tr", { class: m === o.winner ? "winner" : "" },
        name(m, labelOf(m), m === o.winner),
        cell(r.qini, (v) => num(v, 3)),
        cell(r.capture_at[mid], (v) => pct(v)),
        ...show.map((k) => cell(r.uplift_at[k], (v) => num(v, 1))),
        h("td", {}, r.placebo
          ? [h("span", { text: signed(r.placebo.shuffled_mean, 3) }), h("small", { text: `largest ${num(r.placebo.shuffled_largest, 3)}` })]
          : "\u2013"));
    });
    const everyone = o.results[o.winner].curve.value[100];
    const randomRow = h("tr", {},
      name("random", "Random order", false),
      h("td", { text: "0" }), h("td", { text: pct(Number(mid)) }),
      ...show.map(() => h("td", { text: num(everyone, 1) })), h("td", { text: "\u2013" }));
    $("#methods-table").replaceChildren(h("table", {},
      h("thead", {}, h("tr", {},
        h("th", { text: "Method" }), h("th", { text: "Qini score" }), h("th", { text: `Share of all extra ${o.noun} found in the top ${Number(mid) * 100}%` }),
        ...show.map((k) => h("th", { text: `Extra ${o.noun} per 1,000 shown the ad, top ${Number(k) * 100}%` })),
        h("th", { text: "Qini score with shuffled ad flags" }))),
      h("tbody", {}, randomRow, ...rows)));
    const diff = o.differences && o.differences[`${o.winner}_minus_response`];
    const versus =
      o.winner !== "response" && diff
        ? `The winner, "${labelOf(o.winner)}", minus the shortcut, "${labelOf("response")}": Qini score ${signed(diff.qini.value, 3)}${diff.qini.lo != null ? ` (95% range ${signed(diff.qini.lo, 3)} to ${signed(diff.qini.hi, 3)})` : ""}. `
        : "";
    $("#methods-note").textContent = versus + "The small grey numbers under each value are its 95% range. The Qini score is the area between a method's curve and the random line, as a share of everything the ad achieves: 0 means no better than random, higher is better. The last column repeats the Qini score after the ad flags were shuffled among the test users, which destroys any real effect. It should be near 0. It is the check that the scoring cannot find patterns in noise.";
  }

  /* ---------- 6. checks, robustness, limits, credits ---------- */
  function renderChecks() {
    const words = { ok: "OK", warn: "Look", fail: "Failed", info: "Info" };
    const health = META.health || { checks: [] };
    $("#checks-list").replaceChildren(h("ul", { class: "checks" }, ...health.checks.map((c) =>
      h("li", {}, h("span", { class: `badge ${c.status}`, text: words[c.status] || c.status }), h("span", {}, h("b", { text: /[.?!]$/.test(c.name) ? `${c.name} ` : `${c.name}. ` }), c.detail)))));

    const o = cur();
    const rob = o.robustness;
    const parts = [];
    const note = weightedNote(o);
    if (note) parts.push(h("p", { class: "note" }, h("b", { text: "Re-check with weights. " }), note));
    if (rob.seeds.length >= 2) {
      parts.push(
        h("p", { class: "note", text: `The whole experiment was repeated with ${rob.seeds.length} different random cuts of the users (seeds ${rob.seeds.join(", ")}). The Qini score on the test users for each cut:` }),
        h("div", { class: "scroll" }, h("table", {},
          h("thead", {}, h("tr", {}, h("th", { text: "Method" }), ...rob.seeds.map((sd) => h("th", { text: `Seed ${sd}` })))),
          h("tbody", {}, ...METHODS.map((m) => h("tr", {}, h("td", { text: labelOf(m) }), ...rob.qini[m].map((v) => h("td", { text: v == null ? "n/a" : num(v, 3) }))))),
          h("tfoot", {}, h("tr", {}, h("td", { text: "Winner on validation users" }), ...rob.winners.map((w) => h("td", { text: labelOf(w) })))))));
    }
    $("#robust").replaceChildren(...parts);
  }

  /* The re-check with weights that even out small gaps between the ad group and the control group. */
  function weightedNote(o) {
    const w = o.weighted;
    if (!w) return null;
    const eff = w.effect_per_1000;
    const plainGap = (o.differences || {})[`${o.winner}_minus_response`];
    const gap = w.winner_minus_response;
    const balance = ((META.health || { checks: [] }).checks || []).find((c) => c.name === "Ad group and control group look alike");
    const why = balance && balance.status !== "ok"
      ? "The two groups were not perfectly alike on every feature (see the checks above), so each test user was also counted with a weight that evens this out"
      : "As a precaution against small differences between the two groups, each test user was also counted with a weight that evens them out";
    const bits = [
      `${why}: a user who was less likely than most to be in their group counts a little more. With the weights, the ad's average effect on the test users is ${signed(eff.weighted.value, 2)} extra ${o.noun} per 1,000 users${eff.weighted.lo != null ? ` (95% range ${signed(eff.weighted.lo, 2)} to ${signed(eff.weighted.hi, 2)})` : ""}, against ${signed(eff.plain.value, 2)} without them.`,
    ];
    if (gap && plainGap) bits.push(`The winner, "${labelOf(o.winner)}", is ahead of the shortcut, "${labelOf("response")}", by a Qini score of ${signed(gap.value, 3)} with the weights and ${signed(plainGap.qini.value, 3)} without.`);
    if (w.weights) bits.push(`For 98% of the test users the weight is between ${num(w.weights.p01, 2)} and ${num(w.weights.p99, 2)} (1 means no change; the extremes are ${num(w.weights.min, 2)} and ${num(w.weights.max, 2)}).`);
    bits.push(w.same_order ? "The methods come out in the same order." : "The methods come out in a different order.");
    bits.push(`The rule fixed in advance was: the conclusions hold if the order stays the same and the winner's lead stays inside its original 95% range. Result: they ${w.holds ? "hold" : "do not fully hold"}.`);
    return bits.join(" ");
  }

  function renderLimits() {
    const conv = OUT.conversion;
    const balance = ((META.health || { checks: [] }).checks || []).find((c) => c.name === "Ad group and control group look alike");
    const items = [
      "Criteo anonymized the 12 features and mixed their values by a random projection. A method can rank people, but nobody can say what a feature means or why a person ranks high.",
      "The data come from several of Criteo's incrementality tests, in which a random part of the audience was kept from seeing ads. The dataset page does not say which advertisers or countries they were, so these results may not carry over to another company, product, country or year.",
      balance && balance.status !== "ok" ? "The group that could see the ad and the group that could not were not perfectly alike on every feature (see \"What was checked\"). The weights re-check corrects for the differences the 12 features show. It cannot correct for anything they do not show." : null,
      "\"Could see the ad\" is not the same as \"saw the ad\". Everything here compares the group that was allowed to be shown the ad with the group that was held back. That is the fair comparison, because the split was random. Who actually saw the ad was not random.",
      conv ? `Purchases are rare (${num(conv.effect.rate_control * 1000, 1)} per 1,000 people in the group that could not see the ad), so the purchase results are noisier than the visit results.` : null,
      "The prices on this page are yours to set. The data has no costs or revenues.",
      "The 95% ranges show how much the numbers move if the test users are redrawn. They do not cover everything that could go wrong in real use. Repeating the whole experiment on different random cuts of the users, as the table above does, shows how much depends on the cut.",
    ].filter(Boolean);
    $("#limits-list").replaceChildren(...items.map((t) => h("li", { text: t })));
  }

  function renderCredits() {
    const d = META.data || {};
    const lines = [
      h("p", { text: d.credit || "" }),
      d.licence ? h("p", {}, `Data licence: ${d.licence}. This site and repository hold no copy of the data, only numbers computed from it. Source: `, h("a", { href: d.source, text: d.source })) : null,
      h("p", {}, "Code and method: ", h("a", { href: payload.site.repo, text: payload.site.repo }), `. Settings ${META.config_id}, built ${META.generated_at}${d.sha256 ? `, data file fingerprint ${d.sha256.slice(0, 12)}` : ""}.`),
    ];
    $("#credits").replaceChildren(...lines.filter(Boolean));
    $("#repo-link").href = payload.site.repo;
  }

  function renderBanner() {
    const b = $("#banner");
    if (META.demo) { b.textContent = "Demo: every number on this page comes from made-up users, not from the real experiment."; b.hidden = false; }
    else if (META.sample) { b.textContent = `Quick check on ${count(META.users)} users. This is not the final result.`; b.hidden = false; }
  }

  function renderAll() {
    renderSwitch();
    renderMethods();
    renderHero();
    renderCurve();
    renderMoney();
    renderTenths();
    renderTable();
    renderChecks();
  }

  renderBanner();
  renderLimits();
  renderCredits();
  renderAll();
  $("#share").addEventListener("input", (e) => { state.share = Number(e.target.value); renderHero(); });
  $("#price").addEventListener("input", (e) => { state.price = Number(e.target.value); renderMoney(); });
  let queued = false;
  new ResizeObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; renderCurve(); renderMoney(); renderTenths(); });
  }).observe(document.body);
})();
