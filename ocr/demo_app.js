import { outputRows, pageText, allText, automaticItems } from "/demo_output.mjs";

const $ = (id) => document.getElementById(id);
const el = (name, cls, text) => {
  const element = document.createElement(name);
  if (cls) element.className = cls;
  if (text != null) element.textContent = text;
  return element;
};
const icon = (name) => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
};
const button = (text, fn, cls) => {
  const node = el("button", cls, text);
  node.onclick = fn;
  return node;
};
const kinds = {
  amount: "金額",
  id: "番号・コード",
  account: "口座・長い番号",
  date: "日付",
  jp_line: "和文・混在行",
};
const sources = {
  line: "検出行",
  expected: "期待欄",
  cell: "表セル",
  column: "列見出し",
  dropped: "除外領域",
  label: "項目名の右",
  residual: "未割当",
};
const autoActionNames = {
  single_replace: "単一行置換",
  fragment_replace: "分割行統合",
  spanning_split: "結合行分割",
  missing_add: "未検出追記",
};
const skips = {
  limit: "再読上限",
  size: "範囲外",
  routine: "通常行",
  vertical: "縦書き",
  empty_cells: "印字のないセル",
  residual_limit: "印字探索の上限",
};
const examples = {
  "tune-0000-fax.png": "振込台帳（FAX）",
  "photo.png": "支払明細（撮影）",
  "print.png": "支払明細（印刷）",
};
const panels = ["lines", "assist", "tables", "seals"];
const controls = ["profile", "do-seal", "do-table", "do-assist", "workers"];
const opts = () => ({
  profile: $("profile").value,
  seal: $("do-seal").checked,
  table: $("do-table").checked,
  assist: $("do-assist").checked,
  workers: +$("workers").value,
});
const current = () => pages[index];
const result = () => current()?.result;
const cropId = (item) => "item-" + item.id;
const dataOK = (page) => !!page?.result && !page.result.error;
const itemTriage = (item, appliedSet) =>
  appliedSet.has(item)
    ? "adopted"
    : item.triage === "matched" || item.status === "一致"
      ? "matched"
      : "rejected";
const triageCounts = (page) => {
  const items = page?.result?.assist?.items || [];
  const applied = new Set(automaticItems(page?.result));
  let adopted = 0,
    matched = 0,
    rejected = 0;
  for (const it of items) {
    const t = itemTriage(it, applied);
    if (t === "adopted") adopted++;
    else if (t === "matched") matched++;
    else rejected++;
  }
  return { adopted, matched, rejected, total: items.length, applied };
};

let pages = [],
  index = 0,
  epoch = 0,
  busy = false,
  lastOptions;
let info,
  sampleNames,
  activeSample = "",
  timeout,
  controller;
let zoom = 1,
  panel = "lines",
  activeStage = "final",
  hover = null,
  focusBox = null,
  focusLabel = "",
  previewPage = null,
  drawing = 0;
let visibleItems = [],
  markerHits = [];

function status(text, error = false) {
  $("msg").textContent = text;
  $("msg").classList.toggle("error", error);
  $("msg").hidden = !text;
}
function toast(text) {
  clearTimeout(timeout);
  $("toast").textContent = text;
  $("toast").hidden = false;
  timeout = setTimeout(() => ($("toast").hidden = true), 3000);
}
async function request(path, data) {
  const options = { signal: controller?.signal };
  if (data != null) Object.assign(options, { method: "POST", body: data });
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok || value.error) throw Error(value.error || "文書を読み込めませんでした");
  return value;
}
function exportControls() {
  const ok = dataOK(current());
  const allOk = !busy && pages.length > 0 && pages.every(dataOK);
  $("copy").disabled = !ok;
  $("saveText").disabled = !allOk;
  $("saveJson").disabled = !allOk;
  $("saveText").querySelector("span").textContent =
    pages.length > 1 ? "全ページの最終テキストを保存" : "最終テキストを保存";
}
function progress(run) {
  busy = run;
  $("progress").hidden = !run;
  $("rerun").disabled = run || !pages.length;
  exportControls();
}
function begin() {
  controller?.abort();
  controller = new AbortController();
  ++epoch;
  progress(true);
  return epoch;
}
function fail(id, error) {
  if (id !== epoch) return;
  progress(false);
  status(error.message || String(error), true);
}
function createPage(doc, i, name) {
  return {
    doc: doc.doc_id,
    page: i,
    name: name || doc.name + (doc.pages > 1 ? "　" + (i + 1) + " / " + doc.pages : ""),
    focus: null,
    scope: "all",
    lineMode: "final",
    result: null,
  };
}
function pageUrl(p) {
  return `/doc/page/${encodeURIComponent(p.doc)}/${p.page}`;
}
function updateBatch() {
  const batch = $("batch");
  batch.hidden = pages.length <= 1;
  if (batch.hidden) return;
  if (batch.children.length !== pages.length) {
    batch.replaceChildren();
    pages.forEach((p, i) => {
      const b = button(String(i + 1), () => {
        showPage(i);
        b.scrollIntoView({ block: "nearest", inline: "nearest" });
      });
      b.title = p.name;
      b.append(el("em"));
      batch.append(b);
    });
  }
  pages.forEach((p, i) => {
    const btn = batch.children[i];
    btn.setAttribute("aria-current", i === index ? "true" : "false");
    btn.setAttribute("aria-label", i + 1 + " ページ目 " + p.name);
    if (p.result?.error) btn.firstElementChild.textContent = "失敗";
    else if (!p.result) btn.firstElementChild.textContent = "…";
    else if (p.result.assist?.errors?.length) btn.firstElementChild.textContent = "補完エラー";
    else if (!p.result.assist) btn.firstElementChild.textContent = p.result.lines.length + " 行";
    else {
      const tc = triageCounts(p);
      btn.firstElementChild.textContent = [
        tc.adopted ? "採用 " + tc.adopted : "",
        tc.rejected ? "不採用 " + tc.rejected : "",
      ]
        .filter(Boolean)
        .join(" · ") || "一致";
    }
  });
}
function receive(k, value, id) {
  if (id !== epoch || !pages[k]) return;
  const page = pages[k];
  if (!value.error && lastOptions.assist && !value.assist) {
    value.assist = {
      state: "failed",
      items: [],
      errors: ["補完データが届きませんでした。初回OCRの結果を表示します"],
      skipped: {},
      triage_counts: { adopted: 0, matched: 0, rejected: 0 },
    };
  }
  if (value.assist?.auto_applied && automaticItems(value).length !== value.assist.auto_applied) {
    if (!Array.isArray(value.assist.errors)) value.assist.errors = [];
    value.assist.errors.push("自動採用の照合情報に不整合があるため、初回読みを保持しました");
    value.assist.auto_enabled = false;
  }
  page.result = value;
  const tc = triageCounts(page);
  page.scope = tc.adopted ? "adopted" : tc.rejected ? "rejected" : "all";
  updateBatch();
  if (index === k) showResult();
}
async function processPages(jobs, id, startIndex = 0) {
  if (id !== epoch || !jobs.length) return;
  pages = jobs;
  $("batch").replaceChildren();
  const settings = (lastOptions = opts());
  const start = performance.now();
  showPage(startIndex);
  const count = jobs.length;
  let completed = 0,
    workers = 1;
  const label = settings.assist ? "全体OCRと自動補完・自動仕分け" : "初回全体OCR";
  const showProgress = () => status(`${label}を実行中　${completed} / ${count} ページ`);
  showProgress();
  if (count === 1) {
    const p = jobs[0];
    const query = new URLSearchParams({
      doc: p.doc,
      page: p.page,
      profile: settings.profile,
      assist: +settings.assist,
      auto_apply: +settings.assist,
      seal: +settings.seal,
      table: +settings.table,
    });
    const response = await request("/run?" + query, "");
    receive(0, response, id);
  } else {
    const response = await fetch("/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...settings,
        auto_apply: settings.assist,
        jobs: jobs.map((p) => ({ doc: p.doc, page: p.page })),
      }),
      signal: controller.signal,
    });
    if (!response.ok) throw Error("一括処理を開始できませんでした");
    const reader = response.body.getReader(),
      decoder = new TextDecoder();
    let buffer = "";
    while (id === epoch) {
      const { done, value } = await reader.read();
      if (id !== epoch) return;
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = done ? "" : lines.pop();
      for (const line of lines)
        if (line.trim()) {
          const item = JSON.parse(line);
          if (item.error) throw Error(item.error);
          if (item.status === "ready") workers = item.workers;
          else if (item.r) {
            receive(item.k, item.r, id);
            completed++;
            showProgress();
          }
        }
      if (done) break;
    }
    if (completed !== count) throw Error("一部のページの処理結果が届きませんでした");
  }
  if (id !== epoch) return;
  progress(false);
  const seconds = ((performance.now() - start) / 1000).toFixed(2);
  const failed = pages.filter((p) => !dataOK(p)).length;
  const ms = `${count} ページ · ${workers} 並列 · ${seconds} 秒`;
  status(failed ? ms + "　処理失敗 " + failed + " ページ" : count > 1 ? ms : "", !!failed);
}
async function openFiles(files, sample = "") {
  if (!files.length && !sample) return;
  const id = begin();
  try {
    status("文書を開いています…");
    let name;
    if (sample) {
      const response = await fetch("/sample/" + sample, { signal: controller.signal });
      if (!response.ok) throw Error("見本を読み込めませんでした");
      files = [await response.blob()];
      name = sampleNames[+sample];
    }
    const jobs = [];
    for (const file of files) {
      const doc = await request(
        "/doc/open?name=" + encodeURIComponent(name || file.name || "貼り付け画像"),
        file,
      );
      if (epoch !== id) return;
      for (let i = 0; i < doc.pages; i++)
        jobs.push(createPage(doc, i, sample ? $("samples").selectedOptions[0].textContent : ""));
    }
    if (location.search) history.replaceState(null, "", location.pathname);
    activeSample = $("samples").value = sample;
    await processPages(jobs, id);
  } catch (e) {
    if (id === epoch) $("samples").value = activeSample;
    fail(id, e);
  }
}
async function rerun() {
  if (!pages.length) return;
  const id = begin();
  const jobs = pages.map((p) => createPage({ doc_id: p.doc }, p.page, p.name));
  try {
    await processPages(jobs, id, index);
  } catch (e) {
    fail(id, e);
  }
}
function showPage(i) {
  index = i;
  updateBatch();
  const page = current();
  $("name").title = $("name").textContent = page.name;
  $("open-fields").href = `/fields?doc=${encodeURIComponent(page.doc)}&page=${page.page}`;
  hover = previewPage = focusBox = null;
  focusLabel = "";
  zoom = 1;
  $("img").hidden = true;
  $("inner").style.width = $("inner").style.height = "0px";
  $("cv").width = 0;
  $("img").src = pageUrl(page);
  $("img")
    .decode()
    .then(() => {
      if (current() !== page) return;
      previewPage = page;
      $("img").hidden = false;
      fitImage();
      showCrop();
    })
    .catch(() => {
      if (current() === page) {
        previewPage = null;
        status("原画像を表示できません。文書を選び直してください", true);
      }
    });
  showResult();
}

const linkedLayers = { seals: "ts", tables: "tt" };
const layerPreferences = new Map();
function highlightStage(stage) {
  activeStage = stage;
  for (const node of $("pipeline").querySelectorAll(".stage")) {
    node.classList.toggle("current", node.dataset.stage === stage);
  }
}
function setPanel(target, stageHint = null) {
  const leaving = linkedLayers[panel];
  if (leaving && !layerPreferences.has(leaving)) $(leaving).checked = false;
  panel = target;
  const entering = linkedLayers[panel];
  if (entering && !layerPreferences.has(entering)) $(entering).checked = true;
  hover = null;
  panels.forEach((k) => {
    $(k).hidden = k !== target;
    const btn = document.querySelector('[data-panel="' + k + '"]');
    btn.setAttribute("aria-pressed", String(k === target));
  });
  if (stageHint) highlightStage(stageHint);
  else if (target === "lines") {
    highlightStage(current()?.lineMode === "raw" ? "ocr" : "final");
  } else if (target === "assist") {
    highlightStage("triage");
  }
  showCrop();
  footer();
  redraw();
}
function footer() {
  const page = current();
  if (!dataOK(page)) {
    $("outcome").textContent = "文書を読み取っています…";
    return;
  }
  if (panel === "tables") {
    $("outcome").textContent = "CSVは初回抽出の表構造をそのまま保持しています";
    return;
  }
  const a = page.result.assist;
  if (!a) {
    $("outcome").textContent = "自動補完オフ：初回全体OCRの出力を表示中";
    return;
  }
  const tc = triageCounts(page);
  $("outcome").textContent =
    `自動採用 ${tc.adopted} 件を最終出力へ反映 · 自動不採用 ${tc.rejected} 件は初回読み維持 · 初回一致 ${tc.matched} 件（人手操作なし）`;
}
function renderPipeline() {
  const container = $("pipeline");
  const page = current();
  const r = page?.result;
  if (!dataOK(page)) {
    container.hidden = true;
    container.replaceChildren();
    return;
  }
  container.hidden = false;
  container.replaceChildren();
  const a = r.assist;
  const ms = r.ms || {};
  const tc = triageCounts(page);
  const finalCount = outputRows(r).length;
  const makeStage = (id, stepLabel, title, mainText, subText, onClick) => {
    const card = el("div", "stage" + (activeStage === id ? " current" : ""));
    card.dataset.stage = id;
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    const head = el("div", "stageHead");
    head.append(el("span", "stepNum", stepLabel), el("strong", "", title));
    const body = el("div", "stageMain", mainText);
    const foot = el("div", "stageSub", subText);
    card.append(head, body, foot);
    card.onclick = onClick;
    card.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        onClick();
      }
    };
    return card;
  };
  const ocrMeta = [
    r.tables?.length ? `表 ${r.tables.length}` : "",
    r.seals?.length ? `押印 ${r.seals.length}` : "",
    r.side || r.up ? `回転 ${90 * +r.side + 180 * +r.up}°` : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const s1 = makeStage(
    "ocr",
    "Step 1",
    "初回全体OCR",
    `${r.lines.length} 行を検出`,
    (ms["OCR 合計"] != null ? `${ms["OCR 合計"]} ms` : "—") + (ocrMeta ? ` · ${ocrMeta}` : ""),
    () => {
      current().lineMode = a ? "diff" : "raw";
      if (!layerPreferences.has("tb")) $("tb").checked = true;
      renderLines();
      setPanel("lines", "ocr");
    },
  );
  const s2 = makeStage(
    "reread",
    "Step 2",
    "重要欄の再読",
    a ? `${a.crops ?? tc.total} 欄を複数モデル再読` : "OFF",
    a
      ? `${a.ms != null ? Math.round(a.ms) + " ms" : "—"} · ${a.inventory === "matched" ? "期待欄照合" : "自動抽出"}`
      : "設定で有効化可能",
    () => {
      if (!a) return;
      selectScope("all");
      setPanel("assist", "reread");
    },
  );
  if (!a) s2.classList.add("muted");

  const s3 = el("div", "stage triageStage" + (activeStage === "triage" ? " current" : ""));
  s3.dataset.stage = "triage";
  const s3Head = el("div", "stageHead");
  s3Head.append(el("span", "stepNum", "Step 3"), el("strong", "", "無人自動仕分け"));
  const pills = el("div", "triagePills");
  if (a) {
    const mkPill = (cls, text, scope) => {
      const b = button(
        text,
        (e) => {
          e.stopPropagation();
          selectScope(scope);
          setPanel("assist", "triage");
        },
        "pill " + cls,
      );
      return b;
    };
    pills.append(
      mkPill("ok", `自動採用 ${tc.adopted}`, "adopted"),
      mkPill("warn", `自動不採用 ${tc.rejected}`, "rejected"),
      mkPill("neutral", `初回一致 ${tc.matched}`, "matched"),
    );
  } else {
    pills.append(el("span", "pill neutral", "スキップ"));
  }
  const s3Sub = el(
    "div",
    "stageSub",
    a ? "複数モデル・強制CTC採点・PairCheckで判定" : "再読なしのため判定スキップ",
  );
  s3.append(s3Head, pills, s3Sub);
  if (!a) s3.classList.add("muted");
  else
    s3.onclick = () => {
      selectScope(tc.adopted ? "adopted" : tc.rejected ? "rejected" : "all");
      setPanel("assist", "triage");
    };

  const s4 = makeStage(
    "final",
    "Step 4",
    "最終確定出力",
    `${finalCount} 行で出力確定`,
    a
      ? tc.adopted
        ? `自動補完 ${tc.adopted} 件を本文へ反映済み`
        : "初回読みをそのまま出力確定"
      : "初回全体OCRをそのまま出力",
    () => {
      current().lineMode = "final";
      renderLines();
      setPanel("lines", "final");
    },
  );
  s4.classList.add("finalStage");

  const sep = () => {
    const sp = el("span", "stageArrow");
    sp.append(icon("chev"));
    return sp;
  };
  container.append(s1, sep(), s2, sep(), s3, sep(), s4);
}
function showResult() {
  const page = current(),
    r = page.result;
  $("loupe").hidden = true;
  $("bar").replaceChildren();
  $("note").replaceChildren();
  $("time").textContent = $("size").textContent = "";
  $("timing").hidden = !dataOK(page);
  for (const id of ["nr", "nl", "nt", "ns", "cards", "lineList", "tables", "seals"])
    $(id).replaceChildren();
  for (const id of ["cards", "lineList", "tables", "seals"]) $(id).scrollTop = 0;
  visibleItems = [];
  focusBox = null;
  focusLabel = "";
  document.querySelector('[data-panel="assist"]').hidden = !r?.assist;
  exportControls();
  renderPipeline();
  if (!dataOK(page)) {
    $("lineList").append(el("p", "empty", r?.error || "ページを読み取っています…"));
    setPanel("lines", "final");
    return;
  }
  const a = r.assist;
  const ms = r.ms || {};
  const tooSmall = outputRows(r).filter((row) => !row.automatic && row.line?.has_unknown).length;
  const notes = [];
  if (r.side || r.up) notes.push("向き補正 " + (90 * +r.side + 180 * +r.up) + "°");
  if (r.table_info?.skew) notes.push("傾き " + r.table_info.skew + "°");
  if (tooSmall) notes.push("不明文字を含む行 " + tooSmall);
  if (r.icons?.length) notes.push("単独アイコン " + r.icons.length);
  if (!a) notes.push("自動補完 OFF");
  for (const note of notes) $("note").append(el("span", "", note));
  $("size").textContent = r.w + " × " + r.h + " px";
  $("time").textContent =
    "OCR " + (ms["OCR 合計"] ?? "—") + " ms" + (a?.ms != null ? "　仕分け " + Math.round(a.ms) + " ms" : "");
  $("bar").append(el("strong", "", r.profile + " ・ " + r.workers + " 並列"));
  for (const [key, value] of Object.entries(ms)) {
    const row = el("div");
    row.append(el("span", "", key), el("span", "", value + " ms"));
    $("bar").append(row);
  }
  if (a) {
    $("bar").append(
      el(
        "small",
        "",
        `自動再読・仕分け　${a.crops ?? a.items.length} 欄 / ${a.ms ?? "—"} ms (${a.auto_policy || "—"})`,
      ),
    );
  }
  $("bar").append(
    el("small", "", "行の補完モデル採用 " + r.lines.filter((o) => o.reader === "second").length + " 行"),
  );
  $("bar").append(
    el(
      "small",
      "",
      Object.entries(r.models_used || {})
        .map(([k, v]) => k + "=" + v)
        .join("　"),
    ),
  );
  renderLines();
  renderTables();
  renderSeals();
  if (a) {
    const declared = a.inventory === "matched";
    $("coverage").textContent = declared
      ? `原本一致 · 期待欄 ${a.matched_fields} / ${a.expected} 件を照合 (${a.auto_policy || ""})`
      : `期待欄の定義なし · 自動抽出領域を照合 (${a.auto_policy || ""})`;
    const reasons = Object.entries(a.skipped || {}).map(([k, n]) => (skips[k] || k) + " " + n);
    const warnings = [...(a.errors || [])];
    if (a.missing_definitions?.length) {
      const missing = a.missing_definitions.slice(0, 8).map((f) => f.row + " 行 / " + f.field);
      warnings.push("枠なし　" + missing.join("、") + (a.missing_definitions.length > 8 ? " ほか" : ""));
    }
    if (reasons.length) {
      const details = el("details", "skip");
      details.append(el("summary", "", "再読対象外の内訳"), el("p", "", reasons.join(" ／ ")));
      $("note").append(details);
    }
    if (a.skipped?.limit || a.skipped?.size || a.skipped?.residual_limit)
      warnings.push("一部を再読できませんでした　" + reasons.join(" ／ "));
    $("warnings").textContent = warnings.join("　");
    $("warnings").hidden = !warnings.length;
    renderCards();
  }
  setPanel("lines", "final");
  fitImage();
}
function cardOrder(item, appliedSet) {
  const t = itemTriage(item, appliedSet);
  if (t === "adopted") return 0;
  if (t === "rejected" && item.different && item.candidate) return 1;
  if (t === "rejected") return 2;
  return 3;
}
function diffFragment(text, other) {
  const frag = document.createDocumentFragment();
  if (text && other && text !== other) {
    const a = Array.from(text),
      b = Array.from(other);
    let first = 0,
      end = 0;
    while (first < Math.min(a.length, b.length) && a[first] === b[first]) first++;
    while (end < Math.min(a.length, b.length) - first && a.at(-end - 1) === b.at(-end - 1)) end++;
    frag.append(
      a.slice(0, first).join(""),
      el("mark", "", a.slice(first, a.length - end).join("")),
      a.slice(a.length - end).join(""),
    );
  } else {
    frag.textContent = text;
  }
  return frag;
}
function valueColumn(label, text, other, cls, placeholder) {
  const div = el("div", (cls || "") + (!text ? " none" : ""));
  const value = el("b");
  if (text && other && text !== other) value.append(diffFragment(text, other));
  else value.textContent = text || placeholder;
  div.append(el("span", "", label), value);
  return div;
}
function selectedDetails(item, triage) {
  const details = el("div", "details");
  const v = item.verification;
  const scorecard = el("div", "proof " + (triage === "adopted" ? "ok" : triage === "rejected" ? "warn" : "neutral"));
  const heading =
    triage === "adopted"
      ? `自動採用 · ${autoActionNames[v?.auto_action] || "置換"} · ${v?.reason || ""}`
      : triage === "matched"
        ? "初回一致 · 再読モデルと同一結果のため変更なし"
        : `${item.triage_label || "自動不採用"} · ${item.triage_reason || ""}`;
  scorecard.append(el("strong", "", heading));

  if (
    v &&
    (v.models_agreed ||
      v.pair_min != null ||
      v.shape_score != null ||
      v.max_count_error != null ||
      v.ctc_min_margin != null ||
      v.ctc_views_agreed != null ||
      v.char_width != null ||
      v.geom_missing)
  ) {
    const metrics = el("div", "metricGrid");
    const addMetric = (k, val) => {
      const m = el("div", "metric");
      m.append(el("small", "", k), el("span", "", val));
      metrics.append(m);
    };
    if (v.models_agreed != null) addMetric("一致モデル数", `${v.models_agreed} モデル`);
    if (v.jp_method)
      addMetric("和文判定方式", v.jp_method === "ctc_forced" ? "強制CTC採点（6ビュー）" : "6/6両余白一致");
    if (v.ctc_views_agreed != null)
      addMetric("CTC 1位一致ビュー", `${v.ctc_views_agreed} / 6 ビュー`);
    if (v.ctc_min_margin != null)
      addMetric("CTC最小スコア差（6ビュー）", (v.ctc_min_margin >= 0 ? "+" : "") + v.ctc_min_margin.toFixed(2));
    if (v.ctc_max_nll != null) addMetric("CTC最大NLL（6ビュー）", v.ctc_max_nll.toFixed(3));
    if (v.char_width != null) addMetric("1文字幅", `${v.char_width.toFixed(1)} px`);
    if (v.char_aspect != null) addMetric("文字縦横比", v.char_aspect.toFixed(2));
    if (v.effective_rows != null) addMetric("実効文字高", `${v.effective_rows} px`);
    if (v.min_peak != null) addMetric("最低文字確信度", (100 * v.min_peak).toFixed(1) + "%");
    if (v.max_count_error != null) addMetric("推定文字数誤差", v.max_count_error.toFixed(2));
    if (v.max_reject != null) addMetric("最大棄却スコア", v.max_reject.toFixed(3));
    if (v.pair_min != null) addMetric("字形検証 PairCheck", v.pair_min.toFixed(3));
    if (v.shape_score != null && v.shape_threshold != null)
      addMetric("未知記号 ShapeGuard", `${v.shape_score.toFixed(3)} / ${v.shape_threshold.toFixed(2)}`);
    if (v.column_seen)
      addMetric("同列書式裏付け", `${v.column_support} / ${v.column_seen} 件`);
    if (item.confidence != null)
      addMetric("初回OCR信頼度", (100 * item.confidence).toFixed(1) + "%");
    scorecard.append(metrics);
  } else if (item.confidence != null) {
    scorecard.append(
      el("span", "", `初回OCR信頼度 ${(100 * item.confidence).toFixed(1)}% · ${(item.reasons || []).join(" · ")}`),
    );
  }
  details.append(scorecard);
  if (triage === "rejected" && Array.isArray(item.visual_candidates) && item.visual_candidates.length) {
    const lbox = el("div", "latticeBox");
    lbox.append(el("strong", "", "OCR層 候補格子（Rule-Zero・本文は未変更）"));
    if (item.visual_lattice) lbox.append(el("code", "latticeExpr", item.visual_lattice));
    const pills = el("div", "candPills");
    for (const c of item.visual_candidates) {
      pills.append(el("span", "candPill", `${c.text} ${(100 * c.p_vis).toFixed(1)}%`));
    }
    lbox.append(pills);
    details.append(lbox);
  }
  if (triage === "rejected" && item.master_reference) {
    const m = item.master_reference;
    const mbox = el("div", "masterRefBox");
    mbox.append(
      el("strong", "", "参考：別層マスタ照合（本文には未反映）"),
      el("div", "masterRefTerm", `照合候補: ${m.term}（画素側確率 ${(100 * m.p_vis).toFixed(1)}%）`),
      el("small", "", `根拠: ${m.basis}`),
    );
    details.append(mbox);
  }
  if (item.reasons?.length) details.append(el("div", "why", "検出根拠: " + item.reasons.join(" · ")));
  if (item.pieces) {
    const labels = item.pieces.map((p) => (kinds[p.kind] || "欄") + "「" + (p.candidate || "??") + "」");
    details.append(el("div", "why", "分割内訳: " + labels.join(" ／ ")));
  }
  if (item.context?.length)
    details.append(el("div", "why", "隣の欄にまたがる行: " + item.context.join(" ／ ")));
  if (item.alternatives?.length)
    details.append(el("div", "why", "表の別読み: " + item.alternatives.join(" ／ ")));
  return details;
}
function renderCards() {
  const page = current(),
    a = page?.result?.assist;
  if (!a) return;
  const tc = triageCounts(page);
  $("nr").textContent = tc.total;
  $("nr").classList.toggle("ok", tc.adopted > 0 && tc.rejected === 0);
  $("total").textContent = tc.total;
  $("total").title = "再読対象 " + (a.crops ?? tc.total) + " 欄";
  $("cnt-adopted").textContent = tc.adopted;
  $("cnt-rejected").textContent = tc.rejected;
  $("cnt-matched").textContent = tc.matched;
  for (const b of $("scopes").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b.dataset.scope === page.scope));
  }
  visibleItems = a.items
    .filter((item) => page.scope === "all" || itemTriage(item, tc.applied) === page.scope)
    .sort((x, y) => cardOrder(x, tc.applied) - cardOrder(y, tc.applied));
  if (!visibleItems.some((i) => i.id === page.focus)) page.focus = visibleItems[0]?.id ?? null;
  const cards = $("cards"),
    previous = cards.scrollTop;
  const fragment = document.createDocumentFragment();
  if (!visibleItems.length) {
    fragment.append(
      el(
        "p",
        "empty",
        a.state === "failed"
          ? "自動補完・自動仕分けに失敗しました。初回OCRの結果をそのまま出力しています"
          : page.scope === "adopted"
            ? "自動採用された箇所はありません"
            : page.scope === "rejected"
              ? "自動不採用（棄却）された箇所はありません"
              : page.scope === "matched"
                ? "初回一致の箇所はありません"
                : "再読対象の印字は見つかりませんでした",
      ),
    );
  }
  visibleItems.forEach((item, i) => {
    const triage = itemTriage(item, tc.applied),
      active = item.id === page.focus;
    const div = el("article", "item" + (active ? " active" : "") + " triage-" + triage);
    div.id = cropId(item);
    div.tabIndex = 0;
    div.setAttribute("aria-current", String(active));
    const head = el("div", "row itemTitle");
    const tagText =
      triage === "adopted"
        ? "自動採用"
        : triage === "matched"
          ? "初回一致"
          : item.source
            ? "自動不採用・初回維持"
            : "自動不採用・追記見送り";
    const cls = triage === "adopted" || triage === "matched" ? "ok" : "warn";
    head.append(
      el("span", "number", i + 1),
      el("strong", "", item.pieces ? "結合行分割" : kinds[item.kind] || item.kind),
      el("small", "", item.field_id ?? sources[item.origin] ?? ""),
    );
    if (triage === "adopted" && item.verification?.auto_action) {
      head.append(el("span", "chip", autoActionNames[item.verification.auto_action] || ""));
    }
    head.append(el("span", "space"), el("span", "tag " + cls, tagText));
    const vals = el("div", "vals");
    const rightLabel =
      triage === "adopted"
        ? "最終出力に自動採用"
        : triage === "matched"
          ? "再読モデル一致"
          : "不採用の再読候補（自動棄却）";
    const leftLabel =
      triage === "rejected" && item.source ? "初回OCR（維持）" : "初回全体OCR";
    vals.append(
      valueColumn(leftLabel, item.source, item.candidate, "", "未検出"),
      icon("arrow"),
      valueColumn(
        rightLabel,
        item.candidate,
        item.source,
        triage === "adopted" ? "new" : triage === "rejected" ? "rej" : "",
        item.status === "空欄の可能性" ? "印字を確認できず" : "候補なし",
      ),
    );
    div.append(head, vals);
    if (!active && triage === "rejected" && (item.visual_candidates?.length >= 2 || item.master_reference)) {
      const adv = el("div", "advisoryRow");
      if (item.visual_candidates?.length >= 2 && item.visual_lattice) {
        adv.append(el("span", "advisoryChip lattice", `候補格子: ${item.visual_lattice}`));
      }
      if (item.master_reference) {
        adv.append(el("span", "advisoryChip master", "参考照合あり（本文未反映）"));
      }
      div.append(adv);
    }
    if (active) div.append(selectedDetails(item, triage));
    div.onclick = () => focusCard(item.id);
    div.onkeydown = (e) => {
      if (e.target !== div) return;
      if (["Enter", " ", "ArrowUp", "ArrowDown"].includes(e.key)) {
        e.preventDefault();
        const target =
          e.key === "ArrowUp"
            ? visibleItems[i - 1]
            : e.key === "ArrowDown"
              ? visibleItems[i + 1]
              : item;
        if (target) focusCard(target.id, true);
      }
    };
    fragment.append(div);
  });
  cards.replaceChildren(fragment);
  cards.scrollTop = previous;
  showCrop();
  redraw();
}
function focusCard(id, keyboard = false) {
  const page = current();
  if (page.focus !== id) {
    page.focus = id;
    renderCards();
  }
  const active = $("item-" + id);
  if (active) {
    active.scrollIntoView({ block: "nearest" });
    if (keyboard) active.focus({ preventScroll: true });
  }
  const focused = visibleItems.find((x) => x.id === page.focus);
  if (focused) {
    focusBox = focused.box;
    focusLabel = kinds[focused.kind] || "";
  }
  showCrop();
  if (zoom > 1) centerBox(focused?.box);
  redraw();
}
function inspectOnHover(node, item) {
  node.onmouseenter = () => {
    hover = item;
    redraw();
  };
  node.onmouseleave = () => {
    hover = null;
    redraw();
  };
}
function rectFromPoly(poly) {
  const xs = poly.map((p) => p[0]),
    ys = poly.map((p) => p[1]);
  return [
    Math.floor(Math.min(...xs)),
    Math.floor(Math.min(...ys)),
    Math.ceil(Math.max(...xs)),
    Math.ceil(Math.max(...ys)),
  ];
}
function renderLines() {
  const page = current(),
    r = page?.result;
  if (!r || r.error) return;
  const a = r.assist;
  const mode = a ? page.lineMode || "final" : "raw";
  $("lineToolbar").hidden = !a;
  for (const b of $("lineModes").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  }
  const tc = triageCounts(page);
  const rejectedByLine = new Map();
  for (const it of a?.items || []) {
    if (itemTriage(it, tc.applied) === "rejected") {
      for (const lid of it.line_ids || []) rejectedByLine.set(lid, it);
    }
  }
  const finalRows = outputRows(r);
  $("nl").textContent = finalRows.length;
  $("lineNote").textContent =
    mode === "final"
      ? `自動採用 ${tc.adopted} 件を反映済み（確定 ${finalRows.length} 行）`
      : mode === "diff"
        ? `変更・追記された ${tc.adopted} 件を初回読みと並べて比較（未変更 ${finalRows.length - tc.adopted} 行）`
        : `初回全体OCRの出力（${r.lines.length} 行）`;

  const list = $("lineList");
  list.replaceChildren();
  const rows =
    mode === "raw"
      ? r.lines.map((line, index) => ({ text: line.text, line, index }))
      : finalRows;

  rows.forEach((row) => {
    const line = row.line;
    const isAuto = !!row.automatic;
    const rejItem = !isAuto && row.index != null ? rejectedByLine.get(row.index) : null;
    const div = el(
      "div",
      "lineRow" +
        (isAuto ? " approved" : "") +
        (mode === "diff" && !isAuto ? " unchanged" : ""),
    );
    const badges = el("div", "lineBadges");
    if (isAuto) {
      const btn = button(
        row.added ? "自動追記" : "自動採用",
        (e) => {
          e.stopPropagation();
          selectScope("adopted", row.item.id);
          setPanel("assist", "triage");
        },
        "tag ok",
      );
      btn.title = row.item.triage_reason || "自動採用の根拠を表示";
      badges.append(btn);
    } else if (rejItem && mode !== "raw") {
      const btn = button(
        "初回維持",
        (e) => {
          e.stopPropagation();
          selectScope("rejected", rejItem.id);
          setPanel("assist", "triage");
        },
        "tag warn",
      );
      btn.title = "自動不採用: " + (rejItem.triage_reason || "");
      badges.append(btn);
    } else if (line) {
      const conf = el("small", "", line.conf != null ? line.conf.toFixed(2) : "—");
      conf.title = "初回全体OCRの信頼度";
      badges.append(conf);
      if (line.check) badges.append(el("span", "tag", "確認"));
      if (line.reader === "second" || line.reader === "code")
        badges.append(el("small", "engBadge", line.reader === "second" ? "補完" : "code"));
    }

    const content = el("div", "lineContent");
    if (mode === "diff" && isAuto) {
      const oldSpan = el("span", "diffOld");
      if (row.item.source) oldSpan.append(diffFragment(row.item.source, row.text));
      else oldSpan.textContent = "（未検出）";
      const newSpan = el("span", "diffNew");
      newSpan.append(diffFragment(row.text, row.item.source || ""));
      content.append(oldSpan, icon("arrow"), newSpan);
      if (row.item.triage_reason)
        content.append(el("small", "diffWhy", row.item.triage_reason));
    } else if (!isAuto && (line?.has_unknown || line?.unknown_spans?.length)) {
      const spans = line.unknown_spans || [];
      [...row.text].forEach((ch, i) => {
        const flagged = spans.length ? spans.some(([a0, b0]) => i >= a0 && i < b0) : ch === "■";
        content.append(flagged ? el("mark", "", ch) : ch);
      });
    } else {
      content.textContent = row.text;
    }

    div.append(badges, content);
    const boxObj = row.box
      ? { rect: row.box }
      : line
        ? { poly: line.box }
        : { rect: row.item.box };
    const cropRect = row.box || (line ? rectFromPoly(line.box) : row.item.box);
    inspectOnHover(div, boxObj);
    div.onclick = () => {
      focusBox = cropRect;
      focusLabel = isAuto
        ? "自動採用"
        : rejItem
          ? "自動不採用・初回維持"
          : "検出行";
      showCrop();
      if (zoom > 1) centerBox(cropRect);
      redraw();
    };
    list.append(div);
  });
  (r.icons || []).forEach((ic, i) => {
    const div = el("div", "lineRow", "■　未学習アイコン " + (i + 1) + "　" + (ic.p_icon || 0).toFixed(2));
    inspectOnHover(div, { poly: ic.box });
    list.append(div);
  });
  if (!list.childElementCount) list.append(el("p", "empty", "読み取った行はありません"));
}
function renderTables() {
  const tables = result().tables || [],
    target = $("tables");
  $("nt").textContent = tables.length;
  if (!tables.length)
    target.append(
      el(
        "p",
        "empty",
        lastOptions.table ? "表は検出されませんでした" : "設定で「表」を有効にすると表を抽出します",
      ),
    );
  tables.forEach((t, k) => {
    const box = el("div", "tableBox"),
      title = el("div", "row"),
      grid = el("table");
    title.append(
      el("strong", "", "表 " + (k + 1)),
      el(
        "span",
        "",
        `${t.n_rows} 行 × ${t.n_cols} 列 · ${t.cells.length} セル · ${t.ruled ? "罫線あり" : "罫線なし（参考）"}`,
      ),
      button("CSVをコピー", () => copyText(t.csv)),
    );
    for (let j = 0; j < t.n_rows; j++) {
      const tr = el("tr");
      for (const c of t.cells.filter((c) => c.r0 === j).sort((a, b) => a.c0 - b.c0)) {
        const td = el("td", "", c.text);
        td.rowSpan = c.r1 - c.r0;
        td.colSpan = c.c1 - c.c0;
        inspectOnHover(td, { poly: c.poly });
        tr.append(td);
      }
      grid.append(tr);
    }
    box.append(title, grid);
    target.append(box);
  });
}
function renderSeals() {
  const seals = result().seals || [];
  $("ns").textContent = seals.length;
  if (!seals.length)
    $("seals").append(
      el(
        "p",
        "empty",
        lastOptions.seal ? "押印は検出されませんでした" : "設定で「押印」を有効にすると押印を検出します",
      ),
    );
  for (const seal of seals) {
    const box = el("div", "seal");
    for (const [src, title] of [
      [seal.crop, "原画像"],
      [seal.clean, "印影だけ"],
    ]) {
      const img = el("img");
      img.src = src;
      img.alt = img.title = title;
      box.append(img);
    }
    box.append(
      el(
        "div",
        "tag " + (seal.sure ? "ok" : ""),
        (seal.sure ? "高信頼" : "候補") + "　" + (seal.p_seal ?? 0).toFixed(2),
      ),
    );
    inspectOnHover(box, { rect: seal.box });
    $("seals").append(box);
  }
}

function imageOK() {
  const r = result(),
    image = $("img");
  return (
    !!r && !r.error && previewPage === current() && image.naturalWidth === r.w && image.naturalHeight === r.h
  );
}
function turns() {
  const r = result();
  return !$("upright").checked || !r || r.error
    ? 0
    : r.assist?.rotation != null
      ? r.assist.rotation / 90
      : Number(!!r.side) + 2 * Number(!!r.up);
}
function upright(x, y, k, r) {
  return k === 1 ? [y, r.w - x] : k === 2 ? [r.w - x, r.h - y] : k === 3 ? [r.h - y, x] : [x, y];
}
function displayRect(box, k, r) {
  const [x, y] = upright(box[0], box[1], k, r),
    [xx, yy] = upright(box[2], box[3], k, r);
  return [Math.min(x, xx), Math.min(y, yy), Math.max(x, xx), Math.max(y, yy)];
}
function fitImage() {
  if (!previewPage || previewPage !== current()) return;
  const view = $("view"),
    image = $("img");
  const pad = 2 * parseFloat(getComputedStyle(view).paddingLeft);
  const k = turns(),
    w = image.naturalWidth,
    h = image.naturalHeight;
  const ratio = Math.min(
    (view.clientWidth - pad) / (k % 2 ? h : w),
    (view.clientHeight - pad) / (k % 2 ? w : h),
  );
  const scale = Math.max(0.01, ratio * zoom);
  const sw = Math.round(w * scale),
    sh = Math.round(h * scale);
  $("inner").style.width = (k % 2 ? sh : sw) + "px";
  $("inner").style.height = (k % 2 ? sw : sh) + "px";
  Object.assign(image.style, {
    width: sw + "px",
    height: sh + "px",
    transform: "translate(-50%,-50%) rotate(" + -k * 90 + "deg)",
  });
  $("fit").textContent = zoom === 1 ? "全体" : Math.round(zoom * 100) + "%";
  $("smaller").disabled = zoom <= 1;
  $("bigger").disabled = zoom >= 6;
  redraw();
}
function showCrop() {
  let box = focusBox;
  let label = focusLabel;
  if (panel === "assist") {
    const item = visibleItems.find((o) => o.id === current()?.focus);
    box = item?.box || null;
    label = item ? `${visibleItems.indexOf(item) + 1}　${kinds[item.kind] || ""}` : "";
  }
  $("loupe").hidden = !box || !imageOK();
  if ($("loupe").hidden) return;
  const r = result();
  const [x, y, right, bottom] = box.map((v, i) =>
    Math.max(0, Math.min(i % 2 ? r.h : r.w, Math.round(v))),
  );
  const w = Math.max(1, right - x),
    h = Math.max(1, bottom - y);
  const k = turns();
  const canvas = $("crop"),
    holder = $("magnify");
  const cw = k % 2 ? h : w,
    ch = k % 2 ? w : h;
  const ratio = Math.min(holder.clientWidth / cw, holder.clientHeight / ch, 6);
  canvas.width = cw;
  canvas.height = ch;
  canvas.style.width = Math.floor(cw * ratio) + "px";
  canvas.style.height = Math.floor(ch * ratio) + "px";
  const ctx = canvas.getContext("2d");
  ctx.translate(cw / 2, ch / 2);
  ctx.rotate((-k * Math.PI) / 2);
  ctx.drawImage($("img"), x, y, w, h, -w / 2, -h / 2, w, h);
  $("region").textContent = label + (k ? " · 向き補正" : "");
  $("coords").textContent = `x ${x}　y ${y}　${w} × ${h} px`;
}
function centerBox(box) {
  if (!box || !imageOK()) return;
  const k = turns(),
    page = result(),
    [x, y, r, b] = displayRect(box, k, page),
    view = $("view"),
    inner = $("inner");
  view.scrollLeft = (inner.clientWidth * (x + r)) / (2 * (k % 2 ? page.h : page.w)) - view.clientWidth / 2;
  view.scrollTop = (inner.clientHeight * (y + b)) / (2 * (k % 2 ? page.w : page.h)) - view.clientHeight / 2;
}
function rescale(next) {
  zoom = Math.max(1, Math.min(6, next));
  fitImage();
  if (panel === "assist") centerBox(visibleItems.find((o) => o.id === current()?.focus)?.box);
  else if (focusBox) centerBox(focusBox);
}
function redraw() {
  if (drawing) return;
  drawing = requestAnimationFrame(() => {
    drawing = 0;
    draw();
  });
}
function draw() {
  markerHits = [];
  const r = result(),
    canvas = $("cv");
  if (!imageOK()) {
    canvas.width = 0;
    return;
  }
  const scale = Math.min(2, devicePixelRatio, 5200 / Math.max(canvas.offsetWidth, canvas.offsetHeight));
  canvas.width = Math.max(1, Math.round(canvas.offsetWidth * scale));
  canvas.height = Math.max(1, Math.round(canvas.offsetHeight * scale));
  const k = turns(),
    g = canvas.getContext("2d"),
    sx = canvas.width / (k % 2 ? r.h : r.w),
    sy = canvas.height / (k % 2 ? r.w : r.h);
  function shape(item, color, weight = 1, fill) {
    g.beginPath();
    if (item.poly) {
      item.poly.forEach(([u, v], i) => {
        const [x, y] = upright(u, v, k, r);
        i ? g.lineTo(x * sx, y * sy) : g.moveTo(x * sx, y * sy);
      });
      g.closePath();
    } else {
      const [x, y, u, v] = displayRect(item.rect, k, r);
      g.rect(x * sx, y * sy, (u - x) * sx, (v - y) * sy);
    }
    if (fill) {
      g.fillStyle = fill;
      g.fill();
    }
    g.lineWidth = weight * scale;
    g.strokeStyle = color;
    g.stroke();
  }
  if ($("tb").checked)
    for (const o of r.lines) shape({ poly: o.box }, o.has_unknown ? "#c53064" : "#2c6ea881");
  if ($("ti").checked) for (const o of r.icons || []) shape({ poly: o.box }, "#cb2866", 1.7, "#dc286621");
  if ($("ts").checked)
    for (const o of r.seals || []) shape({ rect: o.box }, o.sure ? "#008d69" : "#b95f15", 1.8);
  if ($("tt").checked)
    for (const t of r.tables || []) {
      for (const cell of t.cells) shape({ poly: cell.poly }, "#794cafa1");
      shape({ poly: t.box }, "#633ca0", 1.8);
    }
  if ($("ta").checked && r.assist?.items?.length) {
    const appliedSet = new Set(automaticItems(r));
    const list = panel === "assist" ? visibleItems : r.assist.items.filter((it) => itemTriage(it, appliedSet) !== "matched");
    const focus = panel === "assist" ? current().focus : null;
    const mark = (item, i) => {
      const t = itemTriage(item, appliedSet);
      const selected = item.id === focus;
      const color =
        t === "adopted" ? "#007768" : t === "rejected" ? "#c26012" : "#54819a";
      const fill = selected
        ? "#00ad8c26"
        : t === "adopted"
          ? "#00ad8c14"
          : t === "rejected"
            ? "#efa3300d"
            : "#54819a08";
      shape({ rect: item.box }, color, selected ? 2.5 : 1.4, fill);
      if (panel === "assist") {
        const [x, y, right, bottom] = displayRect(item.box, k, r);
        if ((bottom - y) * sy >= 19 * scale && (selected || list.length <= 12)) {
          const num = String(i + 1);
          const w = (num.length > 2 ? 27 : 19) * scale;
          const xx = Math.max(0, x * sx - w - 2 * scale),
            yy = Math.max(0, y * sy);
          const position = [xx, right * sx + 2 * scale].find((left) => left >= 0 && left + w <= canvas.width);
          if (position === undefined) return;
          markerHits.push({
            item,
            x: position / canvas.width,
            y: yy / canvas.height,
            w: w / canvas.width,
            h: (18 * scale) / canvas.height,
          });
          g.fillStyle = color;
          g.beginPath();
          g.roundRect(position, yy, w, 18 * scale, 4 * scale);
          g.fill();
          g.fillStyle = "#fff";
          g.font = "bold " + 12 * scale + "px sans-serif";
          g.textAlign = "center";
          g.fillText(num, position + w / 2, yy + 13 * scale);
        }
      }
    };
    list.forEach((item, i) => {
      if (item.id !== focus) mark(item, i);
    });
    const ix = list.findIndex((o) => o.id === focus);
    if (ix >= 0) mark(list[ix], ix);
  }
  if (panel === "lines" && focusBox) shape({ rect: focusBox }, "#007768", 2.4, "#00ad8c1f");
  if (hover) shape(hover, "#005e58", 2.5, "#10b39133");
}
function itemUnder(e) {
  if (!$("ta").checked || !imageOK() || !result()?.assist?.items?.length) return;
  const rect = $("cv").getBoundingClientRect();
  const x = e.clientX - rect.left,
    y = e.clientY - rect.top;
  const k = turns(),
    page = result();
  const sx = rect.width / (k % 2 ? page.h : page.w),
    sy = rect.height / (k % 2 ? page.w : page.h);
  if (panel === "assist") {
    const marked = markerHits.find(
      (m) =>
        x >= m.x * rect.width &&
        x <= (m.x + m.w) * rect.width &&
        y >= m.y * rect.height &&
        y <= (m.y + m.h) * rect.height &&
        visibleItems.includes(m.item),
    );
    if (marked) return marked.item;
  }
  const appliedSet = new Set(automaticItems(page));
  const pool =
    panel === "assist"
      ? visibleItems
      : page.assist.items.filter((it) => itemTriage(it, appliedSet) !== "matched");
  return pool.find((item) => {
    const [l, t, r, b] = displayRect(item.box, k, page);
    return x >= l * sx && x <= r * sx && y >= t * sy && y <= b * sy;
  });
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("コピーしました");
  } catch {
    toast("コピーできませんでした。ブラウザの権限をご確認ください");
  }
}
$("copy").onclick = () => copyText(pageText(result()));
$("saveText").onclick = () => {
  try {
    const data = allText(pages);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([data], { type: "text/plain;charset=utf-8" }));
    a.download = pages.length > 1 ? "ocr_final_pages.txt" : "ocr_final.txt";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 15000);
  } catch (e) {
    toast(e.message);
  }
};
$("saveJson").onclick = () => {
  try {
    const payload = {
      generated_at: new Date().toISOString(),
      profile: lastOptions?.profile || info?.profile,
      pages: pages.map((p) => {
        const r = p.result;
        const a = r.assist;
        const tc = triageCounts(p);
        return {
          name: p.name,
          w: r.w,
          h: r.h,
          rotation: a?.rotation ?? 90 * +!!r.side + 180 * +!!r.up,
          auto_policy: a?.auto_policy || null,
          auto_applied: a?.auto_applied || 0,
          triage_counts: a ? { adopted: tc.adopted, matched: tc.matched, rejected: tc.rejected } : null,
          raw_text: r.lines.map((l) => l.text).join("\n"),
          final_text: pageText(r),
          final_text_rule_zero: true,
          advisory_master_references: (a?.items || [])
            .filter((it) => it.master_reference && itemTriage(it, tc.applied) === "rejected")
            .map((it) => ({
              item_id: it.id,
              box: it.box,
              kept_body_text: it.source || "",
              visual_lattice: it.visual_lattice || null,
              matched_term: it.master_reference.term,
              p_vis: it.master_reference.p_vis,
              applied_to_final_text: false,
              basis: it.master_reference.basis,
            })),
          items: (a?.items || []).map((it) => ({
            id: it.id,
            kind: it.kind,
            origin: it.origin,
            box: it.box,
            source: it.source,
            candidate: it.candidate,
            auto_value: it.auto_value,
            triage: itemTriage(it, tc.applied),
            triage_label: it.triage_label,
            triage_reason: it.triage_reason,
            verification: it.verification || null,
            visual_lattice: it.visual_lattice || null,
            visual_candidates: it.visual_candidates || null,
            master_reference: it.master_reference || null,
          })),
        };
      }),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "ocr_pipeline_triage.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 15000);
    toast("仕分けJSONを保存しました");
  } catch (e) {
    toast(e.message);
  }
};
$("rerun").onclick = rerun;
function selectScope(scope, focus = null) {
  current().scope = scope;
  current().focus = focus;
  renderCards();
  $("cards").scrollTop = 0;
  if (current().focus != null) focusCard(current().focus);
}
$("scopes")
  .querySelectorAll("button")
  .forEach((b) => (b.onclick = () => selectScope(b.dataset.scope)));
$("lineModes")
  .querySelectorAll("button")
  .forEach(
    (b) =>
      (b.onclick = () => {
        current().lineMode = b.dataset.mode;
        renderLines();
        highlightStage(b.dataset.mode === "raw" ? "ocr" : "final");
      }),
  );
$("uploadFile").onclick = () => $("files").click();
$("files").onchange = (e) => {
  const files = [...e.target.files];
  e.target.value = "";
  openFiles(files);
};
$("samples").onchange = (e) => {
  if (e.target.value) openFiles([], e.target.value);
};
controls.forEach(
  (k) =>
    ($(k).onchange = () => {
      if (k !== "workers" || pages.length > 1) rerun();
    }),
);
$("tabs")
  .querySelectorAll("button")
  .forEach((b) => (b.onclick = () => setPanel(b.dataset.panel)));
$("smaller").onclick = () => rescale(zoom / 1.45);
$("bigger").onclick = () => rescale(zoom * 1.45);
$("fit").onclick = () => rescale(1);
$("cv").onmousemove = (e) => ($("cv").style.cursor = itemUnder(e) ? "pointer" : "default");
$("cv").onclick = (e) => {
  const item = itemUnder(e);
  if (item) {
    if (panel !== "assist") {
      const tc = triageCounts(current());
      selectScope(itemTriage(item, tc.applied), item.id);
      setPanel("assist", "triage");
    } else {
      focusCard(item.id);
    }
  }
};
$("layers").onchange = (e) => {
  layerPreferences.set(e.target.id, e.target.checked);
  if (e.target.id === "upright") rescale(1);
  else redraw();
};
document.addEventListener("click", (e) => {
  for (const p of document.querySelectorAll(".popup[open]")) if (!p.contains(e.target)) p.open = false;
});
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") document.querySelectorAll(".popup").forEach((p) => (p.open = false));
});
new ResizeObserver(fitImage).observe($("view"));
new ResizeObserver(showCrop).observe($("magnify"));
addEventListener("dragover", (e) => {
  e.preventDefault();
  $("drop").hidden = false;
});
addEventListener("dragleave", (e) => {
  if (!e.relatedTarget) $("drop").hidden = true;
});
addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").hidden = true;
  openFiles([...e.dataTransfer.files]);
});
addEventListener("paste", (e) => {
  const files = [...e.clipboardData.files];
  if (files.length) openFiles(files);
});
async function boot() {
  const id = epoch;
  try {
    [info, sampleNames] = await Promise.all([request("/info"), request("/samples")]);
    $("profile").value = info.profile;
    $("do-table").checked = info.table_default;
    $("do-table").disabled = !info.table_available;
    $("do-assist").checked = info.assist_default !== false;
    $("eng-tag").title = `${info.engine} · 物理 ${info.physical_cores} コア · 論理 ${info.logical_cpus} CPU`;
    for (let i = 1; i <= info.max_workers; i++)
      $("workers").add(new Option(i, i, false, i === info.workers));
    const ordered = sampleNames
      .map((name, i) => ({ name, i }))
      .sort((a, b) => +!!examples[b.name] - +!!examples[a.name]);
    for (const { name, i } of ordered) {
      const [label, desc] = SLAB[name] || [examples[name] || name, name];
      const option = new Option(label, i);
      option.title = desc;
      $("samples").add(option);
    }
    if (epoch !== id) return;
    const params = new URLSearchParams(location.search),
      doc = params.get("doc"),
      page = Number(params.get("page"));
    if (/^[a-f0-9]{12}$/.test(doc || "") && Number.isSafeInteger(page) && page >= 0) {
      const key = begin(),
        data = await request("/fields/doc/" + doc);
      if (key !== epoch) return;
      if (page >= data.pages) throw Error("指定したページはありません");
      await processPages([createPage(data, page)], key);
    } else if (ordered.length) {
      const first = String(ordered[0].i);
      $("samples").value = first;
      await openFiles([], first);
    } else $("name").textContent = "画像かPDFを選択してください";
  } catch (e) {
    if (e.name !== "AbortError") fail(epoch, e);
  }
}
const SLAB = {
  "01_print.jpg": [
    "1. 複合表・細字 (請求書)",
    "請求書兼検収明細書 — 結合セルを含む複合表・細字注記・0/O混在コード・微傾き",
  ],
  "02_handwritten.jpg": [
    "2. 手書き混在 (経費精算)",
    "立替経費精算書 — 活字枠＋手書き記入・二重訂正線・マーカー・斜め認印",
  ],
  "03_fax.jpg": ["3. 強劣化FAX (注文請書)", "FAX注文請書 — 横すじ・網点・感熱かすれ・ごま塩ノイズ"],
  "04_crumpled.jpg": [
    "4. しわ・染み・水ぬれ (稟議書)",
    "特別決裁稟議書 — 強い折りじわ・コーヒー染み・水ぬれにじみ・とじ穴影",
  ],
  "05_seals.jpg": [
    "5. 重なり押印 (検収確認書)",
    "検収確認書 — 文字重なり角印・かすれ日付印・赤ロゴ等の非印影ダミー混在",
  ],
  "06_seals_upside_down.jpg": [
    "6. 上下逆・粗コピー (出荷伝票)",
    "出荷検収伝票 — 180°上下逆・複写太り・低解像度JPEG・逆さ表と押印",
  ],
  "07_dark_skewed_photo.jpg": [
    "7. 暗所・斜め撮影 (工事報告)",
    "工事出来高報告書 — 暗い机上での斜めスマホ撮影・照明むら・手ぶれ",
  ],
  "08_sideways_log.jpg": [
    "8. 横倒し・細字ログ (監査ログ)",
    "監査ログ兼日次確認表 — 90°横倒し・極小等幅コード多数・確認印",
  ],
  "09_wide_squashed_strip.jpg": [
    "9. A4上段・強横長潰れ表 (12列)",
    "A4縦上部に横長12列仕訳表を縦圧縮貼付 — 下部大半が余白・軽量モデル難関",
  ],
  "10_wide_crushed_ledger.jpg": [
    "10. A4上段・横13列台帳 (固定資産)",
    "A4縦上部に横13列固定資産表を縮小貼付 — 下部余白・縦潰れセル",
  ],
  "11_wide_fax_squashed_slip.jpg": [
    "11. A4横上段・FAX縦潰れ表 (10列)",
    "A4横上部に横長10列検収表を縦46%圧縮 — 下部大半が余白・FAXかすれ",
  ],
};
boot();
