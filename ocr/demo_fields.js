"use strict";

const $ = id => document.getElementById(id);
const kinds = {jp_line:"和文1行", id:"番号・ID", amount:"金額", date:"日付", account:"口座番号"};
const labels = {jp_line:"和文", id:"番号", amount:"金額", date:"日付", account:"口座"};
const number = i => String(i + 1).padStart(2, "0");
const candidate = f => (f.kind === "jp_line" ? f.line_review?.candidate : f.candidate) || "";
const active = (id, yes) => $(id).setAttribute("aria-pressed", String(!!yes));
let doc = null, page = 0, current = null, pages = new Map();
let busy = false, zoom = 1, replacing = false, drag = null, nextId = 1, toastTimer;
let items = [], issueText = "";
for (const id of ["kind","changeKind"]) {
  for (const [key, title] of Object.entries(kinds)) $(id).add(new Option(title,key));
}

function message(text) {
  $("alert").textContent = text;
  $("alert").hidden = !text;
}
function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 2400);
}
async function request(url, data) {
  const response = await fetch(url, data);
  const body = await response.json();
  if (!response.ok || body.error) throw Error(body.error || "読み取りに失敗しました");
  return body;
}
function controls() {
  const ready = current && !busy;
  const hasFields = !!current?.spec.fields.length;
  const canCompare = !!doc?.comparison_available;
  const selected = hasFields && current.selected >= 0;
  for (const id of ["print","photo","open"]) $(id).disabled = busy;
  for (const id of ["minus","fit","plus","visible","kind","page","loadSpec","loadEmpty"]) $(id).disabled = !ready;
  for (const id of ["redraw","changeKind","remove"]) $(id).disabled = !ready || !selected;
  for (const id of ["csv","json"]) $(id).disabled = !ready || !current?.result || !hasFields;
  for (const id of ["saveSpec","clear","read","compare"]) $(id).disabled = !ready || !hasFields;
  $("copy").disabled = !ready || !selected || !items[current.selected]?.text;
  $("filter").disabled = busy || !hasFields;
  $("undo").disabled = !ready || !current?.history.length;
  $("prev").disabled = !ready || page === 0;
  $("next").disabled = !ready || page + 1 >= doc?.pages;
  $("compare").hidden = !canCompare || !hasFields;
  $("detect").hidden = !canCompare || hasFields;
  $("auto").hidden = !canCompare;
  $("auto").disabled = $("detect").disabled = !ready || hasFields;
  $("plus").disabled ||= zoom >= 6;
  $("minus").disabled ||= zoom <= 0.5;
  $("paper").classList.toggle("replacing", replacing);
  $("drawLabel").textContent = replacing ? "選択欄を囲み直す" : "囲んで追加";
  $("kind").hidden = replacing;
  $("redraw").lastChild.textContent = replacing ? "修正を中止" : "枠を修正";
  active("redraw", replacing);
  active("compare", current?.compare);
  active("print", doc?.example?.name === "print");
  active("photo", doc?.example?.name === "photo");
}
async function task(title, work) {
  if (busy) return;
  busy = true;
  cancelDrag();
  message("");
  $("loading").textContent = title;
  $("loading").hidden = false;
  $("save").open = false;
  controls();
  try {
    await work();
  } catch (error) {
    message(error.message || "処理に失敗しました。再度お試しください");
  } finally {
    busy = false;
    $("loading").hidden = true;
    refresh();
  }
}

function fit() {
  if (!current) return;
  const view = $("view"), paper = $("paper"), {width, height} = current.spec;
  const pad = parseFloat(getComputedStyle(view).paddingLeft) * 2;
  const scale = Math.min((view.offsetWidth - pad) / width, (view.offsetHeight - pad) / height) * zoom;
  paper.style.width = Math.max(1, width * scale) + "px";
  paper.style.height = Math.max(1, height * scale) + "px";
  paper.classList.toggle("dense", width * scale < 500 || current.spec.fields.length > 40);
  $("fit").textContent = zoom === 1 ? "全体" : Math.round(zoom * 100) + "%";
}
function changeZoom(value) {
  zoom = Math.min(6, Math.max(0.5, value));
  fit();
  controls();
  if (current?.selected >= 0) reveal(current.selected);
}
new ResizeObserver(fit).observe($("view"));
$("fit").onclick = () => changeZoom(1);
$("minus").onclick = () => changeZoom(zoom / 1.25);
$("plus").onclick = () => changeZoom(zoom * 1.25);
function showBoxes(yes) {
  $("boxes").hidden = !yes;
  active("visible", yes);
}
$("visible").onclick = () => showBoxes($("boxes").hidden);

async function switchPage(info, idx, reset) {
  if (!Number.isSafeInteger(idx) || idx < 0 || idx >= info.pages) {
    $("page").value = page + 1;
    throw Error("存在するページ番号を指定してください");
  }
  const image = new Image();
  image.id = "image";
  image.draggable = false;
  image.alt = info.name + " " + (idx + 1) + "ページ目";
  image.src = "/fields/page/" + encodeURIComponent(info.doc_id) + "/" + idx;
  try {
    await image.decode();
  } catch {
    $("page").value = page + 1;
    throw Error("原画像を表示できません。PNG・JPEG・PDFを開き直してください");
  }
  const {naturalWidth:width, naturalHeight:height} = image;
  if (reset) pages = new Map();
  doc = info; page = idx;
  if (!pages.has(page)) {
    const spec = info.example?.definition || {number:page+1, width, height, rotation:0, fields:[]};
    pages.set(page, {spec, selected:spec.fields.length ? 0 : -1, result:null,
      history:[], compare:false, origin:info.example ? "sample" : "manual", omitted:0});
  }
  current = pages.get(page);
  $("image").replaceWith(image);
  $("name").textContent = info.example ? "支払明細書" : info.name;
  $("name").title = info.name;
  $("pager").hidden = info.pages < 2;
  $("page").max = $("pages").textContent = info.pages;
  $("page").value = page + 1;
  $("whole").href = "/?doc=" + info.doc_id + "&page=" + page;
  $("size").textContent = width + " × " + height + " px";
  $("filter").value = "all";
  $("rows").scrollTop = 0;
  $("extra").open = false;
  $("view").scrollTo(0,0);
  replacing = false; zoom = 1;
  showBoxes(true);
  fit();
  refresh();
  if (!current.result && current.spec.fields.length) await read();
}

function example(key) {
  task("見本を読み取っています…", async () => {
    const info = await request("/fields/example/" + key, {method:"POST"});
    await switchPage(info, 0, true);
  });
}
function loadFile(file) {
  if (!file) return;
  task("文書を開いています…", async () => {
    if (file.size > 120 * 1024 * 1024) throw Error("120 MB 以内のファイルを選んでください");
    const info = await request("/doc/open?name=" + encodeURIComponent(file.name), {method:"POST",body:file});
    await switchPage(info, 0, true);
  });
}
const jump = idx => task("ページを開いています…", () => switchPage(doc,idx,false));
$("prev").onclick = () => jump(page - 1);
$("next").onclick = () => jump(page + 1);
$("page").onchange = e => jump(Number(e.target.value) - 1);
$("photo").onclick = () => example("photo");
$("print").onclick = () => example("print");
$("open").onclick = () => $("fileInput").click();
$("fileInput").onchange = e => { loadFile(e.target.files[0]); e.target.value = ""; };
window.addEventListener("dragover", e => {
  e.preventDefault();
  if (e.dataTransfer.types.includes("Files")) $("drop").hidden = false;
});
window.addEventListener("dragleave", e => { if (!e.relatedTarget) $("drop").hidden = true; });
window.addEventListener("drop", e => {
  e.preventDefault(); $("drop").hidden = true;
  if (e.dataTransfer.files.length > 1) return message("指定欄OCRではファイルを1つずつ開いてください");
  loadFile(e.dataTransfer.files[0]);
});
window.addEventListener("paste", e => {
  const file = [...e.clipboardData.files].find(f => /^image\/(jpeg|png)$/.test(f.type));
  if (file) loadFile(file);
});

async function infer(spec, compare, detect) {
  const body = {doc:doc.doc_id, page, compare, detect};
  if (!detect) body.definition = spec;
  const r = await request("/fields/read", {method:"POST",
    headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  if (r.page.number !== page + 1 || r.definition.width !== $("image").naturalWidth ||
      r.definition.height !== $("image").naturalHeight || r.page.fields.length !== r.definition.fields.length ||
      r.page.fields.some((f,i) => f.id !== r.definition.fields[i].id || f.auto_value !== null || f.coverage_verified)) {
    throw Error("ページと読み取り結果が一致しません。文書を開き直してください");
  }
  return r;
}
async function read() {
  current.result = await infer(current.spec, current.compare, false);
  current.spec = current.result.definition;
}
$("read").onclick = () => task("指定欄を再読しています…", read);
$("compare").onclick = () => task("読み取りを更新しています…", async () => {
  const compare = !current.compare;
  const result = await infer(current.spec, compare, false);
  Object.assign(current, {compare, result});
  $("extra").open = compare;
  $("filter").value = "all";
});
function remember() {
  const {spec, selected, compare, origin, omitted} = current;
  current.history.push({spec, selected, compare, origin, omitted});
  if (current.history.length > 25) current.history.shift();
}
async function replaceSpec(spec, selected, options = {}) {
  // Commit edits atomically. An invalid box or an inference error leaves the previous page intact.
  const compare = options.compare ?? current.compare;
  const result = spec.fields.length ? await infer(spec, compare, false) : null;
  if (!options.undo) remember();
  Object.assign(current, {selected, spec:result?.definition || spec, compare, result,
    origin:options.origin ?? current.origin, omitted:options.omitted ?? current.omitted});
  replacing = false;
  $("filter").value = "all";
  showBoxes(true);
}
$("detect").onclick = $("auto").onclick = () => task("ページOCRで行を検出しています…", async () => {
  const result = await infer(null,true,true);
  if (!result.definition.fields.length) throw Error("横書きの枠が見つかりませんでした。原画像で読みたい行を囲んでください");
  remember();
  Object.assign(current, {spec:result.definition, selected:0, compare:true, result,
    origin:"detected", omitted:result.run.omitted});
  showBoxes(true);
  $("filter").value = "all";
});
$("undo").onclick = () => task("直前の枠に戻しています…",async () => {
  const prev = current.history.at(-1);
  await replaceSpec(prev.spec, prev.selected, {...prev, undo:true});
  current.history.pop();
});
$("clear").onclick = () => task("枠を消しています…",() => {
  const {number, width, height, rotation} = current.spec;
  return replaceSpec({number,width,height,rotation,fields:[]},-1,{compare:false,origin:"manual",omitted:0});
});
$("changeKind").onchange = e => {
  const kind = e.target.value, idx = current.selected;
  const fields = current.spec.fields.map((f,i) => i === idx ? {...f,kind} : f);
  task("欄の種類を変更しています…", () => replaceSpec({...current.spec,fields},idx));
};
$("remove").onclick = () => {
  const fields = current.spec.fields.filter((_,i) => i !== current.selected);
  task("枠を削除しています…", () => replaceSpec({...current.spec,fields},Math.min(current.selected,fields.length-1)));
};
$("redraw").onclick = () => {
  replacing = !replacing; showBoxes(true); controls();
  if (replacing) toast("原画像で選択中の範囲を囲み直してください");
};

function position(element, box) {
  const [x,y,r,b] = box, {width,height} = current.spec;
  Object.assign(element.style, {
    left:x / width * 100 + "%", top:y / height * 100 + "%",
    width:(r-x) / width * 100 + "%", height:(b-y) / height * 100 + "%"
  });
}
function point(e) {
  const rect = $("paper").getBoundingClientRect();
  const {width,height} = current.spec;
  const coord = (v, size) => Math.round(Math.max(0,Math.min(1,v)) * size);
  return [coord((e.clientX-rect.left)/rect.width,width), coord((e.clientY-rect.top)/rect.height,height)];
}
function dragBox(e) {
  const [x,y] = drag.start, [u,v] = point(e);
  return [Math.min(x,u), Math.min(y,v), Math.max(x,u), Math.max(y,v)];
}
function cancelDrag() {
  $("pending").hidden = true;
  if (drag && $("paper").hasPointerCapture(drag.id)) $("paper").releasePointerCapture(drag.id);
  drag = null;
}
$("paper").onpointerdown = e => {
  if (!current || busy || e.button !== 0 || !e.isPrimary || drag || e.target.closest(".region")) return;
  e.preventDefault();
  $("paper").setPointerCapture(e.pointerId);
  drag = {id:e.pointerId, start:point(e)};
};
$("paper").onpointermove = e => {
  if (drag?.id !== e.pointerId) return;
  position($("pending"),dragBox(e)); $("pending").hidden = false;
};
$("paper").onpointerup = e => {
  if (drag?.id !== e.pointerId) return;
  const box = dragBox(e);
  cancelDrag();
  if (box[2]-box[0] < 4 || box[3]-box[1] < 4) return toast("1行分の文字を囲んでください");
  const fields = [...current.spec.fields];
  const idx = replacing ? current.selected : fields.length;
  if (replacing) {
    fields[idx] = {...fields[idx],box};
  } else {
    if (idx >= doc.max_fields) return message("指定できるのは1ページに" + doc.max_fields + "欄までです");
    let id;
    do { id = "box-" + nextId++; } while (fields.some(f => f.id === id));
    fields.push({id,box,kind:$("kind").value});
  }
  task("指定欄を読み取っています…", () => replaceSpec({...current.spec,fields},idx));
};
$("paper").onpointercancel = $("paper").onlostpointercapture = cancelDrag;
window.addEventListener("keydown", e => {
  if (e.key === "Escape") {
    replacing = false; cancelDrag(); controls(); $("save").open = false;
  }
  if (!busy && current && !["INPUT","SELECT"].includes(e.target.tagName) &&
      (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault(); $("undo").click();
  }
});

function summarize(spec, i, comparisons) {
  const f = current.result?.page.fields[i], text = f ? candidate(f) : "";
  const other = comparisons.get(spec.id);
  let warning = "";
  if (!f) warning = "未処理";
  else if (f.status === "処理失敗") warning = "処理失敗";
  else if (f.image?.blank) warning = "空欄の可能性";
  else if (!text) warning = "未検出";
  else if (/[□■\uFFFD]/u.test(text) || f.status === "部分不明") warning = "部分不明";
  else if (other && !other.source_text) warning = "ページ未検出";
  else if (other && other.source_text !== text) warning = "読みの相違";
  else if (f.reasons.includes("crop_dispute")) warning = "別候補あり";
  else if (f.reasons.includes("binary_amount_review")) warning = "符号を確認";
  else if (f.reasons.includes("undersampled_binary")) warning = "低解像度";
  else if (other?.reasons.some(r => !["no_visual_verification","uncalibrated_kind","amount_review"].includes(r))) warning = "照合注意";
  return {spec, f, i, text, other, warning};
}
function refresh() {
  controls();
  if (!current) return;
  const r = current.result, comp = r?.comparison;
  const comparisons = new Map(comp?.fields.map(f => [f.id, f]) || []);
  items = current.spec.fields.map((spec,i) => summarize(spec,i,comparisons));
  $("count").textContent = items.length + "欄";
  $("ms").textContent = r ? Math.round(r.page.times["指定欄"]) + " ms" : "—";
  $("review").hidden = !items.length;
  $("empty").hidden = !!items.length;
  $("listbar").hidden = $("rows").hidden = !items.length;
  $("filter").options[1].textContent = "要注意 " + items.filter(x => x.warning).length;
  $("filter").options[2].textContent = "候補なし " + items.filter(x => !x.text).length;
  $("model").textContent = r ? "CPU " + r.run.threads + "スレッド" : "PNG・JPEG・PDF";
  let hint = "合成データで学習したモデルで、指定欄だけを読み取ります。候補は原画像と照合してください。";
  if (comp) {
    hint = "合成学習の指定欄モデルと従来のページOCRを併用中。ページOCRは実画像の学習履歴を含みます。";
    $("model").textContent = "ページOCR " + Math.round(comp.times["ページ全体"]) + " ms ／ 欄照合 " + Math.round(comp.times["欄照合"]) + " ms";
  }
  const alerts = [];
  if (current.origin === "detected") {
    alerts.push("自動検出の枠と種類は仮のものです。読み落としがないか確認してください。" +
      (current.omitted ? "表だけの検出・縦書きなど対象外の候補 " + current.omitted + "件。" : ""));
  }
  if (r?.page.row_issues.length) alerts.push("見本・定義に対して過不足のある行が " + r.page.row_issues.length + " 件あります。");
  if (comp?.outside) alerts.push("指定欄に割り当てられなかったページ上の行は " + comp.outside + " 件です。");
  issueText = alerts.join(" ");
  $("hint").textContent = (issueText ? issueText + " " : "") + hint;
  drawBoxes();
  renderList();
  select(current.selected, "refresh");
}
function drawBoxes() {
  $("boxes").replaceChildren();
  for (const item of items) {
    const b = document.createElement("button");
    b.className = "region" + (item.warning ? " issue" : "");
    b.dataset.no = number(item.i);
    b.setAttribute("aria-label", "欄 " + number(item.i) + " " + kinds[item.spec.kind]);
    b.title = b.getAttribute("aria-label") + "  " + (item.text || item.warning);
    position(b,item.spec.box);
    b.onclick = () => {
      if (busy) return;
      if (!$("rows").querySelector('[data-index="'+item.i+'"]')) {
        $("filter").value = "all"; renderList();
      }
      select(item.i,"image");
    };
    $("boxes").append(b);
  }
}
function shown() {
  const mode = $("filter").value;
  return items.filter(x => mode === "all" || (mode === "issues" ? !!x.warning : !x.text));
}
function renderList() {
  const list = $("rows"), scroll = list.scrollTop;
  list.replaceChildren();
  for (const item of shown()) {
    const row = document.createElement("button");
    row.className = "row"; row.dataset.index = item.i;
    for (const value of [number(item.i),labels[item.spec.kind],item.text || "—",item.warning]) {
      const cell = document.createElement(row.childElementCount === 3 ? "small" : "span");
      cell.textContent = value;
      row.append(cell);
    }
    row.onclick = () => { if (!busy) select(item.i,"row"); };
    list.append(row);
  }
  if (items.length && !list.children.length) {
    const p = document.createElement("p");
    p.className = "noMatch"; p.textContent = "該当する欄はありません";
    list.append(p);
  }
  list.scrollTop = scroll;
}
$("filter").onchange = () => {
  renderList();
  select(shown()[0]?.i ?? -1, "row");
};
function reveal(i) {
  const b = $("boxes").children[i], view = $("view");
  if (!b || $("boxes").hidden) return;
  const r = b.getBoundingClientRect(), rect = view.getBoundingClientRect();
  if (r.top < rect.top || r.left < rect.left || r.bottom > rect.bottom || r.right > rect.right) {
    view.scrollBy(r.x+r.width/2-rect.x-rect.width/2, r.y+r.height/2-rect.y-rect.height/2);
  }
}
function select(i, source) {
  if (source !== "refresh") replacing = false;
  current.selected = i;
  for (const row of $("rows").querySelectorAll(".row")) {
    const selected = +row.dataset.index === i;
    row.setAttribute("aria-pressed",String(selected));
    if (selected && source !== "row") {
      const list = $("rows");
      const a = list.getBoundingClientRect(), b = row.getBoundingClientRect();
      if (b.top < a.top || b.bottom > a.bottom) list.scrollTop += b.top - a.top - (a.height-b.height)/2;
    }
  }
  [...$("boxes").children].forEach((b,k) => b.classList.toggle("active",k===i));
  if (source === "row") { showBoxes(true); reveal(i); }
  $("detail").hidden = !items[i];
  if (items[i]) detail(items[i]);
  controls();
}

function detail({i, spec, f, text, other, warning}) {
  $("selected").textContent = "選択欄 " + number(i);
  $("changeKind").value = spec.kind;
  const [x, y, r, b] = spec.box, w = r-x, h = b-y, angle = current.spec.rotation || 0;
  const c = $("cut");
  c.width = angle % 180 ? h : w;
  c.height = angle % 180 ? w : h;
  const g = c.getContext("2d");
  g.translate(c.width/2,c.height/2); g.rotate(-angle * Math.PI / 180);
  g.drawImage($("image"),x,y,w,h,-w/2,-h/2,w,h);
  $("value").textContent = text || warning;
  $("value").classList.toggle("noValue",!text);
  const lines = ["欄ID　" + spec.id + "　／　範囲　" + spec.box.join(", ")];
  const reasons = r => r.map(k => current.result.labels[k] || k).join("、");
  let note = "";
  if (other) {
    const otherText = other.source_text || "未検出";
    note = "ページOCR　" + otherText + (otherText !== text && text ? "  （相違あり）" : "");
    if (other.candidate && other.candidate !== other.source_text) lines.push("ページ照合の別候補　" + other.candidate);
    if (other.count_range) lines.push("ページ照合の推定文字数　" + other.count_range.join("～"));
    if (other.reasons.length) lines.push("ページ照合　" + reasons(other.reasons));
  }
  if (f) {
    const extra = f.reasons.filter(k => !["crop_review_only","line_review_only"].includes(k));
    if (extra.length) note += (note ? " ／ " : "") + reasons(extra);
    const jp = f.line_review;
    if (jp) {
      lines.push("和文の初回候補　" + (jp.first_candidate || "なし"));
      if (jp.readings.length) lines.push("再読時の候補　" + jp.readings.map(s => s.text || "なし").join(" ／ "));
      if (jp.layout_candidate) lines.push("字間を反映した表示案　" + jp.layout_candidate + "（空白は推定）");
    } else if (f.readings.length) {
      for (const k of [0,1]) {
        const variants = f.readings.filter(s => (s.reader || 0) === k).map(s => s.text || "なし");
        lines.push((k === 0 ? "英数字" : "小さい印字") + "　" + [...new Set(variants)].join(" ／ "));
      }
    }
    if (text) lines.push("候補の文字数　" + [...text].length + "（原本の文字数は未確認）");
  }
  $("explanation").textContent = note;
  $("evidence").textContent = lines.join("\n");
  $("detail").scrollTop = 0;
}

$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(items[current.selected].text);
    toast("候補をコピーしました");
  } catch { message("候補を選択してコピーしてください"); }
};
document.addEventListener("click", e => { if (!e.target.closest("#save")) $("save").open = false; });
function download(content, type, suffix) {
  const a = document.createElement("a");
  const url = URL.createObjectURL(new Blob([content],{type}));
  a.href = url;
  a.download = doc.name.replace(/\.[^.]+$/,"") + "_p" + (page+1) + "_" + suffix;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  $("save").open = false;
}
$("json").onclick = () => {
  const report = {...current.result, name:doc.name, page_count:doc.pages,
    scope:"current_page_only", box_origin:current.origin, excluded_proposals:current.omitted};
  download(JSON.stringify(report,null,2),"application/json","確認用.json");
};
$("saveSpec").onclick = () => {
  download(JSON.stringify(current.spec,null,2),"application/json","欄定義.json");
};
$("csv").onclick = () => {
  const columns = [["ページ","欄ID","種類","状態","候補（要確認）","ページOCR","注意","確認理由","ページ照合の理由","左","上","右","下"]];
  for (const {spec,f,text,other,warning} of items) {
    const reasons = list => list.map(k => current.result.labels[k] || k).join(" ／ ");
    columns.push([page+1,spec.id,kinds[spec.kind],f.status,text,other?.source_text || "",warning,
      reasons(f.reasons),reasons(other?.reasons || []),...spec.box]);
  }
  function quote(value) {
    const s = String(value);
    const safe = /^\s*[=+\-@＝＋－＠]/u.test(s) ? "'" + s : s;
    return '"' + safe.replaceAll('"','""') + '"';
  }
  download("\ufeff" + columns.map(c => c.map(quote).join(",")).join("\r\n") + "\r\n", "text/csv;charset=utf-8","候補.csv");
};
$("loadSpec").onclick = $("loadEmpty").onclick = () => {
  $("save").open = false;
  $("specInput").click();
};
$("specInput").onchange = e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  task("欄定義を照合しています…", async () => {
    if (file.size > 256 * 1024) throw Error("この画面で保存した欄定義のJSONを選んでください");
    let spec;
    try { spec = JSON.parse(await file.text()); } catch { throw Error("欄定義のJSONを開けませんでした"); }
    if (!spec || !Array.isArray(spec.fields) || !spec.fields.length) throw Error("枠を保存したJSONを選んでください");
    await replaceSpec(spec,0,{compare:false,origin:"imported",omitted:0});
    toast("枠を読み込みました。原画像との位置合わせを確認してください");
  });
};

const query = new URLSearchParams(location.search);
if (query.has("doc")) {
  task("文書を開いています…",async () => {
    const info = await request("/fields/doc/" + encodeURIComponent(query.get("doc")));
    await switchPage(info,Number(query.get("page") || 0),true);
  });
} else {
  example(query.get("sample") === "photo" ? "photo" : "print");
}
