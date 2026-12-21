// Zero-touch automated output assembly and integrity verification (print-consensus-4).
// The table CSV is a separate view of the original grid and is never rewritten.
// Reconstruct the exact server transcript from verified automatic items before honoring
// any automatic edit. Missing evidence, stale ids, conflicts, sign drops or a partial
// response safely fall back to the untouched Stage-1 lines.

const POLICY = "print-consensus-4";
const ALLOWED_RULES = new Set([
  "date_marks",
  "amount_group",
  "missing_character",
  "verified_value",
  "verified_jp",
  "spanning_split",
]);
const ALLOWED_ACTIONS = new Set([
  "single_replace",
  "fragment_replace",
  "spanning_split",
  "missing_add",
]);
const ALLOWED_ADD_ORIGINS = new Set(["label", "column", "cell", "expected"]);
const PLAIN = /^[-A-Z0-9.,+/:]{4,24}$/u;
const CURRENCY_CHARS = /[¥￥]/u;
const BAD_CAND_CHARS = /[\r\n\t□■?\uFFFD〓]/u;
const JP_CTC_MIN_EFF_ROWS = 12;
const JP_CTC_MIN_CHAR_W = 13.5;
const JP_CTC_MIN_ASPECT = 0.78;
const JP_CTC_WIDE_CHAR_W = 16.0;

function validScores(v, item) {
  const isJpCtc = v?.rule === "verified_jp" && v?.jp_method === "ctc_forced";
  if (
    !v ||
    v.passed !== true ||
    !ALLOWED_RULES.has(v.rule) ||
    !ALLOWED_ACTIONS.has(v.auto_action) ||
    !Number.isInteger(v.views) ||
    v.views < 1 ||
    v.views > 4 ||
    v.char_count !== item.candidate.length ||
    !Number.isFinite(v.min_peak) ||
    v.min_peak < (isJpCtc ? 0 : 0.7) ||
    v.min_peak > 1 ||
    !Number.isFinite(v.max_reject) ||
    v.max_reject < 0 ||
    v.max_reject > 0.48 ||
    !Number.isFinite(v.max_count_error) ||
    v.max_count_error < 0 ||
    v.max_count_error > 0.42 ||
    !Number.isFinite(v.shape_score) ||
    !Number.isFinite(v.shape_threshold) ||
    v.shape_score >= v.shape_threshold
  ) {
    return false;
  }
  if (isJpCtc) {
    if (
      v.models_agreed !== 3 ||
      v.views !== 2 ||
      v.ctc_views_agreed !== 6 ||
      !Number.isFinite(v.ctc_min_margin) ||
      v.ctc_min_margin < 2.0 ||
      !Number.isFinite(v.ctc_max_nll) ||
      v.ctc_max_nll < 0 ||
      v.ctc_max_nll > 1.0 ||
      !Number.isFinite(v.char_width) ||
      v.char_width < JP_CTC_MIN_CHAR_W ||
      !Number.isFinite(v.char_aspect) ||
      (v.char_width < JP_CTC_WIDE_CHAR_W && v.char_aspect < JP_CTC_MIN_ASPECT) ||
      !Number.isInteger(v.effective_rows) ||
      v.effective_rows < JP_CTC_MIN_EFF_ROWS
    ) {
      return false;
    }
  }
  if (v.rule !== "verified_jp") {
    if (!Number.isFinite(v.pair_min) || v.pair_min < 0.55 || v.pair_min > 1) {
      return false;
    }
  }
  if (v.rule === "missing_character" && v.binary) {
    if (
      !Number.isInteger(v.column_support) ||
      !Number.isInteger(v.column_seen) ||
      v.column_support < 2 ||
      v.column_support > v.column_seen ||
      3 * v.column_support < 2 * v.column_seen
    ) {
      return false;
    }
  }
  return true;
}

function validContent(item, v) {
  const src = item.source || "";
  const dst = item.candidate;
  if (typeof dst !== "string" || !dst.length || BAD_CAND_CHARS.test(dst)) return false;
  if (v.auto_action === "spanning_split") {
    if (
      !Array.isArray(item.auto_pieces) ||
      item.auto_pieces.length < 2 ||
      item.auto_pieces.some(
        (p) =>
          !p ||
          typeof p.text !== "string" ||
          !p.text.length ||
          BAD_CAND_CHARS.test(p.text) ||
          !Array.isArray(p.box) ||
          p.box.length !== 4,
      )
    ) {
      return false;
    }
    return item.auto_pieces.map((p) => p.text).join("　") === dst;
  }
  if (item.kind === "jp_line") {
    return (
      v.rule === "verified_jp" &&
      v.auto_action === "single_replace" &&
      dst.length >= 2 &&
      dst.length <= 16 &&
      !CURRENCY_CHARS.test(src) &&
      !CURRENCY_CHARS.test(dst)
    );
  }
  if (!PLAIN.test(dst)) return false;
  const mightBeAmount =
    item.kind === "amount" || v.eff_kind === "amount" || dst.includes(",");
  if (
    mightBeAmount &&
    (src.startsWith("-") || /^[□■?\uFFFD〓]/u.test(src)) &&
    !dst.startsWith("-")
  ) {
    return false;
  }
  return true;
}

export function automaticItems(result, choices = new Map(), enabled = true) {
  const a = result?.assist;
  if (
    !enabled ||
    a?.auto_enabled !== true ||
    a.enabled !== true ||
    !Array.isArray(a.items) ||
    a.auto_policy !== POLICY ||
    a.state !== "done" ||
    a.errors?.length !== 0 ||
    !a.auto_applied
  ) {
    return [];
  }
  if (
    a.items.some(
      (item) =>
        !Number.isInteger(item?.id) ||
        !Array.isArray(item.line_ids) ||
        !Array.isArray(item.duplicate_ids),
    )
  ) {
    return [];
  }
  const items = a.items.filter((item) => item.auto_value != null);
  if (
    items.length !== a.auto_applied ||
    new Set(a.items.map((i) => i.id)).size !== a.items.length
  ) {
    return [];
  }
  const owners = new Map();
  for (const item of a.items) {
    for (const i of [...item.line_ids, ...item.duplicate_ids]) {
      owners.set(i, (owners.get(i) || 0) + 1);
    }
  }
  const replacements = new Map();
  const removed = new Set();
  const additions = [];
  for (const item of items) {
    const v = item.verification;
    if (
      item.safe !== true ||
      item.detached_mark ||
      item.partial !== false ||
      item.conflict !== false ||
      item.duplicate_ids.length !== 0 ||
      item.alternatives?.length !== 0 ||
      (!item.pieces && item.context?.length) ||
      item.needs_review !== false ||
      item.auto_value !== item.candidate ||
      !validScores(v, item) ||
      !validContent(item, v)
    ) {
      return [];
    }
    const act = v.auto_action;
    if (act === "missing_add") {
      if (
        item.action !== "add" ||
        item.line_ids.length !== 0 ||
        item.pieces ||
        item.source ||
        !ALLOWED_ADD_ORIGINS.has(item.origin)
      ) {
        return [];
      }
      additions.push(item.auto_value);
      continue;
    }
    if (item.action !== "replace" || item.different !== true) return [];
    const ids = item.line_ids;
    if (act === "single_replace" && (ids.length !== 1 || item.pieces)) return [];
    if (act === "fragment_replace" && (ids.length < 2 || item.pieces)) return [];
    if (act === "spanning_split" && (ids.length !== 1 || !item.pieces)) return [];
    let joinedSrc = "";
    for (const idx of ids) {
      if (
        !Number.isInteger(idx) ||
        idx < 0 ||
        idx >= result.lines.length ||
        owners.get(idx) !== 1 ||
        removed.has(idx)
      ) {
        return [];
      }
      const line = result.lines[idx];
      if (line.vert || (line.kind && line.kind !== "印字")) {
        return [];
      }
      joinedSrc += line.text;
      removed.add(idx);
    }
    if (joinedSrc !== item.source || item.source === item.auto_value) return [];
    replacements.set(Math.min(...ids), item.auto_value);
  }
  const rows = [];
  result.lines.forEach((line, index) => {
    if (replacements.has(index)) rows.push(replacements.get(index));
    if (!removed.has(index)) rows.push(line.text);
  });
  rows.push(...additions);
  if (rows.join("\n") !== a.text) return [];
  return items.filter((item) => !choices.has(item.id));
}

export function outputRows(result, choices = new Map(), enabled = true) {
  const replacements = new Map();
  const additions = [];
  const removed = new Set();
  const applied = new Set(automaticItems(result, choices, enabled));
  for (const item of result.assist?.items || []) {
    if (applied.has(item)) {
      if (item.action === "add" && !item.line_ids.length) {
        additions.push({
          text: item.auto_value,
          automatic: true,
          added: true,
          item,
          index: null,
          box: item.box,
        });
      } else {
        for (const i of item.line_ids) removed.add(i);
        const first = Math.min(...item.line_ids);
        replacements.set(first, {
          text: item.auto_value,
          automatic: true,
          item,
          line: result.lines[first],
          index: first,
          box: item.box,
          pieces: item.auto_pieces || null,
        });
      }
      continue;
    }
    if (choices.get(item.id) !== "accept" || !item.safe || !item.candidate || item.partial) {
      continue;
    }
    if (item.action === "add" && !item.line_ids.length) {
      additions.push({ text: item.candidate, approved: true, item, index: null, box: item.box });
    } else if (item.action === "replace" && item.line_ids.length) {
      const ids = [...item.line_ids, ...item.duplicate_ids];
      if (
        ids.some(
          (i) =>
            !Number.isInteger(i) || i < 0 || i >= result.lines.length || removed.has(i),
        )
      ) {
        throw Error("確認済みの範囲が競合しています。選択を見直してください");
      }
      for (const i of ids) removed.add(i);
      const first = Math.min(...item.line_ids);
      replacements.set(first, {
        text: item.candidate,
        approved: true,
        item,
        index: first,
        box: item.box,
      });
    }
  }
  const rows = [];
  result.lines.forEach((line, index) => {
    if (replacements.has(index)) rows.push(replacements.get(index));
    if (!removed.has(index)) rows.push({ text: line.text, line, index });
  });
  return rows.concat(additions);
}

export function pageText(result, choices, enabled = true) {
  return outputRows(result, choices, enabled)
    .map((row) => row.text)
    .join("\n");
}

export function allText(pages, enabled = true) {
  if (!pages.length || pages.some((p) => !p.result || p.result.error)) {
    throw Error("未処理または失敗したページがあります。個別に本文をコピーできます");
  }
  return (
    pages
      .map(
        (p) =>
          (pages.length > 1 ? "===== " + p.name + " =====\n" : "") +
          pageText(p.result, p.choices, enabled),
      )
      .join("\n\n") + "\n"
  );
}
