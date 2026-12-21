import test from "node:test";
import assert from "node:assert/strict";
import { allText, pageText, outputRows, automaticItems } from "./demo_output.mjs";

function sample() {
  return {
    lines: ["日付", "2025.0", "4.11", "2025.04.17", "99,800", "共通"].map((text) => ({ text })),
    tables: [{ csv: "日付,2025.04.17\n金額,99,800" }],
    assist: {
      items: [
        {
          id: 0,
          line_ids: [1, 2],
          duplicate_ids: [3],
          candidate: "2025.04.11",
          safe: true,
          action: "replace",
        },
        { id: 1, line_ids: [4], duplicate_ids: [], candidate: "-99,800", safe: true, action: "replace" },
        { id: 2, line_ids: [], duplicate_ids: [], candidate: "Q-007", safe: true, action: "add" },
        {
          id: 3,
          line_ids: [5],
          duplicate_ids: [],
          candidate: "秘??事項",
          partial: true,
          safe: true,
          action: null,
        },
        { id: 4, line_ids: [5], duplicate_ids: [], candidate: "別の欄", safe: false, action: null },
      ],
    },
  };
}
const base = "日付\n2025.0\n4.11\n2025.04.17\n99,800\n共通";

test("default, keep and undo all leave the exact baseline untouched", () => {
  const r = sample(),
    choices = new Map();
  const clone = structuredClone(r);
  assert.equal(pageText(r), base);
  choices.set(0, "keep");
  assert.equal(allText([{ result: r, choices }]), base + "\n");
  choices.set(0, "accept");
  assert.equal(pageText(r, choices), "日付\n2025.04.11\n99,800\n共通");
  assert.deepEqual(r, clone);
  choices.delete(0);
  assert.equal(pageText(r, choices), base);
  delete r.assist;
  assert.equal(pageText(r, choices), base);
});

test("accepted edits remain local to each page, even with the same item IDs", () => {
  const r = sample(),
    pages = [
      { name: "1", result: r, choices: new Map([[1, "accept"]]) },
      { name: "2", result: sample(), choices: new Map([[2, "accept"]]) },
    ];
  assert.equal(
    allText(pages),
    "===== 1 =====\n" + base.replace("99,800", "-99,800") + "\n\n===== 2 =====\n" + base + "\nQ-007\n",
  );
  const rows = outputRows(r, pages[0].choices);
  assert.equal(rows.filter((o) => o.approved).length, 1);
  assert.equal(rows[4].index, 4);
});

test("partial, unsafe, failed and unspecified decisions cannot become text", () => {
  const r = sample(),
    choices = new Map([
      [3, "accept"],
      [4, "accept"],
      [2, "review"],
    ]);
  for (const item of r.assist.items.slice(-2)) item.action = "replace";
  assert.equal(pageText(r, choices), base);
  r.assist = { state: "failed", items: [] };
  assert.equal(pageText(r, choices), base);
  assert.equal(pageText({ lines: [], assist: sample().assist }, new Map([[2, "accept"]])), "Q-007");
});

test("overlapping or invalid replacements cannot erase other source text", () => {
  for (const index of [3, 2, 1, -1, 7, 0.2]) {
    const r = sample();
    r.assist.items[1].line_ids = [index];
    assert.throws(
      () =>
        pageText(
          r,
          new Map([
            [0, "accept"],
            [1, "accept"],
          ]),
        ),
      /競合/,
    );
    assert.equal(pageText(r), base);
  }
});

test("a failed or pending page blocks a misleading complete document export", () => {
  for (const result of [{ error: "bad page" }, null]) {
    assert.throws(
      () =>
        allText([
          { name: "1", result: sample() },
          { name: "2", result },
        ]),
      /失敗/,
    );
  }
  assert.throws(() => allText([]), /失敗/);
});

function verified() {
  const r = sample();
  r.lines[0].text = "2033.0927";
  r.lines.push({ text: "Y-1524600" });
  const decision = (id, index, candidate, rule, extra = {}) => ({
    id,
    line_ids: extra.line_ids ?? [index],
    duplicate_ids: [],
    origin: extra.origin ?? "expected",
    kind: extra.kind ?? (rule === "date_marks" ? "date" : rule === "missing_character" ? "id" : "amount"),
    box: extra.box ?? [0, 0, 100, 30],
    candidate,
    auto_value: candidate,
    source: extra.source ?? r.lines[index].text,
    safe: true,
    unknown: false,
    partial: false,
    conflict: false,
    alternatives: [],
    action: extra.action ?? "replace",
    needs_review: false,
    different: true,
    status: extra.status ?? "読み違い候補",
    ...(extra.pieces ? { pieces: extra.pieces, auto_pieces: extra.auto_pieces } : {}),
    verification: {
      passed: true,
      auto_action: extra.auto_action ?? "single_replace",
      char_count: candidate.length,
      rule,
      views: 1,
      models_agreed: 4,
      min_peak: 0.99,
      max_reject: 0.06,
      max_count_error: 0.08,
      shape_score: 0.05,
      shape_threshold: 0.83,
      pair_min: 0.98,
      binary: extra.binary ?? false,
      ...(rule === "missing_character" && extra.binary
        ? { column_support: 3, column_seen: 4 }
        : {}),
      ...(extra.verification || {}),
    },
  });
  r.assist.items.push(
    decision(5, 0, "2033.09.27", "date_marks"),
    decision(6, 6, "VY-1524600", "missing_character", { binary: true }),
  );
  Object.assign(r.assist, {
    enabled: true,
    auto_enabled: true,
    auto_policy: "print-consensus-4",
    state: "done",
    errors: [],
    auto_applied: 2,
    text: "2033.09.27\n2025.0\n4.11\n2025.04.17\n99,800\n共通\nVY-1524600",
  });
  return r;
}
const rawText = (r) => r.lines.map((l) => l.text).join("\n");

test("auto-apply changes only the server-verified lines, keeping source, CSV and review candidates intact", () => {
  const r = verified(),
    before = structuredClone(r);
  const changes = outputRows(r).filter((row) => row.automatic);
  assert.deepEqual(
    changes.map((row) => row.index),
    [0, 6],
  );
  assert.ok(changes.every((row) => !row.approved));
  assert.equal(pageText(r), r.assist.text);
  assert.equal(allText([{ result: r }]), r.assist.text + "\n");
  assert.equal(pageText(r, new Map(), false), rawText(r));
  assert.equal(allText([{ result: r }], false), rawText(r) + "\n");
  assert.deepEqual(r, before);
});

test("print-consensus-4 supports fragment_replace, spanning_split and missing_add", () => {
  const r = sample();
  r.lines[1].text = "円";
  r.lines[2].text = "4";
  r.lines[4].text = "発行日2021-06-24";
  const items = [
    {
      id: 10,
      line_ids: [1, 2],
      duplicate_ids: [],
      origin: "label",
      kind: "date",
      box: [0, 20, 120, 45],
      source: "円4",
      candidate: "2021-06-24",
      auto_value: "2021-06-24",
      safe: true,
      unknown: false,
      partial: false,
      conflict: false,
      alternatives: [],
      action: "replace",
      needs_review: false,
      different: true,
      status: "読み違い候補",
      verification: {
        passed: true,
        auto_action: "fragment_replace",
        rule: "verified_value",
        views: 1,
        char_count: 10,
        min_peak: 0.99,
        max_reject: 0.02,
        max_count_error: 0.1,
        shape_score: 0.08,
        shape_threshold: 0.2,
        pair_min: 0.97,
      },
    },
    {
      id: 11,
      line_ids: [4],
      duplicate_ids: [],
      origin: "line",
      kind: "jp_line",
      box: [0, 60, 220, 85],
      source: "発行日2021-06-24",
      candidate: "発行日　2021-06-24",
      auto_value: "発行日　2021-06-24",
      safe: true,
      unknown: false,
      partial: false,
      conflict: false,
      alternatives: [],
      action: "replace",
      needs_review: false,
      different: true,
      status: "結合行の確認",
      pieces: [
        { box: [0, 60, 80, 85], kind: "jp_line", candidate: "発行日" },
        { box: [90, 60, 220, 85], kind: "date", candidate: "2021-06-24" },
      ],
      auto_pieces: [
        { box: [0, 60, 80, 85], kind: "jp_line", text: "発行日" },
        { box: [90, 60, 220, 85], kind: "date", text: "2021-06-24" },
      ],
      verification: {
        passed: true,
        auto_action: "spanning_split",
        rule: "spanning_split",
        views: 1,
        char_count: 14,
        min_peak: 0.98,
        max_reject: 0.02,
        max_count_error: 0.1,
        shape_score: 0.04,
        shape_threshold: 0.2,
        pair_min: 0.98,
      },
    },
    {
      id: 12,
      line_ids: [],
      duplicate_ids: [],
      origin: "label",
      kind: "date",
      box: [10, 100, 140, 125],
      source: "",
      candidate: "2026.08.18",
      auto_value: "2026.08.18",
      safe: true,
      unknown: false,
      partial: false,
      conflict: false,
      alternatives: [],
      action: "add",
      needs_review: false,
      different: false,
      status: "未検出",
      verification: {
        passed: true,
        auto_action: "missing_add",
        rule: "verified_value",
        views: 1,
        char_count: 10,
        min_peak: 0.99,
        max_reject: 0.01,
        max_count_error: 0.05,
        shape_score: 0.05,
        shape_threshold: 0.2,
        pair_min: 0.99,
      },
    },
  ];
  r.assist = {
    enabled: true,
    auto_enabled: true,
    auto_policy: "print-consensus-4",
    state: "done",
    errors: [],
    auto_applied: 3,
    items,
    text: "日付\n2021-06-24\n2025.04.17\n発行日　2021-06-24\n共通\n2026.08.18",
  };
  assert.equal(pageText(r), r.assist.text);
  assert.equal(automaticItems(r).length, 3);
  const rows = outputRows(r);
  assert.equal(rows.at(-1).added, true);
  assert.equal(rows.at(-1).index, null);
  assert.equal(rows[3].pieces.length, 2);
  // Reverting missing_add removes the appended line; reverting fragment restores both original lines.
  assert.equal(
    pageText(r, new Map([[12, "revert"]])),
    "日付\n2021-06-24\n2025.04.17\n発行日　2021-06-24\n共通",
  );
  assert.equal(
    pageText(r, new Map([[10, "revert"]])),
    "日付\n円\n4\n2025.04.17\n発行日　2021-06-24\n共通\n2026.08.18",
  );
});

test("explicit choices take precedence, revert survives the switch, and undo restores the original policy", () => {
  const r = verified(),
    choices = new Map([
      [5, "revert"],
      [1, "accept"],
    ]);
  const manual = rawText(r).replace("99,800", "-99,800");
  assert.equal(pageText(r, choices), manual.replace("Y-1524600", "VY-1524600"));
  assert.equal(pageText(r, choices, false), manual);
  assert.deepEqual(
    automaticItems(r, choices).map((i) => i.id),
    [6],
  );
  choices.set(6, "accept");
  assert.equal(pageText(r, choices), pageText(r, choices, false));
  assert.equal(automaticItems(r, choices).length, 0);
  choices.set(5, "keep");
  assert.ok(pageText(r, choices).startsWith("2033.0927\n"));
  choices.delete(5);
  assert.ok(pageText(r, choices).startsWith("2033.09.27\n"));
  assert.ok(pageText(r, choices, false).startsWith("2033.0927\n"));
});
test("a global switch applies across pages, manual additions and page-local changes survive", () => {
  const a = verified(),
    b = verified();
  const pages = [
    { name: "A", result: a, choices: new Map([[6, "revert"]]) },
    { name: "B", result: b, choices: new Map([[2, "accept"]]) },
  ];
  assert.equal(
    allText(pages),
    "===== A =====\n" +
      a.assist.text.replace("VY-1524600", "Y-1524600") +
      "\n\n===== B =====\n" +
      b.assist.text +
      "\nQ-007\n",
  );
  assert.equal(
    allText(pages, false),
    "===== A =====\n" + rawText(a) + "\n\n===== B =====\n" + rawText(b) + "\nQ-007\n",
  );
});
test("unverified, stale, overlapping or partial auto decisions fall back to raw text for the whole page", () => {
  for (const mutator of [
    (a) => (a.enabled = false),
    (a) => (a.auto_enabled = false),
    (a) => (a.auto_policy = "print-consensus-3"),
    (a) => (a.auto_applied = 1),
    (a) => (a.state = "failed"),
    (a) => (a.state = "partial"),
    (a) => a.errors.push("failed"),
    (a) => (a.text += "extra"),
    (a, i) => (i.id = 0),
    (a, i) => (i.line_ids = [2]),
    (a, i) => (i.source = "stale"),
    (a, i) => (i.verification = null),
    (a, i) => (i.verification.passed = false),
    (a, i) => (i.verification.rule = "other"),
    (a, i) => (i.verification.auto_action = "other"),
    (a, i) => (i.verification.min_peak = NaN),
    (a, i) => (i.verification.max_count_error = 2),
    (a, i) => (i.verification.char_count = 1),
    (a, i) => (i.verification.shape_score = 0.9),
    (a, i) => (i.verification.pair_min = 0.4),
    (a, i) => (i.detached_mark = true),
    (a, i) => delete i.verification.views,
    (a) => (a.items[6].verification.column_support = 1),
    (a) => (a.items[6].verification.column_seen = 5),
    (a, i) => (i.conflict = true),
    (a, i) => (i.alternatives = ["2033.03.27"]),
    (a, i) => (i.safe = false),
    (a, i) => (i.partial = true),
    (a, i) => (i.context = [0]),
    (a, i) => (i.duplicate_ids = [1]),
    (a, i) => (i.pieces = [{}]),
    (a, i) => (i.needs_review = true),
    (a, i) => (i.action = "add"),
    (a, i) => (i.auto_value = "fake"),
    (a) => a.items[1].duplicate_ids.push(0),
    (a, i, r) => (r.lines[0].text = "changed"),
    (a, i, r) => (r.lines[0].vert = true),
    (a, i) => {
      i.auto_value = i.candidate = "新■図書費";
      i.kind = "jp_line";
      i.verification.rule = "verified_jp";
      i.verification.char_count = i.auto_value.length;
      a.text = a.text.replace("2033.09.27", i.auto_value);
    },
    (a, i) => {
      i.auto_value = i.candidate = "203?.09.27";
      a.text = a.text.replace("2033.09.27", i.auto_value);
    },
  ]) {
    const r = verified();
    mutator(r.assist, r.assist.items[5], r);
    assert.equal(pageText(r), rawText(r), String(mutator));
    assert.equal(allText([{ result: r }]), rawText(r) + "\n");
    assert.deepEqual(automaticItems(r), []);
  }
});

test("export rejects dropped minus sign, ¥ in jp_line and noisy residual missing_add", () => {
  const r = verified();
  const amt = r.assist.items[5];
  r.lines[0].text = "-6,281.436.25";
  amt.kind = "amount";
  amt.source = "-6,281.436.25";
  amt.candidate = amt.auto_value = "6,281,436.25";
  amt.verification.rule = "amount_group";
  amt.verification.char_count = amt.auto_value.length;
  r.assist.text = r.assist.text.replace("2033.09.27", amt.auto_value);
  assert.deepEqual(automaticItems(r), []);

  const r2 = verified();
  const jp = r2.assist.items[5];
  r2.lines[0].text = "¥12,500";
  jp.kind = "jp_line";
  jp.source = "¥12,500";
  jp.candidate = jp.auto_value = "Y12,500";
  jp.verification.rule = "verified_jp";
  jp.verification.char_count = jp.auto_value.length;
  r2.assist.text = r2.assist.text.replace("2033.09.27", jp.auto_value);
  assert.deepEqual(automaticItems(r2), []);

  const r3 = verified();
  const add = r3.assist.items[5];
  add.origin = "residual";
  add.action = "add";
  add.line_ids = [];
  add.source = "";
  add.verification.auto_action = "missing_add";
  r3.assist.text = r3.assist.text.replace("2033.09.27\n", "2033.0927\n") + "\n2033.09.27";
  assert.deepEqual(automaticItems(r3), []);

  const r4 = verified();
  const lead = r4.assist.items[5];
  r4.lines[0].text = "■6,281,436.25";
  r4.lines[0].has_unknown = true;
  r4.lines[0].unknown_spans = [[0, 1]];
  lead.kind = "amount";
  lead.source = "■6,281,436.25";
  lead.unknown = true;
  lead.candidate = lead.auto_value = "6,281,436.25";
  lead.verification.rule = "verified_value";
  lead.verification.char_count = lead.auto_value.length;
  r4.assist.text = r4.assist.text.replace("2033.09.27", lead.auto_value);
  assert.deepEqual(automaticItems(r4), []);
});

test("Stage-1 unknown characters resolved cleanly by verified candidate are accepted", () => {
  const r = verified();
  r.lines[0].text = "203■.09.27";
  r.lines[0].has_unknown = true;
  r.lines[0].unknown_spans = [[3, 4]];
  const item = r.assist.items[5];
  item.source = "203■.09.27";
  item.unknown = true;
  item.partial = false;
  item.status = "部分不明";
  assert.equal(automaticItems(r).length, 2);
  assert.equal(pageText(r), r.assist.text);
});

test("verified_jp with ctc_forced enforces delta>=2.0, nll<=1.0, 3 models and allows min_peak<0.7", () => {
  const baseR = () => {
    const r = verified();
    r.lines[0].text = "新■図書費";
    r.lines[0].has_unknown = true;
    const jp = r.assist.items[5];
    jp.kind = "jp_line";
    jp.source = "新■図書費";
    jp.candidate = jp.auto_value = "新聞図書費";
    jp.unknown = true;
    jp.partial = false;
    jp.status = "部分不明";
    jp.verification = {
      passed: true,
      auto_action: "single_replace",
      rule: "verified_jp",
      jp_method: "ctc_forced",
      eff_kind: "jp_line",
      models_agreed: 3,
      views: 2,
      ctc_views_agreed: 6,
      char_count: 5,
      min_peak: 0.58,
      ctc_min_margin: 2.35,
      ctc_max_nll: 0.18,
      char_width: 16.8,
      char_aspect: 0.98,
      effective_rows: 17,
      max_count_error: 0,
      max_reject: 0,
      shape_score: 0,
      shape_threshold: 1,
      binary: false,
    };
    r.assist.text = r.assist.text.replace("2033.09.27", "新聞図書費");
    return r;
  };
  const ok = baseR();
  assert.equal(automaticItems(ok).length, 2);
  assert.equal(pageText(ok), ok.assist.text);

  // Wide text (>= 16.0 px/char) in a tall bordered cell still passes even with aspect < 0.78
  const wide = baseR();
  wide.assist.items[5].verification.char_width = 23.5;
  wide.assist.items[5].verification.char_aspect = 0.70;
  wide.assist.items[5].verification.effective_rows = 30;
  assert.equal(automaticItems(wide).length, 2);

  // consensus_fast without char_width/char_aspect/effective_rows remains unchanged
  const fast = baseR();
  const fv = fast.assist.items[5].verification;
  fv.jp_method = "consensus_fast";
  fv.min_peak = 0.97;
  delete fv.ctc_views_agreed;
  delete fv.ctc_min_margin;
  delete fv.ctc_max_nll;
  delete fv.char_width;
  delete fv.char_aspect;
  delete fv.effective_rows;
  assert.equal(automaticItems(fast).length, 2);

  for (const mutate of [
    (v) => (v.ctc_min_margin = 1.99),
    (v) => (v.ctc_max_nll = 1.01),
    (v) => (v.models_agreed = 2),
    (v) => (v.ctc_views_agreed = 5),
    (v) => delete v.ctc_views_agreed,
    (v) => (v.views = 1),
    (v) => delete v.ctc_min_margin,
    (v) => (v.char_width = 13.49),
    (v) => {
      v.char_width = 14.5;
      v.char_aspect = 0.77;
    },
    (v) => (v.effective_rows = 11),
    (v) => (v.char_width = null),
    (v) => delete v.char_width,
    (v) => delete v.char_aspect,
    (v) => delete v.effective_rows,
    (v) => delete v.jp_method, // fast-path still requires min_peak >= 0.7
  ]) {
    const bad = baseR();
    mutate(bad.assist.items[5].verification);
    assert.deepEqual(automaticItems(bad), [], String(mutate));
    assert.equal(pageText(bad), rawText(bad), String(mutate));
  }
});

test("visual_lattice and advisory master_reference never alter confirmed body text", () => {
  const r = verified();
  r.assist.items.push({
    id: 99,
    line_ids: [5],
    duplicate_ids: [],
    origin: "line",
    kind: "jp_line",
    box: [0, 0, 80, 24],
    source: "共通",
    candidate: "新聞図書費",
    auto_value: null,
    safe: true,
    partial: false,
    conflict: false,
    alternatives: [],
    action: "replace",
    needs_review: true,
    different: true,
    status: "読み違い候補",
    visual_lattice: "新{閲|聞}図書費",
    visual_candidates: [
      { text: "新閲図書費", p_vis: 0.6 },
      { text: "新聞図書費", p_vis: 0.38 },
    ],
    master_reference: {
      term: "新聞図書費",
      p_vis: 0.38,
      applied_to_text: false,
      basis: "参考",
    },
  });
  const text = pageText(r);
  assert.equal(text, r.assist.text);
  assert.ok(!text.includes("新{閲|聞}図書費"));
  assert.ok(!text.includes("新聞図書費"));
  assert.equal(allText([{ result: r }]), r.assist.text + "\n");
});
