// Execute the very same text exporter as the browser on every measured result.
// This step receives neither page geometry nor correct answers.
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { allText, pageText, outputRows } from "../ocr/demo_output.mjs";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";

const dir = process.argv[2];
const src = fs.createReadStream(path.join(dir, "results.jsonl"));
const destination = fs.createWriteStream(path.join(dir, "exports.jsonl"), { flags: "wx" });
for await (const line of readline.createInterface({ input: src, crlfDelay: Infinity })) {
  const { file, arm, cycle, result } = JSON.parse(line);
  if (cycle) continue;
  const text = pageText(result);
  const saved = allText([{ result, name: file, choices: new Map() }]);
  assert.equal(saved, text + "\n");
  const source = result.lines.map((o) => o.text).join("\n");
  const raw = pageText(result, new Map(), false);
  assert.equal(raw, source);
  assert.equal(allText([{ result, name: file }], false), raw + "\n");
  assert.equal(text, result.assist?.text ?? source);
  const finalRows = outputRows(result);
  const applied = finalRows
    .filter((row) => row.automatic)
    .map((row) => ({
      id: row.item.id,
      index: row.index,
      line_ids: row.item.line_ids,
      action: row.item.verification?.auto_action || row.item.action,
      text: row.text,
      box: row.box || row.item.box || null,
      pieces: row.pieces || null,
    }));
  assert.equal(applied.length, result.assist?.auto_applied || 0);
  const undoAll = new Map(applied.map((row) => [row.id, "revert"]));
  assert.equal(pageText(result, undoAll), source);
  for (const row of applied) {
    const choices = new Map([[row.id, "revert"]]);
    const undo = outputRows(result, choices);
    assert.equal(undo.filter((r) => r.automatic).length, applied.length - 1);
    if (row.index === null) {
      assert.equal(undo.length, finalRows.length - 1);
    } else {
      const restored = undo.find((r) => r.index === row.index);
      assert.ok(restored && !restored.automatic);
      assert.equal(restored.text, result.lines[row.index].text);
      for (const lid of row.line_ids) {
        const part = undo.find((r) => r.index === lid);
        assert.ok(part && part.text === result.lines[lid].text);
      }
    }
  }
  const rows = finalRows.map((o) => ({
    index: o.index,
    text: o.text,
    box: o.box || null,
    pieces: o.pieces || null,
    automatic: !!o.automatic,
  }));
  const hash = createHash("sha256").update(text).digest("hex");
  // Exercise one explicit approval at a time, without guessing human choices.
  const actions = [];
  for (const item of result.assist?.items || []) {
    if (!item.action) continue;
    const choices = new Map([[item.id, "accept"]]);
    const proposed = outputRows(result, choices);
    const changed = proposed.filter((o) => o.approved);
    assert.equal(changed.length, 1);
    assert.equal(changed[0].text, item.candidate);
    assert.equal(allText([{ result, name: file, choices }]), pageText(result, choices) + "\n");
    const removed = [];
    if (item.action === "replace") {
      const present = new Set(proposed.filter((o) => !o.approved && o.index !== null).map((o) => o.index));
      const base = new Set(finalRows.filter((o) => o.index !== null).map((o) => o.index));
      for (const idx of base) {
        if (!present.has(idx)) removed.push(idx);
      }
      removed.sort((a, b) => a - b);
    }
    actions.push({ id: item.id, removed, text: changed[0].text });
  }
  destination.write(JSON.stringify({ file, arm, hash, rows, actions, applied }) + "\n");
}
destination.end();
