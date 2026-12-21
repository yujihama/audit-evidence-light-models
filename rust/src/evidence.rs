use crate::pipeline::LineJson;
use crate::reader::LineOutput;
use serde::Serialize;
use unicode_normalization::UnicodeNormalization;

// Positions are relative to the original line quad and survive all page mappings.
// They are CTC peaks of the primary reader, not bounding boxes of the final text.
#[derive(Clone, Debug, Serialize)]
pub struct Trace {
    pub text: String,
    pub second: Option<String>,
    pub peaks: Vec<Peak>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Peak {
    pub u: f32,
    pub p: f32,
    pub alt: Option<char>,
    pub gap: Option<f32>,
}

pub fn trace(line: &LineOutput, chars: &[char], second: Option<&str>) -> Trace {
    let mut peaks = Vec::new();
    let mut start = 0;
    let n = line.raw_ids.len();
    while start < n {
        let id = line.raw_ids[start];
        let mut end = start + 1;
        let mut best = start;
        while end < n && line.raw_ids[end] == id {
            if line.raw_probs[end] > line.raw_probs[best] {
                best = end;
            }
            end += 1;
        }
        if id != 0 {
            let tk = line.topk.as_ref().and_then(|items| items.get(peaks.len()));
            let pair = tk.filter(|t| t.ids.len() >= 2 && t.logps.len() >= 2);
            peaks.push(Peak {
                u: (best as f32 + 0.5) / n as f32,
                p: line.raw_probs[best],
                alt: pair.and_then(|t| chars.get(t.ids[1].checked_sub(1)?).copied()),
                gap: pair.map(|t| t.logps[0] - t.logps[1]),
            });
        }
        start = end;
    }
    Trace {
        text: line.text.clone(),
        second: second.map(str::to_owned),
        peaks,
    }
}

fn overlap(a: [f32; 4], b: [f32; 4]) -> bool {
    let [l, t, r, d] = a;
    let [x, y, xx, yy] = b;
    let w = (r - l).min(xx - x);
    let h = (d - t).min(yy - y);
    w > 0.0
        && h > 0.0
        && (d - t).max(yy - y) <= 2.0 * h
        && r.min(xx) - l.max(x) >= 0.73 * w
        && d.min(yy) - t.max(y) >= 0.65 * h
}

// Same geometry and arbitration as field_audit.evidence.reconcile_lines.
pub fn reconcile_lines(mut lines: Vec<LineJson>, side: bool) -> Vec<LineJson> {
    if !lines.iter().any(|l| l.src == "tab") {
        return lines;
    }
    let boxes: Vec<_> = lines
        .iter()
        .map(|line| {
            let [x, y, r, b] = crate::det::quad_bbox(&line.box_quad);
            if side {
                [y, x, b, r]
            } else {
                [x, y, r, b]
            }
        })
        .collect();
    let norm = |s: &str| s.nfkc().filter(|c| !c.is_whitespace()).collect::<String>();
    let mut remove = vec![false; lines.len()];
    for k in 0..lines.len() {
        if lines[k].src != "tab" {
            continue;
        }
        let mut ids: Vec<_> = (0..lines.len())
            .filter(|&i| lines[i].src != "tab" && overlap(boxes[i], boxes[k]))
            .collect();
        if ids.is_empty() {
            continue;
        }
        ids.sort_by(|&a, &b| boxes[a][0].total_cmp(&boxes[b][0]));
        let text: String = ids.iter().map(|&i| norm(&lines[i].text)).collect();
        let disputed = lines[k].check || text != norm(&lines[k].text);
        let alternate = lines[k].clone();
        lines[ids[0]].alternatives.push(alternate);
        for i in ids {
            let previous = lines[i].check;
            lines[i].check_before_merge.get_or_insert(previous);
            lines[i].check |= disputed;
        }
        remove[k] = true;
    }
    lines
        .into_iter()
        .zip(remove)
        .filter_map(|(line, drop)| (!drop).then_some(line))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(x: f32, y: f32, w: f32, text: &str, src: &'static str) -> LineJson {
        LineJson {
            box_quad: [[x, y], [x + w, y], [x + w, y + 18.0], [x, y + 18.0]],
            text: text.into(),
            conf: 0.98,
            p_text: 0.99,
            src,
            kind: "印字",
            script: "英数字",
            check: false,
            has_unknown: false,
            unknown_spans: Vec::new(),
            p_ok: None,
            reader: "main",
            agree: None,
            sim: None,
            min_conf: None,
            diff: None,
            vert: false,
            check_before_merge: None,
            ctc: None,
            alternatives: Vec::new(),
        }
    }

    #[test]
    fn overlapping_fragments_preserve_the_competing_band_once() {
        let a = sample(10.0, 0.0, 20.0, "11", "det");
        let b = sample(35.0, 0.0, 20.0, "22", "rec");
        let tab = sample(8.0, 0.0, 48.0, "112", "tab");
        let repeated = sample(10.0, 40.0, 20.0, "11", "tab");
        let out = reconcile_lines(vec![a, b, tab, repeated], false);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].alternatives[0].text, "112");
        assert_eq!(out[0].check_before_merge, Some(false));
        assert!(out[0].check && out[1].check && !out[2].check);
        assert!(out[1].alternatives.is_empty());
        assert_eq!(reconcile_lines(out, false).len(), 3);
    }

    #[test]
    fn agreement_preserves_the_original_spelling_and_position() {
        let a = sample(10.0, 30.0, 20.0, "１１", "det");
        let b = sample(10.0, 30.0, 20.0, "11", "tab");
        let out = reconcile_lines(vec![b, a], true);
        assert_eq!(out.len(), 1);
        assert!(!out[0].check);
        assert_eq!(out[0].text, "１１");
        assert_eq!(out[0].alternatives[0].text, "11");
    }

    #[test]
    fn blank_separates_repeated_peaks_and_missing_second_is_not_agreement() {
        let output = LineOutput {
            text: "11".into(),
            conf: 0.96,
            raw_ids: vec![0, 1, 1, 0, 1, 0],
            raw_probs: vec![1.0, 0.75, 0.99, 1.0, 0.93, 1.0],
            margin: 0.0,
            topk: Some(vec![crate::reader::TopKItem {
                ids: vec![1, 2],
                logps: vec![-0.1, -1.1],
                p1: 0.99,
            }]),
        };
        let t = trace(&output, &['1', 'I'], None);
        assert!(t.second.is_none());
        assert_eq!(t.peaks.len(), 2);
        assert_eq!(t.peaks[0].alt, Some('I'));
        assert_eq!(t.peaks[0].p, 0.99);
        assert!(t.peaks[0].u < t.peaks[1].u);
    }
}
