//! Selective re-reading shared by the page and local table passes.
use crate::imgproc::GrayImage;
use crate::pipeline::ProfileBundle;
use crate::reader::{
    accept_fp32_second, decoded_char_probs, is_icon_shape_alias, want_fp32_second, LineOutput,
};
use unicode_normalization::UnicodeNormalization;

pub fn minimum(out: &LineOutput) -> f32 {
    out.raw_ids
        .iter()
        .zip(&out.raw_probs)
        .filter(|(&id, _)| id > 0)
        .map(|(_, &p)| p)
        .reduce(f32::min)
        .unwrap_or(0.)
}

fn ink_gap(main: &LineOutput, crop: &GrayImage) -> Option<usize> {
    if main.text.chars().count() < 5
        || main
            .text
            .chars()
            .any(|c| c.is_ascii() || c.is_whitespace() || c == '□')
    {
        return None;
    }
    let starts: Vec<_> = main
        .raw_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v > 0 && (i == 0 || v != main.raw_ids[i - 1])).then_some(i))
        .collect();
    if starts.len() != main.text.chars().count() || crop.h != 32 {
        return None;
    }
    let gaps: Vec<_> = starts.windows(2).map(|a| (a[1] - a[0]) as f32).collect();
    let pitch = crate::imgproc::median_f32(&gaps);
    let (k, &gap) = gaps.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    if pitch < 5.
        || gap < 1.65 * pitch
        || gap > 2.4 * pitch
        || gaps
            .iter()
            .filter(|&&g| (g - pitch).abs() > 0.35 * pitch)
            .count()
            != 1
    {
        return None;
    }
    let scale = crop.w as f64 / main.raw_ids.len() as f64;
    let pos = |n: f64| ((starts[k] as f64 + n * pitch as f64) * scale).round_ties_even() as usize;
    let (l, r) = (pos(0.40), pos(1.10));
    if l >= r || r > crop.w {
        return None;
    }
    let count: usize = (4..28)
        .map(|y| {
            crop.data[y * crop.w + l..y * crop.w + r]
                .iter()
                .filter(|&&v| v < 160)
                .count()
        })
        .sum();
    (count * 100 >= 8 * 24 * (r - l)).then_some(k + 1)
}

fn recover_gap(main: &LineOutput, alt: &LineOutput, crop: &GrayImage) -> Option<String> {
    if alt.text.chars().count() != main.text.chars().count() + 1 {
        return None;
    }
    let i = ink_gap(main, crop)?;
    let mut chars: Vec<_> = alt.text.chars().collect();
    if chars[..i]
        .iter()
        .chain(&chars[i + 1..])
        .copied()
        .ne(main.text.chars())
    {
        return None;
    }
    let ps = decoded_char_probs(&alt.raw_ids, &alt.raw_probs, chars.len())?;
    if ps.iter().enumerate().any(|(j, &p)| j != i && p < 0.90) {
        return None;
    }
    if ps[i] < 0.97 {
        chars[i] = '□';
    }
    Some(chars.into_iter().collect())
}

fn mixed_token(text: &str) -> bool {
    (4..=16).contains(&text.chars().count())
        && text.chars().filter(|c| c.is_ascii()).count() == 1
        && text.chars().filter(|c| ('一'..='鿿').contains(c)).count() >= 3
}

pub fn retry_lines(
    b: &ProfileBundle,
    crops: &[GrayImage],
    main: &[LineOutput],
    good: &[usize],
    vertical: &[bool],
) -> Result<Vec<Option<LineOutput>>, String> {
    let mut alternatives: Vec<_> = good.iter().map(|_| None).collect();
    let Some(reader) = &b.second else {
        return Ok(alternatives);
    };
    let mut selected = Vec::new();
    for (j, &k) in good.iter().enumerate() {
        if vertical.get(k).copied().unwrap_or(false) {
            continue;
        }
        let m = &main[k];
        let min = minimum(m);
        let wanted = if b.lite_retry {
            m.text.is_empty()
                || mixed_token(&m.text)
                || (!m.text.is_ascii()
                    && !m.text.contains('□')
                    && (m.conf < 0.98 || min < b.second_skip))
        } else {
            want_fp32_second(&m.text, m.conf, min, b.second_skip)
        };
        if wanted || ink_gap(m, &crops[k]).is_some() {
            selected.push(j);
        }
    }
    if !selected.is_empty() {
        let batch: Vec<_> = selected.iter().map(|&j| crops[good[j]].clone()).collect();
        for (j, out) in selected.into_iter().zip(reader.run(&batch, false, 0)?) {
            alternatives[j] = Some(out);
        }
    }
    Ok(alternatives)
}

pub fn select(main: &LineOutput, alt: &LineOutput, crop: &GrayImage, lite: bool) -> Option<String> {
    recover_gap(main, alt, crop).or_else(|| accept(main, alt, lite).then(|| alt.text.clone()))
}

fn accept(main: &LineOutput, alt: &LineOutput, lite: bool) -> bool {
    let mc = (minimum(main) * 1000.).round() / 1000.;
    let second_min = minimum(alt);
    if lite
        && mixed_token(&main.text)
        && !alt.text.contains('□')
        && alt.conf >= 0.95
        && second_min >= 0.75
        && alt.text.chars().count() == main.text.chars().count() + 1
        && (alt.text.starts_with(&main.text) || alt.text.ends_with(&main.text))
    {
        return true;
    }
    (lite
        && !main.text.contains('□')
        && !alt.text.contains('□')
        && main.text.chars().count().abs_diff(alt.text.chars().count()) <= 1
        && alt.conf >= 0.98
        && second_min >= 0.85
        && alt.conf >= main.conf + 0.012
        && second_min > mc)
        || accept_fp32_second(
            &main.text,
            main.conf,
            mc,
            &alt.text,
            alt.conf,
            second_min,
            Some((&main.raw_ids, &main.raw_probs)),
        )
}

pub fn mask_disagreement(text: &mut String, main: &LineOutput, alt: &LineOutput) {
    if text.is_ascii() || text.contains('□') || alt.text.is_empty() || *text == alt.text {
        return;
    }
    let mut chars: Vec<_> = text.chars().collect();
    let n = chars.len();
    if n < 3 || n != alt.text.chars().count() {
        return;
    }
    let mut diff = chars
        .iter()
        .zip(alt.text.chars())
        .enumerate()
        .filter(|(_, (&x, y))| x != *y);
    let Some((i, _)) = diff.next() else { return };
    if i == 0
        || i + 1 == n
        || diff.next().is_some()
        || chars[i].is_ascii()
        || ('０'..='９').contains(&chars[i])
        || ('①'..='⑨').contains(&chars[i])
    {
        return;
    }
    let threshold = if n < 5 { 0.45 } else { 0.70 };
    for out in [main, alt] {
        let Some(ps) = decoded_char_probs(&out.raw_ids, &out.raw_probs, n) else {
            return;
        };
        if ps[i] >= threshold || ps.iter().enumerate().any(|(k, &p)| k != i && p < 0.90) {
            return;
        }
    }
    chars[i] = '□';
    *text = chars.into_iter().collect();
}

pub fn cell_text(refined: bool, text: &str, conf: f32) -> bool {
    refined
        && conf >= 0.97
        && text.chars().count() == 1
        && text
            .chars()
            .any(|c| ('一'..='鿿').contains(&c) && !is_icon_shape_alias(c))
}

fn normalized(text: &str, punctuation: bool) -> String {
    text.nfkc()
        .filter(|c| !c.is_whitespace())
        .map(|c| {
            if punctuation {
                match c {
                    '‐' | '‑' | '‒' | '–' | '—' | '―' | '−' | '─' | '━' => '-',
                    '〇' => '○',
                    '〜' | '∼' => '~',
                    '’' | '‘' => '\'',
                    '“' | '”' => '"',
                    '\\' => '¥',
                    _ => c,
                }
            } else {
                c
            }
        })
        .collect::<String>()
        .to_uppercase()
}

pub struct Comparison {
    pub agree: bool,
    pub sim: f32,
    pub diff: Vec<[usize; 2]>,
}

pub fn compare(text: &str, original: &str, other: &str) -> Comparison {
    let agree = normalized(text, false) == normalized(other, false);
    let a = normalized(original, true);
    let b = normalized(other, true);
    let rhs: Vec<_> = b.chars().collect();
    let sim = if a == b {
        1.
    } else {
        // Indel similarity, using a single row of the LCS matrix.
        let mut row = vec![0usize; rhs.len() + 1];
        for c in a.chars() {
            let mut diag = 0;
            for (i, &d) in rhs.iter().enumerate() {
                let prev = row[i + 1];
                row[i + 1] = if c == d { diag + 1 } else { row[i].max(prev) };
                diag = prev;
            }
        }
        (2000. * row[rhs.len()] as f32 / (a.chars().count() + rhs.len()) as f32).round() / 1000.
    };
    let mut diff: Vec<[usize; 2]> = Vec::new();
    if normalized(text, true) != b {
        let mut lhs = Vec::new();
        let mut indices = Vec::new();
        for (i, c) in text.chars().enumerate() {
            for x in normalized(&c.to_string(), true).chars() {
                lhs.push(x);
                indices.push(i);
            }
        }
        if !indices.is_empty() {
            let mut changes = edit_positions(&lhs, &rhs);
            changes.sort_unstable();
            for j in changes {
                let i = indices[j.min(indices.len() - 1)];
                if let Some([_, end]) = diff.last_mut() {
                    if i <= *end {
                        *end = (*end).max(i + 1);
                        continue;
                    }
                }
                diff.push([i, i + 1]);
            }
        }
    }
    Comparison { agree, sim, diff }
}

fn edit_positions(a: &[char], b: &[char]) -> Vec<usize> {
    let stride = b.len() + 1;
    let mut cost = vec![0u16; (a.len() + 1) * stride];
    for j in 0..stride {
        cost[j] = j as u16;
    }
    for i in 1..=a.len() {
        cost[i * stride] = i as u16;
        for j in 1..stride {
            let p = i * stride + j;
            cost[p] = (cost[p - 1].min(cost[p - stride]) + 1)
                .min(cost[p - stride - 1] + u16::from(a[i - 1] != b[j - 1]));
        }
    }
    let (mut i, mut j) = (a.len(), b.len());
    let mut positions = Vec::new();
    while i > 0 || j > 0 {
        let p = i * stride + j;
        if i > 0 && j > 0 && a[i - 1] == b[j - 1] {
            i -= 1;
            j -= 1;
            continue;
        }
        if i > 0 && j > 0 && cost[p] == cost[p - stride - 1] + 1 {
            i -= 1;
            j -= 1;
        } else if i > 0 && cost[p] == cost[p - stride] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
        positions.push(i);
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(text: &str, positions: &[usize], p: f32) -> LineOutput {
        let mut raw_ids = vec![0; 72];
        let mut raw_probs = vec![0.99; 72];
        for (i, &x) in positions.iter().enumerate() {
            raw_ids[x] = i + 1;
            if i == 2 {
                raw_probs[x] = p;
            }
        }
        LineOutput {
            text: text.into(),
            raw_ids,
            raw_probs,
            conf: 0.99,
            margin: 0.,
            topk: None,
        }
    }

    #[test]
    fn restore_only_supported_slots() {
        let mut crop = GrayImage::new(144, 32, 255);
        let main = reading("確認承認済", &[10, 20, 40, 50, 60], 0.99);
        let mut alt = reading("確認印承認済", &[10, 20, 30, 40, 50, 60], 0.99);
        assert_eq!(recover_gap(&main, &alt, &crop), None);
        for y in 8..24 {
            crop.data[y * 144 + 50..y * 144 + 60].fill(0);
        }
        assert_eq!(
            recover_gap(&main, &alt, &crop).as_deref(),
            Some("確認印承認済")
        );
        alt.raw_probs[30] = 0.55;
        assert_eq!(
            recover_gap(&main, &alt, &crop).as_deref(),
            Some("確認□承認済")
        );
        alt.text = "確認印未承認".into();
        assert_eq!(recover_gap(&main, &alt, &crop), None);
    }

    #[test]
    fn disagreement_and_unicode_offsets() {
        let main = reading("確認⑱承認済", &[10, 20, 30, 40, 50, 60], 0.6);
        let alt = reading("確認秘承認済", &[10, 20, 30, 40, 50, 60], 0.5);
        let mut text = main.text.clone();
        mask_disagreement(&mut text, &main, &alt);
        assert_eq!(text, "確認□承認済");
        let c = compare("確認■承認済", &main.text, &alt.text);
        assert!(!c.agree);
        assert_eq!(c.diff, vec![[2, 3]]);
        assert!(compare("Ａ ２", "Ａ ２", "A2").agree);
    }
}
