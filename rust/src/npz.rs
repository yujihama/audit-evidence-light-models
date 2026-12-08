use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn load_npz(path: &Path) -> Result<HashMap<String, NpyArray>, String> {
    let f = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut zip = ZipArchive::new(f).map_err(|e| format!("Invalid npz {}: {e}", path.display()))?;
    let mut out = HashMap::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().trim_end_matches(".npy").to_string();
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        out.insert(name, parse_npy(&buf)?);
    }
    Ok(out)
}

fn parse_npy(buf: &[u8]) -> Result<NpyArray, String> {
    if buf.len() < 10 || &buf[..6] != b"\x93NUMPY" {
        return Err("Invalid NPY header".into());
    }
    let major = buf[6];
    let (hdr_len, offset) = if major == 1 {
        let l = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        (l, 10)
    } else if major >= 2 && buf.len() >= 12 {
        let l = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
        (l, 12)
    } else {
        return Err("Unsupported NPY version".into());
    };
    if buf.len() < offset + hdr_len {
        return Err("Truncated NPY header".into());
    }
    let hdr = std::str::from_utf8(&buf[offset..offset + hdr_len]).map_err(|e| e.to_string())?;
    let payload = &buf[offset + hdr_len..];

    let descr = extract_quoted_field(hdr, "descr").ok_or("Missing descr in NPY")?;
    let shape = parse_shape(hdr)?;
    let count: usize = shape.iter().copied().product::<usize>().max(1);

    let data = match descr.as_str() {
        "<f4" | "f4" => {
            if payload.len() < count * 4 {
                return Err("Truncated f32 payload".into());
            }
            payload
                .chunks_exact(4)
                .take(count)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        "<f8" | "f8" => {
            if payload.len() < count * 8 {
                return Err("Truncated f64 payload".into());
            }
            payload
                .chunks_exact(8)
                .take(count)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                .collect()
        }
        other => return Err(format!("Unsupported NPY dtype {other}")),
    };

    Ok(NpyArray { shape, data })
}

fn extract_quoted_field(hdr: &str, key: &str) -> Option<String> {
    let pos = hdr.find(key)?;
    let after_key = &hdr[pos + key.len()..];
    let colon = after_key.find(':')?;
    let rest = &after_key[colon + 1..];
    let q1 = rest.find('\'').or_else(|| rest.find('"'))?;
    let quote = rest.as_bytes()[q1] as char;
    let after = &rest[q1 + 1..];
    let q2 = after.find(quote)?;
    Some(after[..q2].to_string())
}

fn parse_shape(hdr: &str) -> Result<Vec<usize>, String> {
    let pos = hdr.find("shape").ok_or("Missing shape in NPY")?;
    let rest = &hdr[pos..];
    let lp = rest.find('(').ok_or("Bad NPY shape tuple")?;
    let rp = rest[lp..].find(')').ok_or("Bad NPY shape tuple")?;
    let inner = rest[lp + 1..lp + rp].trim();
    if inner.is_empty() {
        return Ok(vec![]);
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            dims.push(p.parse::<usize>().map_err(|e| e.to_string())?);
        }
    }
    Ok(dims)
}
