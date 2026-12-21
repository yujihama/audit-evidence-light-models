use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectCfg {
    pub limit: i32,
    pub th: f32,
    #[serde(default)]
    pub two_scale: Value,
    pub model: Option<String>,
    #[serde(default = "one_f32")]
    pub up: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadCfg {
    #[serde(default)]
    pub polarity: String,
    #[serde(default)]
    pub vertical: String,
    #[serde(default)]
    pub models: HashMap<String, Value>,
    #[serde(default = "default_alpha")]
    pub rescore_alpha: f32,
    #[serde(default = "one_f32")]
    pub ctc_temp: f32,
}

impl ReadCfg {
    pub fn model_str(&self, key: &str) -> Option<&str> {
        self.models.get(key).and_then(|v| v.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckCfg {
    pub drop: f32,
    pub drop_conf: f32,
    pub accept: f32,
    pub flag_conf: f32,
    pub flip: f32,
    pub p_hand: f32,
    #[serde(default)]
    pub loose: bool,
    pub flag_sim: Option<f32>,
    pub tau: f32,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SealCfg {
    pub long_side: i32,
    pub p_sure: f32,
    pub p_cand: f32,
    pub models: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableCfg {
    #[serde(default)]
    pub enabled: bool,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityCfg {
    pub scale: f32,
    pub watch: f32,
    pub hard: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    pub detect: DetectCfg,
    pub read: ReadCfg,
    pub check: CheckCfg,
    pub seal: SealCfg,
    #[serde(default)]
    pub table: Option<TableCfg>,
    pub quality: QualityCfg,
}

fn one_f32() -> f32 {
    1.0
}
fn default_alpha() -> f32 {
    0.10
}

fn merge_value(base: &mut Value, overlay: Value) {
    match (base, overlay) {
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in b {
                match a.get_mut(&k) {
                    Some(av) if av.is_object() && v.is_object() => merge_value(av, v),
                    _ => {
                        a.insert(k, v);
                    }
                }
            }
        }
        (a, b) => *a = b,
    }
}

fn read_profile_json(ocr_dir: &Path, name_or_path: &str) -> Result<Value, String> {
    let direct = Path::new(name_or_path);
    let p = if direct.exists() {
        direct.to_path_buf()
    } else {
        ocr_dir.join("profiles").join(format!("{name_or_path}.json"))
    };
    let s = std::fs::read_to_string(&p)
        .map_err(|e| format!("Failed to read profile {}: {e}", p.display()))?;
    serde_json::from_str(&s).map_err(|e| format!("Invalid JSON {}: {e}", p.display()))
}

pub fn load_profile(ocr_dir: &Path, name: &str) -> Result<Profile, String> {
    let mut chain = vec![read_profile_json(ocr_dir, name)?];
    while let Some(base_name) = chain[0].get("base").and_then(|v| v.as_str()).map(str::to_string) {
        chain.insert(0, read_profile_json(ocr_dir, &base_name)?);
    }
    if chain[0].get("name").and_then(|v| v.as_str()) != Some("audit") {
        chain.insert(0, read_profile_json(ocr_dir, "audit")?);
    }
    let mut merged = Value::Object(Default::default());
    for c in chain {
        merge_value(&mut merged, c);
    }
    if let Some(obj) = merged.as_object_mut() {
        if let Some(rm) = obj.get("read").and_then(|v| v.get("models")).cloned() {
            for key in ["rescore_alpha", "ctc_temp"] {
                if let (Some(value), Some(robj)) = (rm.get(key), obj.get_mut("read").and_then(|v| v.as_object_mut())) {
                    robj.insert(key.to_owned(), value.clone());
                }
            }
        }
    }
    // OCR_FULL_INT8=1: commercial の主認識・補完認識を全段 INT8 版(read.models.main_int8 / second_int8)に切り替える(既定は切り替えない)。
    if std::env::var("OCR_FULL_INT8").as_deref() == Ok("1") && merged.get("name").and_then(|v| v.as_str()) == Some("commercial") {
        if let Some(models) = merged.get_mut("read").and_then(|v| v.get_mut("models")).and_then(|v| v.as_object_mut()) {
            if let Some(full) = models.get("main_int8").filter(|v| v.is_string()).cloned() {
                models.insert("main".into(), full);
            }
            if let Some(sec_full) = models.get("second_int8").filter(|v| v.is_string()).cloned() {
                models.insert("second".into(), sec_full);
            }
        }
    }
    serde_json::from_value(merged).map_err(|e| format!("Failed to decode profile {name}: {e}"))
}

pub fn resolve_model_path(ocr_dir: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        ocr_dir.join(p)
    }
}
