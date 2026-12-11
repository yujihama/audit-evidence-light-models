use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

#[repr(C)]
pub struct OrtEnv {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtStatus {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtSession {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtSessionOptions {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtRunOptions {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtValue {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtMemoryInfo {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtTensorTypeAndShapeInfo {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtTypeInfo {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtModelMetadata {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtAllocator {
    _unused: [u8; 0],
}
#[repr(C)]
pub struct OrtArenaCfg {
    _unused: [u8; 0],
}

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "C" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

#[cfg(windows)]
type OrtChar = u16;
#[cfg(not(windows))]
type OrtChar = c_char;

// Verified slot indices from ONNX Runtime C API v1.20.1 header (compatible with ORT 1.17–1.32+)
const SLOT_GET_ERROR_MESSAGE: usize = 2;
const SLOT_CREATE_ENV: usize = 3;
const SLOT_DISABLE_TELEMETRY: usize = 6;
const SLOT_CREATE_SESSION: usize = 7;
const SLOT_CREATE_SESSION_FROM_ARRAY: usize = 8;
const SLOT_RUN: usize = 9;
const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
const SLOT_DISABLE_CPU_MEM_ARENA: usize = 19;
const SLOT_SET_INTRA_OP_NUM_THREADS: usize = 24;
const SLOT_SESSION_GET_INPUT_COUNT: usize = 30;
const SLOT_SESSION_GET_OUTPUT_COUNT: usize = 31;
const SLOT_SESSION_GET_INPUT_TYPE_INFO: usize = 33;
const SLOT_SESSION_GET_INPUT_NAME: usize = 36;
const SLOT_SESSION_GET_OUTPUT_NAME: usize = 37;
const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
const SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO: usize = 55;
const SLOT_GET_DIMENSIONS_COUNT: usize = 61;
const SLOT_GET_DIMENSIONS: usize = 62;
const SLOT_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const SLOT_CREATE_MEMORY_INFO: usize = 68;
const SLOT_CREATE_CPU_MEMORY_INFO: usize = 69;
const SLOT_ALLOCATOR_FREE: usize = 76;
const SLOT_GET_ALLOCATOR_DEFAULT: usize = 78;
const SLOT_RELEASE_ENV: usize = 92;
const SLOT_RELEASE_STATUS: usize = 93;
const SLOT_RELEASE_MEMORY_INFO: usize = 94;
const SLOT_RELEASE_SESSION: usize = 95;
const SLOT_RELEASE_VALUE: usize = 96;
const SLOT_RELEASE_TYPE_INFO: usize = 98;
const SLOT_RELEASE_TENSOR_SHAPE_INFO: usize = 99;
const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;
const SLOT_SESSION_GET_MODEL_METADATA: usize = 111;
const SLOT_METADATA_LOOKUP_CUSTOM: usize = 116;
const SLOT_RELEASE_MODEL_METADATA: usize = 118;
const SLOT_ADD_SESSION_CONFIG_ENTRY: usize = 130;
const SLOT_CREATE_AND_REGISTER_ALLOCATOR: usize = 144;
const SLOT_RELEASE_ARENA_CFG: usize = 157;
const SLOT_CREATE_ARENA_CFG_V2: usize = 164;

const ONNX_TENSOR_FLOAT: u32 = 1;
const ONNX_TENSOR_INT64: u32 = 7;

pub struct TensorOutput {
    pub data: Vec<f32>,
    pub shape: Vec<i64>,
}

pub struct OrtRuntime {
    _lib: Library,
    api: *const *const c_void,
    env: *mut OrtEnv,
    mem_info: *mut OrtMemoryInfo,
    allocator: *mut OrtAllocator,
    env_arena_registered: bool,
    lowmem_mode: String,
}

unsafe impl Send for OrtRuntime {}
unsafe impl Sync for OrtRuntime {}

impl OrtRuntime {
    pub fn find_dylib(explicit: Option<&Path>) -> Result<PathBuf, String> {
        let mut cands = Vec::new();
        if let Some(p) = explicit {
            cands.push(p.to_path_buf());
        }
        if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
            if !p.is_empty() {
                cands.push(PathBuf::from(p));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                cands.push(dir.join("onnxruntime.dll"));
                cands.push(dir.join("libonnxruntime.so"));
            }
        }
        cands.push(PathBuf::from("onnxruntime.dll"));
        cands.push(PathBuf::from("libonnxruntime.so"));
        if let Ok(home) = std::env::var("HOME") {
            cands.push(PathBuf::from(home).join("ort_linux").join("libonnxruntime.so"));
        }
        cands.push(PathBuf::from(r"C:\Users\nyham\evidence_gpu\venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"));
        for c in cands {
            if c.exists() {
                return Ok(c);
            }
        }
        Err("onnxruntime.dll not found. Place alongside executable or set ORT_DYLIB_PATH.".to_string())
    }

    pub fn new(dylib_path: Option<&Path>) -> Result<Arc<Self>, String> {
        let path = Self::find_dylib(dylib_path)?;
        let lowmem_mode = std::env::var("OCR_LOWMEM").unwrap_or_else(|_| "1".to_string());
        unsafe {
            let lib = Library::new(&path).map_err(|e| format!("Failed to load {:?}: {e}", path))?;
            let get_base: libloading::Symbol<unsafe extern "C" fn() -> *const OrtApiBase> =
                lib.get(b"OrtGetApiBase\0").map_err(|e| format!("OrtGetApiBase missing: {e}"))?;
            let base = get_base();
            if base.is_null() {
                return Err("OrtGetApiBase returned null".into());
            }
            let api = ((*base).get_api)(17);
            if api.is_null() {
                return Err("OrtGetApiBase()->GetApi(17) returned null".into());
            }

            let create_env: unsafe extern "C" fn(u32, *const c_char, *mut *mut OrtEnv) -> *mut OrtStatus =
                std::mem::transmute(*api.add(SLOT_CREATE_ENV));
            let mut env: *mut OrtEnv = ptr::null_mut();
            let log_id = CString::new("ocr-rs").unwrap();
            let st = create_env(3 /* ERROR */, log_id.as_ptr(), &mut env);
            Self::check_raw(api, st)?;

            let disable_tel: unsafe extern "C" fn(*const OrtEnv) -> *mut OrtStatus =
                std::mem::transmute(*api.add(SLOT_DISABLE_TELEMETRY));
            let st = disable_tel(env);
            Self::check_raw(api, st).ok();

            let create_mem: unsafe extern "C" fn(i32, i32, *mut *mut OrtMemoryInfo) -> *mut OrtStatus =
                std::mem::transmute(*api.add(SLOT_CREATE_CPU_MEMORY_INFO));
            let mut mem_info: *mut OrtMemoryInfo = ptr::null_mut();
            let st = create_mem(1 /* OrtDeviceAllocator */, 0 /* OrtMemTypeDefault */, &mut mem_info);
            Self::check_raw(api, st)?;

            let get_alloc: unsafe extern "C" fn(*mut *mut OrtAllocator) -> *mut OrtStatus =
                std::mem::transmute(*api.add(SLOT_GET_ALLOCATOR_DEFAULT));
            let mut allocator: *mut OrtAllocator = ptr::null_mut();
            let st = get_alloc(&mut allocator);
            Self::check_raw(api, st)?;

            // Register a single shared, bounded CPU environment arena matching Python ocr_pipe.py (_ensure_env_arena)
            let mut env_arena_registered = false;
            if lowmem_mode != "0" && lowmem_mode != "2" && lowmem_mode != "strict" {
                let create_mem_named: unsafe extern "C" fn(*const c_char, i32, i32, i32, *mut *mut OrtMemoryInfo) -> *mut OrtStatus =
                    std::mem::transmute(*api.add(SLOT_CREATE_MEMORY_INFO));
                let rel_mem: unsafe extern "C" fn(*mut OrtMemoryInfo) =
                    std::mem::transmute(*api.add(SLOT_RELEASE_MEMORY_INFO));
                let create_arena_v2: unsafe extern "C" fn(*const *const c_char, *const usize, usize, *mut *mut OrtArenaCfg) -> *mut OrtStatus =
                    std::mem::transmute(*api.add(SLOT_CREATE_ARENA_CFG_V2));
                let rel_arena: unsafe extern "C" fn(*mut OrtArenaCfg) =
                    std::mem::transmute(*api.add(SLOT_RELEASE_ARENA_CFG));
                let reg_alloc: unsafe extern "C" fn(*mut OrtEnv, *const OrtMemoryInfo, *const OrtArenaCfg) -> *mut OrtStatus =
                    std::mem::transmute(*api.add(SLOT_CREATE_AND_REGISTER_ALLOCATOR));

                let cpu_name = CString::new("Cpu").unwrap();
                let mut arena_mi: *mut OrtMemoryInfo = ptr::null_mut();
                if Self::check_raw(api, create_mem_named(cpu_name.as_ptr(), 0 /* OrtArenaAllocator */, 0, 0 /* OrtMemTypeDefault */, &mut arena_mi)).is_ok() && !arena_mi.is_null() {
                    let k0 = CString::new("arena_extend_strategy").unwrap();
                    let k1 = CString::new("initial_chunk_size_bytes").unwrap();
                    let k2 = CString::new("max_power_of_two_extend_bytes").unwrap();
                    let k3 = CString::new("max_dead_bytes_per_chunk").unwrap();
                    let keys = [k0.as_ptr(), k1.as_ptr(), k2.as_ptr(), k3.as_ptr()];
                    let vals: [usize; 4] = [0, 1024 * 1024, 32 * 1024 * 1024, 8 * 1024 * 1024];
                    let mut acfg: *mut OrtArenaCfg = ptr::null_mut();
                    if Self::check_raw(api, create_arena_v2(keys.as_ptr(), vals.as_ptr(), 4, &mut acfg)).is_ok() && !acfg.is_null() {
                        if Self::check_raw(api, reg_alloc(env, arena_mi, acfg)).is_ok() {
                            env_arena_registered = true;
                        }
                        rel_arena(acfg);
                    }
                    rel_mem(arena_mi);
                }
            }

            Ok(Arc::new(Self {
                _lib: lib,
                api,
                env,
                mem_info,
                allocator,
                env_arena_registered,
                lowmem_mode,
            }))
        }
    }

    unsafe fn check_raw(api: *const *const c_void, st: *mut OrtStatus) -> Result<(), String> {
        if st.is_null() {
            return Ok(());
        }
        let get_msg: unsafe extern "C" fn(*const OrtStatus) -> *const c_char =
            std::mem::transmute(*api.add(SLOT_GET_ERROR_MESSAGE));
        let rel: unsafe extern "C" fn(*mut OrtStatus) =
            std::mem::transmute(*api.add(SLOT_RELEASE_STATUS));
        let msg = CStr::from_ptr(get_msg(st)).to_string_lossy().into_owned();
        rel(st);
        Err(msg)
    }

    unsafe fn check(&self, st: *mut OrtStatus) -> Result<(), String> {
        Self::check_raw(self.api, st)
    }

    #[inline(always)]
    unsafe fn slot<T>(&self, idx: usize) -> T {
        std::mem::transmute_copy(&*self.api.add(idx))
    }
}

impl Drop for OrtRuntime {
    fn drop(&mut self) {
        unsafe {
            if !self.mem_info.is_null() {
                let f: unsafe extern "C" fn(*mut OrtMemoryInfo) = self.slot(SLOT_RELEASE_MEMORY_INFO);
                f(self.mem_info);
            }
            if !self.env.is_null() {
                let f: unsafe extern "C" fn(*mut OrtEnv) = self.slot(SLOT_RELEASE_ENV);
                f(self.env);
            }
        }
    }
}

pub struct Session {
    rt: Arc<OrtRuntime>,
    sess: *mut OrtSession,
    in_names: Vec<CString>,
    out_names: Vec<CString>,
}

unsafe impl Send for Session {}
unsafe impl Sync for Session {}

impl Session {
    pub fn load(rt: Arc<OrtRuntime>, path: &Path, threads: i32, arena: bool) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!("ONNX model not found: {}", path.display()));
        }
        unsafe {
            let create_opts: unsafe extern "C" fn(*mut *mut OrtSessionOptions) -> *mut OrtStatus =
                rt.slot(SLOT_CREATE_SESSION_OPTIONS);
            let mut opts: *mut OrtSessionOptions = ptr::null_mut();
            rt.check(create_opts(&mut opts))?;

            let set_threads: unsafe extern "C" fn(*mut OrtSessionOptions, i32) -> *mut OrtStatus =
                rt.slot(SLOT_SET_INTRA_OP_NUM_THREADS);
            rt.check(set_threads(opts, threads.max(1)))?;

            let add_cfg: unsafe extern "C" fn(*mut OrtSessionOptions, *const c_char, *const c_char) -> *mut OrtStatus =
                rt.slot(SLOT_ADD_SESSION_CONFIG_ENTRY);
            if std::env::var("ORT_SPIN").unwrap_or_else(|_| "0".into()) != "1" {
                for (k, v) in [
                    ("session.intra_op.allow_spinning", "0"),
                    ("session.inter_op.allow_spinning", "0"),
                ] {
                    let ck = CString::new(k).unwrap();
                    let cv = CString::new(v).unwrap();
                    rt.check(add_cfg(opts, ck.as_ptr(), cv.as_ptr()))?;
                }
            }
            let lm = rt.lowmem_mode.as_str();
            let use_arena = (lm == "0") || (arena && lm != "2" && lm != "strict");
            if !use_arena {
                let dis_arena: unsafe extern "C" fn(*mut OrtSessionOptions) -> *mut OrtStatus =
                    rt.slot(SLOT_DISABLE_CPU_MEM_ARENA);
                rt.check(dis_arena(opts))?;
            } else if lm != "0" && rt.env_arena_registered {
                let ck = CString::new("session.use_env_allocators").unwrap();
                let cv = CString::new("1").unwrap();
                rt.check(add_cfg(opts, ck.as_ptr(), cv.as_ptr()))?;
            } else if !arena {
                let dis_arena: unsafe extern "C" fn(*mut OrtSessionOptions) -> *mut OrtStatus =
                    rt.slot(SLOT_DISABLE_CPU_MEM_ARENA);
                rt.check(dis_arena(opts))?;
            }

            let create_sess: unsafe extern "C" fn(*const OrtEnv, *const OrtChar, *const OrtSessionOptions, *mut *mut OrtSession) -> *mut OrtStatus =
                rt.slot(SLOT_CREATE_SESSION);
            let mut sess: *mut OrtSession = ptr::null_mut();

            #[cfg(windows)]
            let res = {
                use std::os::windows::ffi::OsStrExt;
                let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
                rt.check(create_sess(rt.env, wide.as_ptr(), opts, &mut sess))
            };
            #[cfg(not(windows))]
            let res = {
                let cs = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
                rt.check(create_sess(rt.env, cs.as_ptr(), opts, &mut sess))
            };

            let rel_opts: unsafe extern "C" fn(*mut OrtSessionOptions) = rt.slot(SLOT_RELEASE_SESSION_OPTIONS);
            rel_opts(opts);
            res?;

            let get_in_cnt: unsafe extern "C" fn(*const OrtSession, *mut usize) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_INPUT_COUNT);
            let get_out_cnt: unsafe extern "C" fn(*const OrtSession, *mut usize) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_OUTPUT_COUNT);
            let get_in_name: unsafe extern "C" fn(*const OrtSession, usize, *mut OrtAllocator, *mut *mut c_char) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_INPUT_NAME);
            let get_out_name: unsafe extern "C" fn(*const OrtSession, usize, *mut OrtAllocator, *mut *mut c_char) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_OUTPUT_NAME);
            let alloc_free: unsafe extern "C" fn(*mut OrtAllocator, *mut c_void) -> *mut OrtStatus =
                rt.slot(SLOT_ALLOCATOR_FREE);

            let mut nin = 0usize;
            let mut nout = 0usize;
            rt.check(get_in_cnt(sess, &mut nin))?;
            rt.check(get_out_cnt(sess, &mut nout))?;

            let mut in_names = Vec::with_capacity(nin);
            for i in 0..nin {
                let mut p: *mut c_char = ptr::null_mut();
                rt.check(get_in_name(sess, i, rt.allocator, &mut p))?;
                let s = CStr::from_ptr(p).to_owned();
                alloc_free(rt.allocator, p as *mut c_void);
                in_names.push(s);
            }
            let mut out_names = Vec::with_capacity(nout);
            for i in 0..nout {
                let mut p: *mut c_char = ptr::null_mut();
                rt.check(get_out_name(sess, i, rt.allocator, &mut p))?;
                let s = CStr::from_ptr(p).to_owned();
                alloc_free(rt.allocator, p as *mut c_void);
                out_names.push(s);
            }

            Ok(Self {
                rt,
                sess,
                in_names,
                out_names,
            })
        }
    }

    pub fn from_bytes(rt: Arc<OrtRuntime>, model_bytes: &[u8], threads: i32, arena: bool) -> Result<Self, String> {
        unsafe {
            let create_opts: unsafe extern "C" fn(*mut *mut OrtSessionOptions) -> *mut OrtStatus =
                rt.slot(SLOT_CREATE_SESSION_OPTIONS);
            let mut opts: *mut OrtSessionOptions = ptr::null_mut();
            rt.check(create_opts(&mut opts))?;

            let set_threads: unsafe extern "C" fn(*mut OrtSessionOptions, i32) -> *mut OrtStatus =
                rt.slot(SLOT_SET_INTRA_OP_NUM_THREADS);
            rt.check(set_threads(opts, threads.max(1)))?;

            let add_cfg: unsafe extern "C" fn(*mut OrtSessionOptions, *const c_char, *const c_char) -> *mut OrtStatus =
                rt.slot(SLOT_ADD_SESSION_CONFIG_ENTRY);
            if std::env::var("ORT_SPIN").unwrap_or_else(|_| "0".into()) != "1" {
                for (k, v) in [
                    ("session.intra_op.allow_spinning", "0"),
                    ("session.inter_op.allow_spinning", "0"),
                ] {
                    let ck = CString::new(k).unwrap();
                    let cv = CString::new(v).unwrap();
                    rt.check(add_cfg(opts, ck.as_ptr(), cv.as_ptr()))?;
                }
            }
            let lm = rt.lowmem_mode.as_str();
            let use_arena = (lm == "0") || (arena && lm != "2" && lm != "strict");
            if !use_arena {
                let dis_arena: unsafe extern "C" fn(*mut OrtSessionOptions) -> *mut OrtStatus =
                    rt.slot(SLOT_DISABLE_CPU_MEM_ARENA);
                rt.check(dis_arena(opts))?;
            } else if lm != "0" && rt.env_arena_registered {
                let ck = CString::new("session.use_env_allocators").unwrap();
                let cv = CString::new("1").unwrap();
                rt.check(add_cfg(opts, ck.as_ptr(), cv.as_ptr()))?;
            }

            let create_mem: unsafe extern "C" fn(*const OrtEnv, *const c_void, usize, *const OrtSessionOptions, *mut *mut OrtSession) -> *mut OrtStatus =
                rt.slot(SLOT_CREATE_SESSION_FROM_ARRAY);
            let mut sess: *mut OrtSession = ptr::null_mut();
            let res = rt.check(create_mem(rt.env, model_bytes.as_ptr() as *const c_void, model_bytes.len(), opts, &mut sess));
            let rel_opts: unsafe extern "C" fn(*mut OrtSessionOptions) = rt.slot(SLOT_RELEASE_SESSION_OPTIONS);
            rel_opts(opts);
            res?;

            let get_in_cnt: unsafe extern "C" fn(*const OrtSession, *mut usize) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_INPUT_COUNT);
            let get_out_cnt: unsafe extern "C" fn(*const OrtSession, *mut usize) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_OUTPUT_COUNT);
            let get_in_name: unsafe extern "C" fn(*const OrtSession, usize, *mut OrtAllocator, *mut *mut c_char) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_INPUT_NAME);
            let get_out_name: unsafe extern "C" fn(*const OrtSession, usize, *mut OrtAllocator, *mut *mut c_char) -> *mut OrtStatus =
                rt.slot(SLOT_SESSION_GET_OUTPUT_NAME);
            let alloc_free: unsafe extern "C" fn(*mut OrtAllocator, *mut c_void) -> *mut OrtStatus =
                rt.slot(SLOT_ALLOCATOR_FREE);

            let mut nin = 0usize;
            let mut nout = 0usize;
            rt.check(get_in_cnt(sess, &mut nin))?;
            rt.check(get_out_cnt(sess, &mut nout))?;
            let mut in_names = Vec::with_capacity(nin);
            for i in 0..nin {
                let mut p: *mut c_char = ptr::null_mut();
                rt.check(get_in_name(sess, i, rt.allocator, &mut p))?;
                let s = CStr::from_ptr(p).to_owned();
                alloc_free(rt.allocator, p as *mut c_void);
                in_names.push(s);
            }
            let mut out_names = Vec::with_capacity(nout);
            for i in 0..nout {
                let mut p: *mut c_char = ptr::null_mut();
                rt.check(get_out_name(sess, i, rt.allocator, &mut p))?;
                let s = CStr::from_ptr(p).to_owned();
                alloc_free(rt.allocator, p as *mut c_void);
                out_names.push(s);
            }
            Ok(Self {
                rt,
                sess,
                in_names,
                out_names,
            })
        }
    }

    pub fn runtime(&self) -> Arc<OrtRuntime> {
        self.rt.clone()
    }

    pub fn output_names(&self) -> Vec<&str> {
        self.out_names.iter().filter_map(|c| c.to_str().ok()).collect()
    }

    pub fn input_shape(&self, idx: usize) -> Result<Vec<i64>, String> {
        unsafe {
            let get_ti: unsafe extern "C" fn(*const OrtSession, usize, *mut *mut OrtTypeInfo) -> *mut OrtStatus =
                self.rt.slot(SLOT_SESSION_GET_INPUT_TYPE_INFO);
            let cast_ti: unsafe extern "C" fn(*const OrtTypeInfo, *mut *const OrtTensorTypeAndShapeInfo) -> *mut OrtStatus =
                self.rt.slot(SLOT_CAST_TYPE_INFO_TO_TENSOR_INFO);
            let get_nd: unsafe extern "C" fn(*const OrtTensorTypeAndShapeInfo, *mut usize) -> *mut OrtStatus =
                self.rt.slot(SLOT_GET_DIMENSIONS_COUNT);
            let get_dims: unsafe extern "C" fn(*const OrtTensorTypeAndShapeInfo, *mut i64, usize) -> *mut OrtStatus =
                self.rt.slot(SLOT_GET_DIMENSIONS);
            let rel_ti: unsafe extern "C" fn(*mut OrtTypeInfo) = self.rt.slot(SLOT_RELEASE_TYPE_INFO);

            let mut ti: *mut OrtTypeInfo = ptr::null_mut();
            self.rt.check(get_ti(self.sess, idx, &mut ti))?;
            let mut ts: *const OrtTensorTypeAndShapeInfo = ptr::null();
            let res = self.rt.check(cast_ti(ti, &mut ts));
            if res.is_err() || ts.is_null() {
                rel_ti(ti);
                return Err("Not a tensor input".into());
            }
            let mut nd = 0usize;
            self.rt.check(get_nd(ts, &mut nd))?;
            let mut dims = vec![0i64; nd];
            self.rt.check(get_dims(ts, dims.as_mut_ptr(), nd))?;
            rel_ti(ti);
            Ok(dims)
        }
    }

    pub fn custom_meta(&self, key: &str) -> Option<String> {
        unsafe {
            let get_md: unsafe extern "C" fn(*const OrtSession, *mut *mut OrtModelMetadata) -> *mut OrtStatus =
                self.rt.slot(SLOT_SESSION_GET_MODEL_METADATA);
            let lookup: unsafe extern "C" fn(*const OrtModelMetadata, *mut OrtAllocator, *const c_char, *mut *mut c_char) -> *mut OrtStatus =
                self.rt.slot(SLOT_METADATA_LOOKUP_CUSTOM);
            let rel_md: unsafe extern "C" fn(*mut OrtModelMetadata) =
                self.rt.slot(SLOT_RELEASE_MODEL_METADATA);
            let alloc_free: unsafe extern "C" fn(*mut OrtAllocator, *mut c_void) -> *mut OrtStatus =
                self.rt.slot(SLOT_ALLOCATOR_FREE);

            let mut md: *mut OrtModelMetadata = ptr::null_mut();
            if self.rt.check(get_md(self.sess, &mut md)).is_err() || md.is_null() {
                return None;
            }
            let ck = CString::new(key).ok()?;
            let mut val: *mut c_char = ptr::null_mut();
            let ok = self.rt.check(lookup(md, self.rt.allocator, ck.as_ptr(), &mut val)).is_ok() && !val.is_null();
            let out = if ok {
                let s = CStr::from_ptr(val).to_string_lossy().into_owned();
                alloc_free(self.rt.allocator, val as *mut c_void);
                Some(s)
            } else {
                None
            };
            rel_md(md);
            out
        }
    }

    pub fn run_f32(&self, data: &[f32], shape: &[i64]) -> Result<Vec<TensorOutput>, String> {
        self.run_raw(data.as_ptr() as *mut c_void, std::mem::size_of_val(data), shape, ONNX_TENSOR_FLOAT)
    }

    pub fn run_i64(&self, data: &[i64], shape: &[i64]) -> Result<Vec<TensorOutput>, String> {
        self.run_raw(data.as_ptr() as *mut c_void, std::mem::size_of_val(data), shape, ONNX_TENSOR_INT64)
    }

    fn run_raw(&self, ptr_data: *mut c_void, byte_len: usize, shape: &[i64], elem_type: u32) -> Result<Vec<TensorOutput>, String> {
        unsafe {
            let create_tensor: unsafe extern "C" fn(*const OrtMemoryInfo, *mut c_void, usize, *const i64, usize, u32, *mut *mut OrtValue) -> *mut OrtStatus =
                self.rt.slot(SLOT_CREATE_TENSOR_WITH_DATA);
            let run_fn: unsafe extern "C" fn(*mut OrtSession, *const OrtRunOptions, *const *const c_char, *const *const OrtValue, usize, *const *const c_char, usize, *mut *mut OrtValue) -> *mut OrtStatus =
                self.rt.slot(SLOT_RUN);
            let get_shape: unsafe extern "C" fn(*const OrtValue, *mut *mut OrtTensorTypeAndShapeInfo) -> *mut OrtStatus =
                self.rt.slot(SLOT_GET_TENSOR_TYPE_AND_SHAPE);
            let get_nd: unsafe extern "C" fn(*const OrtTensorTypeAndShapeInfo, *mut usize) -> *mut OrtStatus =
                self.rt.slot(SLOT_GET_DIMENSIONS_COUNT);
            let get_dims: unsafe extern "C" fn(*const OrtTensorTypeAndShapeInfo, *mut i64, usize) -> *mut OrtStatus =
                self.rt.slot(SLOT_GET_DIMENSIONS);
            let get_data: unsafe extern "C" fn(*mut OrtValue, *mut *mut c_void) -> *mut OrtStatus =
                self.rt.slot(SLOT_GET_TENSOR_MUTABLE_DATA);
            let rel_val: unsafe extern "C" fn(*mut OrtValue) = self.rt.slot(SLOT_RELEASE_VALUE);
            let rel_si: unsafe extern "C" fn(*mut OrtTensorTypeAndShapeInfo) = self.rt.slot(SLOT_RELEASE_TENSOR_SHAPE_INFO);

            let mut in_val: *mut OrtValue = ptr::null_mut();
            self.rt.check(create_tensor(
                self.rt.mem_info,
                ptr_data,
                byte_len,
                shape.as_ptr(),
                shape.len(),
                elem_type,
                &mut in_val,
            ))?;

            let in_ptrs: Vec<*const c_char> = self.in_names.iter().map(|s| s.as_ptr()).collect();
            let out_ptrs: Vec<*const c_char> = self.out_names.iter().map(|s| s.as_ptr()).collect();
            let in_arr = [in_val as *const OrtValue];
            let mut out_vals = vec![ptr::null_mut::<OrtValue>(); out_ptrs.len()];

            let st = run_fn(
                self.sess,
                ptr::null(),
                in_ptrs.as_ptr(),
                in_arr.as_ptr(),
                1,
                out_ptrs.as_ptr(),
                out_ptrs.len(),
                out_vals.as_mut_ptr(),
            );
            rel_val(in_val);
            if let Err(e) = self.rt.check(st) {
                for ov in out_vals {
                    if !ov.is_null() {
                        rel_val(ov);
                    }
                }
                return Err(e);
            }

            let mut results = Vec::with_capacity(out_vals.len());
            for ov in out_vals {
                let mut si: *mut OrtTensorTypeAndShapeInfo = ptr::null_mut();
                let mut nd = 0usize;
                let mut out_shape = Vec::new();
                let mut vec_out = Vec::new();
                let res = (|| -> Result<(), String> {
                    self.rt.check(get_shape(ov, &mut si))?;
                    self.rt.check(get_nd(si, &mut nd))?;
                    out_shape = vec![0i64; nd];
                    self.rt.check(get_dims(si, out_shape.as_mut_ptr(), nd))?;
                    let total: usize = out_shape.iter().map(|&d| d.max(0) as usize).product();
                    let mut raw_ptr: *mut c_void = ptr::null_mut();
                    self.rt.check(get_data(ov, &mut raw_ptr))?;
                    if total > 0 {
                        let slice = std::slice::from_raw_parts(raw_ptr as *const f32, total);
                        vec_out = slice.to_vec();
                    }
                    Ok(())
                })();
                if !si.is_null() {
                    rel_si(si);
                }
                rel_val(ov);
                res?;
                results.push(TensorOutput {
                    data: vec_out,
                    shape: out_shape,
                });
            }
            Ok(results)
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            if !self.sess.is_null() {
                let f: unsafe extern "C" fn(*mut OrtSession) = self.rt.slot(SLOT_RELEASE_SESSION);
                f(self.sess);
            }
        }
    }
}
