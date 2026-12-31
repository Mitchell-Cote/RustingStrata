//! The shared expert on the prompt's reused host buffers (`host_prefill::Workspace::swiglu_add_on`) in whole prompts beside
//! the prefill chain, resident residuals, groups of chunks and a split, without a GPU: a backend whose memory is the host's
//! and whose kernels compute. The rounding of its attention is its own; every comparison is between two runs on it.
use super::{DsConfig, forward::DsModel, mat, ops};
use crate::backend::{Backend, Buf, GpuTensor, SAME_X, SharedHost};
use crate::gguf::Gguf;
use crate::quant::GgmlType;
use rayon::prelude::*;
use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering::SeqCst}};

#[path = "../../tests/common/ds_gguf.rs"]
#[allow(dead_code)]
mod ds_gguf;
use ds_gguf::{N_EMBD_WIDE, N_EXPERT_GROUP, N_FF, N_VOCAB, build_model};

/// What the cards of a test share.
#[derive(Default)]
struct Ctl {
    /// Bytes each card may still allocate, None without a limit.
    left: Mutex<Option<usize>>,
    /// Pinned memory is refused; the pinned buffers alive.
    no_pins: std::sync::atomic::AtomicBool,
    pins: Arc<AtomicUsize>,
    /// Where they are, and whether the last upload came from one.
    pinned: Arc<Mutex<Vec<std::ops::Range<usize>>>>,
    lent: std::sync::atomic::AtomicBool,
    /// After the refused launch the row kernels fail; whether the upload before the first of them came from pinned memory.
    no_rows: std::sync::atomic::AtomicBool,
    row_lent: Mutex<Option<bool>>,
    /// The shared expert's launches, and the one to refuse (counted from 1; 0: none), with every wait after it if `lost`.
    shared: AtomicUsize,
    refuse: AtomicUsize,
    lost: std::sync::atomic::AtomicBool,
    /// What reached a card since that refusal.
    after: Mutex<Option<Vec<&'static str>>>,
    /// Kernels of the resident residuals, launches with `SAME_X`.
    resident: AtomicUsize,
    same: AtomicUsize,
}
impl Ctl {
    fn note(&self, what: &'static str) { if let Some(v) = &mut *self.after.lock().unwrap() { v.push(what); } }
    fn wait(&self) -> anyhow::Result<()> {
        anyhow::ensure!(!(self.lost.load(SeqCst) && self.after.lock().unwrap().is_some()), "injected: the wait failed");
        Ok(())
    }
}

struct Pin(Vec<f32>, Arc<AtomicUsize>, Arc<Mutex<Vec<std::ops::Range<usize>>>>);
impl SharedHost for Pin { fn f32s(&mut self) -> &mut [f32] { &mut self.0 } }
impl Drop for Pin {
    fn drop(&mut self) {
        self.1.fetch_sub(1, SeqCst);
        let at = self.0.as_ptr() as usize;
        self.2.lock().unwrap().retain(|r| r.start != at);
    }
}

/// A buffer; its bytes count again when it drops.
struct Held(#[allow(dead_code)] Vec<u64>, usize, Arc<Ctl>);
impl Drop for Held { fn drop(&mut self) { if let Some(l) = &mut *self.2.left.lock().unwrap() { *l += self.1; } } }

struct Card { ctl: Arc<Ctl>, free: usize, last: Mutex<Vec<u32>> }

static CTL: Mutex<Option<Arc<Ctl>>> = Mutex::new(None);
/// The free bytes of each card, which are its weight budget (`model`).
static FREE: Mutex<Vec<usize>> = Mutex::new(vec![]);
/// The backend `mat::dev::open` takes for a card while a test here runs.
pub(in crate::deepseek) fn card(d: usize) -> Option<Box<dyn Backend>> {
    CTL.lock().unwrap().as_ref().map(|c| Box::new(Card { ctl: c.clone(), free: FREE.lock().unwrap()[d], last: Mutex::default() }) as Box<dyn Backend>)
}

fn refuse() -> anyhow::Result<()> { anyhow::bail!("the test's card has no such kernel") }
// SAFETY (both): the addresses are those of live `Held` buffers, and the device lock keeps the calls apart.
fn at<'a, T>(p: u64, n: usize) -> &'a [T] { unsafe { std::slice::from_raw_parts(p as *const T, n) } }
fn at_mut<'a, T>(p: u64, n: usize) -> &'a mut [T] { unsafe { std::slice::from_raw_parts_mut(p as *mut T, n) } }
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (a, b) in a.chunks_exact(8).zip(b.chunks_exact(8)) { for i in 0..8 { s[i] += a[i] * b[i]; } }
    s.iter().sum::<f32>() + a.chunks_exact(8).remainder().iter().zip(b.chunks_exact(8).remainder()).map(|(a, b)| a * b).sum::<f32>()
}

impl Card {
    fn gemm(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) {
        let floats: Vec<f32>;
        let m: &[f32] = match w.ty {
            GgmlType::F32 => at(w.ptr, w.rows * w.cols),
            GgmlType::Q8_0 => {
                floats = at::<u8>(w.ptr, w.rows * w.cols / 32 * 34).chunks_exact(34).flat_map(|b| {
                    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                    b[2..].iter().map(move |&v| d * v as i8 as f32)
                }).collect();
                &floats
            }
            ty => panic!("a matrix of type {ty:?}"),
        };
        let out: Vec<f32> = (0..n).into_par_iter().flat_map_iter(|t| {
            let x: &[f32] = at(x + 4 * (t * xs) as u64, w.cols);
            m.chunks_exact(w.cols).map(move |r| w.scale * dot(r, x))
        }).collect();
        for (t, o) in out.chunks_exact(w.rows).enumerate() { at_mut::<f32>(y + 4 * (t * ys) as u64, w.rows).copy_from_slice(o); }
    }
}

impl Card {
    /// The row kernels: far from the GEMM's rounding, so that a matrix that took the wrong one shows.
    fn by_row(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) {
        self.gemm(w, n, x, xs, y, ys);
        for t in 0..n { for v in at_mut::<f32>(y + 4 * (t * ys) as u64, w.rows) { *v *= 1.0009765625; } }
    }
}

impl Backend for Card {
    fn name(&self) -> &'static str { "test" }
    fn device(&self) -> String { "test".into() }
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        self.ctl.note("alloc");
        let mut left = self.ctl.left.lock().unwrap();
        if let Some(l) = &mut *left { anyhow::ensure!(bytes <= *l, "out of memory"); *l -= bytes; }
        let held = Held(vec![0x7fc0_0000_7fc0_0000; bytes.div_ceil(8)], bytes, self.ctl.clone());
        Ok(Buf::new(held.0.as_ptr() as u64, bytes, held))
    }
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        self.ctl.note("htod");
        assert!(off + src.len() <= dst.len());
        let from = src.as_ptr() as usize;
        self.ctl.lent.store(self.ctl.pinned.lock().unwrap().iter().any(|r| r.contains(&from)), SeqCst);
        at_mut::<u8>(dst.addr() + off as u64, src.len()).copy_from_slice(src);
        Ok(())
    }
    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        self.ctl.note("dtoh");
        assert!(off + dst.len() <= src.len());
        dst.copy_from_slice(at(src.addr() + off as u64, dst.len()));
        self.ctl.wait()
    }
    fn dtod(&self, src: &Buf, a: usize, dst: &Buf, b: usize, n: usize) -> anyhow::Result<()> {
        self.ctl.note("dtod");
        assert!(a + n <= src.len() && b + n <= dst.len());
        at_mut::<u8>(dst.addr() + b as u64, n).copy_from_slice(at(src.addr() + a as u64, n));
        Ok(())
    }
    fn memset(&self, dst: &Buf) -> anyhow::Result<()> { self.ctl.note("memset"); at_mut::<u8>(dst.addr(), dst.len()).fill(0); Ok(()) }
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> { self.ctl.note("mem_info"); Ok((self.free, 2 << 30)) }
    fn sync(&self) -> anyhow::Result<()> { self.ctl.wait() }
    fn sync_freed(&self) -> anyhow::Result<()> { self.ctl.wait() }
    fn alloc_shared_host(&self, n: usize) -> anyhow::Result<Option<Box<dyn SharedHost>>> {
        if self.ctl.no_pins.load(SeqCst) { return Ok(None); }
        self.ctl.pins.fetch_add(1, SeqCst);
        let mem = vec![f32::NAN; n];
        self.ctl.pinned.lock().unwrap().push(mem.as_ptr() as usize..mem.as_ptr() as usize + 4 * n);
        Ok(Some(Box::new(Pin(mem, self.ctl.pins.clone(), self.ctl.pinned.clone()))))
    }
    fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
    fn host_mailbox(&self, _words: usize) -> anyhow::Result<(Buf, *mut u32)> { anyhow::bail!("no mailbox") }
    fn int8_gemm(&self, ty: GgmlType) -> bool { ty == GgmlType::Q8_0 }
    fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { refuse() }
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize, act: i32) -> anyhow::Result<()> {
        self.ctl.note("gemm");
        // The shared expert's matrices are the only plain ones of these shapes.
        if w.ty == GgmlType::F32 && [(N_FF, N_EMBD_WIDE), (N_EMBD_WIDE, N_FF)].contains(&(w.rows, w.cols)) {
            let i = self.ctl.shared.fetch_add(1, SeqCst) + 1;
            if i == self.ctl.refuse.load(SeqCst) { *self.ctl.after.lock().unwrap() = Some(vec![]); anyhow::bail!("injected: the launch was refused"); }
        }
        let bits: Vec<u32> = (0..n).flat_map(|t| at::<u32>(x + 4 * (t * xs) as u64, w.cols)).copied().collect();
        let mut last = self.last.lock().unwrap();
        match act {
            0 => *last = bits,
            SAME_X => { assert!(*last == bits, "SAME_X with other rows than the launch before it"); self.ctl.same.fetch_add(1, SeqCst); }
            _ => return refuse(),
        }
        self.gemm(w, n, x, xs, y, ys);
        Ok(())
    }
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> {
        self.ctl.note("gemv");
        if self.ctl.no_rows.load(SeqCst) && self.ctl.after.lock().unwrap().is_some() {
            *self.ctl.row_lent.lock().unwrap() = Some(self.ctl.lent.load(SeqCst));
            anyhow::bail!("injected: the row kernel failed");
        }
        self.by_row(w, 1, x, w.cols, y, w.rows);
        Ok(())
    }
    fn gemvn(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> { self.ctl.note("gemvn"); self.by_row(w, nt, x, xs, y, ys); Ok(()) }
    fn ds_prefill_chain(&self) -> bool { true }
    fn ds_hc(&self) -> bool { true }
    fn ds_hc_collapse(&self, xs: u64, c: u64, y: u64, rows: usize, n: usize) -> anyhow::Result<()> {
        self.ctl.note("hc");
        self.ctl.resident.fetch_add(1, SeqCst);
        for t in 0..rows as u64 { ops::hc_collapse(at(xs + 16 * t * n as u64, 4 * n), &at::<f32>(c + 96 * t, 4).try_into().unwrap(), at_mut(y + 4 * t * n as u64, n)); }
        Ok(())
    }
    fn ds_hc_rms(&self, x: u64, w: u64, y: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
        self.ctl.note("hc");
        for t in 0..rows as u64 {
            let (x, y) = (at(x + 4 * t * n as u64, n).to_vec(), at_mut(y + 4 * t * n as u64, n));
            if w == 0 { ops::rms_norm(&x, eps, y); } else { ops::rms_norm_w(&x, at(w, n), eps, y); }
        }
        Ok(())
    }
    fn ds_hc_post(&self, xs: u64, f: u64, c: u64, rows: usize, n: usize) -> anyhow::Result<()> {
        self.ctl.note("hc");
        for t in 0..rows as u64 {
            let (c, x) = (at::<f32>(c + 96 * t, 24), at_mut::<f32>(xs + 16 * t * n as u64, 4 * n));
            let hc = ops::Hc { pre: c[..4].try_into().unwrap(), post: c[4..8].try_into().unwrap(), comb: c[8..].try_into().unwrap() };
            let old = x.to_vec();
            ops::hc_post(at(f + 4 * t * n as u64, n), &old, &hc, x);
        }
        Ok(())
    }
    fn ds_rope(&self, x: u64, xs: usize, y: u64, ys: usize, rows: usize, nh: usize, hd: usize, ow: usize, n_rot: usize, cs: u64, inverse: bool, scale: f32, sink: usize) -> anyhow::Result<()> {
        self.ctl.note("rope");
        for r in 0..rows {
            let (x, y, cs) = (at::<f32>(x + 4 * (r * xs) as u64, hd), at_mut::<f32>(y + 4 * (r * ys) as u64, ow), at::<f32>(cs + 4 * (r / nh * n_rot) as u64, n_rot));
            y.fill(0.0);
            for (y, x) in y.iter_mut().zip(x) { *y = x * scale; }
            for (p, cs) in y[hd - n_rot..hd].chunks_exact_mut(2).zip(cs.chunks_exact(2)) {
                let s = if inverse { -cs[1] } else { cs[1] };
                (p[0], p[1]) = (p[0] * cs[0] - p[1] * s, p[1] * cs[0] + p[0] * s);
            }
            if sink > 0 { y[sink + r % nh] = 1.0; }
        }
        Ok(())
    }
    fn ds_transpose(&self, x: u64, y: u64, outer: usize, inner: usize, width: usize) -> anyhow::Result<()> {
        self.ctl.note("transpose");
        let (x, y) = (at::<u32>(x, outer * inner * width), at_mut::<u32>(y, outer * inner * width));
        for o in 0..outer { for i in 0..inner { y[(i * outer + o) * width..][..width].copy_from_slice(&x[(o * inner + i) * width..][..width]); } }
        Ok(())
    }
    fn mla_attn(&self, q: u64, kc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, hd: usize, vd: usize, ns: usize, _nmax: usize, _qp: u64, _qps: usize, _qsc: f32) -> anyhow::Result<()> {
        self.ctl.note("attention");
        let cnt = at::<i32>(cnt, nt);
        let list = |t: usize| -> Vec<usize> { if idx == 0 { (0..cnt[t] as usize).collect() } else { at::<u32>(idx + 4 * (t * ns) as u64, cnt[t] as usize).iter().map(|&i| i as usize).collect() } };
        let rows = 1 + (0..nt).flat_map(list).max().unwrap();
        let k: Vec<f32> = at::<half::f16>(kc, rows * hd).par_iter().map(|v| v.to_f32()).collect();
        at_mut::<f32>(out, nt * nh * vd).par_chunks_exact_mut(nh * vd).enumerate().for_each(|(t, out)| {
            let keys = list(t);
            for (h, out) in out.chunks_exact_mut(vd).enumerate() {
                let q: &[f32] = at(q + 4 * ((t * nh + h) * hd) as u64, hd);
                let s: Vec<f32> = keys.iter().map(|&i| dot(q, &k[i * hd..][..hd])).collect();
                let top = s.iter().copied().fold(f32::MIN, f32::max);
                let e: Vec<f32> = s.iter().map(|s| (s - top).exp()).collect();
                let sum: f32 = e.iter().sum();
                out.fill(0.0);
                for (&i, e) in keys.iter().zip(&e) { for (o, v) in out.iter_mut().zip(&k[i * hd..][..vd]) { *o += e / sum * v; } }
            }
        });
        Ok(())
    }
    fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { refuse() }
    fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { refuse() }
    fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { refuse() }
    fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { refuse() }
    fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { refuse() }
    fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { refuse() }
    fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { refuse() }
    fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { refuse() }
    fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { refuse() }
    fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { refuse() }
    fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { refuse() }
    fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { refuse() }
    fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { refuse() }
    fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { refuse() }
    fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { refuse() }
    fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { refuse() }
    fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { refuse() }
    fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { refuse() }
    fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { refuse() }
    fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { refuse() }
    fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { refuse() }
    fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { refuse() }
    fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { refuse() }
    fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { refuse() }
    fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { refuse() }
}

/// Runs `test` again in a process of its own with these variables: the device is one per process, and so is the environment.
fn child(test: &str, vars: &[(&str, &str)]) -> String {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("deepseek::card_tests::{test}"), "--include-ignored", "--nocapture"])
        .env("DS_SHEXP_CHILD", "1").env("STRATA_DS_GPU", "1").env("STRATA_DS_CHUNK", "512").env("STRATA_DS_CPU_SHARE", "0").env("STRATA_DS_PROF", "1")
        .env_remove("STRATA_DS_CPU_ATTN").env_remove("STRATA_MLA_SIMT").env_remove("STRATA_DS_DUMP").env_remove("STRATA_DUMP").env_remove("STRATA_DS_TRACE")
        .env_remove("STRATA_DS_FORCE_TOPK").env_remove("STRATA_DS_PREFILL_HOST").env_remove("STRATA_DS_PREFILL_CHAIN").env_remove("STRATA_DS_PREFILL_RESIDENT").env_remove("STRATA_DS_PREFILL_GROUP")
        .envs(vars.iter().copied()).output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{vars:?}\n{log}\n{}", String::from_utf8_lossy(&out.stdout));
    log
}

/// Prompt tokens whose range moves with each 512: the chunks visit different experts.
fn varied(len: usize) -> Vec<u32> {
    let mut seed = 11u32;
    (0..len).map(|i| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 16) % 24 + 9 * (i / 512) as u32) % N_VOCAB as u32
    }).collect()
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|v| v.to_bits()).collect() }

const SLOTS: usize = 24;

/// The model file of a child, layer 0's matrices on the first card and layer 1's on the last.
fn model() -> (std::path::PathBuf, Gguf) {
    let path = std::env::temp_dir().join(format!("strata_shexp_{}.gguf", std::process::id()));
    build_model(&path, true, true, N_EXPERT_GROUP);
    let g = Gguf::open(&path).unwrap();
    // SAFETY: the child runs this one test, and nothing else reads the environment now.
    let set = |k: &str, v: String| unsafe { std::env::set_var(k, v) };
    let plain = |l0: bool| -> usize {
        g.tensors.iter().filter(|(n, t)| t.dims.len() == 2 && !n.contains("_exps") && !n.ends_with("token_embd.weight") && !n.contains(".indexer.") && (!l0 || n.starts_with("blk.0.")))
            .map(|(_, t)| g.bytes(t).len()).sum()
    };
    let cards = std::env::var("STRATA_DS_DEVICES").unwrap().split(',').count();
    let room = if cards == 1 { plain(false) } else { plain(true) } + 4096;
    let ex = g.tensors.iter().find(|(n, _)| n.contains("_exps")).map(|(_, t)| g.bytes(t).len() / N_EXPERT_GROUP).unwrap();
    // Every card has slots for `SLOTS` expert matrices beside its plain ones, so most experts are staged or evicted, and the
    // prompt before the measured one fills them all: with room left there is no group of chunks (`mat::dev::snapshot`).
    let free: Vec<usize> = (0..cards).map(|d| match (cards, d) { (1, _) => plain(false), (_, 0) => plain(true), _ if d + 1 == cards => plain(false) - plain(true), _ => 0 } + SLOTS * ex + ex / 2).collect();
    set("STRATA_DS_ROOM_GB", format!("{}", room as f64 / 1e9));
    set("STRATA_DS_GPU_EXPERTS", format!("{}", free.iter().sum::<usize>() as f64 / 1e9));
    *FREE.lock().unwrap() = free;
    (path, g)
}

/// What one prompt gave: the logits of its last token and of two steps, and the launches of the resident kernels.
struct Run { bits: Vec<u32>, resident: usize }

/// A prompt of `len` tokens on new cards, after one that fills the expert slots. `short`: bytes left on each card then.
fn run(g: &Gguf, what: &str, len: usize, short: Option<usize>, no_pins: bool, refuse: usize) -> Run {
    let ctl = Arc::new(Ctl::default());
    ctl.no_pins.store(no_pins, SeqCst);
    *CTL.lock().unwrap() = Some(ctl.clone());
    let mut m = DsModel::new(g).unwrap();
    let cards = std::env::var("STRATA_DS_DEVICES").unwrap().split(',').count();
    assert_eq!(m.attn_cards(), [0, cards - 1], "the GPU of each layer");
    m.prefill(&varied(300));
    m.reset();
    assert_eq!(mat::dev_info().unwrap().1, cards * SLOTS, "every slot is taken");
    *ctl.left.lock().unwrap() = short;
    for c in [&ctl.shared, &ctl.resident, &ctl.same] { c.store(0, SeqCst); }
    ctl.refuse.store(refuse, SeqCst);
    eprintln!("RUN {what}");
    let mut logits = m.prefill(&varied(len));
    assert_eq!(ctl.pins.load(SeqCst), 0, "{what}: the prompt keeps no pinned memory");
    logits.extend(m.step(17));
    logits.extend(m.step(5));
    eprintln!("END");
    drop(m);
    mat::dev_free();
    assert!(logits.iter().all(|v| v.is_finite()));
    if refuse > 0 { assert!(ctl.after.lock().unwrap().is_some(), "{what}: the launch to refuse never came"); }
    Run { bits: bits(&logits), resident: ctl.resident.load(SeqCst) }
}

/// The part of a child's log between a run's marks.
fn part<'a>(log: &'a str, what: &str) -> &'a str { log.split_once(&format!("RUN {what}\n")).unwrap_or_else(|| panic!("{what}\n{log}")).1.split_once("END\n").unwrap().0 }
fn count(log: &str, prefix: &str, end: &str) -> usize { log.lines().filter(|l| l.starts_with(prefix) && l.ends_with(end)).count() }

/// One prompt's switches: the chain, the resident residuals, the chunks of a group, the tokens; and whether it also runs
/// without pinned memory, short of memory and with each of the three launches refused.
type Case = (&'static str, &'static str, &'static str, usize, bool);

/// The reused buffers give the bits of the path without them, and were used, on `devices`. `test` is the caller.
fn same_bits(test: &str, devices: &str, cases: &[Case]) {
    // The launches of a chunk are gate, up and down. The first layer's: what the last layer adds to earlier tokens reaches no logits.
    let modes = |more: bool| [("on", None, false, 0), ("unpinned", None, true, 0), ("short", Some(1 << 20), false, 0), ("no gate", None, false, 1), ("no up", None, false, 2), ("no down", None, false, 3)]
        .into_iter().take(if more { 6 } else { 1 });
    let name = |&(chain, resident, group, len, _): &Case| format!("{chain}{resident}{group} {len}");
    if std::env::var_os("DS_SHEXP_CHILD").is_some() {
        if std::env::var("STRATA_DS_DEVICES").unwrap() != devices { return; }
        let (path, g) = model();
        // SAFETY: as in `model`.
        let set = |k: &str, v: &str| unsafe { std::env::set_var(k, v) };
        for case in cases {
            let (&(chain, resident, group, len, more), what) = (case, name(case));
            for (k, v) in [("STRATA_DS_PREFILL_CHAIN", chain), ("STRATA_DS_PREFILL_RESIDENT", resident), ("STRATA_DS_PREFILL_GROUP", group), ("STRATA_DS_PREFILL_HOST", "0")] { set(k, v); }
            let off = run(&g, &format!("{what} off"), len, None, false, 0);
            assert_eq!(off.resident > 0, resident == "1" && devices != "0", "{what}: resident kernels");
            for (mode, short, no_pins, refuse) in modes(more) {
                // Short of memory other steps go to the CPU, and a refused matrix goes row by row: such a prompt is compared
                // with the old path under the same shortage or refusal.
                set("STRATA_DS_PREFILL_HOST", "0");
                let own = (short.is_some() || refuse > 0).then(|| run(&g, &format!("{what} {mode} off"), len, short, no_pins, refuse));
                if refuse > 0 { assert!(own.as_ref().unwrap().bits != off.bits, "{what} {mode}: the refusal must show"); }
                set("STRATA_DS_PREFILL_HOST", "1");
                let on = run(&g, &format!("{what} {mode}"), len, short, no_pins, refuse);
                let off = own.as_ref().unwrap_or(&off);
                assert!(on.bits == off.bits, "{what} {mode}: other bits");
                // Without pinned memory the residuals have no slab.
                assert_eq!(on.resident, if no_pins { 0 } else { off.resident }, "{what} {mode}: resident kernels");
            }
        }
        *CTL.lock().unwrap() = None;
        drop(g);
        return std::fs::remove_file(path).unwrap();
    }
    let log = child(test, &[("STRATA_DS_DEVICES", devices)]);
    for case in cases {
        let (&(_, _, group, len, more), what) = (case, name(case));
        let (chunks, tail) = ((len - 1) / 512, (len - 1) % 512);
        for (mode, used) in std::iter::once(("off", 0)).chain(modes(more).map(|m| (m.0, 1))) {
            let log = part(&log, &format!("{what} {mode}"));
            let refused = usize::from(mode.starts_with("no "));
            assert_eq!([" 512 1", " 512 0"].map(|end| count(log, "DS_SHEXP_HOST ", end)), if used == 0 { [0, 2 * chunks] } else { [2 * chunks - refused, refused] }, "{devices}: {what} {mode}\n{log}");
            if tail > 1 { assert_eq!(count(log, "DS_SHEXP_HOST ", &format!(" {tail} {used}")), 2, "{devices}: {what} {mode}\n{log}"); }
            let grouped = log.lines().any(|l| l.starts_with("DS_PREFILL_GROUP ") && l.contains(&format!("group_limit {group} ")));
            assert!(group == "1" || grouped, "{devices}: {what} {mode}: not grouped\n{log}");
        }
    }
}

/// Two cards, a group of two chunks with resident residuals and a short chunk after it, most experts staged or evicted.
#[test]
fn a_resident_group_matches_the_path_without_the_reused_buffers() {
    same_bits("a_resident_group_matches_the_path_without_the_reused_buffers", "0,1", &[("1", "1", "2", 1110, false)]);
}

/// Every combination on 1, 2 and 4 cards, some also without pinned memory, short of memory and with each of the three launches refused.
#[test]
#[ignore = "takes minutes"]
fn whole_prompts_match_the_path_without_the_reused_buffers() {
    const TEST: &str = "whole_prompts_match_the_path_without_the_reused_buffers";
    same_bits(TEST, "0", &[("0", "0", "1", 1110, true), ("1", "0", "1", 1110, false), ("1", "1", "1", 1110, false), ("1", "0", "2", 1110, false)]);
    same_bits(TEST, "0,1", &[("0", "0", "1", 1110, true), ("1", "0", "1", 1110, false), ("1", "1", "1", 1110, true), ("0", "0", "2", 1110, false), ("1", "0", "2", 1110, false), ("1", "1", "2", 1025, false), ("1", "1", "2", 1110, true)]);
    same_bits(TEST, "0,1,2,3", &[("0", "0", "1", 1110, false), ("1", "1", "1", 1110, false), ("1", "1", "2", 1110, true)]);
}

/// A launch of the shared expert fails and so does the wait after it, with the chunk's residuals on the card or not: the
/// prompt ends with an error, nothing more goes to any card, and what a copy may still use is kept.
fn lost_wait(test: &str, cases: &[(&str, &str, &str)]) {
    if std::env::var_os("DS_SHEXP_CHILD").is_some() {
        let (path, g) = model();
        let ctl = Arc::new(Ctl::default());
        *CTL.lock().unwrap() = Some(ctl.clone());
        let mut m = DsModel::new(&g).unwrap();
        m.prefill(&varied(300));
        m.reset();
        ctl.shared.store(0, SeqCst);
        ctl.resident.store(0, SeqCst);
        ctl.refuse.store(std::env::var("DS_SHEXP_REFUSE").unwrap().parse().unwrap(), SeqCst);
        ctl.lost.store(true, SeqCst);
        let err = m.prefill_images(&varied(1300), &[]).expect_err("a lost wait");
        assert!(err.to_string().contains("quarantined"), "{err:#}");
        assert_eq!(ctl.resident.load(SeqCst) > 0, std::env::var("STRATA_DS_PREFILL_RESIDENT").unwrap() == "1");
        let after = || ctl.after.lock().unwrap().clone().unwrap();
        assert_eq!(after(), [""; 0], "work sent to a card after the lost wait");
        assert!(ctl.pins.load(SeqCst) >= 2, "both buffers are kept");
        let kept = ctl.pins.load(SeqCst);
        // The next request fails too, also once waits succeed again.
        ctl.lost.store(false, SeqCst);
        assert!(m.prefill_images(&varied(600), &[]).is_err() && m.try_step(1).is_err());
        assert_eq!(after(), [""; 0]);
        drop(m);
        assert_eq!(ctl.pins.load(SeqCst), kept);
        eprintln!("KEPT {kept}");
        *CTL.lock().unwrap() = None;
        drop(g);
        return std::fs::remove_file(path).unwrap();
    }
    for &(resident, group, refuse) in cases {
        let log = child(test, &[("STRATA_DS_DEVICES", "0,1"), ("STRATA_DS_PREFILL_CHAIN", "1"), ("STRATA_DS_PREFILL_RESIDENT", resident),
            ("STRATA_DS_PREFILL_GROUP", group), ("DS_SHEXP_REFUSE", refuse)]);
        assert_eq!(log.lines().filter(|l| l.starts_with("KEPT ")).count(), 1, "{log}");
    }
}

/// The down projection of the first chunk, a chunk of the same layer waiting in the pinned slab.
#[test]
fn a_lost_wait_ends_the_prompt_beside_resident_residuals() {
    lost_wait("a_lost_wait_ends_the_prompt_beside_resident_residuals", &[("1", "2", "3")]);
}

/// Gate, up and down of the first chunk and later launches, up to the second card, with and without the residuals there.
#[test]
#[ignore = "takes minutes"]
fn a_lost_wait_ends_the_prompt_at_every_launch() {
    let cases: Vec<_> = [("0", "1"), ("1", "1"), ("1", "2")].into_iter().flat_map(|(r, g)| ["1", "2", "3", "4", "7", "8"].map(|n| (r, g, n))).collect();
    lost_wait("a_lost_wait_ends_the_prompt_at_every_launch", &cases);
}

/// The row kernels take over from a refused launch and fail with their upload just queued, which unwinds: the rows they were
/// uploading are in ordinary memory, not in a pinned buffer that the unwinding frees (the prompt's own, or the one of the
/// resident residuals the chunk's input comes from).
#[test]
fn a_failed_row_kernel_never_holds_a_pinned_buffer() {
    const TEST: &str = "a_failed_row_kernel_never_holds_a_pinned_buffer";
    if std::env::var_os("DS_SHEXP_CHILD").is_none() {
        for refuse in ["1", "2", "3"] {
            let log = child(TEST, &[("STRATA_DS_DEVICES", "0,1"), ("STRATA_DS_PREFILL_CHAIN", "1"), ("STRATA_DS_PREFILL_RESIDENT", "1"), ("STRATA_DS_PREFILL_GROUP", "2"), ("DS_SHEXP_REFUSE", refuse)]);
            assert!(log.contains("UNWOUND"), "{log}");
        }
        return;
    }
    let (path, g) = model();
    let ctl = Arc::new(Ctl::default());
    *CTL.lock().unwrap() = Some(ctl.clone());
    let mut m = DsModel::new(&g).unwrap();
    m.prefill(&varied(300));
    m.reset();
    ctl.shared.store(0, SeqCst);
    ctl.refuse.store(std::env::var("DS_SHEXP_REFUSE").unwrap().parse().unwrap(), SeqCst);
    ctl.no_rows.store(true, SeqCst);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.prefill_images(&varied(1110), &[]).map(|_| ())));
    assert!(unwound.is_err() && ctl.resident.load(SeqCst) > 0);
    assert_eq!(*ctl.row_lent.lock().unwrap(), Some(false), "the row kernel's upload came from pinned memory");
    eprintln!("UNWOUND");
    std::fs::remove_file(path).unwrap();
    // The device lock is poisoned: nothing here can be torn down in order.
    std::process::exit(0);
}

/// A card given up on gets no more work by any door: an open chat handler refuses text and images before it encodes one or
/// answers the client, no second model is built on the open cards, nobody asks for their memory. Cards opened again work.
#[test]
fn a_card_given_up_on_is_left_alone() {
    const WHY: &str = "GPU backend quarantined";
    if std::env::var_os("DS_SHEXP_CHILD").is_none() {
        child("a_card_given_up_on_is_left_alone", &[("STRATA_DS_DEVICES", "0,1"), ("STRATA_WARMUP", "0"), ("STRATA_DS_BACKEND", "test")]);
        return;
    }
    let (path, g) = model();
    let ctl = Arc::new(Ctl::default());
    *CTL.lock().unwrap() = Some(ctl.clone());
    let tok = crate::tokenizer::Tokenizer::from_gguf(&Gguf::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf")).unwrap()).unwrap();
    let mut chat = super::chat::serve_images(&g, &tok, "test", Some("no-such-encoder.gguf".into())).unwrap();
    assert!(mat::dev_stats().unwrap().2.is_some() && mat::dev::live_vram().is_some());
    // The image is one that loads: only the refusal before it keeps the encoder closed.
    let png = {
        let mut b = std::io::Cursor::new(vec![]);
        image::RgbImage::new(64, 64).write_to(&mut b, image::ImageFormat::Png).unwrap();
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(b.into_inner())
    };
    let ask = |chat: &mut crate::serve::Own, image: bool| -> (String, Vec<u8>) {
        let content = if image { serde_json::json!([{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png}")}}]) } else { serde_json::json!("hello") };
        let q = crate::serve::chat_request(serde_json::json!({"messages": [{"role": "user", "content": content}], "stream": true, "max_tokens": 2}).to_string().as_bytes()).unwrap();
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let mut c = l.accept().unwrap().0;
        let e = chat(&mut c, &q).map(|_| ()).unwrap_err();
        drop(c);
        let mut sent = vec![];
        std::io::Read::read_to_end(&mut client, &mut sent).unwrap();
        (format!("{e:#}"), sent)
    };
    // Before: the image request gets as far as the encoder, which is not there.
    assert!(!ask(&mut chat, true).0.contains(WHY));
    mat::dev::get().unwrap().lock().unwrap().poison_part(1, WHY.into());
    *ctl.after.lock().unwrap() = Some(vec![]);
    for image in [true, false] {
        let (e, sent) = ask(&mut chat, image);
        assert!(e.contains(WHY) && sent.is_empty(), "image {image}: {e}, {} bytes sent", sent.len());
    }
    assert!(DsModel::new(&g).err().unwrap().to_string().contains(WHY));
    assert_eq!((mat::dev_stats().unwrap().2, mat::dev::live_vram()), (None, None));
    let w = [0u8; 256];
    assert!(mat::dev::get().unwrap().lock().unwrap().upload(&w, GgmlType::F32, 8, 8, 1.0).is_none());
    assert_eq!(ctl.after.lock().unwrap().clone().unwrap(), [""; 0], "work sent to a card");
    drop(chat);
    mat::dev_free();
    *ctl.after.lock().unwrap() = None;
    assert!(DsModel::new(&g).unwrap().prefill_images(&varied(40), &[]).unwrap().iter().all(|v| v.is_finite()));
    *CTL.lock().unwrap() = None;
    drop(g);
    std::fs::remove_file(path).unwrap();
}
