// Opt-in prefill only. Each parallel task owns whole tokens or contiguous slices of them.
use super::ops::Rope;
use super::mat::{Mat, dev};
use crate::backend::{Backend, Buf, SharedHost};
use rayon::prelude::*;

pub(super) fn enabled(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

pub(super) fn coefficients(rope: &Rope, pos: usize, nt: usize) -> Vec<f32> {
    let mut table = vec![0.; nt * rope.n_dims];
    if rope.n_dims != 0 {
        table.par_chunks_mut(rope.n_dims).enumerate().for_each(|(t, row)| {
            for (i, pair) in row.chunks_exact_mut(2).enumerate() {
                let (c, s) = rope.cs((pos + t) as f32, i);
                pair.copy_from_slice(&[c, s]);
            }
        });
    }
    table
}

pub(super) fn rotate(data: &mut [f32], nh: usize, hd: usize, nr: usize, cs: &[f32], inverse: bool) {
    let sign = if inverse { -1.0 } else { 1.0 };
    data.par_chunks_exact_mut(nh * hd).enumerate().for_each(|(t, token)| {
        let pairs = &cs[t * nr..(t + 1) * nr];
        for head in token.chunks_exact_mut(hd) {
            for (ab, pair) in head[hd - nr..].chunks_exact_mut(2).zip(pairs.chunks_exact(2)) {
                let (a, b, c, s) = (ab[0], ab[1], pair[0], pair[1]);
                ab[0] = a * c - sign * b * s;
                ab[1] = a * s * sign + b * c;
            }
        }
    });
}

fn pad(q: &[f32], dst: &mut [f32], nh: usize, hd: usize, w: usize, vd: usize) {
    let scale = 1.0 / (hd as f32).sqrt();
    dst.par_chunks_exact_mut(nh * w).zip(q.par_chunks_exact(nh * hd)).for_each(|(row, src)| {
        for (h, (d, x)) in row.chunks_exact_mut(w).zip(src.chunks_exact(hd)).enumerate() {
            for (a, b) in d[..hd].iter_mut().zip(x) { *a = *b * scale; }
            d[hd..].fill(0.0);
            d[vd + h] = 1.0;
        }
    });
}

// [outer][inner][width] -> [inner][outer][width], no scalar gathers.
// Swap outer and inner for the return trip, using the projection's output width.
pub(super) fn transpose(src: &[f32], dst: &mut [f32], outer: usize, inner: usize, width: usize) {
    assert_eq!(src.len(), outer * inner * width);
    assert_eq!(dst.len(), src.len());
    dst.par_chunks_exact_mut(width).enumerate().for_each(|(i, chunk)| {
        let start = (i % outer * inner + i / outer) * width;
        chunk.copy_from_slice(&src[start..start + width]);
    });
}

#[derive(Default)]
struct Slab {
    pinned: Option<Box<dyn SharedHost>>,
    ordinary: Vec<f32>,
    capacity: usize,
}

impl Slab {
    fn get(&mut self, n: usize, be: &dyn Backend) -> &mut [f32] {
        self.get_with(n, || be.alloc_shared_host(n).ok().flatten())
    }

    fn get_with(&mut self, n: usize, allocate: impl FnOnce() -> Option<Box<dyn SharedHost>>) -> &mut [f32] {
        if self.capacity < n {
            self.pinned = None;
            self.pinned = allocate();
            if self.pinned.is_none() { self.ordinary.resize(n, 0.0); }
            else { self.ordinary = Vec::new(); }
            self.capacity = n;
            if enabled("STRATA_DS_PROF") {
                eprintln!("DS_HOST_BUFFER floats {n} pinned {}", self.pinned.is_some() as u8);
            }
        }
        match &mut self.pinned {
            Some(p) => &mut p.f32s()[..n],
            None => &mut self.ordinary[..n],
        }
    }

    fn slice(&mut self, n: usize) -> &mut [f32] {
        match &mut self.pinned {
            Some(p) => &mut p.f32s()[..n],
            None => &mut self.ordinary[..n],
        }
    }
}

#[derive(Default)]
pub(super) struct Workspace {
    // The two readbacks share a slab. The two uploads share the other one.
    result: Slab,
    input: Slab,
    // Set when a failed submission's DMA drain also fails or unwinds: both slabs
    // are quarantined (leaked) so in-flight device DMA cannot hit freed memory.
    poisoned: bool,
}

pub(super) fn read_into(be: &dyn Backend, b: &Buf, at: usize, n: usize, out: &mut [f32]) -> Option<()> {
    if n != out.len() { return None; }
    // All f32 bit patterns are valid. dtoh completes before returning.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), size_of_val(out)) };
    be.dtoh(b, 4 * at, bytes).ok()
}

// Guards slab ownership across a GPU submission: if the submission fails and the
// DMA drain cannot confirm completion (or the backend panics), Drop quarantines
// both slabs before either can be unpinned, freed, or reused.
struct InFlight<'a> {
    ws: &'a mut Workspace,
    done: bool,
}

impl<'a> InFlight<'a> {
    fn new(ws: &'a mut Workspace) -> Self { Self { ws, done: false } }
    fn complete(mut self) { self.done = true; }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        if !self.done { self.ws.quarantine(); }
    }
}

/// After a refused submission: wait until GPU `d` has ended every copy. When that fails too the GPU gets no more work.
fn drain(g: &mut dev::Dev, d: usize, what: &str) -> anyhow::Result<()> {
    let Err(err) = g.parts[d].be.sync_freed() else { return Ok(()) };
    let msg = format!("{what} DMA drain failed; GPU backend quarantined: {err:#}");
    g.poison_part(d, msg.clone());
    anyhow::bail!("{msg}")
}

impl Workspace {
    pub(super) fn is_empty(&self) -> bool {
        self.result.capacity == 0 && self.input.capacity == 0
    }

    // Successful readbacks and confirmed drains fence both slabs. A poisoned
    // workspace stays disabled across finish() so unresolved buffers are never
    // replaced or reused through it.
    pub(super) fn finish(&mut self) {
        if !self.is_empty() {
            self.result = Slab::default();
            self.input = Slab::default();
        }
    }

    fn quarantine(&mut self) {
        std::mem::forget(std::mem::take(&mut self.result));
        std::mem::forget(std::mem::take(&mut self.input));
        self.poisoned = true;
    }

    pub(super) fn project_on(&mut self, gpu: &std::sync::Mutex<dev::Dev>, d: usize, key: usize, sent: usize, kv: &[u16],
        idx: &[u32], ns: usize, cnt: &[i32], qr: &[f32], q: Mat, groups: &[Mat],
        nh: usize, hd: usize, w: usize, vd: usize, nr: usize, cs: &[f32]) -> anyhow::Result<Option<Vec<f32>>> {
        if self.poisoned {
            anyhow::bail!("host prefill workspace poisoned after unconfirmed DMA completion");
        }
        let (nt, og) = (cnt.len(), groups.len());
        if vd != hd || q.rows != nh * hd || q.cols * nt != qr.len() || og == 0 || nh * hd % og != 0 { return Ok(None); }
        let width = nh * hd / og;
        let r = groups[0].rows;
        if q.gpu.is_none_or(|i| i == dev::STAGED || dev::gpu_of(i) != d) { return Ok(None); }
        if groups.iter().any(|m| m.cols != width || m.rows != r || m.gpu.is_none_or(|i| i == dev::STAGED || dev::gpu_of(i) != d)) { return Ok(None); }
        let batch = dev::SCRATCH / (nt * width.max(r));
        if batch == 0 { return Ok(None); }
        {
            let guard = gpu.lock().unwrap();
            if guard.is_poisoned(d) {
                anyhow::bail!("{}", guard.poisoned_error().unwrap_or("GPU device poisoned after unconfirmed DMA completion"));
            }
            let Some(part) = guard.parts.get(d) else { return Ok(None); };
            let be = &*part.be;
            self.result.get(nt * nh * hd, be);
            self.input.get(nt * nh * w, be);
        }
        let xs: Vec<_> = qr.chunks_exact(q.cols).collect();
        let out_len = nt * nh * hd;
        let in_len = nt * nh * w;
        {
            let flight = InFlight::new(self);
            let out = flight.ws.result.slice(out_len);
            let mut g = gpu.lock().unwrap();
            let res = g.rows_with(&q, &xs, |be, b, at, n| read_into(be, b, at, n, out));
            if res.is_some() {
                flight.complete();
            } else {
                drain(&mut g, d, "prefill")?;
                flight.complete();
                return Ok(None);
            }
        }
        rotate(self.result.slice(out_len), nh, hd, nr, cs, false);
        pad(self.result.slice(out_len), self.input.slice(in_len), nh, hd, w, vd);
        {
            let flight = InFlight::new(self);
            let (out, input) = (flight.ws.result.slice(out_len), flight.ws.input.slice(in_len));
            let mut g = gpu.lock().unwrap();
            let res = g.mla_with(d, key, sent, input, kv, Some((idx, ns)), cnt, nh, w, vd,
                |be, b, at, n| read_into(be, b, at, n, out));
            if res.is_some() {
                flight.complete();
            } else {
                drain(&mut g, d, "prefill")?;
                flight.complete();
                return Ok(None);
            }
        }
        rotate(self.result.slice(out_len), nh, hd, nr, cs, true);
        transpose(self.result.slice(out_len), self.input.slice(out_len), nt, og, width);
        let mut y = Vec::with_capacity(og * nt * r);
        for (gi, ms) in groups.chunks(batch).enumerate() {
            let jobs = ms.iter().map(|m| (*m, nt)).collect::<Vec<_>>();
            let start = gi * batch * nt * width;
            let len = ms.len() * nt * width;
            let flight = InFlight::new(self);
            let x = &flight.ws.input.slice(out_len)[start..start + len];
            let mut g = gpu.lock().unwrap();
            if let Some(chunk) = g.rows_many(&jobs, x) {
                flight.complete();
                y.extend(chunk);
            } else {
                drain(&mut g, d, "prefill")?;
                flight.complete();
                return Ok(None);
            }
        }
        let mut oa = vec![0.; y.len()];
        transpose(&y, &mut oa, og, nt, r);
        Ok(Some(oa))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn same(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "element {i}");
        }
    }

    #[test]
    fn attention_host_matches_scalar_bits() {
        for (nt, nh, hd, vd, og, rot, pos) in [
            (3, 4, 16, 32, 2, 8, 13), (7, 8, 32, 32, 4, 32, 0),
            (512, 64, 512, 512, 8, 64, 3584),
        ] {
            let w = vd + nh;
            let rope = if pos == 0 { Rope::new(10000., 1., 0., rot, 0, 32., 1.) }
                else { Rope::new(160000., 1. / 16., 1., rot, 65536, 32., 1.) };
            let cs = coefficients(&rope, pos, nt);
            let mut data = (0..nt * nh * hd).map(|i| {
                (i as u32).wrapping_mul(2654435761) as i32 as f32 / 2147483648.
            }).collect::<Vec<_>>();
            data[0] = -0.;
            data[1] = f32::from_bits(1);
            let mut reference = data.clone();
            for inv in [false, true] {
                for (i, head) in reference.chunks_exact_mut(hd).enumerate() {
                    rope.apply(head, pos + i / nh, inv);
                }
                rotate(&mut data, nh, hd, rot, &cs, inv);
                same(&reference, &data);
                let mut padded = vec![f32::NAN; nt * nh * w];
                pad(&data, &mut padded, nh, hd, w, vd);
                let scale = 1.0 / (hd as f32).sqrt();
                let mut want = vec![0.; nt * nh * w];
                for (i, d) in want.chunks_exact_mut(w).enumerate() {
                    for (x, v) in d.iter_mut().zip(&reference[i * hd..(i + 1) * hd]) { *x = v * scale; }
                    d[vd + i % nh] = 1.0;
                }
                same(&want, &padded);
            }
            let width = nh * hd / og;
            data[2] = f32::from_bits(0x7fc12345);
            let packed: Vec<_> = (0..og).flat_map(|g| data.chunks_exact(nh * hd)
                .flat_map(move |o| o[g * width..(g + 1) * width].iter().copied())).collect();
            let mut got = vec![0.; data.len()];
            transpose(&data, &mut got, nt, og, width);
            same(&packed, &got);
            let r = width / 4;
            let want: Vec<_> = (0..nt).flat_map(|t| (0..og).flat_map(move |g|
                (g * nt + t) * r..(g * nt + t + 1) * r)).map(|i| packed[i]).collect();
            transpose(&got[..want.len()], &mut data[..want.len()], og, nt, r);
            same(&want, &data[..want.len()]);
        }
    }

    #[test]
    fn shared_workspace_reuses_both_slabs_across_cards_and_short_tails() {
        struct Mock(Vec<f32>);
        impl SharedHost for Mock { fn f32s(&mut self) -> &mut [f32] { &mut self.0 } }
        let mut ws = Workspace::default();
        for (slab, n) in [(&mut ws.result, 1024), (&mut ws.input, 1152)] {
            let a = slab.get_with(n, || Some(Box::new(Mock(vec![1.; n]))));
            let ptr = a.as_ptr();
            for len in [n, n / 2, n] {
                let b = slab.get_with(len, || panic!("unexpected re-allocation"));
                assert_eq!(ptr, b.as_ptr());
                assert_eq!(b.len(), len);
            }
            assert!(slab.ordinary.is_empty());
        }
    }

    #[test]
    fn decode_workspace_matches_flag_off_after_each_prefill() {
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering::SeqCst}};
        struct Mock(Vec<f32>, Arc<AtomicUsize>);
        impl SharedHost for Mock { fn f32s(&mut self) -> &mut [f32] { &mut self.0 } }
        impl Drop for Mock { fn drop(&mut self) { self.1.fetch_sub(1, SeqCst); } }
        let pins = Arc::new(AtomicUsize::new(0));
        let state = |ws: &Workspace| (
            pins.load(SeqCst), ws.is_empty(), ws.result.ordinary.capacity(), ws.input.ordinary.capacity()
        );
        let mut ws = Workspace::default();
        let off = state(&ws);
        for pinned in [true, false, true] {
            for slab in [&mut ws.result, &mut ws.input] {
                slab.get_with(1024, || pinned.then(|| {
                    pins.fetch_add(1, SeqCst);
                    Box::new(Mock(vec![0.; 1024], pins.clone())) as Box<dyn SharedHost>
                }));
            }
            assert_eq!(pins.load(SeqCst), if pinned { 2 } else { 0 });
            assert!(!ws.is_empty());
            ws.finish();
            assert_eq!(state(&ws), off);
            ws.finish();
            assert_eq!(state(&ws), off);
        }
    }

    #[test]
    fn unpinned_workspace_reuses_capacity_and_exact_prefix() {
        let be = crate::expert_cache::tests::copy_stub(|_, _| Ok(()));
        let mut slab = Slab::default();
        let a = slab.get(1024, &*be);
        a.fill(3.);
        let ptr = a.as_ptr();
        let b = slab.get(32, &*be);
        assert_eq!(b.as_ptr(), ptr);
        assert_eq!(b, &[3.; 32]);
        assert_eq!(slab.get(2048, &*be).len(), 2048);
        assert!(slab.pinned.is_none());
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(in crate::deepseek) enum Op {
        Htod { src_ptr: usize, dst_addr: u64, bytes: usize },
        GemmDense { w_ptr: u64, n: usize, x: u64, xs: usize, y: u64, ys: usize, act: i32 },
        Dtoh { src_addr: u64, dst_ptr: usize, bytes: usize },
        SyncFreed,
    }

    pub(in crate::deepseek) struct SwigluStubState {
        pub x_mem: Vec<f32>,
        pub y_mem: Vec<f32>,
        pub weights: std::collections::HashMap<u64, (usize, usize, Vec<f32>)>,
        pub ops: Vec<Op>,
        pub op_count: usize,
        pub fail_at: Option<usize>,
        pub panic_at: Option<usize>,
        pub fail_sync_freed: bool,
        pub ring: crate::cuda::RingState<usize>,
        pub ring_fail_record_at: Option<usize>,
        pub ring_fail_sync_stream: bool,
        pub rows_ready: bool,
        pub pinned: bool,
        pub live_pins: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    pub(in crate::deepseek) struct SwigluStub {
        x_base: u64,
        y_base: u64,
        st: std::sync::Arc<std::sync::Mutex<SwigluStubState>>,
    }

    impl SwigluStub {
        pub(in crate::deepseek) fn new(x_floats: usize, y_floats: usize, pinned: bool, live_pins: std::sync::Arc<std::sync::atomic::AtomicUsize>) -> (Self, std::sync::Arc<std::sync::Mutex<SwigluStubState>>) {
            let st = std::sync::Arc::new(std::sync::Mutex::new(SwigluStubState {
                x_mem: vec![0.0; x_floats],
                y_mem: vec![0.0; y_floats],
                weights: Default::default(),
                ops: vec![],
                op_count: 0,
                fail_at: None,
                panic_at: None,
                fail_sync_freed: false,
                ring: crate::cuda::RingState::new(),
                ring_fail_record_at: None,
                ring_fail_sync_stream: false,
                rows_ready: false,
                pinned,
                live_pins,
            }));
            (Self { x_base: 0x1000_0000, y_base: 0x2000_0000, st: st.clone() }, st)
        }
    }

    struct CountedPin(Vec<f32>, std::sync::Arc<std::sync::atomic::AtomicUsize>);
    impl SharedHost for CountedPin { fn f32s(&mut self) -> &mut [f32] { &mut self.0 } }
    impl Drop for CountedPin { fn drop(&mut self) { self.1.fetch_sub(1, std::sync::atomic::Ordering::SeqCst); } }

    impl Backend for SwigluStub {
        fn name(&self) -> &'static str { "stub" }
        fn device(&self) -> String { "stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(Buf::new(0x3000_0000, bytes, ())) }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            let mut s = self.st.lock().unwrap();
            s.op_count += 1;
            let op_id = s.op_count;
            let addr = dst.addr() + off as u64;
            s.ops.push(Op::Htod { src_ptr: src.as_ptr() as usize, dst_addr: addr, bytes: src.len() });
            if s.fail_at == Some(op_id) { anyhow::bail!("injected htod failure"); }
            if s.ring_fail_record_at.is_some() || s.ring.is_poisoned() {
                let fail_rec = s.ring_fail_record_at == Some(op_id);
                let fail_sync = s.ring_fail_sync_stream;
                s.ring.step(
                    1 << 20,
                    src.len().max(1),
                    |_| Ok::<(), &str>(()),
                    |_| Ok(()),
                    || if fail_rec { Err("record_event") } else { Ok(op_id) },
                    || if fail_sync { Err("sync_stream") } else { Ok(()) },
                ).map_err(|e| match e {
                    Some(m) => anyhow::anyhow!("injected ring {m} failure"),
                    None => anyhow::anyhow!("htod: upload ring has an unconfirmed async transfer"),
                })?;
            }
            assert_eq!(addr, self.x_base);
            let n = src.len() / 4;
            let floats = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), n) };
            s.x_mem[..n].copy_from_slice(floats);
            Ok(())
        }
        fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            let mut s = self.st.lock().unwrap();
            s.op_count += 1;
            let addr = src.addr() + off as u64;
            s.ops.push(Op::Dtoh { src_addr: addr, dst_ptr: dst.as_ptr() as usize, bytes: dst.len() });
            if s.fail_at == Some(s.op_count) { anyhow::bail!("injected dtoh failure"); }
            assert_eq!(addr, self.y_base);
            let n = dst.len() / 4;
            let out = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<f32>(), n) };
            out.copy_from_slice(&s.y_mem[..n]);
            Ok(())
        }
        fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn sync_freed(&self) -> anyhow::Result<()> {
            let mut s = self.st.lock().unwrap();
            s.ops.push(Op::SyncFreed);
            let side = if s.fail_sync_freed { Err("injected sync_freed failure") } else { Ok(()) };
            s.ring.check_sync(side, Ok(()), Ok(())).map_err(|e| match e {
                Some(m) => anyhow::anyhow!("{m}"),
                None => anyhow::anyhow!("CUDA upload ring poisoned after unconfirmed async transfer"),
            })
        }
        fn rows_ready(&self, _ty: crate::quant::GgmlType, _cols: usize, _n: usize) -> bool {
            self.st.lock().unwrap().rows_ready
        }
        fn alloc_shared_host(&self, n: usize) -> anyhow::Result<Option<Box<dyn SharedHost>>> {
            let s = self.st.lock().unwrap();
            if !s.pinned { return Ok(None); }
            s.live_pins.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Some(Box::new(CountedPin(vec![f32::NAN; n], s.live_pins.clone()))))
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn host_mailbox(&self, _words: usize) -> anyhow::Result<(Buf, *mut u32)> { anyhow::bail!("stub") }
        fn int8_gemm(&self, ty: crate::quant::GgmlType) -> bool { ty == crate::quant::GgmlType::Q8_0 }
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: crate::quant::GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, w: &crate::backend::GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize, act: i32) -> anyhow::Result<()> {
            let mut s = self.st.lock().unwrap();
            s.op_count += 1;
            s.ops.push(Op::GemmDense { w_ptr: w.ptr, n, x, xs, y, ys, act });
            if s.panic_at == Some(s.op_count) { drop(s); panic!("injected gemm_dense panic"); }
            if s.fail_at == Some(s.op_count) { anyhow::bail!("injected gemm_dense failure"); }
            let (rows, cols, mat) = s.weights.get(&w.ptr).expect("unknown weight").clone();
            assert_eq!((rows, cols), (w.rows, w.cols));
            let y_off = ((y - self.y_base) / 4) as usize;
            let x_off = ((x - self.x_base) / 4) as usize;
            for t in 0..n {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols { acc += mat[r * cols + c] * s.x_mem[x_off + t * xs + c]; }
                    s.y_mem[y_off + t * ys + r] = acc * w.scale;
                }
            }
            Ok(())
        }
        fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: crate::quant::GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    fn make_stub_mats<'a>(
        st: &std::sync::Arc<std::sync::Mutex<SwigluStubState>>,
        card: usize,
        nl: usize, nf: usize, out_cols: usize,
        gate_ty: crate::quant::GgmlType, up_ty: crate::quant::GgmlType,
    ) -> (Vec<crate::backend::GpuTensor>, [Mat<'a>; 3], [Vec<f32>; 3]) {
        let fill = |mut seed: u32, len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale
            }).collect()
        };
        let gw = fill(11, nf * nl, 1.8);
        let uw = fill(29, nf * nl, 1.6);
        let dw = fill(47, out_cols * nf, 1.4);
        let host = |w: &[f32]| -> &'static [u8] { Box::leak(w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().into_boxed_slice()) };
        let (gh, uh, dh) = (host(&gw), host(&uw), host(&dw));
        let mut s = st.lock().unwrap();
        s.weights.insert(0x4000_0001, (nf, nl, gw.clone()));
        s.weights.insert(0x4000_0002, (nf, nl, uw.clone()));
        s.weights.insert(0x4000_0003, (out_cols, nf, dw.clone()));
        let ts = vec![
            crate::backend::GpuTensor::new(gate_ty, nf, nl, Buf::new(0x4000_0001, 4 * nf * nl, ())),
            crate::backend::GpuTensor::new(up_ty, nf, nl, Buf::new(0x4000_0002, 4 * nf * nl, ())),
            crate::backend::GpuTensor::new(gate_ty, out_cols, nf, Buf::new(0x4000_0003, 4 * out_cols * nf, ())),
        ];
        let mats = [
            Mat { data: gh, ty: gate_ty, rows: nf, cols: nl, cpu: false, gpu: Some(dev::test_mat_id(card, 0)), scale: 1.0 },
            Mat { data: uh, ty: up_ty, rows: nf, cols: nl, cpu: false, gpu: Some(dev::test_mat_id(card, 1)), scale: 1.0 },
            Mat { data: dh, ty: gate_ty, rows: out_cols, cols: nf, cpu: false, gpu: Some(dev::test_mat_id(card, 2)), scale: 1.0 },
        ];
        (ts, mats, [gw, uw, dw])
    }

    /// Production `#639` queue quarantine: once a card is poisoned, `Dev::queues`, `Dev::ready_run`,
    /// and `Dev::rows_queued` must never schedule or submit GPU work to the quarantined card.
    #[test]
    fn queued_experts_refuse_poisoned_card_without_gpu_submissions() {
        use std::sync::{Arc, Mutex, atomic::AtomicUsize};
        use crate::quant::GgmlType;

        let (nl, nf, nt) = (16, 8, 8);
        let (be0, st0) = SwigluStub::new(1024, 1024, false, Arc::new(AtomicUsize::new(0)));
        let (be1, st1) = SwigluStub::new(1024, 1024, false, Arc::new(AtomicUsize::new(0)));
        st0.lock().unwrap().rows_ready = true;
        st1.lock().unwrap().rows_ready = true;
        let (ts0, m0, _) = make_stub_mats(&st0, 0, nl, nf, nl, GgmlType::F32, GgmlType::F32);
        let (ts1, m1, _) = make_stub_mats(&st1, 1, nl, nf, nl, GgmlType::F32, GgmlType::F32);

        let dev = Mutex::new(dev::test_dev_with_parts(vec![
            (Box::new(be0), Buf::new(0x1000_0000, 4 * 1024, ()), Buf::new(0x2000_0000, 4 * 1024, ()), ts0),
            (Box::new(be1), Buf::new(0x1000_0000, 4 * 1024, ()), Buf::new(0x2000_0000, 4 * 1024, ()), ts1),
        ]));
        let row = vec![0.25f32; nl];
        let xs = vec![row.as_slice(); nt];

        // Healthy two-card split: queues, ready_run, and rows_queued run across both cards.
        {
            let d = dev.lock().unwrap();
            assert!(d.queues(&m0[0]));
            let experts = vec![(m0, xs.clone()), (m1, xs.clone())];
            assert_eq!(d.ready_run(&experts), 2);
            let sets: [&[&[f32]]; 2] = [&xs, &xs];
            let jobs = [(m0[0], 0), (m1[0], 1)];
            let res = d.rows_queued(&sets, &jobs);
            assert!(res[0].is_some() && res[1].is_some());
            assert!(!st0.lock().unwrap().ops.is_empty());
            assert!(!st1.lock().unwrap().ops.is_empty());
        }

        // Poison card 0 and clear recorded ops.
        dev.lock().unwrap().poison_part(0, "ring poisoned on card 0".into());
        st0.lock().unwrap().ops.clear();
        st1.lock().unwrap().ops.clear();

        {
            let d = dev.lock().unwrap();
            assert!(!d.queues(&m0[0]), "queues must return false once any card is poisoned");
            assert!(!d.queues(&m1[0]), "queues must return false once any card is poisoned");
            assert_eq!(d.ready_run(&[(m0, xs.clone()), (m1, xs.clone())]), 0, "poisoned card 0 stops ready_run immediately");
            assert_eq!(d.ready_run(&[(m1, xs.clone()), (m0, xs.clone())]), 1, "ready_run must stop before poisoned card 0");
            let sets: [&[&[f32]]; 2] = [&xs, &xs];
            let jobs = [(m0[0], 0), (m1[0], 1)];
            let res = d.rows_queued(&sets, &jobs);
            assert!(res[0].is_none(), "rows_queued must decline jobs targeting poisoned card 0");
            assert!(res[1].is_some(), "healthy card 1 job may still return");
            assert!(st0.lock().unwrap().ops.is_empty(), "ZERO GPU ops may be submitted to poisoned card 0");
        }
    }
}
