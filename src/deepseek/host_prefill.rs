// Opt-in prefill only. Each parallel task owns whole tokens or contiguous slices of them.
use super::ops::Rope;
use super::mat::{Mat, dev, dev::PairFault, matvec_rows_on, matvec_rows_refused_on};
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

/// GPU `d` gets no more work: `why` is the error of this request and of later ones.
fn give_up(g: &mut dev::Dev, d: usize, why: String) -> anyhow::Error {
    g.poison_part(d, why.clone());
    anyhow::anyhow!(why)
}

/// After a refused submission: wait until GPU `d` has ended every copy. When that fails too it is given up on.
fn drain(g: &mut dev::Dev, d: usize, what: &str) -> anyhow::Result<()> {
    let Err(err) = g.parts[d].be.sync_freed() else { return Ok(()) };
    Err(give_up(g, d, format!("{what} DMA drain failed; GPU backend quarantined: {err:#}")))
}

/// What became of a chunk's shared expert (`Workspace::swiglu_add_on`).
#[derive(Debug, PartialEq)]
pub(super) enum Shared {
    /// Added to the output through the reused buffers.
    Done,
    /// Not for this path (its shape, or where its matrices are): nothing ran.
    Elsewhere,
    /// The GPU refused a step, and `matvec_rows`' ways finished the work: the down projection's rows, still to be added.
    Refused(Vec<f32>),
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

    /// Resident shared-expert SwiGLU added into `out` in two GPU round trips using the two reusable
    /// prompt slabs: slab A (`input`) carries packed `xs` up and `down` back; slab B (`result`) carries
    /// `[gate | up]` back and the in-place CPU-activated `gate` up. Preserves `swiglu_rows`'s exact
    /// activation and summation order; `out` changes only with `Shared::Done`.
    /// A matrix whose launch is refused goes row by row and the others by GEMM, as in `matvec_rows`: the two round
    /// differently, so none is launched twice and what ran is read again. The row kernels may fail with a copy under
    /// way, outside the guard: they get rows in ordinary memory of their own, never a pinned slab.
    /// `Err` when a transfer's end could not be confirmed, or a finished output not be read in two tries (slabs and
    /// device part are quarantined; the caller must not fall back to GPU work).
    pub(super) fn swiglu_add_on(&mut self, gpu: &std::sync::Mutex<dev::Dev>, gate: &Mat, up: &Mat, down: &Mat,
        xs: &[&[f32]], lim: f32, out: &mut [f32]) -> anyhow::Result<Shared> {
        if self.poisoned {
            anyhow::bail!("host prefill workspace poisoned after unconfirmed DMA completion");
        }
        let (nt, nl, nf, out_cols) = (xs.len(), gate.cols, gate.rows, down.rows);
        if nt <= 4 || nl == 0 || nf == 0 || out_cols == 0
            || out.len() != nt.checked_mul(out_cols).unwrap_or(usize::MAX) || xs.iter().any(|x| x.len() != nl)
        {
            return Ok(Shared::Elsewhere);
        }
        let Some(slab_a_len) = nt.checked_mul(nl.max(out_cols)) else { return Ok(Shared::Elsewhere); };
        let Some(slab_b_len) = nt.checked_mul(nf).and_then(|v| v.checked_mul(2)) else { return Ok(Shared::Elsewhere); };
        let d = {
            let guard = gpu.lock().unwrap();
            if guard.mat_poisoned(gate) || guard.mat_poisoned(up) || guard.mat_poisoned(down) {
                anyhow::bail!("{}", guard.poisoned_error().unwrap_or("GPU device poisoned after unconfirmed DMA completion"));
            }
            let Some(d) = guard.shared_expert_card(gate, up, down, nt) else { return Ok(Shared::Elsewhere); };
            let be = &*guard.parts[d].be;
            self.input.get(slab_a_len, be);
            self.result.get(slab_b_len, be);
            d
        };
        let x_len = nt * nl;
        {
            let dst_x = self.input.slice(x_len);
            let pack_row = |(dst, src): (&mut [f32], &&[f32])| dst.copy_from_slice(src);
            if x_len < 1 << 14 {
                dst_x.chunks_exact_mut(nl).zip(xs.iter()).for_each(pack_row);
            } else {
                dst_x.par_chunks_exact_mut(nl).zip(xs.par_iter()).for_each(pack_row);
            }
        }
        let act_len = nt * nf;
        let fault = {
            let flight = InFlight::new(self);
            let slab_a = flight.ws.input.slice(x_len);
            let slab_b = flight.ws.result.slice(slab_b_len);
            let mut g = gpu.lock().unwrap();
            let res = g.gemm_pair_with(d, gate, up, slab_a, nt, |be, b, at, n| read_into(be, b, at, n, slab_b));
            let fault = res.err();
            if let Some(fault) = fault {
                drain(&mut g, d, "shared-expert prefill")?;
                // What was launched has ended: its rows are still in the GPU's output buffer.
                let ran = match fault { PairFault::Upload | PairFault::First => 0, PairFault::Second => act_len, PairFault::Read => slab_b_len };
                if ran > 0 {
                    let p = &g.parts[d];
                    if read_into(&*p.be, &p.y, 0, ran, &mut slab_b[..ran]).is_none() {
                        return Err(give_up(&mut g, d, "shared-expert prefill output could not be read; GPU backend quarantined".into()));
                    }
                }
            }
            flight.complete();
            fault
        };
        if let Some(fault @ (PairFault::Upload | PairFault::First | PairFault::Second)) = fault {
            let own = xs.concat();
            let xs: Vec<&[f32]> = own.chunks_exact(nl).collect();
            let (rows, by_row) = (|m| matvec_rows_on(Some(gpu), m, &xs), |m| matvec_rows_refused_on(Some(gpu), m, &xs));
            let gy = match fault { PairFault::First => by_row(gate), PairFault::Second => self.result.slice(act_len).to_vec(), _ => rows(gate) };
            let uy = if fault == PairFault::Second { by_row(up) } else { rows(up) };
            let act = super::forward::activate(gy, &uy, nf, lim);
            return Ok(Shared::Refused(matvec_rows_on(Some(gpu), down, &act.chunks_exact(nf).collect::<Vec<_>>())));
        }
        {
            let (gy, uy) = self.result.slice(slab_b_len).split_at_mut(act_len);
            super::forward::activate_in_place(gy, uy, nf, lim);
        }
        let out_len = nt * out_cols;
        let refused = {
            let flight = InFlight::new(self);
            let slab_b = flight.ws.result.slice(act_len);
            let slab_a = flight.ws.input.slice(out_len);
            let mut g = gpu.lock().unwrap();
            let res = g.gemm_flat_with(d, down, slab_b, nt,
                |be, b, at, n| read_into(be, b, at, n, slab_a));
            if res.is_none() { drain(&mut g, d, "shared-expert prefill")?; }
            flight.complete();
            res.is_none()
        };
        if refused {
            let act = self.result.slice(act_len).to_vec();
            return Ok(Shared::Refused(matvec_rows_refused_on(Some(gpu), down, &act.chunks_exact(nf).collect::<Vec<_>>())));
        }
        let add_row = |(o, d): (&mut [f32], &[f32])| for (o, &d) in o.iter_mut().zip(d) { *o += d; };
        let down_out = self.input.slice(out_len);
        if out_len < 1 << 14 {
            add_row((out, down_out));
        } else {
            out.par_chunks_exact_mut(out_cols).zip(down_out.par_chunks_exact(out_cols)).for_each(add_row);
        }
        Ok(Shared::Done)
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
        /// A second failure, of a readback.
        pub fail_read_at: Option<usize>,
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
                fail_read_at: None,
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
            if [s.fail_at, s.fail_read_at].contains(&Some(s.op_count)) { anyhow::bail!("injected dtoh failure"); }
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

    fn scalar_swiglu_add(xs: &[&[f32]], ws: &[Vec<f32>; 3], nl: usize, nf: usize, out_cols: usize, lim: f32, out: &mut [f32]) {
        for (t, x) in xs.iter().enumerate() {
            let mut act_row = vec![0.0f32; nf];
            for r in 0..nf {
                let (mut g, mut u) = (0.0f32, 0.0f32);
                for c in 0..nl {
                    g += ws[0][r * nl + c] * x[c];
                    u += ws[1][r * nl + c] * x[c];
                }
                act_row[r] = super::super::forward::act(g, u, lim);
            }
            for r in 0..out_cols {
                let mut acc = 0.0f32;
                for c in 0..nf { acc += ws[2][r * nf + c] * act_row[c]; }
                out[t * out_cols + r] += acc;
            }
        }
    }

    #[test]
    fn shared_expert_workspace_matches_exact_bits_and_launch_contract() {
        use crate::quant::GgmlType;
        use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering::SeqCst}};

        let (nl, nf, out_cols) = (64, 48, 56);
        for pinned in [true, false] {
            let live_pins = Arc::new(AtomicUsize::new(0));
            let (be, st) = SwigluStub::new(300 * nl, 300 * 2 * nf, pinned, live_pins.clone());
            let (ts, [gate, up, down], ws_mat) = make_stub_mats(&st, 0, nl, nf, out_cols, GgmlType::F32, GgmlType::F32);
            let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![(
                Box::new(be),
                Buf::new(0x1000_0000, 4 * 300 * nl, ()),
                Buf::new(0x2000_0000, 4 * 300 * 2 * nf, ()),
                ts,
            )]));
            let mut ws = Workspace::default();
            let mut prev_ptrs: Option<(usize, usize)> = None;
            // Cover both < 1<<14 (nt=5, 17) and >= 1<<14 (nt=280: 280*64=17920) parallel paths, plus shrink reuse.
            for &(nt, lim) in &[(280usize, 10.0f32), (17, 0.0), (5, 10.0), (280, 0.0)] {
                let mut seed = (nt as u32).wrapping_mul(97) ^ lim.to_bits();
                let mut next = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 28.0
                };
                let mut rows_data: Vec<Vec<f32>> = (0..nt).map(|_| (0..nl).map(|_| next()).collect()).collect();
                rows_data[0][0] = -0.0;
                rows_data[0][1] = 0.0;
                rows_data[0][2] = 1e-30;
                let xs: Vec<&[f32]> = rows_data.iter().map(Vec::as_slice).collect();
                let mut ref_out: Vec<f32> = (0..nt * out_cols).map(|_| next()).collect();
                let mut got_out = ref_out.clone();
                scalar_swiglu_add(&xs, &ws_mat, nl, nf, out_cols, lim, &mut ref_out);

                st.lock().unwrap().ops.clear();
                assert_eq!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, lim, &mut got_out).unwrap(), Shared::Done);
                same(&ref_out, &got_out);

                let a_ptr = match &ws.input.pinned { Some(p) => p.as_ref() as *const dyn SharedHost as *const () as usize, None => ws.input.ordinary.as_ptr() as usize };
                let b_ptr = match &ws.result.pinned { Some(p) => p.as_ref() as *const dyn SharedHost as *const () as usize, None => ws.result.ordinary.as_ptr() as usize };
                let (a_data, b_data) = (
                    match &mut ws.input.pinned { Some(p) => p.f32s().as_ptr() as usize, None => ws.input.ordinary.as_ptr() as usize },
                    match &mut ws.result.pinned { Some(p) => p.f32s().as_ptr() as usize, None => ws.result.ordinary.as_ptr() as usize },
                );
                if let Some((pa, pb)) = prev_ptrs { assert_eq!((a_ptr, b_ptr), (pa, pb), "slabs must be reused without realloc"); }
                prev_ptrs = Some((a_ptr, b_ptr));

                let ops = st.lock().unwrap().ops.clone();
                assert_eq!(ops, vec![
                    Op::Htod { src_ptr: a_data, dst_addr: 0x1000_0000, bytes: 4 * nt * nl },
                    Op::GemmDense { w_ptr: 0x4000_0001, n: nt, x: 0x1000_0000, xs: nl, y: 0x2000_0000, ys: nf, act: 0 },
                    Op::GemmDense { w_ptr: 0x4000_0002, n: nt, x: 0x1000_0000, xs: nl, y: 0x2000_0000 + (4 * nt * nf) as u64, ys: nf, act: 0 },
                    Op::Dtoh { src_addr: 0x2000_0000, dst_ptr: b_data, bytes: 4 * 2 * nt * nf },
                    Op::Htod { src_ptr: b_data, dst_addr: 0x1000_0000, bytes: 4 * nt * nf },
                    Op::GemmDense { w_ptr: 0x4000_0003, n: nt, x: 0x1000_0000, xs: nf, y: 0x2000_0000, ys: out_cols, act: 0 },
                    Op::Dtoh { src_addr: 0x2000_0000, dst_ptr: a_data, bytes: 4 * nt * out_cols },
                ]);
            }
            assert_eq!(live_pins.load(SeqCst), if pinned { 2 } else { 0 });
            ws.finish();
            assert!(ws.is_empty());
            assert_eq!(live_pins.load(SeqCst), 0);
        }

        // SAME_X only for two matrices of one type whose GEMM quantizes its input; else the flag could change the kernel
        // (Vulkan runs BF16 and MXFP8 as `gemm_h` with act 0 alone).
        use GgmlType::*;
        for (gate_ty, up_ty, act) in [(Q8_0, Q8_0, crate::backend::SAME_X), (F32, Q5K, 0), (Q8_0, F32, 0), (F32, F32, 0), (BF16, BF16, 0), (MXFP8, MXFP8, 0)] {
            let (be, st) = SwigluStub::new(16 * nl, 16 * 2 * nf, false, Arc::new(AtomicUsize::new(0)));
            let (ts, [gate, up, down], _) = make_stub_mats(&st, 0, nl, nf, out_cols, gate_ty, up_ty);
            let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![(
                Box::new(be), Buf::new(0x1000_0000, 4 * 16 * nl, ()), Buf::new(0x2000_0000, 4 * 16 * 2 * nf, ()), ts,
            )]));
            let mut ws = Workspace::default();
            let rows = vec![vec![0.25f32; nl]; 8];
            let xs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
            let mut out = vec![1.0f32; 8 * out_cols];
            assert_eq!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).unwrap(), Shared::Done);
            let acts: Vec<i32> = st.lock().unwrap().ops.iter().filter_map(|op| match op { Op::GemmDense { act, .. } => Some(*act), _ => None }).collect();
            assert_eq!(acts, vec![0, act, 0], "{gate_ty:?} {up_ty:?}");
        }
    }

    #[test]
    fn shared_expert_workspace_drains_dma_and_preserves_out_on_every_error() {
        use crate::quant::GgmlType;
        use std::sync::{Arc, Mutex, atomic::AtomicUsize};

        let (nl, nf, out_cols, nt) = (32, 24, 32, 8);
        let live_pins = Arc::new(AtomicUsize::new(0));
        let (be, st) = SwigluStub::new(nt * nl, nt * 2 * nf, true, live_pins);
        let (ts, [gate, up, down], ws_mat) = make_stub_mats(&st, 0, nl, nf, out_cols, GgmlType::F32, GgmlType::F32);
        let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![(
            Box::new(be), Buf::new(0x1000_0000, 4 * nt * nl, ()), Buf::new(0x2000_0000, 4 * nt * 2 * nf, ()), ts,
        )]));
        // The host's copies are scaled a little, so that a matrix computed row by row shows; the stub's tensors are not.
        let [gate, up, down] = [gate, up, down].map(|m| Mat { scale: 1.0009765625, ..m });
        let mut ws = Workspace::default();
        let rows: Vec<Vec<f32>> = (0..nt).map(|t| (0..nl).map(|c| (t * nl + c) as f32 * 0.01 - 0.5).collect()).collect();
        let xs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let initial: Vec<f32> = (0..nt * out_cols).map(|i| (i as f32) * 0.125 - 3.0).collect();

        // What `matvec_rows` gives on the stub (its GEMM adds in order) and for a refused matrix (here the host's rows).
        let gemm = |i: usize, x: &[&[f32]], rows: usize| -> Vec<f32> {
            x.iter().flat_map(|x| ws_mat[i].chunks_exact(x.len()).take(rows).map(|w| { let mut s = 0.0f32; for c in 0..x.len() { s += w[c] * x[c]; } s }).collect::<Vec<_>>()).collect()
        };
        let by_row = |m: &Mat, x: &[&[f32]]| matvec_rows_refused_on(None, m, x);
        let expected = |refused: usize| -> Vec<f32> {
            let gy = if refused == 0 { by_row(&gate, &xs) } else { gemm(0, &xs, nf) };
            let uy = if refused == 1 { by_row(&up, &xs) } else { gemm(1, &xs, nf) };
            let act = super::super::forward::activate(gy, &uy, nf, 10.0);
            let act: Vec<&[f32]> = act.chunks_exact(nf).collect();
            if refused == 2 { by_row(&down, &act) } else { gemm(2, &act, out_cols) }
        };
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for i in 0..3 { assert_ne!(bits(&expected(i)), bits(&expected(3)), "row by row must round differently, matrix {i}"); }

        // Inject a failure at every one of the 7 GPU operations (put1, gate, up, dtoh1, put2, down, dtoh2). It holds for the
        // one operation only: a matrix that got a second GEMM would show.
        for step in 1..=7 {
            {
                let mut s = st.lock().unwrap();
                s.ops.clear();
                s.op_count = 0;
                s.fail_at = Some(step);
            }
            let mut out = initial.clone();
            // Upload: nothing had run, so all three by GEMM. Read of both outputs: read again, nothing launched again.
            let want = expected([3, 0, 1, 3, 2, 2, 2][step - 1]);
            match ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).unwrap() {
                Shared::Refused(d) => { assert_ne!(step, 4); same(&want, &d); same(&initial, &out); }
                Shared::Done => { assert_eq!(step, 4); same(&initial.iter().zip(&want).map(|(a, b)| a + b).collect::<Vec<_>>(), &out); }
                Shared::Elsewhere => panic!("step {step}"),
            }
            let launches = |ptr: u64| st.lock().unwrap().ops.iter().filter(|op| matches!(op, Op::GemmDense { w_ptr, .. } if *w_ptr == ptr)).count();
            assert_eq!([0x4000_0001, 0x4000_0002, 0x4000_0003].map(launches), [[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 1]][step - 1], "step {step}: no second launch");
            let drains = st.lock().unwrap().ops.iter().filter(|op| **op == Op::SyncFreed).count();
            assert_eq!(drains, 1, "step {step} must drain DMA once");
            assert!(!dev_mutex.lock().unwrap().is_poisoned(0), "confirmed drain must not poison card");
        }
        // Subsequent healthy call succeeds and matches exact reference.
        {
            let mut s = st.lock().unwrap();
            s.ops.clear();
            s.op_count = 0;
            s.fail_at = None;
        }
        let mut ref_out = initial.clone();
        let mut got_out = initial;
        scalar_swiglu_add(&xs, &ws_mat, nl, nf, out_cols, 10.0, &mut ref_out);
        assert_eq!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut got_out).unwrap(), Shared::Done);
        same(&ref_out, &got_out);
        ws.finish();
    }

    /// A finished output that can't be read a second time either: the GPU is given up on, with both slabs kept.
    #[test]
    fn shared_expert_workspace_gives_up_when_a_finished_output_cannot_be_read() {
        use crate::quant::GgmlType::F32;
        use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering::SeqCst}};
        let (nl, nf, out_cols, nt) = (32, 24, 32, 8);
        // The up launch refused, then the gate's read; the read of both, then its second try.
        for (first, second) in [(3, 4), (4, 5)] {
            let live_pins = Arc::new(AtomicUsize::new(0));
            let (be, st) = SwigluStub::new(nt * nl, nt * 2 * nf, true, live_pins.clone());
            let (ts, [gate, up, down], _) = make_stub_mats(&st, 0, nl, nf, out_cols, F32, F32);
            let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![(
                Box::new(be), Buf::new(0x1000_0000, 4 * nt * nl, ()), Buf::new(0x2000_0000, 4 * nt * 2 * nf, ()), ts,
            )]));
            { let mut s = st.lock().unwrap(); (s.fail_at, s.fail_read_at) = (Some(first), Some(second)); }
            let mut ws = Workspace::default();
            let rows = vec![vec![0.5f32; nl]; nt];
            let xs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
            let mut out = vec![1.5f32; nt * out_cols];
            assert!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).unwrap_err().to_string().contains("could not be read"));
            assert!(out.iter().all(|&v| v == 1.5) && ws.poisoned && dev_mutex.lock().unwrap().is_poisoned(0));
            let ops = st.lock().unwrap().ops.len();
            assert!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).is_err());
            assert_eq!((st.lock().unwrap().ops.len(), live_pins.load(SeqCst)), (ops, 2));
        }
    }

    #[test]
    fn shared_expert_workspace_quarantines_slabs_when_dma_fence_fails() {
        use crate::quant::GgmlType;
        use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering::SeqCst}};

        let (nl, nf, out_cols, nt) = (32, 24, 32, 8);
        let rows: Vec<Vec<f32>> = (0..nt).map(|t| (0..nl).map(|c| (t * nl + c) as f32 * 0.01 - 0.5).collect()).collect();
        let xs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let initial: Vec<f32> = (0..nt * out_cols).map(|i| (i as f32) * 0.125 - 3.0).collect();

        // Test failure + failed sync_freed across all 7 GPU operations in both gate/up and down phases,
        // for both pinned SharedHost and ordinary backing.
        for pinned in [true, false] {
            for step in 1..=7 {
                let live_pins = Arc::new(AtomicUsize::new(0));
                let (be, st) = SwigluStub::new(nt * nl, nt * 2 * nf, pinned, live_pins.clone());
                let (ts, [gate, up, down], _) = make_stub_mats(&st, 0, nl, nf, out_cols, GgmlType::F32, GgmlType::F32);
                let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![(
                    Box::new(be), Buf::new(0x1000_0000, 4 * nt * nl, ()), Buf::new(0x2000_0000, 4 * nt * 2 * nf, ()), ts,
                )]));
                {
                    let mut s = st.lock().unwrap();
                    s.fail_at = Some(step);
                    s.fail_sync_freed = true;
                }
                let mut ws = Workspace::default();
                let mut out = initial.clone();
                assert!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).is_err(), "pinned={pinned} step={step}");
                same(&initial, &out);
                assert!(ws.poisoned && ws.is_empty());
                assert!(dev_mutex.lock().unwrap().is_poisoned(0), "failed fence must poison device part");
                assert_eq!(st.lock().unwrap().ops.iter().filter(|op| **op == Op::SyncFreed).count(), 1);
                let want_pins = if pinned { 2 } else { 0 };
                assert_eq!(live_pins.load(SeqCst), want_pins, "unresolved slabs must stay pinned/allocated");

                // finish() must NOT clear quarantine or free unresolved slabs.
                ws.finish();
                assert!(ws.poisoned && ws.is_empty());
                assert_eq!(live_pins.load(SeqCst), want_pins);

                // Subsequent healthy calls on a poisoned workspace must fail closed without GPU ops.
                {
                    let mut s = st.lock().unwrap();
                    s.ops.clear();
                    s.op_count = 0;
                    s.fail_at = None;
                    s.fail_sync_freed = false;
                }
                assert!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).is_err());
                same(&initial, &out);
                assert!(st.lock().unwrap().ops.is_empty(), "poisoned workspace must not submit GPU work");
                // A fresh workspace on the same poisoned device part must also fail closed without GPU ops.
                let mut ws2 = Workspace::default();
                assert!(ws2.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).is_err());
                assert!(st.lock().unwrap().ops.is_empty(), "poisoned device part must not accept GPU work");
                assert_eq!(live_pins.load(SeqCst), want_pins);

                // Dropping the workspace must STILL keep quarantined buffers alive.
                drop(ws);
                assert_eq!(live_pins.load(SeqCst), want_pins);
            }
        }
    }

    #[test]
    fn shared_expert_workspace_quarantines_slabs_on_backend_panic() {
        use crate::quant::GgmlType;
        use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering::SeqCst}};

        let (nl, nf, out_cols, nt) = (32, 24, 32, 8);
        let rows: Vec<Vec<f32>> = (0..nt).map(|t| (0..nl).map(|c| (t * nl + c) as f32 * 0.01).collect()).collect();
        let xs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let initial: Vec<f32> = (0..nt * out_cols).map(|i| (i as f32) * 0.5 - 1.0).collect();

        for panic_step in [2usize, 6] {
            let live_pins = Arc::new(AtomicUsize::new(0));
            let (be, st) = SwigluStub::new(nt * nl, nt * 2 * nf, true, live_pins.clone());
            let (ts, [gate, up, down], _) = make_stub_mats(&st, 0, nl, nf, out_cols, GgmlType::F32, GgmlType::F32);
            let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![(
                Box::new(be), Buf::new(0x1000_0000, 4 * nt * nl, ()), Buf::new(0x2000_0000, 4 * nt * 2 * nf, ()), ts,
            )]));
            st.lock().unwrap().panic_at = Some(panic_step);
            let mut ws = Workspace::default();
            let mut out = initial.clone();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out)
            }));
            assert!(res.is_err(), "expected injected panic at step {panic_step}");
            same(&initial, &out);
            assert!(ws.poisoned && ws.is_empty());
            assert_eq!(live_pins.load(SeqCst), 2, "InFlight drop must quarantine slabs during unwind");
            drop(ws);
            assert_eq!(live_pins.load(SeqCst), 2);
        }
    }

    #[test]
    fn shared_expert_workspace_rejects_ineligible_shapes_cards_and_tails() {
        use crate::quant::GgmlType;
        use std::sync::{Arc, Mutex, atomic::AtomicUsize};

        let (nl, nf, out_cols) = (32, 24, 32);
        let live_pins = Arc::new(AtomicUsize::new(0));
        let (be0, st0) = SwigluStub::new(8 * nl, 8 * 2 * nf, true, live_pins.clone());
        let (be1, _st1) = SwigluStub::new(8 * nl, 8 * 2 * nf, true, live_pins.clone());
        let (ts0, [gate, up, down], _) = make_stub_mats(&st0, 0, nl, nf, out_cols, GgmlType::F32, GgmlType::F32);
        let ts1 = vec![crate::backend::GpuTensor::new(GgmlType::F32, nf, nl, Buf::new(0x5000_0001, 4 * nf * nl, ()))];
        let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![
            (Box::new(be0), Buf::new(0x1000_0000, 4 * 8 * nl, ()), Buf::new(0x2000_0000, 4 * 8 * 2 * nf, ()), ts0),
            (Box::new(be1), Buf::new(0x1000_0000, 4 * 8 * nl, ()), Buf::new(0x2000_0000, 4 * 8 * 2 * nf, ()), ts1),
        ]));
        let mut ws = Workspace::default();
        let mut check_none = |g: &Mat, u: &Mat, d: &Mat, nt: usize, out_len: usize| {
            let rows = vec![vec![1.0f32; nl]; nt];
            let xs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
            let orig = vec![7.25f32; out_len];
            let mut out = orig.clone();
            assert_eq!(ws.swiglu_add_on(&dev_mutex, g, u, d, &xs, 10.0, &mut out).unwrap(), Shared::Elsewhere);
            same(&orig, &out);
            assert!(ws.is_empty(), "rejected calls must not allocate slabs");
            assert!(st0.lock().unwrap().ops.is_empty(), "rejected calls must not issue GPU ops");
        };

        // Short tails (nt <= 4) stay on gemvn.
        for nt in 0..=4 { check_none(&gate, &up, &down, nt, nt * out_cols); }
        // Staged matrix on any side.
        fn staged(mut m: Mat<'_>) -> Mat<'_> { m.gpu = Some(dev::STAGED); m }
        check_none(&staged(gate), &up, &down, 8, 8 * out_cols);
        check_none(&gate, &staged(up), &down, 8, 8 * out_cols);
        check_none(&gate, &up, &staged(down), 8, 8 * out_cols);
        // Packed by column on any side.
        let by_column = |mut m: Mat<'static>| { m.ty = GgmlType::MXFP4Cols; m };
        check_none(&by_column(gate), &up, &down, 8, 8 * out_cols);
        check_none(&gate, &by_column(up), &down, 8, 8 * out_cols);
        check_none(&gate, &up, &by_column(down), 8, 8 * out_cols);
        // Split across cards or CPU-only.
        let mut other_card = up; other_card.gpu = Some(dev::test_mat_id(1, 0));
        check_none(&gate, &other_card, &down, 8, 8 * out_cols);
        let mut cpu_only = down; cpu_only.gpu = None;
        check_none(&gate, &up, &cpu_only, 8, 8 * out_cols);
        // Geometry mismatch and output length mismatch.
        let mut bad_up = up; bad_up.rows = nf + 1;
        check_none(&gate, &bad_up, &down, 8, 8 * out_cols);
        check_none(&gate, &up, &down, 8, 8 * out_cols - 1);
        // Scratch overflow (cap is 8 rows, ask for 9).
        check_none(&gate, &up, &down, 9, 9 * out_cols);
        assert_eq!(live_pins.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn shared_expert_workspace_releases_device_lock_during_host_work() {
        use crate::quant::GgmlType;
        use std::sync::{Arc, Mutex, atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst}};

        let (nl, nf, out_cols, nt) = (128, 64, 128, 256);
        let live_pins = Arc::new(AtomicUsize::new(0));
        let (be, st) = SwigluStub::new(nt * nl, nt * 2 * nf, false, live_pins);
        let (ts, [gate, up, down], _) = make_stub_mats(&st, 0, nl, nf, out_cols, GgmlType::F32, GgmlType::F32);
        let dev_mutex = Arc::new(Mutex::new(dev::test_dev_with_parts(vec![(
            Box::new(be), Buf::new(0x1000_0000, 4 * nt * nl, ()), Buf::new(0x2000_0000, 4 * nt * 2 * nf, ()), ts,
        )])));
        let stop = Arc::new(AtomicBool::new(false));
        let acquires = Arc::new(AtomicUsize::new(0));
        let (dm2, stop2, acq2) = (dev_mutex.clone(), stop.clone(), acquires.clone());
        let peer = std::thread::spawn(move || {
            while !stop2.load(SeqCst) {
                let _g = dm2.lock().unwrap();
                acq2.fetch_add(1, SeqCst);
                std::thread::yield_now();
            }
        });
        let mut ws = Workspace::default();
        let rows = vec![vec![0.1f32; nl]; nt];
        let xs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.5f32; nt * out_cols];
        for _ in 0..8 {
            assert_eq!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, 10.0, &mut out).unwrap(), Shared::Done);
        }
        stop.store(true, SeqCst);
        peer.join().unwrap();
        assert!(acquires.load(SeqCst) > 0);
        ws.finish();
    }

    /// Direct CUDA qualification test: real Q5_K / Q6_K / F32 matrices at 1214 shared-expert geometry
    /// (5120 -> 2304 -> 5120) comparing Workspace::swiglu_add bit-for-bit against 3-trip rows + activate
    /// across nonzero routed accumulators, multiple repetitions with distinct inputs, short tails, and finish().
    #[test]
    #[ignore = "requires CUDA GPU 0"]
    fn cuda_shared_expert_workspace_matches_swiglu_rows_bits() {
        use crate::quant::GgmlType;
        use std::sync::Mutex;

        let (nl, nf) = (5120usize, 2304usize);
        let make_quant_bytes = |ty: GgmlType, rows: usize, cols: usize, mut seed: u64| -> Vec<u8> {
            let bytes = rows * ty.row_bytes(cols as u64);
            let mut raw = vec![0u8; bytes];
            for c in raw.chunks_exact_mut(8) {
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                c.copy_from_slice(&seed.to_le_bytes());
            }
            match ty {
                GgmlType::Q5K => {
                    for (bi, blk) in raw.chunks_exact_mut(176).enumerate() {
                        let d_bits: u16 = 0x2000 | ((bi as u16) & 0x03ff);
                        let m_bits: u16 = 0x1c00 | (((bi * 3) as u16) & 0x03ff);
                        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                        blk[2..4].copy_from_slice(&m_bits.to_le_bytes());
                    }
                }
                GgmlType::Q6K => {
                    for (bi, blk) in raw.chunks_exact_mut(210).enumerate() {
                        let d_bits: u16 = 0x2000 | ((bi as u16) & 0x03ff);
                        blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
            raw
        };

        for ty in [GgmlType::Q5K, GgmlType::Q6K] {
            let be_gpu = crate::cuda::Gpu::new(0).expect("open CUDA GPU 0");
            let x_buf = be_gpu.alloc(4 * dev::SCRATCH).expect("alloc x scratch");
            let y_buf = be_gpu.alloc(4 * dev::SCRATCH).expect("alloc y scratch");
            let g_raw = make_quant_bytes(ty, nf, nl, 0x1111_2222_3333_4444 ^ ty as u64);
            let u_raw = make_quant_bytes(ty, nf, nl, 0x5555_6666_7777_8888 ^ ty as u64);
            let d_raw = make_quant_bytes(ty, nl, nf, 0x9999_aaaa_bbbb_cccc ^ ty as u64);
            let upload = |raw: &[u8], rows: usize, cols: usize| {
                let b = be_gpu.alloc(raw.len()).expect("alloc weight");
                be_gpu.htod(raw, &b, 0).expect("htod weight");
                crate::backend::GpuTensor::new(ty, rows, cols, b)
            };
            let ts = vec![upload(&g_raw, nf, nl), upload(&u_raw, nf, nl), upload(&d_raw, nl, nf)];
            let dev_mutex = Mutex::new(dev::test_dev_with_parts(vec![(Box::new(be_gpu), x_buf, y_buf, ts)]));
            let gate = Mat { data: &g_raw, ty, rows: nf, cols: nl, cpu: false, gpu: Some(dev::test_mat_id(0, 0)), scale: 1.0 };
            let up = Mat { data: &u_raw, ty, rows: nf, cols: nl, cpu: false, gpu: Some(dev::test_mat_id(0, 1)), scale: 1.0 };
            let down = Mat { data: &d_raw, ty, rows: nl, cols: nf, cpu: false, gpu: Some(dev::test_mat_id(0, 2)), scale: 1.0 };

            let mut ws = Workspace::default();
            let mut pin_ptrs: Option<(usize, usize)> = None;
            for &(rep, nt, lim) in &[(0u64, 512usize, 10.0f32), (1, 100, 10.0), (2, 5, 0.0), (3, 512, 0.0)] {
                let mut seed = 0xfeed_face_0000_0001u64 ^ (rep << 16) ^ (nt as u64) ^ (ty as u64);
                let mut next = || {
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                    (((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 4.0
                };
                let rows_data: Vec<Vec<f32>> = (0..nt).map(|_| (0..nl).map(|_| next()).collect()).collect();
                let xs: Vec<&[f32]> = rows_data.iter().map(Vec::as_slice).collect();
                let mut ref_out: Vec<f32> = (0..nt * nl).map(|_| next()).collect();
                let mut got_out = ref_out.clone();

                // Reference: exact 3-trip rows + CPU activate + scalar add.
                let ref_d = {
                    let g = dev_mutex.lock().unwrap();
                    let mut gy = g.rows(&gate, &xs).expect("ref gate");
                    let uy = g.rows(&up, &xs).expect("ref up");
                    super::super::forward::activate_in_place(&mut gy, &uy, nf, lim);
                    let act_rows: Vec<&[f32]> = gy.chunks_exact(nf).collect();
                    g.rows(&down, &act_rows).expect("ref down")
                };
                for (o, d) in ref_out.iter_mut().zip(&ref_d) { *o += d; }

                assert_eq!(ws.swiglu_add_on(&dev_mutex, &gate, &up, &down, &xs, lim, &mut got_out).unwrap(), Shared::Done);
                same(&ref_out, &got_out);
                assert!(ws.input.pinned.is_some() && ws.result.pinned.is_some(), "CUDA must allocate pinned SharedHost");
                let cur = (ws.input.pinned.as_mut().unwrap().f32s().as_ptr() as usize, ws.result.pinned.as_mut().unwrap().f32s().as_ptr() as usize);
                if let Some(prev) = pin_ptrs { assert_eq!(cur, prev, "pinned slabs must be reused across 512 -> 100 -> 5 -> 512"); }
                pin_ptrs = Some(cur);
            }
            ws.finish();
            assert!(ws.is_empty());
        }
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
