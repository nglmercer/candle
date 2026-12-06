//! Single-dispatch Vulkan fast paths for three composite operations. Each
//! method returns `Ok(None)` when its preconditions do not hold (other device,
//! dtype, layout or size), and the caller then uses the general composition.
#[cfg(feature = "vulkan")]
use crate::op::BackpropOp;
#[cfg(feature = "vulkan")]
use crate::storage::Storage;
#[cfg(feature = "vulkan")]
use crate::tensor::from_storage;
#[cfg(feature = "vulkan")]
use crate::{DType, Device, Result, Tensor};
#[cfg(not(feature = "vulkan"))]
use crate::{Result, Tensor};

#[cfg(feature = "vulkan")]
impl Tensor {
    /// Depthwise conv1d (groups == channels, stride 1) of f32 `(b, c, l)` input with
    /// `(c, 1, k)` weights. `None` when the fast path does not apply.
    pub fn depthwise_conv1d_fused(&self, kernel: &Tensor, padding: usize, dilation: usize) -> Result<Option<Tensor>> {
        if !matches!(self.device(), Device::Vulkan(_)) || self.dtype() != DType::F32 || kernel.dtype() != DType::F32 {
            return Ok(None);
        }
        if !self.is_contiguous() || !kernel.is_contiguous() {
            return Ok(None);
        }
        let (b, c, l_in) = self.dims3()?;
        let (kc, kone, k) = kernel.dims3()?;
        if kc != c || kone != 1 || k == 0 {
            return Ok(None);
        }
        let span = dilation * (k - 1) + 1;
        if l_in + 2 * padding < span {
            return Ok(None);
        }
        let l_out = l_in + 2 * padding - span + 1;
        let storage = {
            let x = self.storage();
            let w = kernel.storage();
            match (&*x, &*w) {
                (Storage::Vulkan(x), Storage::Vulkan(w)) => {
                    x.depthwise_conv1d_f32(self.layout(), w, kernel.layout(), l_out, padding, dilation)?
                }
                _ => return Ok(None),
            }
        };
        Ok(Some(from_storage(Storage::Vulkan(storage), (b, c, l_out), BackpropOp::none(), false)))
    }

    /// Zero-pad a contiguous f32 tensor of at most four dims, with `left` and `right`
    /// padding per dim. `None` when the fast path does not apply.
    pub fn pad_constant_fused(&self, left: &[usize], right: &[usize]) -> Result<Option<Tensor>> {
        let rank = self.rank();
        if rank == 0 || rank > 4 || left.len() != rank || right.len() != rank {
            return Ok(None);
        }
        if !matches!(self.device(), Device::Vulkan(_)) || self.dtype() != DType::F32 || !self.is_contiguous() {
            return Ok(None);
        }
        let dims = self.dims().to_vec();
        // Left-pad the shape to four dims with size-1 dims so the kernel always sees four.
        let pad4 = |v: &[usize], fill: usize| -> [usize; 4] {
            let mut out = [fill; 4];
            let off = 4 - rank;
            for (i, x) in v.iter().enumerate() {
                out[off + i] = *x;
            }
            out
        };
        let in4 = pad4(&dims, 1);
        let left4 = pad4(left, 0);
        let mut out4 = [1usize; 4];
        for i in 0..4 {
            out4[i] = in4[i] + left4[i] + pad4(right, 0)[i];
        }
        let out_dims: Vec<usize> = out4[4 - rank..].to_vec();
        let storage = {
            let x = self.storage();
            match &*x {
                Storage::Vulkan(x) => x.pad_constant_f32(self.layout(), out4, in4, left4)?,
                _ => return Ok(None),
            }
        };
        Ok(Some(from_storage(Storage::Vulkan(storage), out_dims, BackpropOp::none(), false)))
    }

    /// bf16 RMSNorm over the last dim with an `(n,)` weight, as one dispatch. `None` when
    /// the fast path does not apply.
    pub fn rms_norm_fused(&self, alpha: &Tensor, eps: f64) -> Result<Option<Tensor>> {
        if !matches!(self.device(), Device::Vulkan(_)) || self.dtype() != DType::BF16 || alpha.dtype() != DType::BF16 {
            return Ok(None);
        }
        if self.rank() < 2 || !self.is_contiguous() || !alpha.is_contiguous() || alpha.rank() != 1 {
            return Ok(None);
        }
        let n = self.dim(self.rank() - 1)?;
        if alpha.dim(0)? != n || n == 0 {
            return Ok(None);
        }
        let dims = self.dims().to_vec();
        let storage = {
            let x = self.storage();
            let a = alpha.storage();
            match (&*x, &*a) {
                (Storage::Vulkan(x), Storage::Vulkan(a)) => x.rms_norm_bf16(self.layout(), a, alpha.layout(), eps)?,
                _ => return Ok(None),
            }
        };
        Ok(Some(from_storage(Storage::Vulkan(storage), dims, BackpropOp::none(), false)))
    }

    /// `(self + h, RMSNorm(self + h) * alpha)` for contiguous bf16 `self`, `h` of shape `(..., n)`
    /// and bf16 `alpha` `(n,)`, as one dispatch. `None` when the fast path does not apply.
    pub fn add_rms_norm_fused(&self, h: &Tensor, alpha: &Tensor, eps: f64) -> Result<Option<(Tensor, Tensor)>> {
        if !matches!(self.device(), Device::Vulkan(_))
            || self.dtype() != DType::BF16
            || h.dtype() != DType::BF16
            || alpha.dtype() != DType::BF16
        {
            return Ok(None);
        }
        if self.rank() < 2 || self.dims() != h.dims() || !self.is_contiguous() || !h.is_contiguous() || !alpha.is_contiguous() {
            return Ok(None);
        }
        let n = self.dim(self.rank() - 1)?;
        if alpha.rank() != 1 || alpha.dim(0)? != n || n == 0 {
            return Ok(None);
        }
        let dims = self.dims().to_vec();
        let (res, norm) = {
            let x = self.storage();
            let y = h.storage();
            let a = alpha.storage();
            match (&*x, &*y, &*a) {
                (Storage::Vulkan(x), Storage::Vulkan(y), Storage::Vulkan(a)) => {
                    x.add_rms_norm_bf16(self.layout(), y, h.layout(), a, alpha.layout(), eps)?
                }
                _ => return Ok(None),
            }
        };
        Ok(Some((
            from_storage(Storage::Vulkan(res), dims.clone(), BackpropOp::none(), false),
            from_storage(Storage::Vulkan(norm), dims, BackpropOp::none(), false),
        )))
    }

    /// One row: `(silu(self[:h]) * self[h:]) @ W^T` for a contiguous bf16 `self` of `2h` elements and
    /// `w (n, h)`, as one dispatch. `None` when the fast path does not apply.
    pub fn gated_linear_fused(&self, w: &Tensor) -> Result<Option<Tensor>> {
        if !matches!(self.device(), Device::Vulkan(_)) || self.dtype() != DType::BF16 || w.dtype() != DType::BF16 {
            return Ok(None);
        }
        let two_h = self.elem_count();
        if two_h == 0 || two_h % 2 != 0 || w.rank() != 2 || w.dim(1)? != two_h / 2 || !self.is_contiguous() || !w.is_contiguous() {
            return Ok(None);
        }
        let n = w.dim(0)?;
        let mut out_dims = self.dims().to_vec();
        *out_dims.last_mut().expect("rank >= 1 since elements > 0") = n;
        let out = {
            let y = self.storage();
            let wm = w.storage();
            match (&*y, &*wm) {
                (Storage::Vulkan(y), Storage::Vulkan(wm)) => y.gated_gemv_bf16(self.layout(), wm, w.layout(), n, two_h / 2)?,
                _ => return Ok(None),
            }
        };
        Ok(Some(from_storage(Storage::Vulkan(out), out_dims, BackpropOp::none(), false)))
    }

    /// Gated activation over a contiguous bf16 projection `self` of shape `(..., 2h)`:
    /// `silu(self[..., :h]) * self[..., h:]`, shape `(..., h)`, as one dispatch. `None` when
    /// the fast path does not apply.
    pub fn silu_gate_fused(&self, h: usize) -> Result<Option<Tensor>> {
        if !matches!(self.device(), Device::Vulkan(_)) || self.dtype() != DType::BF16 || !self.is_contiguous() {
            return Ok(None);
        }
        let mut dims = self.dims().to_vec();
        match dims.last() {
            Some(&last) if last == 2 * h && h > 0 => {}
            _ => return Ok(None),
        }
        let storage = {
            let y = self.storage();
            match &*y {
                Storage::Vulkan(y) => y.silu_gate_bf16(self.layout(), h)?,
                _ => return Ok(None),
            }
        };
        *dims.last_mut().expect("checked non-empty above") = h;
        Ok(Some(from_storage(Storage::Vulkan(storage), dims, BackpropOp::none(), false)))
    }

    /// Single-token rotary embedding + KV append for the packed bf16 row `self` `(1, 1, 3 * heads * d)`
    /// `[q | k | v]`: the rotated k and raw v are written at row `row` of the preallocated bf16
    /// caches `dst_k`/`dst_v` `(1, heads, max_len, d)` in place, and the rotated q `(1, heads, 1, d)` is
    /// returned. `cos`/`sin` are the `(max_pos, d / 2)` tables; row `pos` is used. `None` when the fast
    /// path does not apply (nothing is written then).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv_append_fused(
        &self,
        cos: &Tensor,
        sin: &Tensor,
        pos: usize,
        heads: usize,
        head_dim: usize,
        dst_k: &Tensor,
        dst_v: &Tensor,
        row: usize,
        rotate: bool,
    ) -> Result<Option<Tensor>> {
        if !matches!(self.device(), Device::Vulkan(_))
            || [self.dtype(), cos.dtype(), sin.dtype(), dst_k.dtype(), dst_v.dtype()].iter().any(|dt| *dt != DType::BF16)
        {
            return Ok(None);
        }
        if head_dim < 2 || head_dim % 2 != 0 || self.elem_count() != 3 * heads * head_dim || !self.is_contiguous() {
            return Ok(None);
        }
        // Without rotation the tables are bound but never read, so their shape does not matter.
        if rotate
            && (cos.rank() != 2
                || cos.dims() != sin.dims()
                || cos.dim(1)? != head_dim / 2
                || pos >= cos.dim(0)?
                || !cos.is_contiguous()
                || !sin.is_contiguous())
        {
            return Ok(None);
        }
        if !cos.is_contiguous() || !sin.is_contiguous() {
            return Ok(None);
        }
        let (db, dh, max_len, dd) = match dst_k.dims4() {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if db != 1 || dh != heads || dd != head_dim || row >= max_len || dst_v.dims() != dst_k.dims() {
            return Ok(None);
        }
        let (ks, vs) = (dst_k.stride(), dst_v.stride());
        if ks != vs || ks.len() != 4 || ks[1] != max_len * head_dim || ks[2] != head_dim || ks[3] != 1 {
            return Ok(None);
        }
        let out = {
            let x = self.storage();
            let c = cos.storage();
            let s = sin.storage();
            let kx = dst_k.storage();
            let vx = dst_v.storage();
            match (&*x, &*c, &*s, &*kx, &*vx) {
                (Storage::Vulkan(x), Storage::Vulkan(c), Storage::Vulkan(s), Storage::Vulkan(kx), Storage::Vulkan(vx)) => x
                    .rope_kv_append_bf16(
                        self.layout(),
                        c,
                        cos.layout(),
                        s,
                        sin.layout(),
                        kx,
                        dst_k.layout(),
                        vx,
                        dst_v.layout(),
                        heads,
                        head_dim,
                        pos,
                        max_len,
                        row,
                        rotate,
                    )?,
                _ => return Ok(None),
            }
        };
        Ok(Some(from_storage(Storage::Vulkan(out), (1, heads, 1, head_dim), BackpropOp::none(), false)))
    }

    /// Appends the one-token bf16 rows `self` and `v`, each `(1, heads, 1, d)`, at row `row` of the
    /// preallocated bf16 `(1, heads, max_len, d)` caches `dst_k`/`dst_v`, in place, as one dispatch.
    /// Returns `false` (and writes nothing) when the fast path does not apply.
    pub fn kv_append_fused(&self, v: &Tensor, dst_k: &Tensor, dst_v: &Tensor, row: usize) -> Result<bool> {
        if !matches!(self.device(), Device::Vulkan(_))
            || self.dtype() != DType::BF16
            || v.dtype() != DType::BF16
            || dst_k.dtype() != DType::BF16
            || dst_v.dtype() != DType::BF16
        {
            return Ok(false);
        }
        let (b, heads, q_len, d) = self.dims4()?;
        if b != 1 || q_len != 1 || v.dims() != self.dims() || !self.is_contiguous() || !v.is_contiguous() {
            return Ok(false);
        }
        let (db, dh, max_len, dd) = dst_k.dims4()?;
        if db != 1 || dh != heads || dd != d || row >= max_len || dst_v.dims() != dst_k.dims() {
            return Ok(false);
        }
        let (dk_stride, dv_stride) = (dst_k.stride(), dst_v.stride());
        if dk_stride != dv_stride || dk_stride.len() != 4 || dk_stride[1] != max_len * d || dk_stride[2] != d || dk_stride[3] != 1 {
            return Ok(false);
        }
        {
            let x = self.storage();
            let vx = v.storage();
            let kx = dst_k.storage();
            let vdx = dst_v.storage();
            match (&*x, &*vx, &*kx, &*vdx) {
                (Storage::Vulkan(x), Storage::Vulkan(vx), Storage::Vulkan(kx), Storage::Vulkan(vdx)) => x.kv_append_bf16(
                    self.layout(),
                    vx,
                    v.layout(),
                    kx,
                    dst_k.layout(),
                    vdx,
                    dst_v.layout(),
                    heads,
                    d,
                    max_len,
                    row,
                )?,
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Single-query attention for bf16 Vulkan tensors: `self` is `(1, heads, 1, d)`, `k` and
    /// `v` are `(1, heads, kv, d)`. `None` when the fast path does not apply.
    pub fn decode_attention_fused(&self, k: &Tensor, v: &Tensor, scale: f32) -> Result<Option<Tensor>> {
        if !matches!(self.device(), Device::Vulkan(_)) || self.dtype() != DType::BF16 {
            return Ok(None);
        }
        let (b, h, q_len, d) = self.dims4()?;
        if b != 1 || q_len != 1 || k.dims().len() != 4 || k.dims() != v.dims() {
            return Ok(None);
        }
        let (kb, kh, kv, kd) = k.dims4()?;
        if kb != 1 || kh != h || kd != d || kv == 0 || kv > 1024 || d > 128 {
            return Ok(None);
        }
        // K/V rows are contiguous; the head stride may exceed kv * d (a cache view).
        let (k_stride, v_stride) = (k.stride(), v.stride());
        if !self.is_contiguous()
            || k_stride != v_stride
            || k_stride.len() != 4
            || k_stride[2] != d
            || k_stride[3] != 1
            || k_stride[1] < kv * d
            || k.dtype() != DType::BF16
            || v.dtype() != DType::BF16
        {
            return Ok(None);
        }
        let kv_stride = k_stride[1];
        let storage = {
            let q = self.storage();
            let ks = k.storage();
            let vs = v.storage();
            match (&*q, &*ks, &*vs) {
                (Storage::Vulkan(q), Storage::Vulkan(ks), Storage::Vulkan(vs)) => q.decode_attention_bf16(
                    self.layout(),
                    ks,
                    k.layout(),
                    vs,
                    v.layout(),
                    h,
                    kv,
                    d,
                    kv_stride,
                    scale,
                )?,
                _ => return Ok(None),
            }
        };
        Ok(Some(from_storage(Storage::Vulkan(storage), (1, h, 1, d), BackpropOp::none(), false)))
    }
}

// Without the Vulkan backend there is no device to fast-path: every method declines.
#[cfg(not(feature = "vulkan"))]
impl Tensor {
    pub fn depthwise_conv1d_fused(&self, _kernel: &Tensor, _padding: usize, _dilation: usize) -> Result<Option<Tensor>> {
        Ok(None)
    }

    pub fn pad_constant_fused(&self, _left: &[usize], _right: &[usize]) -> Result<Option<Tensor>> {
        Ok(None)
    }

    pub fn decode_attention_fused(&self, _k: &Tensor, _v: &Tensor, _scale: f32) -> Result<Option<Tensor>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_kv_append_fused(
        &self,
        _cos: &Tensor,
        _sin: &Tensor,
        _pos: usize,
        _heads: usize,
        _head_dim: usize,
        _dst_k: &Tensor,
        _dst_v: &Tensor,
        _row: usize,
        _rotate: bool,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    pub fn kv_append_fused(&self, _v: &Tensor, _dst_k: &Tensor, _dst_v: &Tensor, _row: usize) -> Result<bool> {
        Ok(false)
    }

    pub fn rms_norm_fused(&self, _alpha: &Tensor, _eps: f64) -> Result<Option<Tensor>> {
        Ok(None)
    }

    pub fn add_rms_norm_fused(&self, _h: &Tensor, _alpha: &Tensor, _eps: f64) -> Result<Option<(Tensor, Tensor)>> {
        Ok(None)
    }

    pub fn gated_linear_fused(&self, _w: &Tensor) -> Result<Option<Tensor>> {
        Ok(None)
    }

    pub fn silu_gate_fused(&self, _h: usize) -> Result<Option<Tensor>> {
        Ok(None)
    }
}
