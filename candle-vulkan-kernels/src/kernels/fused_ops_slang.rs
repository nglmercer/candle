//! Single-dispatch Slang kernels for depthwise conv1d, constant pad and
//! single-query bf16 decode attention. Parameters travel through the push
//! constant block; each call records exactly one dispatch.
use crate::err::VulkanKernelError;
use crate::kernel::{KernelName, Kernels};
use crate::push_constants::{DecodeAttentionBf16Params, DepthwiseConv1dParams, GatedGemvParams, KvAppendBf16Params, NormParams, PadConstantParams, RopeKvAppendBf16Params, SiluMulParams};
use crate::source::Source;
use vulkano::buffer::Subbuffer;
use vulkano::command_buffer::{AutoCommandBufferBuilder, PrimaryAutoCommandBuffer};
use vulkano::descriptor_set::{DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet};
use vulkano::pipeline::PipelineBindPoint;

fn buf_info<T>(buf: &Subbuffer<[T]>) -> DescriptorBufferInfo<'_> {
    DescriptorBufferInfo {
        buffer: Some(buf.buffer()),
        offset: buf.offset(),
        range: Some(buf.size()),
        ..Default::default()
    }
}

/// Binds `writes` to the pipeline, pushes `push`, and dispatches `groups`.
fn record<P: bytemuck::AnyBitPattern + Copy + Send + Sync + 'static>(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    source: Source,
    name: KernelName,
    writes: Vec<WriteDescriptorSet>,
    push: &P,
    groups: [u32; 3],
) -> Result<(), VulkanKernelError> {
    let entry = kernels.load_entry(source, name)?;
    let set = DescriptorSet::new(kernels.dss_alloc(), &entry.set_layout, &writes, &[])
        .map_err(|e| VulkanKernelError::DescriptorSet(e.to_string()))?;
    cbb.bind_pipeline_compute(entry.pipeline.clone())
        .map_err(|e| VulkanKernelError::CommandBuffer(e.to_string()))?;
    cbb.bind_descriptor_sets(PipelineBindPoint::Compute, entry.layout.clone(), 0, set)
        .map_err(|e| VulkanKernelError::CommandBuffer(e.to_string()))?;
    cbb.push_constants(entry.layout.clone(), 0, *push)
        .map_err(|e| VulkanKernelError::CommandBuffer(e.to_string()))?;
    unsafe { cbb.dispatch(groups) }.map_err(|e| VulkanKernelError::CommandBuffer(e.to_string()))?;
    Ok(())
}

/// Depthwise conv1d over `(b, c, l_in)` input and `(c, k)` weights into `(b, c, l_out)`.
pub fn call_depthwise_conv1d_f32(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    input: &Subbuffer<[f32]>,
    weight: &Subbuffer<[f32]>,
    out: &Subbuffer<[f32]>,
    params: &DepthwiseConv1dParams,
) -> Result<(), VulkanKernelError> {
    let (i, w, o) = (buf_info(input), buf_info(weight), buf_info(out));
    let writes = vec![
        WriteDescriptorSet::buffer(0, &i),
        WriteDescriptorSet::buffer(1, &w),
        WriteDescriptorSet::buffer(2, &o),
    ];
    let groups = [params.total.div_ceil(256) as u32, 1, 1];
    record(cbb, kernels, Source::DepthwiseConv1dF32, KernelName::DepthwiseConv1dF32, writes, params, groups)
}

/// Zero-pads a contiguous f32 tensor of up to four dims.
pub fn call_pad_constant_f32(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    input: &Subbuffer<[f32]>,
    out: &Subbuffer<[f32]>,
    params: &PadConstantParams,
) -> Result<(), VulkanKernelError> {
    let (i, o) = (buf_info(input), buf_info(out));
    let writes = vec![WriteDescriptorSet::buffer(0, &i), WriteDescriptorSet::buffer(1, &o)];
    let groups = [params.total.div_ceil(256) as u32, 1, 1];
    record(cbb, kernels, Source::PadConstantF32, KernelName::PadConstantF32, writes, params, groups)
}

/// Single-query attention: one workgroup per head (`heads` along Y).
pub fn call_decode_attention_bf16(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    q: &Subbuffer<[half::bf16]>,
    k: &Subbuffer<[half::bf16]>,
    v: &Subbuffer<[half::bf16]>,
    out: &Subbuffer<[half::bf16]>,
    params: &DecodeAttentionBf16Params,
) -> Result<(), VulkanKernelError> {
    let (qi, ki, vi, oi) = (buf_info(q), buf_info(k), buf_info(v), buf_info(out));
    let writes = vec![
        WriteDescriptorSet::buffer(0, &qi),
        WriteDescriptorSet::buffer(1, &ki),
        WriteDescriptorSet::buffer(2, &vi),
        WriteDescriptorSet::buffer(3, &oi),
    ];
    let groups = [1, params.heads as u32, 1];
    record(cbb, kernels, Source::DecodeAttentionBf16, KernelName::DecodeAttentionBf16, writes, params, groups)
}

/// bf16 RMSNorm over the last dim: `n_rows` workgroups of 256 threads (one per row).
pub fn call_rms_norm_bf16(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    src: &Subbuffer<[half::bf16]>,
    alpha: &Subbuffer<[half::bf16]>,
    dst: &Subbuffer<[half::bf16]>,
    params: &NormParams,
    n_rows: usize,
) -> Result<(), VulkanKernelError> {
    let (s, a, d) = (buf_info(src), buf_info(alpha), buf_info(dst));
    let writes = vec![
        WriteDescriptorSet::buffer(0, &s),
        WriteDescriptorSet::buffer(1, &a),
        WriteDescriptorSet::buffer(2, &d),
    ];
    record(cbb, kernels, Source::RmsNormBf16, KernelName::RmsNormBf16, writes, params, [n_rows as u32, 1, 1])
}

/// Gated activation `silu(y[:, :h]) * y[:, h:]` over a fused `(rows, 2h)` projection.
pub fn call_silu_mul_bf16(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    y: &Subbuffer<[half::bf16]>,
    out: &Subbuffer<[half::bf16]>,
    params: &SiluMulParams,
) -> Result<(), VulkanKernelError> {
    let (yi, oi) = (buf_info(y), buf_info(out));
    let writes = vec![WriteDescriptorSet::buffer(0, &yi), WriteDescriptorSet::buffer(1, &oi)];
    let groups = [params.n.div_ceil(256) as u32, 1, 1];
    record(cbb, kernels, Source::SiluMulBf16, KernelName::SiluMulBf16, writes, params, groups)
}

/// Appends one token: `k`/`v` are `(heads, head_dim)` bf16 rows, written at row `row` of the
/// `(heads, max_len, head_dim)` bf16 caches `dst_k`/`dst_v` (head stride `params.stride`).
pub fn call_kv_append_bf16(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    k: &Subbuffer<[half::bf16]>,
    v: &Subbuffer<[half::bf16]>,
    dst_k: &Subbuffer<[half::bf16]>,
    dst_v: &Subbuffer<[half::bf16]>,
    params: &KvAppendBf16Params,
) -> Result<(), VulkanKernelError> {
    let (ki, vi, dki, dvi) = (buf_info(k), buf_info(v), buf_info(dst_k), buf_info(dst_v));
    let writes = vec![
        WriteDescriptorSet::buffer(0, &ki),
        WriteDescriptorSet::buffer(1, &vi),
        WriteDescriptorSet::buffer(2, &dki),
        WriteDescriptorSet::buffer(3, &dvi),
    ];
    let groups = [(params.heads * params.head_dim).div_ceil(256) as u32, 1, 1];
    record(cbb, kernels, Source::KvAppendBf16, KernelName::KvAppendBf16, writes, params, groups)
}

/// Residual add fused with RMSNorm: `res = a + b` (bf16) and `dst = RMSNorm(res) * alpha`, one row
/// per workgroup (`n_rows` workgroups of 256 threads).
pub fn call_add_rms_norm_bf16(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    a: &Subbuffer<[half::bf16]>,
    b: &Subbuffer<[half::bf16]>,
    alpha: &Subbuffer<[half::bf16]>,
    res: &Subbuffer<[half::bf16]>,
    dst: &Subbuffer<[half::bf16]>,
    params: &NormParams,
    n_rows: usize,
) -> Result<(), VulkanKernelError> {
    let (ai, bi, al, ri, di) = (buf_info(a), buf_info(b), buf_info(alpha), buf_info(res), buf_info(dst));
    let writes = vec![
        WriteDescriptorSet::buffer(0, &ai),
        WriteDescriptorSet::buffer(1, &bi),
        WriteDescriptorSet::buffer(2, &al),
        WriteDescriptorSet::buffer(3, &ri),
        WriteDescriptorSet::buffer(4, &di),
    ];
    record(cbb, kernels, Source::AddRmsNormBf16, KernelName::AddRmsNormBf16, writes, params, [n_rows as u32, 1, 1])
}

/// Single-token rotary embedding of q and k plus the KV append: see `rope_kv_append_bf16.slang`.
pub fn call_rope_kv_append_bf16(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    qkv: &Subbuffer<[half::bf16]>,
    cos: &Subbuffer<[half::bf16]>,
    sin: &Subbuffer<[half::bf16]>,
    out_q: &Subbuffer<[half::bf16]>,
    dst_k: &Subbuffer<[half::bf16]>,
    dst_v: &Subbuffer<[half::bf16]>,
    params: &RopeKvAppendBf16Params,
) -> Result<(), VulkanKernelError> {
    let (qi, ci, si, oi, ki, vi) = (buf_info(qkv), buf_info(cos), buf_info(sin), buf_info(out_q), buf_info(dst_k), buf_info(dst_v));
    let writes = vec![
        WriteDescriptorSet::buffer(0, &qi),
        WriteDescriptorSet::buffer(1, &ci),
        WriteDescriptorSet::buffer(2, &si),
        WriteDescriptorSet::buffer(3, &oi),
        WriteDescriptorSet::buffer(4, &ki),
        WriteDescriptorSet::buffer(5, &vi),
    ];
    let pairs = params.heads * (params.head_dim / 2);
    record(cbb, kernels, Source::RopeKvAppendBf16, KernelName::RopeKvAppendBf16, writes, params, [pairs.div_ceil(256) as u32, 1, 1])
}

/// Gated activation + GEMV for one row: `out[col] = gemv(silu(y[:k]) * y[k:], W[col])`.
pub fn call_gated_gemv_bf16(
    cbb: &mut AutoCommandBufferBuilder<PrimaryAutoCommandBuffer>,
    kernels: &Kernels,
    y: &Subbuffer<[half::bf16]>,
    w: &Subbuffer<[half::bf16]>,
    out: &Subbuffer<[half::bf16]>,
    params: &GatedGemvParams,
) -> Result<(), VulkanKernelError> {
    let (yi, wi, oi) = (buf_info(y), buf_info(w), buf_info(out));
    let writes = vec![WriteDescriptorSet::buffer(0, &yi), WriteDescriptorSet::buffer(1, &wi), WriteDescriptorSet::buffer(2, &oi)];
    record(cbb, kernels, Source::GatedGemvBf16, KernelName::GatedGemvBf16, writes, params, [params.n as u32, 1, 1])
}
