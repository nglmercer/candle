// bf16 GEMV for single-row activations (decode): out[b, 0, n] = lhs[b, 0, k] . rhs[b, n, k]
//
// The rhs is the transposed weight layout (b, n, k) with k contiguous, so each
// workgroup owns one output column and its 128 threads read consecutive k
// elements (coalesced). bf16 is decoded in-register and reduced in f32.
// The tiled GEMM would read the same weights with a stride of k between
// neighbouring threads, which wastes most of the memory bandwidth.
//
// Requires m == 1 and rhs_transposed == 1 (the caller guarantees both).
// Barriers are executed by all threads in uniform control flow.
// Params: [0]=batch, [1]=m(=1), [2]=n, [3]=k, [4]=rhs_transposed(=1)
import bf16_type;
import common_gemm;
StructuredBuffer<BF16> g_Lhs;
StructuredBuffer<BF16> g_Rhs;
RWStructuredBuffer<BF16> g_Out;
layout(push_constant) Params g_Params;
static groupshared float red[128];
[shader("compute")]
[numthreads(128, 1, 1)]
void main_gemv(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    uint64_t n = g_Params.n;
    uint64_t k = g_Params.k;
    uint64_t col = groupID.x;
    uint64_t batch = groupID.z;
    uint t = localID.x;
    uint64_t rbase = batch * n * k + col * k;
    uint64_t lbase = batch * k;
    float acc = 0.0;
    for (uint64_t kk = t; kk < k; kk += 128u)
    {
        acc += bf16_decode(g_Lhs[lbase + kk]) * bf16_decode(g_Rhs[rbase + kk]);
    }
    red[t] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (t < s)
        {
            red[t] += red[t + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0u)
    {
        g_Out[batch * n + col] = bf16_encode(red[0]);
    }
}
