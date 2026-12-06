// Single-row bf16 gated activation + GEMV, one 128-thread workgroup per output column.
// The input row is y = [a | b] (2h); lhs[k] = bf16(silu(a[k]) * b[k]) as in silu_mul_bf16, and
// out[col] = bf16(sum_k lhs[k] * W[col, k]) with the gemv_bf16 reduction (bit-identical).
import bf16_type;

StructuredBuffer<BF16> g_Y;
StructuredBuffer<BF16> g_W;
RWStructuredBuffer<BF16> g_Out;

struct Params
{
    uint64_t n;
    uint64_t k;
};
layout(push_constant) Params g_Params;

static groupshared float gRed[128];

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    uint64_t k = g_Params.k;
    uint64_t col = groupID.x;
    uint t = localID.x;
    uint64_t rbase = col * k;
    float acc = 0.0f;
    for (uint64_t kk = uint64_t(t); kk < k; kk += 128u)
    {
        float a = bf16_decode(g_Y[kk]);
        float b = bf16_decode(g_Y[k + kk]);
        float s = a / (1.0 + exp(-a));
        BF16 lhs = bf16_encode(s * b);
        acc += bf16_decode(lhs) * bf16_decode(g_W[rbase + kk]);
    }
    gRed[t] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint r = 64u; r > 0u; r >>= 1u)
    {
        if (t < r)
        {
            gRed[t] += gRed[t + r];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0u)
    {
        g_Out[col] = bf16_encode(gRed[0]);
    }
}
