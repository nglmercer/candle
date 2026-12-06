// bf16 residual add fused with RMSNorm over the last dim, one 256-thread workgroup per row.
// s = bf16(a + b) is the residual stream (written to res, rounded to bf16 exactly as the
// unfused add); out[i][j] = s[i][j] / m[i] * alpha[j] with m[i] = sqrt(sum_j(s^2) / n + eps).
// Same reduction and normalization as rms_norm_bf16.slang, so the outputs match the unfused path.
// Each element is read and written by the same thread in both passes (the strided pattern is
// identical), so the residual writes need no barrier.
import bf16_type;
import common_norm;

StructuredBuffer<BF16> g_A;
StructuredBuffer<BF16> g_B;
StructuredBuffer<BF16> g_Alpha;
RWStructuredBuffer<BF16> g_Res;
RWStructuredBuffer<BF16> g_Dst;
layout(push_constant) Params g_Params;

static groupshared float gRed[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 groupThreadID : SV_GroupThreadID, uint3 groupID : SV_GroupID)
{
    uint i = groupID.x;
    uint tid = groupThreadID.x;
    if (i >= uint(g_Params.n_rows))
    {
        return;
    }
    uint64_t n = g_Params.n;
    uint64_t base = uint64_t(i) * n;
    float ps = 0.0f;
    for (uint64_t j = tid; j < n; j += 256u)
    {
        BF16 s = bf16_encode(bf16_decode(g_A[base + j]) + bf16_decode(g_B[base + j]));
        g_Res[base + j] = s;
        float v = bf16_decode(s);
        float sq = v * v;
        ps += sq;
    }
    gRed[tid] = ps;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u)
    {
        for (uint t = 1u; t < 256u; ++t)
        {
            gRed[0] = gRed[0] + gRed[t];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float normed = float(double(gRed[0]) * (1.0 / double(n)));
    float m = sqrt(float(double(normed) + g_Params.eps));
    for (uint64_t j = tid; j < n; j += 256u)
    {
        g_Dst[base + j] = bf16_encode((bf16_decode(g_Res[base + j]) / m) * bf16_decode(g_Alpha[j]));
    }
}
