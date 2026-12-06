// Single-query (decode) attention over a bf16 K/V cache, one workgroup per head.
// out[h, :] = softmax((q[h] . k[h, t]) * scale over t) @ v[h, t, :]
// q: (heads, head_dim), k and v: (heads, kv_len, head_dim) with rows contiguous and head stride
// kv_stride (>= kv_len * head_dim; a cache view passes its full capacity), out: (heads, head_dim).
// bf16 is decoded in registers and all reductions run in f32. kv_len <= 1024.
// The dispatch is [1, heads, 1] (heads along Y: see the RADV note in decode_attention.slang).
import bf16_type;

StructuredBuffer<BF16> g_Q;
StructuredBuffer<BF16> g_K;
StructuredBuffer<BF16> g_V;
RWStructuredBuffer<BF16> g_Out;

struct Params
{
    uint64_t heads;
    uint64_t kv_len;
    uint64_t head_dim;
    float scale;
    float pad;
    uint64_t kv_stride;
};
layout(push_constant) Params g_Params;

static groupshared float gScores[1024];
static groupshared float gRed[128];
static groupshared float gMax;
static groupshared float gSum;

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID)
{
    uint h = groupID.y;
    uint tid = localID.x;
    uint64_t kv = g_Params.kv_len;
    uint64_t d = g_Params.head_dim;
    uint64_t hb = uint64_t(h);
    // 1. scores for this thread's positions, and the block maximum.
    float localMax = -3.0e38;
    for (uint64_t t = uint64_t(tid); t < kv; t += 128)
    {
        float s = 0.0;
        for (uint64_t j = 0; j < d; j++)
        {
            s += bf16_decode(g_Q[hb * d + j]) * bf16_decode(g_K[hb * g_Params.kv_stride + t * d + j]);
        }
        s = s * g_Params.scale;
        gScores[t] = s;
        localMax = max(localMax, s);
    }
    gRed[tid] = localMax;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        float m = gRed[0];
        for (uint i = 1; i < 128; i++)
        {
            m = max(m, gRed[i]);
        }
        gMax = m;
    }
    GroupMemoryBarrierWithGroupSync();
    // 2. exponentials and the block sum.
    float localSum = 0.0;
    for (uint64_t t = uint64_t(tid); t < kv; t += 128)
    {
        float e = exp(gScores[t] - gMax);
        gScores[t] = e;
        localSum += e;
    }
    gRed[tid] = localSum;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        float s = 0.0;
        for (uint i = 0; i < 128; i++)
        {
            s += gRed[i];
        }
        gSum = s;
    }
    GroupMemoryBarrierWithGroupSync();
    // 3. weighted sum of the value rows, one output channel per thread.
    float inv = 1.0 / gSum;
    for (uint64_t j = uint64_t(tid); j < d; j += 128)
    {
        float acc = 0.0;
        for (uint64_t t = 0; t < kv; t++)
        {
            acc += gScores[t] * bf16_decode(g_V[hb * g_Params.kv_stride + t * d + j]);
        }
        g_Out[hb * d + j] = bf16_encode(acc * inv);
    }
}
