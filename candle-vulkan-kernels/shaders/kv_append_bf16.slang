// Appends one token of bf16 K and V, each (heads, head_dim), into row `row` of preallocated
// (heads, max_len, head_dim) caches whose head stride is `stride` (>= max_len * head_dim).
// One thread per element; K and V are written in the same dispatch.
import bf16_type;

StructuredBuffer<BF16> g_SrcK;
StructuredBuffer<BF16> g_SrcV;
RWStructuredBuffer<BF16> g_DstK;
RWStructuredBuffer<BF16> g_DstV;

struct Params
{
    uint64_t heads;
    uint64_t head_dim;
    uint64_t row;
    uint64_t stride;
};
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint64_t i = uint64_t(dispatchThreadID.x);
    uint64_t n = g_Params.heads * g_Params.head_dim;
    if (i >= n)
    {
        return;
    }
    uint64_t h = i / g_Params.head_dim;
    uint64_t j = i % g_Params.head_dim;
    uint64_t dst = h * g_Params.stride + g_Params.row * g_Params.head_dim + j;
    g_DstK[dst] = bf16_encode(bf16_decode(g_SrcK[i]));
    g_DstV[dst] = bf16_encode(bf16_decode(g_SrcV[i]));
}
