// Constant (zero) padding of up to 4 dims, F32, one thread per output element.
// out[i0,i1,i2,i3] = in[i0-l0, i1-l1, i2-l2, i3-l3] when inside the input, else 0.
// Dims are row-major (dim 3 fastest). Replaces the per-dim zero-fill and
// concatenation chain (about 11 dispatches per pad).
StructuredBuffer<float> g_In;
RWStructuredBuffer<float> g_Out;

struct Params
{
    uint64_t total;
    uint64_t o0;
    uint64_t o1;
    uint64_t o2;
    uint64_t o3;
    uint64_t s0;
    uint64_t s1;
    uint64_t s2;
    uint64_t s3;
    uint64_t l0;
    uint64_t l1;
    uint64_t l2;
    uint64_t l3;
};
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint64_t idx = uint64_t(dispatchThreadID.x);
    if (idx >= g_Params.total)
    {
        return;
    }
    uint64_t r = idx;
    uint64_t i3 = r % g_Params.o3; r = r / g_Params.o3;
    uint64_t i2 = r % g_Params.o2; r = r / g_Params.o2;
    uint64_t i1 = r % g_Params.o1; r = r / g_Params.o1;
    uint64_t i0 = r;
    int64_t p0 = int64_t(i0) - int64_t(g_Params.l0);
    int64_t p1 = int64_t(i1) - int64_t(g_Params.l1);
    int64_t p2 = int64_t(i2) - int64_t(g_Params.l2);
    int64_t p3 = int64_t(i3) - int64_t(g_Params.l3);
    float v = 0.0;
    if (p0 >= 0 && p0 < int64_t(g_Params.s0) && p1 >= 0 && p1 < int64_t(g_Params.s1)
        && p2 >= 0 && p2 < int64_t(g_Params.s2) && p3 >= 0 && p3 < int64_t(g_Params.s3))
    {
        uint64_t src = ((uint64_t(p0) * g_Params.s1 + uint64_t(p1)) * g_Params.s2 + uint64_t(p2)) * g_Params.s3 + uint64_t(p3);
        v = g_In[src];
    }
    g_Out[idx] = v;
}
