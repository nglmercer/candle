// Depthwise (groups == channels, stride 1) 1-D convolution, F32, one thread per output.
// out[b, c, t] = sum_j in[b, c, t + j * dilation - padding] * w[c, j]
// in: (b, c, l_in), w: (c, k), out: (b, c, l_out); out-of-range taps contribute 0.
// Replaces the per-tap narrow / multiply / add chain (about 15 dispatches per conv).
StructuredBuffer<float> g_In;
StructuredBuffer<float> g_W;
RWStructuredBuffer<float> g_Out;

struct Params
{
    uint64_t total;
    uint64_t c;
    uint64_t l_in;
    uint64_t l_out;
    uint64_t k;
    uint64_t dilation;
    uint64_t padding;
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
    uint64_t t = idx % g_Params.l_out;
    uint64_t row = idx / g_Params.l_out;
    uint64_t ch = row % g_Params.c;
    float acc = 0.0;
    for (uint64_t j = 0; j < g_Params.k; j++)
    {
        int64_t pos = int64_t(t + j * g_Params.dilation) - int64_t(g_Params.padding);
        if (pos >= 0 && pos < int64_t(g_Params.l_in))
        {
            acc += g_In[row * g_Params.l_in + uint64_t(pos)] * g_W[ch * g_Params.k + j];
        }
    }
    g_Out[idx] = acc;
}
