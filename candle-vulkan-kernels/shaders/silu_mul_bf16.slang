// Gated-MLP activation for bf16 over a fused projection: y is (rows, 2h) with the gate in
// columns [0, h) and the value in [h, 2h). out[r, i] = silu(y[r, i]) * y[r, h + i], f32 math.
import bf16_type;

StructuredBuffer<BF16> g_Y;
RWStructuredBuffer<BF16> g_Out;

struct Params
{
    uint64_t n;   // rows * h
    uint64_t h;
};
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint64_t i = uint64_t(dispatchThreadID.x);
    if (i >= g_Params.n)
    {
        return;
    }
    uint64_t row = i / g_Params.h;
    uint64_t col = i % g_Params.h;
    float a = bf16_decode(g_Y[row * 2u * g_Params.h + col]);
    float b = bf16_decode(g_Y[row * 2u * g_Params.h + g_Params.h + col]);
    float s = a / (1.0 + exp(-a));
    g_Out[i] = bf16_encode(s * b);
}
