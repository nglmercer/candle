// Single-token interleaved rotary embedding for q and k, plus the KV append, bf16 in/out with f32
// math. qkv is (3 * heads * head_dim) bf16 = [q | k | v], each section (heads, head_dim) row-major.
// cos/sin are (max_pos, head_dim / 2) bf16 tables; row `pos` is used. The arithmetic matches
// rotary_emb_int: out[2j] = a * cos - b * sin, out[2j+1] = a * sin + b * cos, one bf16 rounding.
// out_q is the rotated q (heads, head_dim); dst_k receives rotated k and dst_v raw v at row `row`
// of the (heads, max_len, head_dim) caches (head stride `stride`). With rotate == 0 the rotation is
// skipped and the values are copied unchanged (the cos/sin tables are not read). One thread per pair.
import bf16_type;

StructuredBuffer<BF16> g_Qkv;
StructuredBuffer<BF16> g_Cos;
StructuredBuffer<BF16> g_Sin;
RWStructuredBuffer<BF16> g_OutQ;
RWStructuredBuffer<BF16> g_DstK;
RWStructuredBuffer<BF16> g_DstV;

struct Params
{
    uint64_t heads;
    uint64_t head_dim;
    uint64_t pos;
    uint64_t row;
    uint64_t stride;
    uint64_t rotate;
};
layout(push_constant) Params g_Params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint64_t p = uint64_t(dispatchThreadID.x);
    uint64_t hd = g_Params.head_dim;
    uint64_t half_d = hd / 2u;
    if (p >= g_Params.heads * half_d)
    {
        return;
    }
    uint64_t h = p / half_d;
    uint64_t jj = p % half_d;
    uint64_t dim = g_Params.heads * hd;
    uint64_t e = h * hd + 2u * jj;
    float qa = bf16_decode(g_Qkv[e]);
    float qb = bf16_decode(g_Qkv[e + 1u]);
    float ka = bf16_decode(g_Qkv[dim + e]);
    float kb = bf16_decode(g_Qkv[dim + e + 1u]);
    float va = bf16_decode(g_Qkv[2u * dim + e]);
    float vb = bf16_decode(g_Qkv[2u * dim + e + 1u]);
    float q0 = qa;
    float q1 = qb;
    float k0 = ka;
    float k1 = kb;
    if (g_Params.rotate != 0u)
    {
        uint64_t c = g_Params.pos * half_d + jj;
        float cs = bf16_decode(g_Cos[c]);
        float sn = bf16_decode(g_Sin[c]);
        q0 = qa * cs - qb * sn;
        q1 = qa * sn + qb * cs;
        k0 = ka * cs - kb * sn;
        k1 = ka * sn + kb * cs;
    }
    g_OutQ[e] = bf16_encode(q0);
    g_OutQ[e + 1u] = bf16_encode(q1);
    uint64_t dst = h * g_Params.stride + g_Params.row * hd + 2u * jj;
    g_DstK[dst] = bf16_encode(k0);
    g_DstK[dst + 1u] = bf16_encode(k1);
    g_DstV[dst] = bf16_encode(va);
    g_DstV[dst + 1u] = bf16_encode(vb);
}
