// gather4_po / gather4_po_c channel select, Texture2DArray gather with programmable offset, int texture gather
Texture2D<float4> tx : register(t0);
Texture2DArray<float4> ta : register(t1);
Texture2D<float> dp : register(t2);
Texture2D<int4> ti : register(t3);
SamplerState smp : register(s0);
SamplerComparisonState cmp : register(s1);
RWStructuredBuffer<float4> outA : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	if (any(tid >= uint3(8, 8, 1))) return;	// other groups would alias i
	uint i = tid.x + tid.y * 8;
	float2 uv = (float2(tid.xy) + 0.5) / 8.0;
	int2 po = int2(tid.x & 3, tid.y & 1) - 1;
	outA[i * 4] = tx.GatherAlpha(smp, uv, po);
	outA[i * 4 + 1] = ta.GatherGreen(smp, float3(uv, 1), po);
	outA[i * 4 + 2] = dp.GatherCmpRed(cmp, uv, uv.y, po);
	outA[i * 4 + 3] = (float4)ti.GatherBlue(smp, uv, po);
}
