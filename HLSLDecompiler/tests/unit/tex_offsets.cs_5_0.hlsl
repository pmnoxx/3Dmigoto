// texture op variants: immediate offsets (aoffimmi) on SampleLevel/SampleGrad/Load, SampleCmpLevelZero,
// GatherCmpGreen, Gather with a programmable offset (gather4_po)
Texture2D<float4> tx : register(t0);
Texture2DArray<float4> ta : register(t1);
Texture2D<float> dp : register(t2);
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
	float4 a = tx.SampleLevel(smp, uv, 1.0, int2(1, -2));
	float4 b = ta.SampleGrad(smp, float3(uv, tid.z), float2(0.1, 0), float2(0, 0.2), int2(-1, 1));
	float4 c = tx.Load(int3(tid.xy, 0), int2(2, -1));
	float d = dp.SampleCmpLevelZero(cmp, uv, uv.x, int2(1, 1));
	float4 g = dp.GatherCmpGreen(cmp, uv, 0.5);
	float4 h = tx.Gather(smp, uv, po);
	outA[i * 3] = a + b;
	outA[i * 3 + 1] = c * d + g;
	outA[i * 3 + 2] = h;
}
