// int/uint typed UAVs and buffers: atomics on RWTexture2D<int>, typed uint UAV read-modify-write, Buffer<int2>,
// GatherRed on a uint texture (its result must keep raw bits, not convert into a float temp)
Buffer<int2> inB : register(t0);
Texture2D<uint> tu : register(t1);
SamplerState smp : register(s0);
RWTexture2D<int> outI : register(u0);
RWBuffer<uint> rwU : register(u1);
RWStructuredBuffer<float4> outA : register(u2);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	uint i = tid.x + tid.y * 32 + tid.z * 512;   // unique per thread (no cross-group races)
	int2 b = inB[i];
	InterlockedAdd(outI[tid.xy & 3], b.x);
	InterlockedMin(outI[(tid.xy & 3) + uint2(4, 0)], b.y);   // own cells: add and min don't commute
	uint u = rwU[i];
	rwU[i] = (u >> 3) + (uint)b.y;
	uint4 g = tu.GatherRed(smp, float2(tid.xy) / 8.0);
	outA[i] = float4(asfloat(g.x), asfloat(g.w), (float)(g.y + g.z), (float)b.x * asfloat(u));
}
