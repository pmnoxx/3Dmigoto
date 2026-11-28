// local array (indexable temp) holding cbuffer int bits, dynamic index; groupshared float array
cbuffer cb0 : register(b0) { int4 ci[4]; float4 cf[4]; };
StructuredBuffer<uint> inA : register(t0);
RWStructuredBuffer<int4> outA : register(u0);
groupshared float gsf[64];
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
	int tmp[4] = { ci[0].x, ci[1].y, ci[2].z, ci[3].w };
	float ft[4] = { cf[0].x, cf[1].y, cf[2].z, cf[3].w };
	uint k = inA[tid.x];
	int v = tmp[k & 3] - tmp[(k >> 2) & 3];
	gsf[gi] = ft[(k >> 4) & 3] * (float)v;
	GroupMemoryBarrierWithGroupSync();
	float o = gsf[(gi + 1) & 63] + gsf[gi ^ 5];
	outA[tid.x] = int4(v, tmp[(k >> 6) & 3] * 3, asint(o), (int)o);
}
