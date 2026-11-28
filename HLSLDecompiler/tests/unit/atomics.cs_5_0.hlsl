// atomics on raw, structured and groupshared memory (final values are order independent)
StructuredBuffer<uint> inA : register(t0);
RWByteAddressBuffer raw : register(u0);
RWStructuredBuffer<uint> st : register(u1);
RWStructuredBuffer<uint2> outA : register(u2);
groupshared uint gs[8];
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
	// Leave room for the unit runner's 3 x 2 x 2 groups.
	uint index = tid.x + 256 * (tid.y + 2 * tid.z);
	uint v = inA[tid.x];
	if (gi < 8) gs[gi] = 0;
	GroupMemoryBarrierWithGroupSync();
	InterlockedAdd(gs[gi & 7], v);
	GroupMemoryBarrierWithGroupSync();
	InterlockedMax(gs[(gi + 1) & 7], v & 0xFFFFu);
	GroupMemoryBarrierWithGroupSync();
	raw.InterlockedAdd(0, v);
	raw.InterlockedMin(4, v);
	raw.InterlockedMax(8, (int)v);
	raw.InterlockedOr(12, v);
	raw.InterlockedAnd(16, v | 0xF0F0F0F0u);
	raw.InterlockedXor(20, v);
	InterlockedAdd(st[tid.x & 15], v);
	InterlockedMin(st[16 + (tid.x & 3)], v);
	uint prev;
	raw.InterlockedExchange(256 + index * 4, v, prev);
	uint cmpOut;
	raw.InterlockedCompareExchange(8192 + index * 4, prev, v + 1, cmpOut);
	outA[index] = uint2(prev + cmpOut, gs[gi & 7]);
}
