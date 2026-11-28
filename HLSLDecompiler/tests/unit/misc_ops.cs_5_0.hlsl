// raw buffers (Load2/Load3/Store3), groupshared, sincos, f16 conversion, rounding modes, rcp/rsq/exp/log,
// switch with shared cases, loop with break/continue
ByteAddressBuffer rb : register(t0);
RWByteAddressBuffer wb : register(u0);
groupshared float4 gs[64];
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex, uint3 grp : SV_GroupID)
{
	uint2 w2 = rb.Load2(gi * 8);
	uint3 w3 = rb.Load3(gi * 12 + 512);
	float f = asfloat(w2.x) * 1e-30;
	float s, c;
	sincos(f, s, c);
	gs[gi] = float4(s, c, frac(f), round(f * 3.7));
	GroupMemoryBarrierWithGroupSync();
	float4 g = gs[63 - gi];
	uint h = f32tof16(g.x) | (f32tof16(g.y) << 16);
	float2 back = float2(f16tof32(h), f16tof32(h >> 16));
	float4 m = float4(floor(g.z * 9), ceil(g.w), trunc(-g.z * 5), rcp(abs(g.y) + 1));
	m += float4(rsqrt(abs(g.x) + 1), exp2(frac(f)), log2(abs(f) + 2), back.x + back.y);
	uint acc = 0;
	for (uint k = 0; k < (w3.x & 15); k++)
	{
		if ((w3.y >> k) & 1) continue;
		if (k == (w3.z & 7)) break;
		acc += k * 3 + 1;
	}
	switch (w2.y & 7)
	{
	case 0: acc ^= 0x55; break;
	case 1: acc += 7; break;
	case 2: case 5: acc *= 3; break;
	default: acc = ~acc; break;
	}
	if (any(grp)) return;	// other groups would alias the output
	wb.Store3(gi * 32, uint3(acc, h, asuint(m.x)));
	wb.Store4(gi * 32 + 12, asuint(float4(m.yzw, g.w)));
}
