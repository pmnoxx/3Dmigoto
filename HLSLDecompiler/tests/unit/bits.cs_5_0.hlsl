// bfi, ubfe/ibfe, variable shifts, countbits, firstbit*, reversebits, logic with immediates
cbuffer cb0 : register(b0) { uint4 cu; int4 ci; };
ByteAddressBuffer inR : register(t0);
RWByteAddressBuffer outR : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	uint4 v = inR.Load4(tid.x * 16);
	int4 s = asint(v);
	uint sh = v.w & 31u;
	uint4 r;
	r.x = (v.x << sh) | (v.y >> (31u - sh));
	r.y = asuint(s.z >> (int)(v.x & 15u));          // ishr
	r.z = ((v.y >> 5) & 0x3Fu) | ((v.z & 0xFFu) << 8); // ubfe / bfi patterns
	r.w = asuint((s.w << 20) >> 26);                  // ibfe
	outR.Store4(tid.x * 32, r);
	uint4 t;
	t.x = countbits(v.x) + firstbithigh(v.y) + firstbitlow(v.z);
	t.y = reversebits(v.w) ^ 0xA5A5A5A5u;
	t.z = ~v.x & cu.x;
	t.w = asuint(firstbithigh(s.y)) + (v.z & ~cu.y);
	outR.Store4(tid.x * 32 + 16, t);
}
