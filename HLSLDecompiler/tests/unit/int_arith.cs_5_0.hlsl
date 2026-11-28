// iadd with negated operands, imul (low), imad, ineg, imin/imax, umin/umax, udiv/urem
cbuffer cb0 : register(b0) { int4 ci; uint4 cu; float4 cf; };
StructuredBuffer<int4> inA : register(t0);
RWStructuredBuffer<int4> outA : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	int4 a = inA[tid.x], b = inA[tid.x + 64];
	int4 r;
	r.x = b.x - a.x;                 // iadd r, -a, b
	r.y = a.y * b.y + ci.x;           // imad
	r.z = -(a.z * (int)tid.x);        // imul + ineg
	r.w = min(a.w, b.w) - max(a.x, ci.y);
	outA[tid.x * 3] = r;
	uint4 ua = asuint(a), ub = asuint(b) | 1u;
	uint4 q = ua / ub, m = ua % ub;   // udiv
	outA[tid.x * 3 + 1] = asint(q + m * 3u + min(ua, ub) - max(ua, cu));
	outA[tid.x * 3 + 2] = int4(a.x * 7, a.y * -3, abs(a.z), a.w / 4);
}
