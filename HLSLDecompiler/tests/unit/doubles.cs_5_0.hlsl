// KNOWN BUG (not used by IXION): double ops are not decompiled ("Unknown statement: ftod"); see PROGRESS.md
// double precision: dadd/dmul/dmax/dmin, ftod/dtof, deq/dlt/dge, dmov/dmovc, asuint split via asdouble
StructuredBuffer<float4> inA : register(t0);
RWStructuredBuffer<uint4> outA : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	float4 a = inA[tid.x];
	double x = a.x, y = a.y;
	double s = x * y + (double)a.z;
	double m = max(x, y) - min(s, y);
	double c = (x < y) ? s : m;
	uint lo, hi;
	asuint(c, lo, hi);
	outA[tid.x] = uint4(lo, hi, asuint((float)(s + m)), (x == y) | ((s >= m) << 1));
}
