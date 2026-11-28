// ieq/ine/ilt/ige/ult/uge feeding movc, and/or of booleans, int->float, float->int
cbuffer cb0 : register(b0) { int4 ci; float4 cf; };
StructuredBuffer<int4> inA : register(t0);
StructuredBuffer<float4> inF : register(t1);
RWStructuredBuffer<float4> outF : register(u0);
RWStructuredBuffer<int4> outI : register(u1);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	int4 a = inA[tid.x];
	float4 f = inF[tid.x];
	bool b0 = a.x < ci.x, b1 = a.y >= a.z, b2 = (uint)a.z < (uint)ci.w, b3 = a.w == ci.y;
	int4 r = int4(b0 ? a.y : a.z, (b1 && b2) ? 5 : -7, (b3 || a.x != a.w) ? a.x : ci.z, (b0 != b1) ? 1 : 0);
	outI[tid.x * 2] = r;
	float4 g = float4(a) * cf + (float4)(uint4)asuint(a & 0xFF);
	int4 back = int4(f * 100.0);
	uint4 ub = uint4(abs(f) * 50.0);
	outF[tid.x] = float4(g.xy, (float2)back.xy + (float2)ub.zw);
	outI[tid.x * 2 + 1] = int4(back.zw, asint(f.x) & 0x7FFFFFFF, asint(asfloat(asint(f.y) ^ (int)0x80000000)));
}
