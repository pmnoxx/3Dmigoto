// one movc reading an int web (compare result) and a float web (mad) from the same register, with a source modifier
StructuredBuffer<float4> inA : register(t0);
RWStructuredBuffer<float4> outA : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	float4 a = inA[tid.x], b = inA[tid.x + 64];
	float4 m = a * b + a.wzyx;          // float web in .yzw
	bool c = a.x < b.y;                 // int web in .x of the same temp (fxc packs them)
	float3 v = c ? -abs(m.yzw) : m.wyz;
	outA[tid.x] = float4(v, c ? m.x : b.w);
	uint u = asuint(m.y) ^ (uint)c;     // float bits read as int
	outA[tid.x + 64] = float4(asfloat(u), m.z, (float)c, a.y);
}
