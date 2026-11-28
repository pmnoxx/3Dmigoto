// ld from uint/int textures whose result is used as float; typed UAV store; indexable temp holding floats
Texture2D<uint4> tu : register(t0);
Texture2D<int2> ti : register(t1);
StructuredBuffer<float4> inA : register(t2);
RWTexture2D<float4> outT : register(u0);
RWStructuredBuffer<float4> outA : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	uint4 q = tu.Load(int3(tid.xy & 7, 0));
	int2 s = ti.Load(int3(tid.yx & 7, 0));
	float4 a = inA[tid.x + tid.y * 8];
	float f = asfloat(q.x) * a.x + (float)s.y;   // int texel bits reinterpreted as float
	float arr[4] = { a.x, a.y, f, asfloat(s.x) };
	float g = arr[q.y & 3] + arr[tid.x & 3];
	outT[tid.xy] = float4(f, g, asfloat(q.z ^ 0x80000000u), a.w);
	outA[tid.x + tid.y * 8] = float4(asfloat(q.w), g * 2, f - a.z, arr[s.y & 3]);
}
