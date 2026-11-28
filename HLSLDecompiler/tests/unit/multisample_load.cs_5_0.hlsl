Texture2DMS<uint4, 4> source : register(t0);
Texture2DMSArray<float4, 4> arraySource : register(t1);
RWStructuredBuffer<uint4> result : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	int2 coord = int2(tid.x & 15u, (tid.x >> 4u) & 15u);
	uint sampleIndex = tid.x & 3u;
	uint layer = (tid.x >> 2u) & 3u;
	uint4 a = source.Load(coord, sampleIndex);
	float4 b = arraySource.Load(int3(coord, layer), sampleIndex);
	result[tid.x] = a ^ asuint(b);
}
