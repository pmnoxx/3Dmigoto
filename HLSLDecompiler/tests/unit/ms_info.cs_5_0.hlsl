// Texture2DMS queries: GetDimensions with sample count (resinfo + sampleinfo_uint), GetSamplePosition (samplepos)
Texture2DMS<float4> ms : register(t0);
RWStructuredBuffer<float4> outA : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	uint w, h, n;
	ms.GetDimensions(w, h, n);
	float2 p = ms.GetSamplePosition(tid.x % n);
	outA[tid.x + tid.y * 8 + tid.z * 64] = float4(asfloat(w * 3 + h), asfloat(n), p);
}
