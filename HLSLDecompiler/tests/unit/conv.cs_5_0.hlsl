// f32tof16/f16tof32, ftoi/ftou on negative values, int round trip through float registers, mixed loads
cbuffer cb0 : register(b0) { float4 cf; uint4 cu; };
StructuredBuffer<float4> inF : register(t0);
RWStructuredBuffer<uint4> outA : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	float4 f = inF[tid.x] * cf;
	uint4 h = f32tof16(f);
	float4 back = f16tof32(h | (cu & 0x8000u));
	int4 i = (int4)(f * 37.0);          // negatives preserved
	uint4 u = (uint4)(abs(f) * 37.0);
	outA[tid.x * 3] = h ^ (asuint(back) >> 16);
	outA[tid.x * 3 + 1] = asuint(i) + u;
	outA[tid.x * 3 + 2] = asuint((float4)i * 0.25 + (float4)u);
}
