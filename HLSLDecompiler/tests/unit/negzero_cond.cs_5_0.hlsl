// float results (can be -0.0) used directly as movc / if_nz / breakc conditions: DXBC tests the raw bits, so -0.0 is true
StructuredBuffer<float4> inA : register(t0);
RWStructuredBuffer<float4> outA : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	float4 a = inA[tid.x], b = inA[tid.x + 64];
	float4 f = max(a, 0.0f) * -abs(b);   // -0.0 whenever a <= 0
	float4 r = asuint(f.x) ? a : b;      // movc on f.x bits
	if (asuint(f.y))                     // if_nz on f.y bits
		r.y += 2.0f;
	[loop] for (uint i = 0; i < 4; i++) {
		if (asuint(f.z * (float)i))       // breakc_nz on float bits
			break;
		r.z += 1.0f;
	}
	outA[tid.x] = r + f.w;
}
