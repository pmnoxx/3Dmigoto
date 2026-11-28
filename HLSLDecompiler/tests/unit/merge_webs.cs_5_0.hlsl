// values merging at loop back-edges / switch / if-else joins; int counters and float accumulators sharing registers
cbuffer cb0 : register(b0) { uint4 cu; float4 cf; };
StructuredBuffer<float4> inA : register(t0);
RWStructuredBuffer<float4> outA : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	float4 a = inA[tid.x];
	float acc = 0;
	uint bits = 0;
	[loop] for (uint i = 0; i < (cu.x & 7) + 1; i++) {
		acc = acc * 0.5f + a[i & 3];
		bits = (bits << 1) | (acc > cf.x ? 1u : 0u);
	}
	float s;
	switch (tid.x & 3) {
	case 0: s = acc; break;
	case 1: s = asfloat(bits | 0x3f800000u); break;
	case 2: s = (float)bits; break;
	default: s = -acc; break;
	}
	uint t = tid.x;
	if (a.y > 0) t = asuint(a.z); else t = t * 3 + bits;
	[loop] while (t > 16 && acc < 100) { t >>= 2; acc += 1.5f; }
	outA[tid.x] = float4(acc, s, asfloat(t), asfloat(bits));
}
