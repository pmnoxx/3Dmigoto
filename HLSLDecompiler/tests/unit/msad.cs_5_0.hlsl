// KNOWN BUG (not used by IXION): msad (opcode 213) is not decoded ("unsupported opcode 213"); see PROGRESS.md
StructuredBuffer<uint4> inA : register(t0);
RWStructuredBuffer<uint4> outA : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	uint4 a = inA[tid.x];
	outA[tid.x] = msad4(a.x, a.yz, uint4(1, 2, 3, 4) + a.w);
}
