Buffer<float4> inputData : register(t0);
RWByteAddressBuffer result : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	float4 data = inputData[tid.x];
	float offset = mad(data.x, data.y, -1.0);
	precise float coord = (floor(data.z) + offset) - 0.5;
	result.Store(tid.x * 4, asuint(coord) & 0xffu);
}
