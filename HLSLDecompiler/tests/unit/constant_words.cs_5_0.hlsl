cbuffer Params : register(b0)
{
	uint4 values[4];
};

RWBuffer<uint4> result : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	static const int2 offsets[] = { int2(-1, 3), int2(0, 7), int2(1, -2), int2(2, 0) };
	uint index = tid.x & 3u;
	uint2 offset = asuint(offsets[index]);
	uint direct = values[0].x;
	uint relative = values[index].y;
	result[tid.x] = uint4(offset.x, direct, relative + offset.y, offset.x);
}
