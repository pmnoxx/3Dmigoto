// GetDimensions on several resource kinds, switch with fallthrough-free cases, loops with break/continue
cbuffer cb0 : register(b0) { uint4 cu; };
Texture2D<float4> tex : register(t0);
Buffer<float4> buf : register(t1);
StructuredBuffer<uint2> sb : register(t2);
ByteAddressBuffer rb : register(t3);
RWTexture2D<float> rwt : register(u0);
RWStructuredBuffer<uint4> outA : register(u1);
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	uint w, h, mips, n, stride, bytes, rw, rh;
	tex.GetDimensions(0, w, h, mips);
	buf.GetDimensions(n);
	sb.GetDimensions(n, stride);
	rb.GetDimensions(bytes);
	rwt.GetDimensions(rw, rh);
	uint2 d = sb[tid.x];
	uint acc = 0;
	switch (d.x & 7u)
	{
		case 0: acc = w + h; break;
		case 1: acc = mips * 3u; break;
		case 2: case 3: acc = n ^ stride; break;
		case 5: acc = bytes >> 2; break;
		default: acc = rw * rh + d.y; break;
	}
	uint cnt = 0;
	for (uint i = 0; i < 16u; i++)
	{
		if (((d.y >> i) & 1u) == 0) continue;
		cnt += i;
		if (cnt > (cu.x & 63u)) break;
	}
	outA[tid.x] = uint4(acc, cnt, w * 1000u + h, mips + n);
}
