// raw (Load2/Store3), structured with mixed fields, typed buffers and textures, overlapping loads
struct S { float3 p; uint flags; int2 idx; float w; };
StructuredBuffer<S> inS : register(t0);
ByteAddressBuffer inR : register(t1);
Buffer<float4> inT : register(t2);
Texture2D<float4> tex : register(t3);
RWStructuredBuffer<S> outS : register(u0);
RWByteAddressBuffer outR : register(u1);
RWBuffer<float4> outT : register(u2);
RWTexture2D<float4> outTex : register(u3);
RWBuffer<uint> outU : register(u4);
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
	S s = inS[gi];
	s.p = s.p * 2.0 + float3(s.idx, s.w);
	s.flags ^= 0x10u;
	s.idx += int2(1, -1);
	outS[gi] = s;
	uint2 a = inR.Load2(gi * 4);         // overlaps with the next thread's load
	uint b = inR.Load(gi * 4 + 4);
	outR.Store3(gi * 12, uint3(a, a.x ^ b));
	float4 t = inT[gi] + tex.Load(int3(tid.xy & 7, 0));
	outT[gi] = t * 0.5;
	outTex[tid.xy] = t.wzyx;
	outU[gi] = asuint(t.x) & 0xFFFF00u;
}
