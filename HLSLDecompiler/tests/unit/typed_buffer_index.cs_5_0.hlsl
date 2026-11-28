Buffer<uint> indexes : register(t0);
RWByteAddressBuffer result : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint index = (tid.x & 1u) ? 3u : 5u;
    result.Store(tid.x * 4u, indexes[index]);
}
