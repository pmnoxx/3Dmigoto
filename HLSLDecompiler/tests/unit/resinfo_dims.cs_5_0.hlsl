// resinfo on every texture dim (float and uint outputs, variable mip): 1D array, cube array, 3D, MS array, typed UAV 3D
Texture1DArray<float4> a1 : register(t0);
TextureCubeArray<float4> ca : register(t1);
Texture3D<float4> t3 : register(t2);
Texture2DMSArray<float4> msa : register(t3);
Texture1D<float4> t1 : register(t4);
RWTexture3D<float4> u3 : register(u1);
RWStructuredBuffer<float4> outA : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	uint i = tid.x + tid.y * 4 + tid.z * 16, mip = tid.x & 1;
	float w, e, m, h, d, n;
	uint uw, uh, ue, un, um;
	a1.GetDimensions(mip, w, e, m);
	outA[i * 4] = float4(w, e, m, 1);
	ca.GetDimensions(mip, uw, uh, ue, um);
	t3.GetDimensions(w, h, d);
	outA[i * 4 + 1] = float4(asfloat(uw + uh * 3), asfloat(ue + um * 5), w + h, d);
	msa.GetDimensions(w, h, e, n);
	u3.GetDimensions(uw, uh, ue);
	outA[i * 4 + 2] = float4(w, h * e, n, asfloat(uw ^ uh ^ ue));
	t1.GetDimensions(mip, uw, un);
	outA[i * 4 + 3] = float4(asfloat(uw), asfloat(un), 0, 0);
}
