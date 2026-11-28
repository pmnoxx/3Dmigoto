// cs_runner: run compute shaders on the D3D11 WARP device and compare UAV output.
//
//   cs_runner A.cso [B.cso] [--mode N] [--seed S] [--groups X Y Z] [--cores N]
//
// --cores N (default 2) pins the process to N logical CPUs: WARP otherwise spreads every
// dispatch over all cores, and shaders with data-driven loops can spin for a long time.
//
// Every resource bound by A (taken from A's reflection) is created and filled with
// deterministic pseudo-random data selected by --mode:
//   0 = floats in [-1, 3), 1 = small integers 0..63, 2 = per-dword mix of both.
// A is dispatched twice, then B once on fresh copies of the same inputs.
// A mismatch triggers more runs of A to check whether the original produces
// consistent results at the disputed UAV words.
// Output is one line of JSON on stdout. Exit code: 0 = run completed, 2 = setup error.
#include <d3d11.h>
#include <d3dcompiler.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "d3dcompiler.lib")
#pragma comment(lib, "dxguid.lib")

template <class T> struct Com
{
	T *p = nullptr;
	~Com() { if (p) p->Release(); }
	T **operator&() { return &p; }
	T *operator->() const { return p; }
	operator T *() const { return p; }
};

static std::vector<uint8_t> readFile(const char *path)
{
	std::vector<uint8_t> d;
	FILE *f = nullptr;
	if (fopen_s(&f, path, "rb") || !f) return d;
	fseek(f, 0, SEEK_END);
	d.resize(ftell(f));
	fseek(f, 0, SEEK_SET);
	fread(d.data(), 1, d.size(), f);
	fclose(f);
	return d;
}

static uint64_t g_rng = 1;
static uint32_t rnd()
{
	g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
	return (uint32_t)(g_rng >> 16);
}

static int g_mode = 0;
static int g_dump = 0;
static uint32_t rndDword()
{
	int m = g_mode == 2 ? (rnd() & 1) : g_mode;
	if (m == 1) return rnd() & 63;
	float f = (rnd() & 0xffffff) / 16777216.0f * 4.0f - 1.0f;
	uint32_t u; memcpy(&u, &f, 4); return u;
}

static std::vector<uint32_t> rndData(size_t dwords)
{
	std::vector<uint32_t> v(dwords);
	for (auto &x : v) x = rndDword();
	return v;
}

// Bytes for formats chosen by fmtFor; texel data for UNORM/SNORM formats is plain random bytes.
static UINT fmtBytes(DXGI_FORMAT f)
{
	switch (f)
	{
	case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT:
	case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_SNORM: return 4;
	case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R32G32_UINT: case DXGI_FORMAT_R32G32_SINT: return 8;
	case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8_SNORM: return 1;
	case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_SNORM: return 2;
	default: return 16;
	}
}

static DXGI_FORMAT fmtFor(D3D_RESOURCE_RETURN_TYPE rt, int comps)
{
	if (comps == 3) comps = 4;
	switch (rt)
	{
	case D3D_RETURN_TYPE_UINT: return comps == 1 ? DXGI_FORMAT_R32_UINT : comps == 2 ? DXGI_FORMAT_R32G32_UINT : DXGI_FORMAT_R32G32B32A32_UINT;
	case D3D_RETURN_TYPE_SINT: return comps == 1 ? DXGI_FORMAT_R32_SINT : comps == 2 ? DXGI_FORMAT_R32G32_SINT : DXGI_FORMAT_R32G32B32A32_SINT;
	case D3D_RETURN_TYPE_UNORM: return comps == 1 ? DXGI_FORMAT_R8_UNORM : comps == 2 ? DXGI_FORMAT_R8G8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
	case D3D_RETURN_TYPE_SNORM: return comps == 1 ? DXGI_FORMAT_R8_SNORM : comps == 2 ? DXGI_FORMAT_R8G8_SNORM : DXGI_FORMAT_R8G8B8A8_SNORM;
	default: return comps == 1 ? DXGI_FORMAT_R32_FLOAT : comps == 2 ? DXGI_FORMAT_R32G32_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT;
	}
}

struct Binding
{
	D3D11_SHADER_INPUT_BIND_DESC desc;
	std::string name;
	UINT cbSize = 0;
};

// Initial contents of one resource; recreated identically for every run.
struct ResData
{
	Binding b;
	DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
	UINT w = 1, h = 1, d = 1, mips = 1, array = 1, elems = 0, stride = 0, samples = 1;
	bool decrementsCounter = false;
	std::vector<std::vector<uint32_t>> sub;	// per subresource
};

static ID3D11Device *g_dev;
static ID3D11DeviceContext *g_ctx;
static std::string g_err;

static bool isUav(D3D_SHADER_INPUT_TYPE t)
{
	return t == D3D_SIT_UAV_RWTYPED || t == D3D_SIT_UAV_RWSTRUCTURED || t == D3D_SIT_UAV_RWBYTEADDRESS ||
		t == D3D_SIT_UAV_APPEND_STRUCTURED || t == D3D_SIT_UAV_CONSUME_STRUCTURED || t == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER;
}

static UINT counterFlags(D3D_SHADER_INPUT_TYPE type)
{
	if (type == D3D_SIT_UAV_APPEND_STRUCTURED || type == D3D_SIT_UAV_CONSUME_STRUCTURED)
		return D3D11_BUFFER_UAV_FLAG_APPEND;
	return type == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER ? D3D11_BUFFER_UAV_FLAG_COUNTER : 0;
}

struct CounterUse { bool increment = false, decrement = false, ordered = false; };
using CounterUses = std::array<CounterUse, D3D11_1_UAV_SLOT_COUNT>;

static bool readCounterUses(const std::vector<uint8_t> &code, CounterUses &uses)
{
	Com<ID3DBlob> listing;
	if (FAILED(D3DDisassemble(code.data(), code.size(), 0, nullptr, &listing)))
		return false;
	std::istringstream text(static_cast<const char *>(listing->GetBufferPointer()));
	std::string line;
	while (std::getline(text, line))
	{
		std::istringstream fields(line);
		std::string opcode;
		fields >> opcode;
		bool increment = opcode == "imm_atomic_alloc", decrement = opcode == "imm_atomic_consume";
		bool ordered = opcode.find("dcl_uav_structured") == 0 && opcode.find("_opc") != std::string::npos;
		if (!increment && !decrement && !ordered) continue;
		std::string dest;
		if (increment || decrement) std::getline(fields, dest, ',');
		char prefix;
		UINT slot;
		if (fields >> prefix >> slot && prefix == 'u' && slot < uses.size())
		{
			uses[slot].increment |= increment;
			uses[slot].decrement |= decrement;
			uses[slot].ordered |= ordered;
		}
	}
	return true;
}

static bool reflect(const std::vector<uint8_t> &code, std::vector<Binding> &out, UINT tg[3])
{
	Com<ID3D11ShaderReflection> r;
	if (FAILED(D3DReflect(code.data(), code.size(), IID_ID3D11ShaderReflection, (void **)&r))) { g_err = "reflect"; return false; }
	D3D11_SHADER_DESC sd; r->GetDesc(&sd);
	r->GetThreadGroupSize(&tg[0], &tg[1], &tg[2]);
	for (UINT i = 0; i < sd.BoundResources; i++)
	{
		Binding b; r->GetResourceBindingDesc(i, &b.desc);
		b.name = b.desc.Name; b.desc.Name = nullptr;
		if (b.desc.Type == D3D_SIT_CBUFFER)
		{
			D3D11_SHADER_BUFFER_DESC bd;
			auto *cb = r->GetConstantBufferByName(b.name.c_str());
			if (cb && SUCCEEDED(cb->GetDesc(&bd))) b.cbSize = bd.Size;
			if (b.cbSize == 0) b.cbSize = 4096 * 16;
		}
		out.push_back(b);
	}
	return true;
}

static ResData makeData(const Binding &b)
{
	ResData r; r.b = b;
	auto t = b.desc.Type;
	int comps = ((b.desc.uFlags & D3D_SIF_TEXTURE_COMPONENTS) >> 2) + 1;
	if (t == D3D_SIT_CBUFFER)
	{
		r.elems = (b.cbSize + 15) & ~15u;
		r.sub.push_back(rndData(r.elems / 4));
		return r;
	}
	if (t == D3D_SIT_SAMPLER) return r;
	if (t == D3D_SIT_STRUCTURED || t == D3D_SIT_UAV_RWSTRUCTURED || t == D3D_SIT_UAV_APPEND_STRUCTURED ||
		t == D3D_SIT_UAV_CONSUME_STRUCTURED || t == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER)
	{
		r.stride = b.desc.NumSamples ? b.desc.NumSamples : 4;
		r.elems = 1024;
		r.sub.push_back(rndData(r.elems * r.stride / 4));
		return r;
	}
	if (t == D3D_SIT_BYTEADDRESS || t == D3D_SIT_UAV_RWBYTEADDRESS)
	{
		r.elems = 16384;
		r.sub.push_back(rndData(r.elems));
		return r;
	}
	r.fmt = fmtFor(b.desc.ReturnType, comps);
	bool uav = isUav(t);
	switch (b.desc.Dimension)
	{
	case D3D_SRV_DIMENSION_BUFFER: r.elems = 4096; break;
	case D3D_SRV_DIMENSION_TEXTURE1D: r.w = 64; break;
	case D3D_SRV_DIMENSION_TEXTURE1DARRAY: r.w = 64; r.array = 4; break;
	case D3D_SRV_DIMENSION_TEXTURE2D: case D3D_SRV_DIMENSION_TEXTURE2DMS: r.w = r.h = 32; break;
	case D3D_SRV_DIMENSION_TEXTURE2DARRAY: case D3D_SRV_DIMENSION_TEXTURE2DMSARRAY: r.w = r.h = 32; r.array = 4; break;
	case D3D_SRV_DIMENSION_TEXTURE3D: r.w = r.h = r.d = 16; break;
	case D3D_SRV_DIMENSION_TEXTURECUBE: r.w = r.h = 16; r.array = 6; break;
	case D3D_SRV_DIMENSION_TEXTURECUBEARRAY: r.w = r.h = 16; r.array = 12; break;
	default: r.w = r.h = 32; break;
	}
	bool ms = b.desc.Dimension == D3D_SRV_DIMENSION_TEXTURE2DMS || b.desc.Dimension == D3D_SRV_DIMENSION_TEXTURE2DMSARRAY;
	if (ms)
		r.samples = b.desc.NumSamples && b.desc.NumSamples != UINT(-1) ? b.desc.NumSamples : 4;
	if (!uav && b.desc.Dimension != D3D_SRV_DIMENSION_BUFFER && !ms)
	{
		UINT m = max(r.w, max(r.h, r.d)); r.mips = 1; while (m > 1) { m >>= 1; r.mips++; }
	}
	UINT bpp = fmtBytes(r.fmt);
	if (r.elems)
	{
		r.sub.push_back(rndData((r.elems * bpp + 3) / 4));
		return r;
	}
	for (UINT a = 0; a < r.array * r.samples; a++)
		for (UINT m = 0; m < r.mips; m++)
		{
			UINT w = max(1u, r.w >> m), h = max(1u, r.h >> m), d = max(1u, r.d >> m);
			std::vector<uint32_t> v = rndData((w * h * d * bpp + 3) / 4);
			if (r.fmt == DXGI_FORMAT_R8G8B8A8_UNORM || r.fmt == DXGI_FORMAT_R8_UNORM || r.fmt == DXGI_FORMAT_R8G8_UNORM ||
				r.fmt == DXGI_FORMAT_R8G8B8A8_SNORM || r.fmt == DXGI_FORMAT_R8_SNORM || r.fmt == DXGI_FORMAT_R8G8_SNORM)
				for (auto &x : v) x = rnd();
			r.sub.push_back(v);
		}
	return r;
}

// Live D3D objects for one run.
struct Live
{
	ID3D11Resource *res = nullptr;
	ID3D11Buffer *cb = nullptr;
	ID3D11ShaderResourceView *srv = nullptr;
	ID3D11UnorderedAccessView *uav = nullptr;
	ID3D11SamplerState *smp = nullptr;
	void release()
	{
		if (srv) srv->Release(); if (uav) uav->Release(); if (smp) smp->Release();
		if (cb) cb->Release(); else if (res) res->Release();
		*this = Live();
	}
};

// Multisampled textures cannot take initial subresource data. Draw each
// destination sample from its own layer of a single-sampled upload texture.
static bool createMultisampled(const ResData &r, Live &live)
{
	const char *vsSource =
		"float4 main(uint i : SV_VertexID) : SV_Position {"
		" float2 p = float2((i << 1) & 2, i & 2);"
		" return float4(p * float2(2,-2) + float2(-1,1), 0, 1); }";
	std::string type = r.b.desc.ReturnType == D3D_RETURN_TYPE_UINT ? "uint4" :
		r.b.desc.ReturnType == D3D_RETURN_TYPE_SINT ? "int4" : "float4";
	std::string psSource = "Texture2DArray<" + type + "> data : register(t0); " + type +
		" main(float4 pos : SV_Position, uint sample : SV_SampleIndex) : SV_Target {"
		" return data.Load(int4(int2(pos.xy), sample, 0)); }";
	Com<ID3DBlob> vsCode, psCode;
	Com<ID3D11VertexShader> vs;
	Com<ID3D11PixelShader> ps;
	if (FAILED(D3DCompile(vsSource, strlen(vsSource), nullptr, nullptr, nullptr, "main", "vs_5_0", 0, 0, &vsCode, nullptr)) ||
		FAILED(D3DCompile(psSource.data(), psSource.size(), nullptr, nullptr, nullptr, "main", "ps_5_0", 0, 0, &psCode, nullptr)) ||
		FAILED(g_dev->CreateVertexShader(vsCode->GetBufferPointer(), vsCode->GetBufferSize(), nullptr, &vs)) ||
		FAILED(g_dev->CreatePixelShader(psCode->GetBufferPointer(), psCode->GetBufferSize(), nullptr, &ps)))
		return false;

	UINT pitch = r.w * fmtBytes(r.fmt);
	std::vector<D3D11_SUBRESOURCE_DATA> uploadData;
	for (const auto &layer : r.sub)
		uploadData.push_back({layer.data(), pitch, pitch * r.h});
	D3D11_TEXTURE2D_DESC uploadDesc = {r.w, r.h, 1, r.array * r.samples, r.fmt, {1, 0},
		D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, 0};
	D3D11_TEXTURE2D_DESC targetDesc = {r.w, r.h, 1, r.array, r.fmt, {r.samples, 0},
		D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, 0, 0};
	Com<ID3D11Texture2D> upload, target;
	if (FAILED(g_dev->CreateTexture2D(&uploadDesc, uploadData.data(), &upload)) ||
		FAILED(g_dev->CreateTexture2D(&targetDesc, nullptr, &target)))
		return false;

	bool arrayView = r.b.desc.Dimension == D3D_SRV_DIMENSION_TEXTURE2DMSARRAY;
	D3D11_SHADER_RESOURCE_VIEW_DESC view = {};
	view.Format = r.fmt;
	view.ViewDimension = arrayView ? D3D11_SRV_DIMENSION_TEXTURE2DMSARRAY : D3D11_SRV_DIMENSION_TEXTURE2DMS;
	if (arrayView) view.Texture2DMSArray.ArraySize = r.array;
	if (FAILED(g_dev->CreateShaderResourceView(target, &view, &live.srv)))
		return false;

	const D3D11_VIEWPORT viewport = {0, 0, float(r.w), float(r.h), 0, 1};
	g_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	g_ctx->RSSetViewports(1, &viewport);
	g_ctx->VSSetShader(vs, nullptr, 0);
	g_ctx->PSSetShader(ps, nullptr, 0);
	bool ok = true;
	for (UINT a = 0; a < r.array && ok; a++)
	{
		D3D11_SHADER_RESOURCE_VIEW_DESC source = {};
		source.Format = r.fmt;
		source.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
		source.Texture2DArray = {0, 1, a * r.samples, r.samples};
		D3D11_RENDER_TARGET_VIEW_DESC dest = {};
		dest.Format = r.fmt;
		dest.ViewDimension = arrayView ? D3D11_RTV_DIMENSION_TEXTURE2DMSARRAY : D3D11_RTV_DIMENSION_TEXTURE2DMS;
		if (arrayView) dest.Texture2DMSArray = {a, 1};
		Com<ID3D11ShaderResourceView> src;
		Com<ID3D11RenderTargetView> dst;
		ok = SUCCEEDED(g_dev->CreateShaderResourceView(upload, &source, &src)) &&
			SUCCEEDED(g_dev->CreateRenderTargetView(target, &dest, &dst));
		if (!ok) break;
		g_ctx->PSSetShaderResources(0, 1, &src);
		g_ctx->OMSetRenderTargets(1, &dst, nullptr);
		g_ctx->Draw(3, 0);
	}
	ID3D11ShaderResourceView *empty = nullptr;
	g_ctx->PSSetShaderResources(0, 1, &empty);
	g_ctx->OMSetRenderTargets(0, nullptr, nullptr);
	g_ctx->VSSetShader(nullptr, nullptr, 0);
	g_ctx->PSSetShader(nullptr, nullptr, 0);
	if (ok)
	{
		live.res = target.p;
		target.p = nullptr;
	}
	return ok;
}

static bool create(const ResData &r, Live &L)
{
	auto t = r.b.desc.Type;
	bool uav = isUav(t);
	HRESULT hr;
	if (t == D3D_SIT_SAMPLER)
	{
		D3D11_SAMPLER_DESC sd = {};
		bool cmp = (r.b.desc.uFlags & D3D_SIF_COMPARISON_SAMPLER) != 0;
		sd.Filter = cmp ? D3D11_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR : D3D11_FILTER_MIN_MAG_MIP_LINEAR;
		sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
		sd.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
		sd.MaxLOD = D3D11_FLOAT32_MAX;
		return SUCCEEDED(g_dev->CreateSamplerState(&sd, &L.smp));
	}
	if (t == D3D_SIT_CBUFFER)
	{
		D3D11_BUFFER_DESC bd = {r.elems, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
		D3D11_SUBRESOURCE_DATA sd = {r.sub[0].data(), 0, 0};
		hr = g_dev->CreateBuffer(&bd, &sd, &L.cb);
		L.res = L.cb;
		return SUCCEEDED(hr);
	}
	if (r.stride || t == D3D_SIT_BYTEADDRESS || t == D3D_SIT_UAV_RWBYTEADDRESS || r.elems)
	{
		bool raw = t == D3D_SIT_BYTEADDRESS || t == D3D_SIT_UAV_RWBYTEADDRESS;
		UINT bytes = (UINT)r.sub[0].size() * 4;
		D3D11_BUFFER_DESC bd = {bytes, D3D11_USAGE_DEFAULT, (UINT)(uav ? D3D11_BIND_UNORDERED_ACCESS : D3D11_BIND_SHADER_RESOURCE), 0,
			(UINT)(r.stride ? D3D11_RESOURCE_MISC_BUFFER_STRUCTURED : raw ? D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS : 0), r.stride};
		D3D11_SUBRESOURCE_DATA sd = {r.sub[0].data(), 0, 0};
		ID3D11Buffer *buf = nullptr;
		if (FAILED(g_dev->CreateBuffer(&bd, &sd, &buf))) { g_err = "buffer " + r.b.name; return false; }
		L.res = buf;
		DXGI_FORMAT f = r.stride ? DXGI_FORMAT_UNKNOWN : raw ? DXGI_FORMAT_R32_TYPELESS : r.fmt;
		UINT n = r.stride ? r.elems : raw ? bytes / 4 : bytes / fmtBytes(r.fmt);
		if (uav)
		{
			D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
			ud.Format = f; ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER; ud.Buffer.NumElements = n;
			ud.Buffer.Flags = raw ? D3D11_BUFFER_UAV_FLAG_RAW : counterFlags(t);
			hr = g_dev->CreateUnorderedAccessView(buf, &ud, &L.uav);
		}
		else
		{
			D3D11_SHADER_RESOURCE_VIEW_DESC vd = {};
			vd.Format = f;
			if (raw) { vd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX; vd.BufferEx.NumElements = n; vd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW; }
			else { vd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER; vd.Buffer.NumElements = n; }
			hr = g_dev->CreateShaderResourceView(buf, &vd, &L.srv);
		}
		if (FAILED(hr)) g_err = "view " + r.b.name;
		return SUCCEEDED(hr);
	}
	// Textures
	auto dim = r.b.desc.Dimension;
	if (dim == D3D_SRV_DIMENSION_TEXTURE2DMS || dim == D3D_SRV_DIMENSION_TEXTURE2DMSARRAY)
	{
		if (createMultisampled(r, L)) return true;
		g_err = "multisampled texture " + r.b.name + " (" + std::to_string(r.samples) + " samples)";
		return false;
	}
	UINT bpp = fmtBytes(r.fmt);
	std::vector<D3D11_SUBRESOURCE_DATA> sd;
	for (UINT a = 0, i = 0; a < r.array; a++)
		for (UINT m = 0; m < r.mips; m++, i++)
		{
			UINT w = max(1u, r.w >> m), h = max(1u, r.h >> m);
			sd.push_back({r.sub[i].data(), w * bpp, w * h * bpp});
		}
	UINT bind = uav ? D3D11_BIND_UNORDERED_ACCESS : D3D11_BIND_SHADER_RESOURCE;
	if (dim == D3D_SRV_DIMENSION_TEXTURE3D)
	{
		D3D11_TEXTURE3D_DESC td = {r.w, r.h, r.d, r.mips, r.fmt, D3D11_USAGE_DEFAULT, bind, 0, 0};
		ID3D11Texture3D *tex; hr = g_dev->CreateTexture3D(&td, sd.data(), &tex); L.res = tex;
	}
	else if (dim == D3D_SRV_DIMENSION_TEXTURE1D || dim == D3D_SRV_DIMENSION_TEXTURE1DARRAY)
	{
		D3D11_TEXTURE1D_DESC td = {r.w, r.mips, r.array, r.fmt, D3D11_USAGE_DEFAULT, bind, 0, 0};
		ID3D11Texture1D *tex; hr = g_dev->CreateTexture1D(&td, sd.data(), &tex); L.res = tex;
	}
	else
	{
		bool cube = dim == D3D_SRV_DIMENSION_TEXTURECUBE || dim == D3D_SRV_DIMENSION_TEXTURECUBEARRAY;
		D3D11_TEXTURE2D_DESC td = {r.w, r.h, r.mips, r.array, r.fmt, {1, 0}, D3D11_USAGE_DEFAULT, bind, 0, (UINT)(cube ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0)};
		ID3D11Texture2D *tex; hr = g_dev->CreateTexture2D(&td, sd.data(), &tex); L.res = tex;
	}
	if (FAILED(hr)) { g_err = "texture " + r.b.name; return false; }
	if (uav)
	{
		D3D11_UNORDERED_ACCESS_VIEW_DESC ud = {};
		ud.Format = r.fmt;
		switch (dim)
		{
		case D3D_SRV_DIMENSION_TEXTURE1D: ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE1D; break;
		case D3D_SRV_DIMENSION_TEXTURE1DARRAY: ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE1DARRAY; ud.Texture1DArray.ArraySize = r.array; break;
		case D3D_SRV_DIMENSION_TEXTURE2DARRAY: ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY; ud.Texture2DArray.ArraySize = r.array; break;
		case D3D_SRV_DIMENSION_TEXTURE3D: ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE3D; ud.Texture3D.WSize = r.d; break;
		default: ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D; break;
		}
		hr = g_dev->CreateUnorderedAccessView(L.res, &ud, &L.uav);
	}
	else
	{
		D3D11_SHADER_RESOURCE_VIEW_DESC vd = {};
		vd.Format = r.fmt;
		switch (dim)
		{
		case D3D_SRV_DIMENSION_TEXTURE1D: vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE1D; vd.Texture1D.MipLevels = r.mips; break;
		case D3D_SRV_DIMENSION_TEXTURE1DARRAY: vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE1DARRAY; vd.Texture1DArray.MipLevels = r.mips; vd.Texture1DArray.ArraySize = r.array; break;
		case D3D_SRV_DIMENSION_TEXTURE2DARRAY: vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY; vd.Texture2DArray.MipLevels = r.mips; vd.Texture2DArray.ArraySize = r.array; break;
		case D3D_SRV_DIMENSION_TEXTURE3D: vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D; vd.Texture3D.MipLevels = r.mips; break;
		case D3D_SRV_DIMENSION_TEXTURECUBE: vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE; vd.TextureCube.MipLevels = r.mips; break;
		case D3D_SRV_DIMENSION_TEXTURECUBEARRAY: vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBEARRAY; vd.TextureCubeArray.MipLevels = r.mips; vd.TextureCubeArray.NumCubes = r.array / 6; break;
		default: vd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; vd.Texture2D.MipLevels = r.mips; break;
		}
		hr = g_dev->CreateShaderResourceView(L.res, &vd, &L.srv);
	}
	if (FAILED(hr)) g_err = "view " + r.b.name;
	return SUCCEEDED(hr);
}

// Copy a resource to a staging copy and return all its bytes.
static std::vector<uint8_t> readBack(ID3D11Resource *res)
{
	std::vector<uint8_t> out;
	D3D11_RESOURCE_DIMENSION rd; res->GetType(&rd);
	ID3D11Resource *st = nullptr;
	UINT subs = 1;
	if (rd == D3D11_RESOURCE_DIMENSION_BUFFER)
	{
		D3D11_BUFFER_DESC bd; ((ID3D11Buffer *)res)->GetDesc(&bd);
		bd.Usage = D3D11_USAGE_STAGING; bd.BindFlags = 0; bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ; bd.MiscFlags = 0; bd.StructureByteStride = 0;
		g_dev->CreateBuffer(&bd, nullptr, (ID3D11Buffer **)&st);
		g_ctx->CopyResource(st, res);
		D3D11_MAPPED_SUBRESOURCE m;
		if (SUCCEEDED(g_ctx->Map(st, 0, D3D11_MAP_READ, 0, &m))) { out.assign((uint8_t *)m.pData, (uint8_t *)m.pData + bd.ByteWidth); g_ctx->Unmap(st, 0); }
		st->Release();
		return out;
	}
	UINT w = 1, h = 1, d = 1, bpp = 16;
	if (rd == D3D11_RESOURCE_DIMENSION_TEXTURE1D)
	{
		D3D11_TEXTURE1D_DESC td; ((ID3D11Texture1D *)res)->GetDesc(&td);
		w = td.Width; subs = td.ArraySize * td.MipLevels; bpp = fmtBytes(td.Format);
		td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ; td.MiscFlags = 0;
		g_dev->CreateTexture1D(&td, nullptr, (ID3D11Texture1D **)&st);
	}
	else if (rd == D3D11_RESOURCE_DIMENSION_TEXTURE2D)
	{
		D3D11_TEXTURE2D_DESC td; ((ID3D11Texture2D *)res)->GetDesc(&td);
		w = td.Width; h = td.Height; subs = td.ArraySize * td.MipLevels; bpp = fmtBytes(td.Format);
		td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ; td.MiscFlags = 0;
		g_dev->CreateTexture2D(&td, nullptr, (ID3D11Texture2D **)&st);
	}
	else
	{
		D3D11_TEXTURE3D_DESC td; ((ID3D11Texture3D *)res)->GetDesc(&td);
		w = td.Width; h = td.Height; d = td.Depth; subs = td.MipLevels; bpp = fmtBytes(td.Format);
		td.Usage = D3D11_USAGE_STAGING; td.BindFlags = 0; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ; td.MiscFlags = 0;
		g_dev->CreateTexture3D(&td, nullptr, (ID3D11Texture3D **)&st);
	}
	if (!st) return out;
	g_ctx->CopyResource(st, res);
	for (UINT s = 0; s < subs; s++)
	{
		D3D11_MAPPED_SUBRESOURCE m;
		if (FAILED(g_ctx->Map(st, s, D3D11_MAP_READ, 0, &m))) continue;
		for (UINT z = 0; z < d; z++)
			for (UINT y = 0; y < h; y++)
			{
				uint8_t *row = (uint8_t *)m.pData + z * m.DepthPitch + y * m.RowPitch;
				out.insert(out.end(), row, row + w * bpp);
			}
		g_ctx->Unmap(st, s);
	}
	st->Release();
	return out;
}

static bool readCounter(ID3D11UnorderedAccessView *uav, UINT &count)
{
	D3D11_BUFFER_DESC desc = {sizeof(count), D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0};
	Com<ID3D11Buffer> staging;
	if (FAILED(g_dev->CreateBuffer(&desc, nullptr, &staging))) return false;
	g_ctx->CopyStructureCount(staging, 0, uav);
	D3D11_MAPPED_SUBRESOURCE mapped;
	if (FAILED(g_ctx->Map(staging, 0, D3D11_MAP_READ, 0, &mapped))) return false;
	memcpy(&count, mapped.pData, sizeof(count));
	g_ctx->Unmap(staging, 0);
	return true;
}

static void sortAppendedRecords(std::vector<uint8_t> &bytes, UINT count, UINT stride)
{
	std::vector<const uint8_t *> records(count);
	for (UINT i = 0; i < count; i++) records[i] = bytes.data() + i * stride;
	std::sort(records.begin(), records.end(), [stride](const uint8_t *a, const uint8_t *b) {
		return memcmp(a, b, stride) < 0;
	});
	std::vector<uint8_t> sorted;
	sorted.reserve(count * stride);
	for (auto record : records) sorted.insert(sorted.end(), record, record + stride);
	std::copy(sorted.begin(), sorted.end(), bytes.begin());
}

static bool runOnce(const std::vector<uint8_t> &code, const std::vector<ResData> &data, UINT gx, UINT gy, UINT gz,
	std::vector<std::vector<uint8_t>> &uavOut)
{
	Com<ID3D11ComputeShader> cs;
	if (FAILED(g_dev->CreateComputeShader(code.data(), code.size(), nullptr, &cs))) { g_err = "CreateComputeShader"; return false; }
	std::vector<Live> live(data.size());
	bool ok = true;
	for (size_t i = 0; i < data.size() && ok; i++) ok = create(data[i], live[i]);
	if (ok)
	{
		g_ctx->CSSetShader(cs, nullptr, 0);
		for (size_t i = 0; i < data.size(); i++)
		{
			const auto &b = data[i].b.desc;
			for (UINT k = 0; k < max(1u, b.BindCount); k++)
			{
				UINT slot = b.BindPoint + k;
				if (live[i].cb) g_ctx->CSSetConstantBuffers(slot, 1, &live[i].cb);
				if (live[i].srv) g_ctx->CSSetShaderResources(slot, 1, &live[i].srv);
				if (live[i].smp) g_ctx->CSSetSamplers(slot, 1, &live[i].smp);
				if (live[i].uav)
				{
					UINT initial = data[i].decrementsCounter ? data[i].elems : 0;
					g_ctx->CSSetUnorderedAccessViews(slot, 1, &live[i].uav, &initial);
				}
			}
		}
		g_ctx->Dispatch(gx, gy, gz);
		ID3D11UnorderedAccessView *nullUav[D3D11_1_UAV_SLOT_COUNT] = {};
		g_ctx->CSSetUnorderedAccessViews(0, D3D11_1_UAV_SLOT_COUNT, nullUav, nullptr);
		uavOut.clear();
		for (size_t i = 0; i < data.size() && ok; i++)
		{
			if (!live[i].uav) continue;
			auto bytes = readBack(live[i].res);
			if (bytes.empty()) { g_err = "UAV readback"; ok = false; break; }
			auto type = data[i].b.desc.Type;
			if (counterFlags(type))
			{
				UINT count;
				if (!readCounter(live[i].uav, count)) { g_err = "counter readback"; ok = false; break; }
				if (count > data[i].elems) { g_err = "counter out of buffer bounds"; ok = false; break; }
				if (type == D3D_SIT_UAV_APPEND_STRUCTURED)
					sortAppendedRecords(bytes, count, data[i].stride);
				auto countBytes = reinterpret_cast<const uint8_t *>(&count);
				bytes.insert(bytes.end(), countBytes, countBytes + sizeof(count));
			}
			uavOut.push_back(std::move(bytes));
		}
	}
	ID3D11ShaderResourceView *nullSrv[D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT] = {};
	g_ctx->CSSetShaderResources(0, D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT, nullSrv);
	g_ctx->CSSetShader(nullptr, nullptr, 0);
	for (auto &l : live) l.release();
	return ok;
}

struct Diff { size_t dwords = 0, exact = 0, approx = 0, mismatch = 0; int64_t maxUlp = 0; long firstBad = -1; };

static bool isNan(uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu); }

static Diff compare(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, bool exactBits,
	std::vector<size_t> &badWords)
{
	Diff d;
	size_t n = min(a.size(), b.size()) / 4;
	d.dwords = n;
	for (size_t i = 0; i < n; i++)
	{
		uint32_t x, y; memcpy(&x, &a[i * 4], 4); memcpy(&y, &b[i * 4], 4);
		if (x == y || (!exactBits && isNan(x) && isNan(y))) { d.exact++; continue; }
		// Values that look like normal floats of the same sign may differ by a few ulp when
		// fxc reassociates arithmetic; small integers (denormal bit patterns) must match exactly.
		bool normal = ((x >> 23) & 0xff) != 0 && ((y >> 23) & 0xff) != 0 && ((x ^ y) >> 31) == 0;
		int64_t ulp = (int64_t)(x & 0x7fffffffu) - (int64_t)(y & 0x7fffffffu);
		if (ulp < 0) ulp = -ulp;
		if (!exactBits && normal && ulp <= 64) { d.approx++; if (ulp > d.maxUlp) d.maxUlp = ulp; continue; }
		d.mismatch++;
		badWords.push_back(i);
		if (d.firstBad < 0) d.firstBad = (long)i;
		if ((long)d.mismatch <= g_dump) { float fx, fy; memcpy(&fx, &x, 4); memcpy(&fy, &y, 4); fprintf(stderr, "  [%zu] A=%08x (%g) B=%08x (%g)%c", i, x, fx, y, fy, 10); }
	}
	if (a.size() != b.size()) d.mismatch++;
	return d;
}

int main(int argc, char **argv)
{
	const char *pa = nullptr, *pb = nullptr;
	UINT groups[3] = {3, 2, 2};
	uint64_t seed = 12345;
	int cores = 2;
	for (int i = 1; i < argc; i++)
	{
		if (!strcmp(argv[i], "--dump") && i + 1 < argc) g_dump = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--mode") && i + 1 < argc) g_mode = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = _strtoui64(argv[++i], nullptr, 10);
		else if (!strcmp(argv[i], "--cores") && i + 1 < argc) cores = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--groups") && i + 3 < argc) { for (int k = 0; k < 3; k++) groups[k] = atoi(argv[++i]); }
		else if (!pa) pa = argv[i];
		else pb = argv[i];
	}
	if (!pa) { fprintf(stderr, "usage: cs_runner A.cso [B.cso] [--mode N] [--seed S] [--groups X Y Z]\n"); return 2; }
	if (cores > 0 && cores < 64)
	{
		// Spread runners over the machine: pick a block of cores from the pid.
		DWORD_PTR proc = 0, sys = 0;
		if (GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys))
		{
			int n = 0; for (int b = 0; b < 64; b++) if (sys >> b & 1) n++;
			int start = n > cores ? (int)(GetCurrentProcessId() / 4 * cores % (n - cores + 1)) : 0;
			DWORD_PTR mask = 0; int k = 0;
			for (int b = 0; b < 64 && k < start + cores; b++) if (sys >> b & 1) { if (k >= start) mask |= (DWORD_PTR)1 << b; k++; }
			if (mask) SetProcessAffinityMask(GetCurrentProcess(), mask);
		}
	}
	g_rng = seed * 0x9E3779B97F4A7C15ull + 1 + g_mode;
	auto ca = readFile(pa), cb = pb ? readFile(pb) : std::vector<uint8_t>();
	if (ca.empty() || (pb && cb.empty())) { printf("{\"status\":\"error\",\"error\":\"read\"}\n"); return 2; }

	D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1, got;
	if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &g_dev, &got, &g_ctx)))
	{
		printf("{\"status\":\"error\",\"error\":\"device\"}\n"); return 2;
	}
	std::vector<Binding> binds; UINT tg[3];
	if (!reflect(ca, binds, tg)) { printf("{\"status\":\"error\",\"error\":\"%s\"}\n", g_err.c_str()); return 2; }
	// Game shaders are usually stripped of RDEF; take the binding layout from B instead.
	if (binds.empty() && pb) { UINT tg2[3]; reflect(cb, binds, tg2); }
	CounterUses countersA = {}, countersB = {};
	if (!readCounterUses(ca, countersA) || (pb && !readCounterUses(cb, countersB)))
	{
		printf("{\"status\":\"error\",\"error\":\"counter declaration scan\"}\n");
		return 2;
	}
	std::vector<ResData> data;
	std::vector<bool> exactUavs;
	for (auto &b : binds)
	{
		bool uav = isUav(b.desc.Type);
		bool counter = false, decrement = false;
		if (uav)
		{
			const auto &a = countersA[b.desc.BindPoint];
			const auto &c = countersB[b.desc.BindPoint];
			counter = a.increment || a.decrement;
			if (pb && (a.ordered != c.ordered || (!a.ordered && (a.increment != c.increment || a.decrement != c.decrement))))
			{
				printf("{\"status\":\"mismatch\",\"error\":\"counter declaration differs at u%u\"}\n", b.desc.BindPoint);
				return 0;
			}
			decrement = a.decrement;
			if (counter)
				b.desc.Type = a.ordered ? D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER :
					decrement ? D3D_SIT_UAV_CONSUME_STRUCTURED : D3D_SIT_UAV_APPEND_STRUCTURED;
			exactUavs.push_back(counter || (b.desc.Type == D3D_SIT_UAV_RWTYPED &&
				(b.desc.ReturnType == D3D_RETURN_TYPE_UINT || b.desc.ReturnType == D3D_RETURN_TYPE_SINT)));
		}
		data.push_back(makeData(b));
		data.back().decrementsCounter = decrement;
	}

	std::vector<std::vector<uint8_t>> a1, a2, b1;
	if (!runOnce(ca, data, groups[0], groups[1], groups[2], a1) || !runOnce(ca, data, groups[0], groups[1], groups[2], a2))
	{
		printf("{\"status\":\"error\",\"error\":\"A: %s\"}\n", g_err.c_str()); return 2;
	}
	bool det = a1 == a2;
	if (!pb)
	{
		printf("{\"status\":\"ran\",\"deterministic\":%s,\"uavs\":%zu}\n", det ? "true" : "false", a1.size());
		return 0;
	}
	if (!runOnce(cb, data, groups[0], groups[1], groups[2], b1)) { printf("{\"status\":\"error\",\"error\":\"B: %s\"}\n", g_err.c_str()); return 2; }
	Diff tot; int badUav = -1;
	std::vector<std::vector<size_t>> disputed(a1.size());
	for (size_t i = 0; i < a1.size() && i < b1.size(); i++)
	{
		Diff d = compare(a1[i], b1[i], exactUavs[i], disputed[i]);
		tot.dwords += d.dwords; tot.exact += d.exact; tot.approx += d.approx; tot.mismatch += d.mismatch;
		if (d.maxUlp > tot.maxUlp) tot.maxUlp = d.maxUlp;
		if (d.mismatch && badUav < 0) { badUav = (int)i; tot.firstBad = d.firstBad; }
	}
	size_t repeated = tot.mismatch;
	for (int referenceRun = 2; repeated && referenceRun <= 8; referenceRun++)
	{
		if (referenceRun > 2 && !runOnce(ca, data, groups[0], groups[1], groups[2], a2))
		{
			printf("{\"status\":\"error\",\"error\":\"A (repeat): %s\"}\n", g_err.c_str());
			return 2;
		}
		det = det && a1 == a2;
		for (size_t i = 0; i < disputed.size(); i++)
		{
			auto &words = disputed[i];
			auto changed = std::remove_if(words.begin(), words.end(), [&](size_t word) {
				size_t offset = word * sizeof(uint32_t);
				return offset + sizeof(uint32_t) <= a2[i].size() &&
					memcmp(a1[i].data() + offset, a2[i].data() + offset, sizeof(uint32_t)) != 0;
			});
			repeated -= words.end() - changed;
			words.erase(changed, words.end());
		}
	}
	const char *st = repeated ? "mismatch" : !det ? "nondeterministic" : tot.approx ? "approx" : "exact";
	printf("{\"status\":\"%s\",\"deterministic\":%s,\"uavs\":%zu,\"dwords\":%zu,\"approx\":%zu,\"mismatch\":%zu,\"repeated_mismatch\":%zu,\"max_ulp\":%lld,\"bad_uav\":%d,\"first_bad\":%ld}\n",
		st, det ? "true" : "false", a1.size(), tot.dwords, tot.approx, tot.mismatch, repeated, (long long)tot.maxUlp, badUav, tot.firstBad);
	return 0;
}
