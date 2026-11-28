// cmd_Decompiler.cpp : Defines the entry point for the console application.
//

#include "stdafx.h"

#include <iostream>     // console output
#include <algorithm>

#include <D3Dcompiler.h>
#include "DecompileHLSL.h"
#include "version.h"
#include "log.h"
#define MIGOTO_DX 11 // Selects the DX11 disassembler in util.h - the DX9 dis/assembler is not very
                     // interesting since it is just Microsoft's - we can add it later, but low priority.
                     // The DX9 decompiler is more interesting, which is unrelated to this flag.
#include "util.h"
#include "shader.h"

using namespace std;

FILE *LogFile = stderr; // Log to stderr by default
bool gLogDebug = false;

static void PrintHelp(int argc, char *argv[])
{
	LogInfo("usage: %s [OPTION] FILE...\n\n", argv[0]);

	LogInfo("  -D, --decompile\n");
	LogInfo("\t\t\tDecompile binary shaders with 3DMigoto's decompiler\n");

	LogInfo("  -C, --compile\n");
	LogInfo("\t\t\tCompile HLSL to a binary shader (.cso) with Microsoft's compiler.\n");
	LogInfo("\t\t\tThe shader model comes from --target or from a name like foo.ps_5_0.hlsl\n");

	LogInfo("  -T, --target MODEL\n");
	LogInfo("\t\t\tShader model to compile for, e.g. ps_5_0 (default: from the file name)\n");

	LogInfo("  -E, --entry NAME\n");
	LogInfo("\t\t\tEntry point to compile (default: main)\n");

	LogInfo("  -O0, -O1, -O2, -O3\n");
	LogInfo("\t\t\tOptimisation level when compiling (default: -O1, the same as fxc)\n");

	LogInfo("  --compare\n");
	LogInfo("\t\t\tWith --compile: compare the result against the existing .cso of the same\n");
	LogInfo("\t\t\tname (or --reference) section by section instead of writing it\n");

	LogInfo("  --reference FILE\n");
	LogInfo("\t\t\tBinary shader to compare against with --compare\n");

	LogInfo("  -d, --disassemble, --disassemble-flugan\n");
	LogInfo("\t\t\tDisassemble binary shaders with Flugan's disassembler\n");

	LogInfo("  -x, --disassemble-hexdump\n");
	LogInfo("\t\t\tIntermix the disassembly with the raw hex codes (implies --disassemble-flugan)\n");

	LogInfo("  --disassemble-ms\n");
	LogInfo("\t\t\tDisassemble binary shaders with Microsoft's disassembler\n");

	// Only applicable to the vs2017 branch / d3dcompiler_47 version:
	LogInfo("  -6, --disassemble-46\n");
	LogInfo("\t\t\tApply backwards compatibility formatting patch to disassembler output\n");

	LogInfo("  -16, --patch-cb-offsets\n");
	LogInfo("\t\t\tReplace constant buffer byte offsets with indices when disassembling\n");

	LogInfo("  -a, --assemble\n");
	LogInfo("\t\t\tAssemble shaders with Flugan's assembler\n");

	LogInfo("  --copy-reflection FILE\n");
	LogInfo("\t\t\t\tCopy reflection & signature sections from FILE when assembling");

	// Only --compile honours this so far, since its output would otherwise
	// replace the original game shader the HLSL was decompiled from:
	LogInfo("  -f, --force\n");
	LogInfo("\t\t\tAllow --compile to overwrite an existing .cso\n");

	// Call this validate not verify, because it's impossible to machine
	// verify the decompiler:
	LogInfo("  -V, --validate\n");
	LogInfo("\t\t\tRun a validation pass after decompilation / disassembly\n");

	LogInfo("  --lenient\n");
	LogInfo("\t\t\tDon't fail shader validation for certain types of section mismatches\n");

	LogInfo("  -S, --stop-on-failure\n");
	LogInfo("\t\t\tStop processing files if an error occurs\n");

	LogInfo("  -v, --verbose\n");
	LogInfo("\t\t\tVerbose debugging output\n");

	exit(EXIT_FAILURE);
}

static void PrintVersion()
{
	LogInfo("3DMigoto cmd_Decompiler version %s\n", VER_FILE_VERSION_STR);

	exit(EXIT_SUCCESS);
}

static struct {
	std::vector<std::string> files;
	bool decompile;
	bool compile;
	bool disassemble_ms;
	bool disassemble_flugan;
	int disassemble_hexdump;
	bool disassemble_46;
	bool patch_cb_offsets;
	std::string reflection_reference;
	bool assemble;
	bool force;
	std::string target;
	std::string entry = "main";
	UINT optimisation = D3DCOMPILE_OPTIMIZATION_LEVEL1;
	bool compare;
	std::string compare_reference;
	bool validate;
	bool lenient;
	bool stop;
} args;

void parse_args(int argc, char *argv[])
{
	bool terminated = false;
	char *arg;
	int i;

	// I'd prefer to use an existing library for this (e.g. that allows
	// these to be specified declaratively and handles --help, --usage,
	// abbreviations and all the other goodness that these libraries
	// provide), but getopt is absent on Windows and I don't particularly
	// want to drag in all of boost for this one thing, so for now just use
	// fairly simple posix style option parsing that can later be expanded
	// to use a full library

	for (i = 1; i < argc; i++) {
		arg = argv[i];
		if (!terminated && !strncmp(arg, "-", 1)) {
			if (!strcmp(arg, "--help") || !strcmp(arg, "--usage")) {
				PrintHelp(argc, argv); // Does not return
			}
			if (!strcmp(arg, "--version")) {
				PrintVersion(); // Does not return
			}
			if (!strcmp(arg, "--")) {
				terminated = true;
				continue;
			}
			if (!strcmp(arg, "-D") || !strcmp(arg, "--decompile")) {
				args.decompile = true;
				continue;
			}
			if (!strcmp(arg, "-C") || !strcmp(arg, "--compile")) {
				args.compile = true;
				continue;
			}
			if (!strcmp(arg, "-T") || !strcmp(arg, "--target")) {
				if (++i >= argc)
					PrintHelp(argc, argv);
				args.target = argv[i];
				continue;
			}
			if (!strcmp(arg, "-E") || !strcmp(arg, "--entry")) {
				if (++i >= argc)
					PrintHelp(argc, argv);
				args.entry = argv[i];
				continue;
			}
			if (!strcmp(arg, "-O0")) {
				args.optimisation = D3DCOMPILE_OPTIMIZATION_LEVEL0;
				continue;
			}
			if (!strcmp(arg, "-O1")) {
				args.optimisation = D3DCOMPILE_OPTIMIZATION_LEVEL1;
				continue;
			}
			if (!strcmp(arg, "-O2")) {
				args.optimisation = D3DCOMPILE_OPTIMIZATION_LEVEL2;
				continue;
			}
			if (!strcmp(arg, "-O3")) {
				args.optimisation = D3DCOMPILE_OPTIMIZATION_LEVEL3;
				continue;
			}
			if (!strcmp(arg, "--compare")) {
				args.compare = true;
				continue;
			}
			if (!strcmp(arg, "--reference")) {
				if (++i >= argc)
					PrintHelp(argc, argv);
				args.compare_reference = argv[i];
				continue;
			}
			if (!strcmp(arg, "-d") || !strcmp(arg, "--disassemble") || !strcmp(arg, "--disassemble-flugan")) {
				args.disassemble_flugan = true;
				continue;
			}
			if (!strcmp(arg, "-x") || !strcmp(arg, "--disassemble-hexdump")) {
				args.disassemble_hexdump = 1;
				continue;
			}
			if (!strcmp(arg, "-6") || !strcmp(arg, "--disassemble-46")) {
				args.disassemble_46 = true;
				continue;
			}
			if (!strcmp(arg, "-16") || !strcmp(arg, "--patch-cb-offsets")) {
				args.patch_cb_offsets = true;
				continue;
			}

			if (!strcmp(arg, "--copy-reflection")) {
				if (++i >= argc)
					PrintHelp(argc, argv);
				args.reflection_reference = argv[i];
				continue;
			}
			if (!strcmp(arg, "--disassemble-ms")) {
				args.disassemble_ms = true;
				continue;
			}
			if (!strcmp(arg, "-a") || !strcmp(arg, "--assemble")) {
				args.assemble = true;
				continue;
			}
			if (!strcmp(arg, "-f") || !strcmp(arg, "--force")) {
				args.force = true;
				continue;
			}
			if (!strcmp(arg, "-V") || !strcmp(arg, "--validate")) {
				args.validate = true;
				continue;
			}
			if (!strcmp(arg, "--lenient")) {
				args.lenient = true;
				continue;
			}
			if (!strcmp(arg, "-S") || !strcmp(arg, "--stop-on-failure")) {
				args.stop = true;
				continue;
			}
			if (!strcmp(arg, "-v") || !strcmp(arg, "--verbose")) {
				gLogDebug = true;
				continue;
			}
			LogInfo("Unrecognised argument: %s\n", arg);
			PrintHelp(argc, argv); // Does not return
		}
		args.files.push_back(arg);
	}

	if (args.decompile + args.compile
			+ args.disassemble_ms
			+ args.disassemble_flugan
			+ args.disassemble_hexdump
			+ args.disassemble_46
			+ args.assemble < 1) {
		LogInfo("No action specified\n");
		PrintHelp(argc, argv); // Does not return
	}

	if ((args.compare || !args.compare_reference.empty()) && !args.compile) {
		LogInfo("--compare and --reference require --compile\n");
		PrintHelp(argc, argv); // Does not return
	}
	if (!args.compare_reference.empty())
		args.compare = true;

}

// Old version directly using D3DDisassemble, suffers from precision issues due
// to bug in MS's disassembler that always prints floats with %f, which does
// not have sufficient precision to reproduce a 32bit floating point value
// exactly. Might still be useful for comparison:
static HRESULT DisassembleMS(const void *pShaderBytecode, size_t BytecodeLength, string *asmText)
{
	ID3DBlob *disassembly = nullptr;
	UINT flags = D3D_DISASM_ENABLE_DEFAULT_VALUE_PRINTS;
	string comments = "//   using 3Dmigoto command line v" + string(VER_FILE_VERSION_STR) + " on " + LogTime() + "//\n";

	HRESULT hr = D3DDisassemble(pShaderBytecode, BytecodeLength, flags, comments.c_str(), &disassembly);
	if (FAILED(hr)) {
		LogInfo("  disassembly failed. Error: %x\n", hr);
		return hr;
	}

	// Successfully disassembled into a Blob.  Let's turn it into a C++ std::string
	// so that we don't have a null byte as a terminator.  If written to a file,
	// the null bytes otherwise cause Git diffs to fail.
	*asmText = string(static_cast<char*>(disassembly->GetBufferPointer()));

	disassembly->Release();
	return S_OK;
}

static HRESULT DisassembleFlugan(const void *pShaderBytecode, size_t BytecodeLength, string *asmText,
		int hexdump, bool d3dcompiler_46_compat)
{
	// FIXME: This is a bit of a waste - we convert from a vector<char> to
	// a void* + size_t to a vector<byte>

	*asmText = BinaryToAsmText(pShaderBytecode, BytecodeLength, args.patch_cb_offsets, true, hexdump, d3dcompiler_46_compat);
	if (*asmText == "")
		return E_FAIL;

	return S_OK;
}

static int validate_section(char section[4], unsigned char *old_section, unsigned char *new_section, size_t size, struct dxbc_header *old_dxbc)
{
	unsigned char *p1 = old_section, *p2 = new_section;
	int rc = 0;
	size_t pos;
	size_t off = (size_t)(old_section - (unsigned char*)old_dxbc);

	for (pos = 0; pos < size; pos++, p1++, p2++) {
		if (*p1 == *p2)
			continue;

		if (!rc)
			LogInfo("\n*** Assembly verification pass failed: mismatch in section %.4s:\n", section);
		LogInfo("  %.4s+0x%04Ix (0x%08Ix): expected 0x%02x, found 0x%02x\n",
				section, pos, off+pos, *p1, *p2);
		rc = 1;
	}

	return rc;
}

static int validate_assembly(string *assembly, vector<char> *old_shader)
{
	vector<char> assembly_vec(assembly->begin(), assembly->end());
	vector<byte> new_shader;
	struct dxbc_header *old_dxbc_header = NULL, *new_dxbc_header = NULL;
	struct section_header *old_section_header = NULL, *new_section_header = NULL;
	uint32_t *old_section_offset_ptr = NULL, *new_section_offset_ptr = NULL;
	unsigned char *old_section = NULL, *new_section = NULL;
	uint32_t size;
	unsigned i, j;
	int rc = 0;
	HRESULT hret;

	// Assemble the disassembly and compare it to the original shader. We
	// use the version that reconstructs the signature sections from the
	// assembly text so that we can check the signature parsing separately
	// from the assembler. FIXME: We really need to clean up how the
	// buffers are passed between these functions
	try {
		hret = AssembleFluganWithSignatureParsing(&assembly_vec, &new_shader);
		if (FAILED(hret)) {
			LogInfo("\n*** Assembly verification pass failed: Reassembly failed 0x%x\n", hret);
			return 1;
		}
	} catch (AssemblerParseError &e) {
		string disassembly;

		LogInfo("\n%s\n\n", e.what());

		// Assembler threw a parse error. Switch to disassembly with
		// hexdump mode 2 enabled to identify bad instructions:
		hret = DisassembleFlugan(old_shader->data(), old_shader->size(), &disassembly, 2, false);
		if (SUCCEEDED(hret))
			LogInfo("%s\n", disassembly.c_str());
		return 1;
	}

	// Get some useful pointers into the buffers:
	old_dxbc_header = (struct dxbc_header*)old_shader->data();
	new_dxbc_header = (struct dxbc_header*)new_shader.data();

	old_section_offset_ptr = (uint32_t*)((char*)old_dxbc_header + sizeof(struct dxbc_header));
	for (i = 0; i < old_dxbc_header->num_sections; i++, old_section_offset_ptr++) {
		old_section_header = (struct section_header*)((char*)old_dxbc_header + *old_section_offset_ptr);

		// Find the matching section in the new shader:
		new_section_offset_ptr = (uint32_t*)((char*)new_dxbc_header + sizeof(struct dxbc_header));
		for (j = 0; j < new_dxbc_header->num_sections; j++, new_section_offset_ptr++) {
			new_section_header = (struct section_header*)((char*)new_dxbc_header + *new_section_offset_ptr);

			if (memcmp(old_section_header->signature, new_section_header->signature, 4)) {
				// If it's a mismatch between SHDR and SHEX
				// (SHader EXtension) we'll flag a failure and
				// warn, but still compare since the sections
				// are identical
				if ((!strncmp(old_section_header->signature, "SHDR", 4) &&
				     !strncmp(new_section_header->signature, "SHEX", 4)) ||
				    (!strncmp(old_section_header->signature, "SHEX", 4) &&
				     !strncmp(new_section_header->signature, "SHDR", 4))) {
					if (args.lenient) {
						LogInfo("Notice: SHDR / SHEX mismatch\n");
					} else {
						LogInfo("\n*** Assembly verification pass failed: SHDR / SHEX mismatch ***\n");
						rc = 1;
					}
				} else
					continue;
			}

			LogDebugNoNL(" Checking section %.4s...", old_section_header->signature);

			size = min(old_section_header->size, new_section_header->size);
			old_section = (unsigned char*)old_section_header + sizeof(struct section_header);
			new_section = (unsigned char*)new_section_header + sizeof(struct section_header);

			if (validate_section(old_section_header->signature, old_section, new_section, size, old_dxbc_header)) {
				rc = 1;

				// If the failure was in a bytecode section,
				// output the disassembly with hexdump enabled:
				if (!strncmp(old_section_header->signature, "SHDR", 4) ||
				    !strncmp(old_section_header->signature, "SHEX", 4)) {
					string disassembly;
					hret = DisassembleFlugan(old_shader->data(), old_shader->size(), &disassembly, 2, false);
					if (SUCCEEDED(hret))
						LogInfo("\n%s\n", disassembly.c_str());
				}
			} else
				LogDebug(" OK\n");

			if (old_section_header->size != new_section_header->size) {
				LogInfo("\n*** Assembly verification pass failed: size mismatch in section %.4s, expected %i, found %i\n",
						old_section_header->signature, old_section_header->size, new_section_header->size);
				rc = 1;
			}

			break;
		}
		if (j == new_dxbc_header->num_sections) {
			// Whitelist sections that are okay to be missed:
			if (!args.lenient &&
			    strncmp(old_section_header->signature, "STAT", 4) && // Compiler Statistics
			    strncmp(old_section_header->signature, "RDEF", 4) && // Resource Definitions
			    strncmp(old_section_header->signature, "SDBG", 4) && // Debug Info
			    strncmp(old_section_header->signature, "Aon9", 4)) { // Level 9 shader bytecode
			    //strncmp(old_section_header->signature, "SFI0", 4)) { // Subtarget Feature Info (not yet sure if this is critical or not)
				LogInfo("*** Assembly verification pass failed: Reassembled shader missing %.4s section (not whitelisted)\n", old_section_header->signature);
				rc = 1;
			} else
				LogInfo("Reassembled shader missing %.4s section\n", old_section_header->signature);
		}
	}

	// List any sections in the new shader that weren't in the old (e.g. section version mismatches):
	new_section_offset_ptr = (uint32_t*)((char*)new_dxbc_header + sizeof(struct dxbc_header));
	for (i = 0; i < new_dxbc_header->num_sections; i++, new_section_offset_ptr++) {
		new_section_header = (struct section_header*)((char*)new_dxbc_header + *new_section_offset_ptr);

		old_section_offset_ptr = (uint32_t*)((char*)old_dxbc_header + sizeof(struct dxbc_header));
		for (j = 0; j < old_dxbc_header->num_sections; j++, old_section_offset_ptr++) {
			old_section_header = (struct section_header*)((char*)old_dxbc_header + *old_section_offset_ptr);
			if (!memcmp(old_section_header->signature, new_section_header->signature, 4))
				break;
		}
		if (j == old_dxbc_header->num_sections)
			LogInfo("Reassembled shader contains %.4s section not in original\n", new_section_header->signature);
	}

	if (!rc)
		LogInfo("    Assembly verification pass succeeded\n");
	return rc;
}


static HRESULT Decompile(const void *pShaderBytecode, size_t BytecodeLength, string *hlslText, string *shaderModel)
{
	// Set all to zero, so we only init the ones we are using here:
	ParseParameters p = {0};
	DecompilerSettings d;
	bool patched = false;
	bool errorOccurred = false;
	string disassembly;
	HRESULT hret;

	hret = DisassembleMS(pShaderBytecode, BytecodeLength, &disassembly);
	if (FAILED(hret))
		return E_FAIL;

	LogInfo("    creating HLSL representation\n");

	p.bytecode = pShaderBytecode;
	p.decompiled = disassembly.c_str(); // XXX: Why do we call this "decompiled" when it's actually disassembled?
	p.decompiledSize = disassembly.size();
	p.G = &d;

	// Disable IniParams and StereoParams registers. This avoids inserting
	// these in a shader that already has them, such as some of our test
	// cases. Also, while cmd_Decompiler is part of 3DMigoto, it is NOT
	// 3DMigoto so it doesn't really make sense that it should add 3DMigoto
	// registers, and if someone wants these registers there is nothing
	// stopping them from adding them by hand. May break scripts that use
	// cmd_Decompiler and expect these to be here, but those scripts can be
	// updated to add them or they can keep using an old version.
	d.IniParamsReg = -1;
	d.StereoParamsReg = -1;

	*hlslText = DecompileBinaryHLSL(p, patched, *shaderModel, errorOccurred);
	if (!hlslText->size() || errorOccurred) {
		LogInfo("    error while decompiling\n");
		return E_FAIL;
	}

	return S_OK;
}

static int validate_hlsl(string *hlsl, string *shaderModel)
{
	ID3DBlob *ppBytecode = NULL;
	ID3DBlob *pErrorMsgs = NULL;
	HRESULT hr;

	// Using optimisation level 0 for faster verification:
	hr = D3DCompile(hlsl->c_str(), hlsl->size(), "wrapper1349", 0, D3D_COMPILE_STANDARD_FILE_INCLUDE,
		"main", shaderModel->c_str(), D3DCOMPILE_OPTIMIZATION_LEVEL0, 0, &ppBytecode, &pErrorMsgs);

	if (ppBytecode)
		ppBytecode->Release();

	if (pErrorMsgs && LogFile) { // Check LogFile so the fwrite doesn't crash
		LPVOID errMsg = pErrorMsgs->GetBufferPointer();
		SIZE_T errSize = pErrorMsgs->GetBufferSize();
		LogInfo("--------------------------------------------- BEGIN ---------------------------------------------\n");
		fwrite(errMsg, 1, errSize - 1, LogFile);
		LogInfo("---------------------------------------------- END ----------------------------------------------\n");
		pErrorMsgs->Release();
	}

	if (FAILED(hr)) {
		LogInfo("\n*** Decompiler validation pass failed!\n");
		return EXIT_FAILURE;
	}

	// Not a guarantee that the decompilation result is correct, but at
	// least it compiled...

	LogInfo("    Decompiler validation pass succeeded\n");
	return EXIT_SUCCESS;
}

template<typename T>
static int ReadInput(vector<T> *srcData, string const *filename)
{
	DWORD srcDataSize;
	DWORD readSize;
	BOOL bret;
	HANDLE fp;

	// TODO: Handle reading from stdin for use in a pipeline

	fp = CreateFileA(filename->c_str(), GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
	if (fp == INVALID_HANDLE_VALUE) {
		LogInfo("    Shader not found: %s\n", filename->c_str());
		return EXIT_FAILURE;
	}

	srcDataSize = GetFileSize(fp, 0);
	srcData->resize(srcDataSize);

	bret = ReadFile(fp, srcData->data(), srcDataSize, &readSize, 0);
	CloseHandle(fp);
	if (!bret || srcDataSize != readSize) {
		LogInfo("    Error reading input file\n");
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}

static int WriteOutput(string const *in_filename, char const *extension, string const *output)
{
	string out_filename;
	FILE *fp;

	// TODO: Use 3DMigoto style filenames when possible, but remember we
	// have no guarantee that the input filename is already in a form that
	// 3DMigoto can understand, and we should not assume as such. Maybe
	// make it an option.
	//
	// TODO: Handle writing to stdout for use in a pipeline

	// Also handles the case where the file has no extension (well, unless
	// some fool does foo.bar\baz):
	out_filename = in_filename->substr(0, in_filename->rfind(".")) + extension;
	LogInfo("  -> %s\n", out_filename.c_str());

	fopen_s(&fp, out_filename.c_str(), "wb");
	if (!fp)
		return EXIT_FAILURE;

	fwrite(output->c_str(), 1, output->size(), fp);
	fclose(fp);

	return EXIT_SUCCESS;
}

// Takes the shader model from a 3DMigoto / RenoDX style file name such as
// 0x12345678.ps_5_0.hlsl or ShaderName_0x12345678.cs_5_0.hlsl
static string ShaderModelFromFilename(string const *filename)
{
	size_t slash = filename->find_last_of("\\/");
	string name = filename->substr(slash == string::npos ? 0 : slash + 1);
	size_t ext = name.rfind('.');
	if (ext == string::npos || ext == 0)
		return "";
	size_t start = name.rfind('.', ext - 1);
	string model = name.substr(start == string::npos ? 0 : start + 1, ext - (start == string::npos ? 0 : start + 1));
	if (model.size() != 6 || model[2] != '_' || model[4] != '_' || !isdigit(model[3]) || !isdigit(model[5]))
		return "";
	return model;
}

static HRESULT Compile(vector<char> const *hlsl, string const *filename, string const *model, vector<char> *bytecode)
{
	ID3DBlob *pBytecode = NULL;
	ID3DBlob *pErrorMsgs = NULL;

	// Passing the real file name lets the standard include handler resolve
	// #include directives relative to the shader being compiled:
	HRESULT hr = D3DCompile(hlsl->data(), hlsl->size(), filename->c_str(), 0, D3D_COMPILE_STANDARD_FILE_INCLUDE,
		args.entry.c_str(), model->c_str(), args.optimisation, 0, &pBytecode, &pErrorMsgs);

	if (pErrorMsgs && LogFile) { // Check LogFile so the fwrite doesn't crash
		LogInfo("--------------------------------------------- BEGIN ---------------------------------------------\n");
		fwrite(pErrorMsgs->GetBufferPointer(), 1, pErrorMsgs->GetBufferSize() - 1, LogFile);
		LogInfo("---------------------------------------------- END ----------------------------------------------\n");
	}
	if (pErrorMsgs)
		pErrorMsgs->Release();

	if (FAILED(hr) || !pBytecode) {
		LogInfo("    compilation failed. Error: %x\n", hr);
		if (pBytecode)
			pBytecode->Release();
		return FAILED(hr) ? hr : E_FAIL;
	}

	char *data = static_cast<char*>(pBytecode->GetBufferPointer());
	bytecode->assign(data, data + pBytecode->GetBufferSize());
	pBytecode->Release();
	return S_OK;
}

struct dxbc_section {
	string name;
	const unsigned char *data;
	uint32_t size;
};

// Returns false if the blob is not a well formed DXBC container
static bool ListSections(vector<char> const *shader, vector<dxbc_section> *sections)
{
	size_t size = shader->size();
	if (size < sizeof(struct dxbc_header))
		return false;
	auto header = (struct dxbc_header*)shader->data();
	if (memcmp(header->signature, "DXBC", 4) || header->num_sections > 64
			|| size < sizeof(struct dxbc_header) + header->num_sections * sizeof(uint32_t))
		return false;
	auto offsets = (uint32_t*)(shader->data() + sizeof(struct dxbc_header));
	for (uint32_t i = 0; i < header->num_sections; i++) {
		if (offsets[i] > size || size - offsets[i] < sizeof(struct section_header))
			return false;
		auto section = (struct section_header*)(shader->data() + offsets[i]);
		if (section->size > size - offsets[i] - sizeof(struct section_header))
			return false;
		sections->push_back({string(section->signature, 4),
			(unsigned char*)section + sizeof(struct section_header), section->size});
	}
	return true;
}

// Compares a freshly compiled shader with a reference binary. Sections that
// only describe the shader (resource names, statistics, debug info) are
// reported but do not fail the comparison, since a decompiled shader cannot
// reproduce the original variable names.
static int CompareShaders(vector<char> const *compiled, vector<char> const *reference)
{
	if (*compiled == *reference) {
		LogInfo("    identical to reference (%Iu bytes)\n", reference->size());
		return EXIT_SUCCESS;
	}

	vector<dxbc_section> new_sections, ref_sections;
	if (!ListSections(compiled, &new_sections) || !ListSections(reference, &ref_sections)) {
		LogInfo("\n*** Compare failed: reference is not a valid DXBC shader\n");
		return EXIT_FAILURE;
	}

	auto informational = [](string const &name) {
		return name == "RDEF" || name == "STAT" || name == "SDBG" || name == "SPDB";
	};
	// SHDR and SHEX hold the same bytecode token stream:
	auto same_kind = [](string const &a, string const &b) {
		return a == b || ((a == "SHDR" || a == "SHEX") && (b == "SHDR" || b == "SHEX"));
	};

	int rc = EXIT_SUCCESS;
	for (auto const &ref : ref_sections) {
		auto match = find_if(new_sections.begin(), new_sections.end(),
			[&](dxbc_section const &s) { return same_kind(s.name, ref.name); });
		const char *note = informational(ref.name) ? " (informational)" : "";
		if (match == new_sections.end()) {
			LogInfo("    %s: missing from compiled shader%s\n", ref.name.c_str(), note);
			if (!*note)
				rc = EXIT_FAILURE;
			continue;
		}
		uint32_t common = min(ref.size, match->size);
		uint32_t diff = 0;
		while (diff < common && ref.data[diff] == match->data[diff])
			diff++;
		if (diff == common && ref.size == match->size) {
			LogInfo("    %s: identical (%u bytes)\n", ref.name.c_str(), ref.size);
			continue;
		}
		LogInfo("    %s: differs at +0x%04x (reference %u bytes, compiled %u bytes)%s\n",
			ref.name.c_str(), diff, ref.size, match->size, note);
		if (!*note)
			rc = EXIT_FAILURE;
	}
	for (auto const &compiled_section : new_sections) {
		if (none_of(ref_sections.begin(), ref_sections.end(),
				[&](dxbc_section const &s) { return same_kind(s.name, compiled_section.name); }))
			LogInfo("    %s: only in compiled shader\n", compiled_section.name.c_str());
	}

	if (rc)
		LogInfo("\n*** Compiled shader does not match the reference\n");
	else
		LogInfo("    bytecode and signatures match the reference\n");
	return rc;
}

static int process(string const *filename)
{
	HRESULT hret;
	string output;
	vector<char> srcData;
	string model;

	if (ReadInput(&srcData, filename))
		return EXIT_FAILURE;

	if (args.disassemble_ms) {
		LogInfo("Disassembling (MS) %s...\n", filename->c_str());
		hret = DisassembleMS(srcData.data(), srcData.size(), &output);
		if (FAILED(hret))
			return EXIT_FAILURE;

		if (args.validate) {
			if (validate_assembly(&output, &srcData))
				return EXIT_FAILURE;
		}

		if (WriteOutput(filename, ".msasm", &output))
			return EXIT_FAILURE;
	}

	if (args.disassemble_flugan || args.disassemble_hexdump || args.disassemble_46) {
		LogInfo("Disassembling (Flugan) %s...\n", filename->c_str());
		hret = DisassembleFlugan(srcData.data(), srcData.size(), &output, args.disassemble_hexdump, args.disassemble_46);
		if (FAILED(hret))
			return EXIT_FAILURE;

		if (args.validate) {
			if (validate_assembly(&output, &srcData))
				return EXIT_FAILURE;
			// TODO: Validate signature parsing instead of binary identical files
		}

		if (WriteOutput(filename, ".asm", &output))
			return EXIT_FAILURE;

	}

	if (args.assemble) {
		LogInfo("Assembling %s...\n", filename->c_str());
		vector<byte> new_bytecode;
		if (args.reflection_reference.empty()) {
			hret = AssembleFluganWithSignatureParsing(&srcData, &new_bytecode);
			if (FAILED(hret))
				return EXIT_FAILURE;
		} else {
			vector<byte> refData;
			if (ReadInput(&refData, &args.reflection_reference))
				return EXIT_FAILURE;
			new_bytecode = AssembleFluganWithOptionalSignatureParsing(&srcData, false, &refData);
		}

		// TODO:
		// if (args.validate)
		// disassemble again and perform fuzzy compare

		output = string(new_bytecode.begin(), new_bytecode.end());
		if (WriteOutput(filename, ".shdr", &output))
			return EXIT_FAILURE;

	}

	if (args.decompile) {
		LogInfo("Decompiling %s...\n", filename->c_str());
		hret = Decompile(srcData.data(), srcData.size(), &output, &model);
		if (FAILED(hret))
			return EXIT_FAILURE;

		if (args.validate) {
			if (validate_hlsl(&output, &model))
				return EXIT_FAILURE;
		}

		if (WriteOutput(filename, ".hlsl", &output))
			return EXIT_FAILURE;

	}

	if (args.compile) {
		model = args.target.empty() ? ShaderModelFromFilename(filename) : args.target;
		if (model.empty()) {
			LogInfo("    Cannot tell the shader model of %s, pass --target\n", filename->c_str());
			return EXIT_FAILURE;
		}
		LogInfo("Compiling %s as %s...\n", filename->c_str(), model.c_str());
		vector<char> bytecode;
		if (FAILED(Compile(&srcData, filename, &model, &bytecode)))
			return EXIT_FAILURE;

		string cso_filename = filename->substr(0, filename->rfind(".")) + ".cso";
		if (args.compare) {
			string const &reference_filename = args.compare_reference.empty() ? cso_filename : args.compare_reference;
			vector<char> reference;
			if (ReadInput(&reference, &reference_filename))
				return EXIT_FAILURE;
			LogInfo("    comparing with %s\n", reference_filename.c_str());
			return CompareShaders(&bytecode, &reference);
		}

		if (!args.force && GetFileAttributesA(cso_filename.c_str()) != INVALID_FILE_ATTRIBUTES) {
			LogInfo("    %s already exists, pass --force to overwrite it\n", cso_filename.c_str());
			return EXIT_FAILURE;
		}
		output = string(bytecode.begin(), bytecode.end());
		if (WriteOutput(filename, ".cso", &output))
			return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}


//-----------------------------------------------------------------------------
// Console App Entry-Point.
//-----------------------------------------------------------------------------
int main(int argc, char *argv[])
{
	int rc = EXIT_SUCCESS;

	parse_args(argc, argv);

	for (string const &filename : args.files) {
		try {
			rc = process(&filename) || rc;
		} catch (const exception & e) {
			LogInfo("\n*** UNHANDLED EXCEPTION: %s\n", e.what());
			rc = EXIT_FAILURE;
		}

		if (rc && args.stop)
			return rc;
	}

	if (rc)
		LogInfo("\n*** At least one error occurred during run ***\n");

	return rc;
}

