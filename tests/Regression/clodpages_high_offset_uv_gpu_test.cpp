// UVs of pages far into a page pool buffer. A buffer is up to 1 GiB, which has more bits than 32 bits count, so a reader that adds a
// page's offset to a bit position reads other pages' bits past 512 MiB. Both UV decoders' own text, cut from the production files, over
// a made-up buffer whose every word is a hash of its address. WARP with BR_GPU_TESTS_WARP=1. Runs from the renderer's runtime directory.
// Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using limits_test::Gpu;
using limits_test::ReadText;
using vsm_review::Block;

constexpr char kStubs[] = R"(
struct TestSlab
{
    uint Load(uint address) { return address * 2654435761u; }
    uint3 Load3(uint address) { return uint3(Load(address), Load(address + 4u), Load(address + 8u)); }
};
struct CLodMeshletAttributeDescriptor { uint bitOffset; float minX, minY, scaleX, scaleY; };
CLodMeshletAttributeDescriptor LoadMeshletAttributeDescriptor(uint slab, uint page, uint descriptors, uint sets, uint meshlet, uint set)
{
    CLodMeshletAttributeDescriptor descriptor = { FIRST_BIT, 0.0f, 0.0f, 1.0f, 1.0f };
    return descriptor;
}
uint CLodAttributeDescBitsX(CLodMeshletAttributeDescriptor descriptor) { return BITS_U; }
uint CLodAttributeDescBitsY(CLodMeshletAttributeDescriptor descriptor) { return BITS_V; }
uint LoadPageAttributeBitstreamOffset(uint slab, uint page, uint directory, uint set) { return STREAM_OFFSET; }
struct MeshletResolveData
{
    uint pagePoolSlabDescriptorIndex, pageByteOffset, attributeSetCount, attributeDescriptorBase, attributeBitstreamDirectoryBase;
    uint2 drawcallAndMeshlet;
};
struct MeshletUvDecodeInfo { CLodMeshletAttributeDescriptor uvDesc; uint attributeBitstreamBase; bool isValid; };
)";

constexpr char kEntry[] = R"(
[numthreads(1, 1, 1)]
void CSMain()
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[1];
    static const uint pages[4] = { PAGES };
    for (uint p = 0u; p < 4u; ++p)
        for (uint v = 0u; v < VERTICES; ++v)
        {
            TestSlab slab;
            const CLodAttributeStream stream = CLodLoadAttributeStream(0u, pages[p], 1u, 0u, 0u, 0u, 0u);
            MeshletResolveData d = (MeshletResolveData)0;
            d.pageByteOffset = d.attributeDescriptorBase = d.attributeBitstreamDirectoryBase = pages[p];
            d.attributeSetCount = 1u;
            const uint2 a = uint2(CLodDecodeUv(slab, stream, v));
            const uint2 b = uint2(DecodeCompressedUV(v, LoadMeshletUvDecodeInfo(0u, d), d));
            results[(p * VERTICES + v) * 4u + 0u] = a.x;
            results[(p * VERTICES + v) * 4u + 1u] = a.y;
            results[(p * VERTICES + v) * 4u + 2u] = b.x;
            results[(p * VERTICES + v) * 4u + 3u] = b.y;
        }
}
)";

constexpr uint32_t kPages[4] = { 64u << 10u, (512u << 20u) - 4096u, 512u << 20u, (1024u << 20u) - 4096u };
constexpr uint32_t kFirstBit = 77u, kBitsU = 13u, kBitsV = 11u, kStreamOffset = 1284u, kVertices = 32u;

void Replace(std::string& text, const std::string& from, const std::string& to) {
	for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
}

// The bits as the encoder places them: from the page's stream, least significant first.
uint32_t Bits(uint32_t page, uint64_t bit, uint32_t count) {
	uint32_t value = 0u;
	for (uint32_t i = 0; i < count; ++i, ++bit) {
		const uint32_t address = page + kStreamOffset + static_cast<uint32_t>(bit / 32u) * 4u;
		value |= ((address * 2654435761u) >> (bit % 32u) & 1u) << i;
	}
	return value;
}

int Decode() {
	const std::string format = ReadText(CLOD_CLUSTER_FORMAT), resolve = ReadText(CLOD_RESOLVE_MESHLET), fetch = ReadText(CLOD_FETCH);
	std::string cut = Block(format, "struct CLodAttributeStream") + Block(format, "uint CLodReadPackedBits32(") + Block(format, "CLodAttributeStream CLodLoadAttributeStream(") +
		Block(format, "float2 CLodDecodeUv(") + Block(resolve, "uint ExtractBits32FromPair(") + Block(resolve, "uint2 ReadPackedBitPair32_BA(") +
		Block(fetch, "MeshletUvDecodeInfo LoadMeshletUvDecodeInfo(") + Block(fetch, "float2 DecodeCompressedUV(uint meshletLocalVertex, MeshletUvDecodeInfo");
	Replace(cut, " = ResourceDescriptorHeap[NonUniformResourceIndex(d.pagePoolSlabDescriptorIndex)]", "");
	Replace(cut, "ByteAddressBuffer", "TestSlab");
	std::string defines;
	const auto define = [&](const char* name, uint32_t value) { defines += "#define " + std::string(name) + " " + std::to_string(value) + "u\n"; };
	define("FIRST_BIT", kFirstBit);
	define("BITS_U", kBitsU);
	define("BITS_V", kBitsV);
	define("STREAM_OFFSET", kStreamOffset);
	define("VERTICES", kVertices);
	defines += "#define PAGES ";
	for (const uint32_t page : kPages) defines += std::to_string(page) + (page == kPages[3] ? "u\n" : "u, ");

	Gpu gpu;
	gpu.MakeWords(0, 4u * kVertices * 4u);
	const auto pipeline = gpu.Compile("clodpages_high_offset_uv", "CSMain", defines + kStubs + cut + kEntry, {});
	gpu.Run(pipeline.Get(), {}, { 1u, 1u, 1u });
	const auto r = gpu.Read(0);
	int bugs = 0;
	for (uint32_t p = 0; p < 4u; ++p) {
		uint32_t wrong[2]{};
		for (uint32_t v = 0; v < kVertices; ++v) {
			const uint64_t bit = kFirstBit + v * (kBitsU + kBitsV);
			const uint32_t u = Bits(kPages[p], bit, kBitsU), w = Bits(kPages[p], bit + kBitsU, kBitsV);
			const uint32_t* got = r.data() + (size_t{ p } * kVertices + v) * 4u;
			wrong[0] += got[0] != u || got[1] != w;
			wrong[1] += got[2] != u || got[3] != w;
		}
		if (wrong[0] != 0u) std::printf("BUG: page at %u: CLodDecodeUv has %u of %u vertices wrong\n", kPages[p], wrong[0], kVertices), ++bugs;
		if (wrong[1] != 0u) std::printf("BUG: page at %u: DecodeCompressedUV has %u of %u vertices wrong\n", kPages[p], wrong[1], kVertices), ++bugs;
	}
	return bugs != 0 ? 1 : 0;
}

} // namespace

int main() {
	try {
		if (const int result = Decode(); result != 0) return result;
		std::printf("ok\n");
		return 0;
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
