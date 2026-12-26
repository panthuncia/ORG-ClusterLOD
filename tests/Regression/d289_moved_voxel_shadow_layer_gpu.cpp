// The voxel raster's shadow write (VoxelRasterWriteVirtualShadow, voxelSoftwareRaster.hlsl) in the rigid permutation. Culling marks a
// moved rigid instance's voxel clusters dynamic in the payload, as it does triangle clusters. Their cubes must then draw into the
// dynamic layer: over every allocated and visited page, leaving kVsmDynamicContentMask, whether the page budget admitted it or not.
// Expected values: VsmPageEntryCanRasterLayer's rule for the layer, and the content mask of that layer.
// Controls: the static layer refuses a clean page and draws a dirty, admitted one; no layer draws an empty page.
// Covers the write only, not the culling's mark or VoxelRasterCS's choice of the physical texture.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

const char* const kKernel = R"(
[numthreads(1, 1, 1)]
void CSMain()
{
    RWTexture2DArray<uint> pageTable = ResourceDescriptorHeap[0];
    RWTexture2D<uint> physicalPages = ResourceDescriptorHeap[1];
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[2];

    VsmClipmapInfo clipInfo = (VsmClipmapInfo)0;
    clipInfo.flags = kVsmClipmapValidFlag;
    clipInfo.depthRange = 1.0f;

    const uint clean = kVsmAllocatedMask | kVsmVisitedMask;
    const uint entries[3] = { clean, clean | kVsmDirtyMask | kVsmAdmittedThisFrameMask, 0u };
    const uint2 pixel = uint2(10u, 20u); // page (0, 0), physical page 0
    [loop]
    for (uint i = 0u; i < 6u; ++i)
    {
        pageTable[uint3(0u, 0u, 0u)] = entries[i / 2u];
        physicalPages[pixel] = kVsmClearedDepth;
        g_voxelRasterDynamicShadowLayer = (i & 1u) != 0u;
        const bool written = VoxelRasterWriteVirtualShadow(pixel, 0.5f, clipInfo, pageTable, physicalPages);
        const uint entry = pageTable[uint3(0u, 0u, 0u)];
        results[i] = (written ? 1u : 0u) |
            (physicalPages[pixel] != kVsmClearedDepth ? 2u : 0u) |
            ((entry & kVsmDynamicContentMask) != 0u ? 4u : 0u) |
            ((entry & kVsmContentValidMask) != 0u ? 8u : 0u);
    }
}
)";

constexpr uint32_t kResults = 6;
constexpr uint32_t kStaticDraw = 1u | 2u | 8u;
constexpr uint32_t kDynamicDraw = 1u | 2u | 4u;

ComPtr<ID3D12Resource> MakeUintTexture(ID3D12Device* device, const char* name) {
	D3D12_HEAP_PROPERTIES heapProperties{};
	heapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC desc{};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = 128;
	desc.Height = 128;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = DXGI_FORMAT_R32_UINT;
	desc.SampleDesc.Count = 1;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	ComPtr<ID3D12Resource> texture;
	Check(device->CreateCommittedResource(&heapProperties, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
			  IID_PPV_ARGS(&texture)),
		name);
	return texture;
}

std::vector<uint32_t> Dispatch(const std::vector<uint8_t>& shader) {
	bool isWarp = false;
	ID3D12Device* const device = slab_gpu_test::TestDevice(isWarp);

	D3D12_VERSIONED_ROOT_SIGNATURE_DESC rootDesc{};
	rootDesc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
	rootDesc.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
	ComPtr<ID3DBlob> blob, errors;
	Check(D3D12SerializeVersionedRootSignature(&rootDesc, &blob, &errors), "root signature");
	ComPtr<ID3D12RootSignature> root;
	Check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)), "root");
	D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
	pipelineDesc.pRootSignature = root.Get();
	pipelineDesc.CS = { shader.data(), shader.size() };
	ComPtr<ID3D12PipelineState> pipeline;
	Check(device->CreateComputePipelineState(&pipelineDesc, IID_PPV_ARGS(&pipeline)), "pipeline");

	// One slice of 128 x 128 page table entries, and an atlas of one physical page of 128 x 128 texels.
	const auto pageTable = MakeUintTexture(device, "page table");
	const auto physicalPages = MakeUintTexture(device, "physical pages");
	auto results = MakeBuffer(device, D3D12_HEAP_TYPE_DEFAULT, kResults * 4u, D3D12_RESOURCE_STATE_COMMON,
		D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
	auto readback = MakeBuffer(device, D3D12_HEAP_TYPE_READBACK, kResults * 4u, D3D12_RESOURCE_STATE_COPY_DEST);

	D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	ComPtr<ID3D12DescriptorHeap> heap;
	Check(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)), "descriptor heap");
	const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	D3D12_CPU_DESCRIPTOR_HANDLE slot = heap->GetCPUDescriptorHandleForHeapStart();
	D3D12_UNORDERED_ACCESS_VIEW_DESC arrayView{};
	arrayView.Format = DXGI_FORMAT_R32_UINT;
	arrayView.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
	arrayView.Texture2DArray.ArraySize = 1;
	device->CreateUnorderedAccessView(pageTable.Get(), nullptr, &arrayView, slot);
	slot.ptr += step;
	D3D12_UNORDERED_ACCESS_VIEW_DESC textureView{};
	textureView.Format = DXGI_FORMAT_R32_UINT;
	textureView.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	device->CreateUnorderedAccessView(physicalPages.Get(), nullptr, &textureView, slot);
	slot.ptr += step;
	D3D12_UNORDERED_ACCESS_VIEW_DESC bufferView{};
	bufferView.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
	bufferView.Buffer.NumElements = kResults;
	bufferView.Buffer.StructureByteStride = 4u;
	device->CreateUnorderedAccessView(results.Get(), nullptr, &bufferView, slot);

	ComPtr<ID3D12CommandAllocator> allocator;
	Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator)), "allocator");
	ComPtr<ID3D12GraphicsCommandList> list;
	Check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "list");
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(root.Get());
	list->SetPipelineState(pipeline.Get());
	list->Dispatch(1, 1, 1);
	// The dispatch promoted the buffer from COMMON to UNORDERED_ACCESS.
	D3D12_RESOURCE_BARRIER barrier{};
	barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	barrier.Transition.pResource = results.Get();
	barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
	list->ResourceBarrier(1, &barrier);
	list->CopyResource(readback.Get(), results.Get());
	Check(list->Close(), "close");

	ID3D12CommandQueue* const queue = slab_gpu_test::TestQueue(device);
	ID3D12CommandList* lists[] = { list.Get() };
	queue->ExecuteCommandLists(1, lists);
	ComPtr<ID3D12Fence> fence;
	Check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
	Check(queue->Signal(fence.Get(), 1), "signal");
	Check(fence->SetEventOnCompletion(1, nullptr), "wait");
	Check(device->GetDeviceRemovedReason(), "device removed");

	std::vector<uint32_t> values(kResults);
	void* memory = nullptr;
	Check(readback->Map(0, nullptr, &memory), "map");
	std::memcpy(values.data(), memory, kResults * 4u);
	readback->Unmap(0, nullptr);
	return values;
}

int Run() {
	const std::string raster = ReadText(VOXEL_RASTER_SHADER);
	std::string text = "#define PSO_SKINNED 0\n#include \"VsmShaders/vsmClipmap.hlsli\"\n#include \"VsmShaders/vsmDepth.hlsli\"\n";
	text += vsm_review::Line(raster, "static uint2 g_voxelRasterVirtualShadowPixelOffset");
	// A shader that takes the layer from the permutation alone has no such variable: the kernel's choice then has no effect.
	const std::string layer = "static bool g_voxelRasterDynamicShadowLayer";
	text += raster.find(layer) != std::string::npos ? vsm_review::Line(raster, layer) : layer + " = false;\n";
	text += vsm_review::Block(raster, "bool VoxelRasterWriteVirtualShadow(");
	text += kKernel;
	const std::filesystem::path path = std::filesystem::temp_directory_path() / "MovedVoxelShadowLayer.hlsl";
	{
		std::ofstream out(path, std::ios::binary);
		out << text;
		Require(out.good(), "the shader could not be written");
	}
	const auto shader = slab_gpu_test::CompileComputeShader(path.c_str(), std::vector<std::wstring>{ STAGED_SHADERS_DIR }, {}, nullptr, L"cs_6_6");
	std::error_code ignored;
	std::filesystem::remove(path, ignored);

	// Pairs of static and dynamic layer: a clean page, an admitted page, an empty page.
	const auto got = Dispatch(shader);
	if (got[0] != 0u || got[2] != kStaticDraw || got[4] != 0u || got[5] != 0u) {
		std::printf("CONTROL broken: static layer on a clean page %u (expected 0) and an admitted page %u (expected %u), empty page %u %u "
					"(expected 0 0)\n",
			got[0], got[2], kStaticDraw, got[4], got[5]);
		return 2;
	}
	std::printf("CONTROL ok: the static layer draws admitted pages only, no layer draws an empty page\n");
	// The clean and admitted entries start without content, so the dynamic layer's draw leaves its own mask alone.
	if (got[1] != kDynamicDraw || got[3] != kDynamicDraw) {
		std::printf("BUG: expected a moved rigid voxel cluster to draw into the dynamic layer (%u) on a clean and an admitted page, got %u and %u\n",
			kDynamicDraw, got[1], got[3]);
		return 1;
	}
	std::printf("ok\n");
	return 0;
}

} // namespace

int main() {
	try {
		return Run();
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
