// vsm-2: the mesh shader's triangle test against the page table (CLodTriangleTouchesRenderableVirtualShadowPages,
// clodRasterVirtualShadow.hlsli) for a cluster that draws to the dynamic layer. Culling marks a moved rigid instance's clusters
// dynamic in the payload (CLodVisibleClusterMarkDynamicShadowPayload) and the pixel shader writes them to the dynamic layer, which
// every allocated and visited page takes. The triangle test must ask about the same layer. It asks by PSO_SKINNED, so a rigid
// cluster's triangles survive only over pages that are dirty and admitted this frame.
// Expected values: VsmPageEntryCanRasterLayer's rule for the layer the payload names. The rigid permutation is compiled.
// Controls: a dirty, admitted page takes both layers' triangles; a clean page refuses the static layer; an empty page refuses both.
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
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[1];

    VsmClipmapInfo clipInfo = (VsmClipmapInfo)0;
    clipInfo.flags = kVsmClipmapValidFlag;
    ClodViewRasterInfo view = (ClodViewRasterInfo)0;
    view.scissorMaxX = kVsmFixedVirtualResolution;
    view.scissorMaxY = kVsmFixedVirtualResolution;

    // Pixels (10, 10), (10, 60), (60, 10): a front face inside page (0, 0).
    const float scale = 2.0f / float(kVsmFixedVirtualResolution);
    const float4 p0 = float4(10.0f * scale - 1.0f, 1.0f - 10.0f * scale, 0.5f, 1.0f);
    const float4 p1 = float4(10.0f * scale - 1.0f, 1.0f - 60.0f * scale, 0.5f, 1.0f);
    const float4 p2 = float4(60.0f * scale - 1.0f, 1.0f - 10.0f * scale, 0.5f, 1.0f);

    const uint clean = kVsmAllocatedMask | kVsmVisitedMask | kVsmContentValidMask;
    const uint entries[3] = { clean, clean | kVsmDirtyMask | kVsmAdmittedThisFrameMask, 0u };
    const uint staticPayload = CLodBuildVisibleClusterVsmPayloadFromClipmapIndex(0u);
    const uint dynamicPayload = CLodVisibleClusterMarkDynamicShadowPayload(staticPayload);
    [loop]
    for (uint i = 0u; i < 3u; ++i)
    {
        pageTable[uint3(0u, 0u, 0u)] = entries[i];
        results[2u * i] = CLodTriangleTouchesRenderableVirtualShadowPages(p0, p1, p2, view, staticPayload, clipInfo, pageTable) ? 1u : 0u;
        results[2u * i + 1u] = CLodTriangleTouchesRenderableVirtualShadowPages(p0, p1, p2, view, dynamicPayload, clipInfo, pageTable) ? 1u : 0u;
    }
}
)";

constexpr uint32_t kResults = 6;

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

	// The page table: one slice of kVsmMaxPageTableResolution (128) pages an axis.
	D3D12_HEAP_PROPERTIES heapProperties{};
	heapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC textureDesc{};
	textureDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	textureDesc.Width = 128;
	textureDesc.Height = 128;
	textureDesc.DepthOrArraySize = 1;
	textureDesc.MipLevels = 1;
	textureDesc.Format = DXGI_FORMAT_R32_UINT;
	textureDesc.SampleDesc.Count = 1;
	textureDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	ComPtr<ID3D12Resource> pageTable;
	Check(device->CreateCommittedResource(&heapProperties, D3D12_HEAP_FLAG_NONE, &textureDesc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
			  IID_PPV_ARGS(&pageTable)),
		"page table");
	auto results = MakeBuffer(device, D3D12_HEAP_TYPE_DEFAULT, kResults * 4u, D3D12_RESOURCE_STATE_COMMON,
		D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
	auto readback = MakeBuffer(device, D3D12_HEAP_TYPE_READBACK, kResults * 4u, D3D12_RESOURCE_STATE_COPY_DEST);

	D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	ComPtr<ID3D12DescriptorHeap> heap;
	Check(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)), "descriptor heap");
	D3D12_CPU_DESCRIPTOR_HANDLE slot = heap->GetCPUDescriptorHandleForHeapStart();
	D3D12_UNORDERED_ACCESS_VIEW_DESC textureView{};
	textureView.Format = DXGI_FORMAT_R32_UINT;
	textureView.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
	textureView.Texture2DArray.ArraySize = 1;
	device->CreateUnorderedAccessView(pageTable.Get(), nullptr, &textureView, slot);
	slot.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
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
	std::string text = "#define ResourceDescriptorIndex(name) 0u\n#include \"CLodShaders/include/visibleClusterPacking.hlsli\"\n"; // includes VsmShaders/vsmClipmap.hlsli
	text += vsm_review::Block(ReadText(CLOD_RASTER_TYPES), "struct ClodViewRasterInfo");
	text += vsm_review::Block(ReadText(CLOD_RASTER_VIRTUAL_SHADOW), "bool CLodTriangleTouchesRenderableVirtualShadowPages(");
	text += kKernel;
	const std::filesystem::path path = std::filesystem::temp_directory_path() / "Review6VsmMovedCaster.hlsl";
	{
		std::ofstream out(path, std::ios::binary);
		out << text;
		Require(out.good(), "the shader could not be written");
	}
	const auto shader = slab_gpu_test::CompileComputeShader(path.c_str(), std::vector<std::wstring>{ STAGED_SHADERS_DIR }, {}, nullptr, L"cs_6_6");
	std::error_code ignored;
	std::filesystem::remove(path, ignored);

	const auto got = Dispatch(shader);
	if (got[0] != 0u || got[2] != 1u || got[3] != 1u || got[4] != 0u || got[5] != 0u) {
		std::printf("CONTROL broken: clean page static %u (expected 0), admitted page static %u dynamic %u (expected 1 1), empty page %u %u "
					"(expected 0 0)\n",
			got[0], got[2], got[3], got[4], got[5]);
		return 2;
	}
	std::printf("CONTROL ok: admitted, clean and empty pages answer as expected for the static layer\n");
	if (got[1] != 1u) {
		std::printf("BUG vsm-2: expected a moved rigid caster's triangle (dynamic payload) over a visited page that is not admitted to be kept "
					"(1), got %u\n",
			got[1]);
		return 1;
	}
	std::printf("vsm-2 ok\n");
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
