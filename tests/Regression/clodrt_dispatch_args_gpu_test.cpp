// Review 2026-12-26, area clodrt.
//   F3  BuildPureComputeDispatchArgsCS (computeCulling.hlsl) must keep every dimension of the arguments it writes within
//       D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION (65535) for every count its pass allows
// Only the arguments are computed and read back: nothing is ever dispatched with them. WARP with BR_GPU_TESTS_WARP=1. Runs from
// the renderer's runtime directory (dxcompiler.dll).
//
// computeCulling.hlsl as a whole needs BasicRenderer's shader preprocessor (ResourceDescriptorIndex) and the host's shader
// interfaces, which raw DXC does not have. So the test compiles the entry point's own text, cut from the production file at run
// time, with the production root constant header and orgDispatch.hlsli.
// Returns 0 pass, 1 bug, 2 broken control or setup.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "SlabGpuHarness.h"

namespace {

using slab_gpu_test::Check;
using slab_gpu_test::ComPtr;
using slab_gpu_test::MakeBuffer;
using slab_gpu_test::Require;

constexpr uint32_t kRootConstants = 48; // MiscUintRootConstants (orgModuleAbi.hlsli)
constexpr uint32_t kMaxGroups = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;

// The function whose text starts with `head`, from `first` (its attributes, or the head itself) to the brace that closes it.
std::string Function(const std::string& source, const std::string& head, const std::string& first) {
	const std::string& name = head;
	const size_t at = source.find(head + "(");
	Require(at != std::string::npos, "computeCulling.hlsl has no " + name);
	const size_t begin = source.rfind(first, at);
	Require(begin != std::string::npos, name + " has no " + first);
	size_t end = source.find('{', at);
	Require(end != std::string::npos, name + " has no body");
	for (int depth = 0; end < source.size(); ++end) {
		if (source[end] == '{') ++depth;
		if (source[end] == '}' && --depth == 0) return source.substr(begin, end + 1 - begin);
	}
	throw std::runtime_error(name + " does not end");
}

std::vector<uint8_t> CompileArgsShader() {
	std::ifstream file(COMPUTE_CULLING_SHADER, std::ios::binary);
	Require(file.good(), "computeCulling.hlsl is missing");
	const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	std::string text = "cbuffer Constants : register(b4) { uint4 g_constants[12]; };\n";
	for (uint32_t i = 0; i < kRootConstants; ++i) {
		text += "#define UintRootConstant" + std::to_string(i) + " g_constants[" + std::to_string(i / 4u) + "]." + "xyzw"[i % 4u] + "\n";
	}
	text += "#include \"clodPureComputeCullingRootConstants.h\"\n#include \"orgDispatch.hlsli\"\n";
	text += Function(source, "uint3 PureComputeDispatchGroups", "uint3") + "\n";
	text += "void CLodNoteListWanted(uint list, uint wanted) {}\n";
	text += Function(source, "void BuildPureComputeDispatchArgsCS", "[numthreads");
	text += "\n";
	const std::filesystem::path path = std::filesystem::temp_directory_path() / "clodrt_dispatch_args.hlsl";
	{
		std::ofstream out(path, std::ios::binary);
		out << text;
		Require(out.good(), "the shader could not be written");
	}
	const std::vector<std::wstring> includes = { CLOD_ROOT_CONSTANTS_DIR, ORG_MODULE_SHADERS_DIR };
	const std::vector<std::wstring> defines = { L"BuildPureComputeDispatchArgsCS=CSMain" };
	auto shader = slab_gpu_test::CompileComputeShader(path.c_str(), includes, defines, nullptr, L"cs_6_6");
	std::error_code ignored;
	std::filesystem::remove(path, ignored);
	return shader;
}

struct Args {
	uint32_t x = 0, y = 0, z = 0;
};

class ArgsKernel {
public:
	ArgsKernel() {
		bool isWarp = false;
		m_device = slab_gpu_test::TestDevice(isWarp);
		D3D12_ROOT_PARAMETER1 constants{};
		constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		constants.Constants = { 4, 0, kRootConstants };
		D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
		desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
		desc.Desc_1_1 = { 1, &constants, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED };
		ComPtr<ID3DBlob> blob, errors;
		Check(D3D12SerializeVersionedRootSignature(&desc, &blob, &errors), "root signature");
		Check(m_device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&m_root)), "root");
		D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
		Check(m_device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&m_heap)), "descriptor heap");
		Check(m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence)), "fence");
		const std::vector<uint8_t> shader = CompileArgsShader();
		D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline{};
		pipeline.pRootSignature = m_root.Get();
		pipeline.CS = { shader.data(), shader.size() };
		Check(m_device->CreateComputePipelineState(&pipeline, IID_PPV_ARGS(&m_pipeline)), "pipeline");
	}

	// The arguments the kernel writes for `count` records, as CullClusterFrontier's pass sets it up.
	Args Build(uint32_t count, uint32_t threadsPerGroup, uint32_t countLimit) {
		auto counter = MakeBuffer(m_device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ);
		void* memory = nullptr;
		Check(counter->Map(0, nullptr, &memory), "map counter");
		std::memcpy(memory, &count, sizeof(count));
		counter->Unmap(0, nullptr);
		auto args = MakeBuffer(m_device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		auto readback = MakeBuffer(m_device, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST);

		D3D12_CPU_DESCRIPTOR_HANDLE slot = m_heap->GetCPUDescriptorHandleForHeapStart();
		D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
		srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
		srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		srv.Buffer.NumElements = 1;
		srv.Buffer.StructureByteStride = sizeof(uint32_t);
		m_device->CreateShaderResourceView(counter.Get(), &srv, slot);
		slot.ptr += m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
		uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
		uav.Buffer.NumElements = 1;
		uav.Buffer.StructureByteStride = sizeof(Args);
		m_device->CreateUnorderedAccessView(args.Get(), nullptr, &uav, slot);

		// clodPureComputeCullingRootConstants.h: CLOD_PC_DISPATCH_*.
		std::array<uint32_t, kRootConstants> constants{};
		constants[20] = 0u; // COUNTER_DESCRIPTOR_INDEX
		constants[21] = 1u; // ARGS_DESCRIPTOR_INDEX
		constants[22] = threadsPerGroup;
		constants[26] = countLimit;

		ComPtr<ID3D12CommandAllocator> allocator;
		Check(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator)), "allocator");
		ComPtr<ID3D12GraphicsCommandList> list;
		Check(m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "list");
		ID3D12DescriptorHeap* heaps[] = { m_heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		list->SetComputeRootSignature(m_root.Get());
		list->SetPipelineState(m_pipeline.Get());
		list->SetComputeRoot32BitConstants(0, kRootConstants, constants.data(), 0);
		list->Dispatch(1, 1, 1);
		D3D12_RESOURCE_BARRIER barrier{};
		barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		barrier.Transition = { args.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
		list->ResourceBarrier(1, &barrier);
		list->CopyBufferRegion(readback.Get(), 0, args.Get(), 0, sizeof(Args));
		Check(list->Close(), "close");
		ID3D12CommandQueue* const queue = slab_gpu_test::TestQueue(m_device);
		ID3D12CommandList* lists[] = { list.Get() };
		queue->ExecuteCommandLists(1, lists);
		Check(queue->Signal(m_fence.Get(), ++m_fenceValue), "signal");
		Check(m_fence->SetEventOnCompletion(m_fenceValue, nullptr), "wait");
		Check(m_device->GetDeviceRemovedReason(), "device removed");

		Args result;
		Check(readback->Map(0, nullptr, &memory), "map readback");
		std::memcpy(&result, memory, sizeof(result));
		readback->Unmap(0, nullptr);
		return result;
	}

private:
	ID3D12Device* m_device = nullptr;
	ComPtr<ID3D12RootSignature> m_root;
	ComPtr<ID3D12DescriptorHeap> m_heap;
	ComPtr<ID3D12PipelineState> m_pipeline;
	ComPtr<ID3D12Fence> m_fence;
	uint64_t m_fenceValue = 0;
};

bool Valid(const Args& args, uint32_t count, uint32_t threadsPerGroup) {
	return args.x <= kMaxGroups && args.y <= kMaxGroups && args.z <= kMaxGroups &&
		uint64_t{ args.x } * args.y * args.z * threadsPerGroup >= count;
}

int Run() {
	// CullClusterFrontier (ComputeCullingCommands.cpp): 64 / the default phase 1 expansion factor 16, and the default
	// clodVisibleClusterCapacity.
	constexpr uint32_t kThreads = 4, kLimit = 4'000'000;
	ArgsKernel kernel;
	const Args fewGroups = kernel.Build(1000, kThreads, kLimit);
	if (!Valid(fewGroups, 1000, kThreads) || fewGroups.x * fewGroups.y * fewGroups.z != 250u) {
		std::printf("CONTROL broken: 1000 records in groups of 4 gave %u x %u x %u groups, expected 250\n", fewGroups.x, fewGroups.y, fewGroups.z);
		return 2;
	}
	std::puts("CONTROL ok");
	constexpr uint32_t kCount = 300'000;
	const Args large = kernel.Build(kCount, kThreads, kLimit);
	if (!Valid(large, kCount, kThreads)) {
		std::printf("BUG clodrt-F3: expected at most %u groups in each dimension that cover %u records, got %u x %u x %u\n", kMaxGroups, kCount, large.x, large.y,
			large.z);
		return 1;
	}
	std::puts("PASS clodrt-F3");
	return 0;
}

} // namespace

int main() {
	int result = 2;
	try {
		result = Run();
	} catch (const std::exception& e) {
		std::printf("setup threw: %s\n", e.what());
	}
	std::fflush(stdout);
	return result;
}
