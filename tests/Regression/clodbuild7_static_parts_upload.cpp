// Review round 7, 2026-12-26, area clodbuild, F1: a skinned mesh of which some triangles follow no bone must still be uploaded.
//
// Since cache schema 87 the builder flags a node that lists bones and also holds clusters without any (CLOD_NODE_SKINNING_FLAG_STATIC_PARTS).
// CLodGeometryStore::CheckMesh, which MeshManager::AddMesh asks before it uploads a mesh, must accept that flag.
// The device is WARP and gets no command list: it only backs the store's buffers. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <DirectXMath.h>
#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <OpenRenderGraph/Runtime.h>
#include <Render/Runtime/ITaskService.h>
#include <Render/Runtime/ScopedActiveGraphServices.h>
#include <Render/Runtime/UploadPolicyServiceAccess.h>
#include <Render/Runtime/IUploadPolicyService.h>

#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include <ORGClusterLOD/CLodMeshAsset.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStorage.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>

namespace {

namespace clod = org::clod;
namespace modules = org::modules;
using namespace org::clod;
using DirectX::XMFLOAT3;
using DirectX::XMFLOAT4;
using DirectX::XMUINT4;

constexpr int kPass = 0, kBug = 1, kBroken = 2;

// ---- The host, as Regression/clodrt_streaming_tests.cpp makes it.

class InlineTaskService final : public org::runtime::ITaskService {
	struct Scope final : org::runtime::ITaskScope {
		void Cancel() noexcept override {}
		void Wait() override {}
		void CancelAndWait() override {}
		bool Idle() const noexcept override { return true; }
	};

public:
	void ParallelFor(std::string_view, size_t count, std::function<void(size_t)> func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	void ParallelForLimited(std::string_view, size_t count, size_t, std::function<void(size_t)> func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	std::shared_ptr<org::runtime::ITaskScope> CreateScope(std::string_view) override { return std::make_shared<Scope>(); }
	bool Submit(const std::shared_ptr<org::runtime::ITaskScope>&, org::runtime::TaskPriority, std::string_view, std::function<void()>&& func) override {
		func();
		return true;
	}
	bool ScheduleAfter(const std::shared_ptr<org::runtime::ITaskScope>&, std::chrono::steady_clock::duration delay, org::runtime::TaskPriority,
		std::string_view, std::function<void()>&& func) override {
		std::this_thread::sleep_for(delay);
		func();
		return true;
	}
};

class NoPipelines final : public modules::IModulePipelineService {
public:
	bool RegisterShaderRoot(const modules::ShaderRootDesc&) override { return true; }
	modules::ModulePipeline DeclarePipeline(const modules::ComputePipelineDesc&) override { return {}; }
	modules::ModulePipeline DeclarePipeline(const modules::GraphicsPipelineDesc&) override { return {}; }
	modules::ModuleCommandSignature DeclareCommandSignature(const modules::CommandSignatureDesc&) override { return {}; }
};

class NoFrames final : public clod::ICLodFrameSource {
public:
	std::shared_ptr<const clod::CLodFrame> ReadBuildSeed() const override { return nullptr; }
	clod::CLodRenderSize BuildRenderSize() const override { return {}; }
};

// No scheduler: the streaming service never starts, and the test runs its steps.
class NoTasks final : public clod::ICLodTaskRunner {
public:
	std::shared_ptr<clod::ICLodTaskScope> CreateScope(std::string_view) override { return nullptr; }
	bool Submit(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskLane, clod::CLodTaskKind, std::string_view, clod::CLodTask) override { return false; }
	bool SubmitBlockingIo(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskKind, std::string_view, clod::CLodTask, clod::CLodTaskLane,
		clod::CLodTask) override {
		return false;
	}
	void ParallelFor(std::string_view, size_t, const std::function<void(size_t)>&) override {}
	uint32_t BlockingThreadCount() const noexcept override { return 0; }
};

class NoPublishedState final : public clod::ICLodPublishedState {
public:
	std::shared_ptr<clod::ICLodNonResidentBitsBinding> BindNonResidentBits(std::shared_ptr<org::Buffer>) const override { return nullptr; }
	void DeclareCullingInputs(org::RenderPassBuilder&, const clod::CLodPhase&, bool) const override {}
};

void InstallHost(rhi::Device device) {
	static NoPipelines pipelines;
	static modules::DefaultModuleHost host;
	host.Provide<modules::IModulePipelineService>(&pipelines);
	clod::CLodHostServices services;
	services.moduleHost = &host;
	services.frameSource = std::make_shared<NoFrames>();
	services.taskRunner = std::make_shared<NoTasks>();
	services.device = [device] { return device; };
	services.publishedState = std::make_shared<NoPublishedState>();
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

struct SourceMesh {
	std::vector<std::byte> vertices;
	std::vector<uint32_t> indices;
	uint32_t stride = VertexLayout::VertexSize(kVertexNormals);
};

// A bumpy unit sheet of (cells x cells) quads with +z normals.
SourceMesh MakeSheet(uint32_t cells)
{
	SourceMesh mesh;
	for (uint32_t row = 0; row <= cells; ++row) {
		for (uint32_t column = 0; column <= cells; ++column) {
			const float u = static_cast<float>(column) / static_cast<float>(cells), v = static_cast<float>(row) / static_cast<float>(cells);
			const XMFLOAT3 p{ u, v, 0.08f * std::sin(u * 17.0f) * std::cos(v * 13.0f) + 0.02f * std::sin(u * 51.0f + v * 43.0f) };
			const XMFLOAT3 n{ 0.0f, 0.0f, 1.0f };
			const size_t offset = mesh.vertices.size();
			mesh.vertices.resize(offset + mesh.stride);
			std::memcpy(mesh.vertices.data() + offset + VertexLayout::PositionOffset, &p, sizeof(p));
			std::memcpy(mesh.vertices.data() + offset + VertexLayout::NormalOffset, &n, sizeof(n));
		}
	}
	const uint32_t rowStride = cells + 1u;
	for (uint32_t row = 0; row < cells; ++row) {
		for (uint32_t column = 0; column < cells; ++column) {
			const uint32_t a = row * rowStride + column, b = a + 1u, c = a + rowStride, d = c + 1u;
			mesh.indices.insert(mesh.indices.end(), { a, b, d, a, d, c });
		}
	}
	return mesh;
}

ClusterLODBuilderSettings Settings()
{
	ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
	settings.voxelFork = ClusterLODVoxelForkMode::Off; // triangles only
	settings.coveragePreservationMode = ClusterLODCoveragePreservationMode::PrioritizeEdges;
	return settings;
}

// The sheet, skinned to a few bones; the columns from firstStatic on have no weight.
// Skinning vertex: position, normal, joints (2 x uint4), weights (2 x float4).
ClusterLODPrebuiltData SkinnedSheet(uint32_t firstStatic) {
	constexpr uint32_t kCells = 192u; // enough for leaves without any bone
	constexpr uint32_t kStride = 2u * sizeof(XMFLOAT3) + 2u * sizeof(XMUINT4) + 2u * sizeof(XMFLOAT4);
	const SourceMesh sheet = MakeSheet(kCells);
	std::vector<std::byte> skinning(static_cast<size_t>(kCells + 1u) * (kCells + 1u) * kStride);
	for (uint32_t row = 0; row <= kCells; ++row) {
		for (uint32_t column = 0; column <= kCells; ++column) {
			const size_t vertex = static_cast<size_t>(row) * (kCells + 1u) + column;
			std::byte* at = skinning.data() + vertex * kStride;
			const bool follows = column < firstStatic;
			const XMUINT4 joints[2] = { { follows ? column / 64u : 0u, 0u, 0u, 0u }, { 0u, 0u, 0u, 0u } };
			const XMFLOAT4 weights[2] = { { follows ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
			std::memcpy(at, sheet.vertices.data() + vertex * sheet.stride, 2u * sizeof(XMFLOAT3));
			std::memcpy(at + 2u * sizeof(XMFLOAT3), joints, sizeof(joints));
			std::memcpy(at + 2u * sizeof(XMFLOAT3) + sizeof(joints), weights, sizeof(weights));
		}
	}
	return BuildClusterLODArtifactsFromGeometry(
		sheet.vertices, sheet.stride, &skinning, kStride, sheet.indices, {}, kVertexNormals | kVertexSkinned, Settings()).prebuiltData;
}

struct Outcome {
	size_t nodes = 0;
	size_t flagged = 0;      // nodes with the static-parts flag
	size_t inconsistent = 0; // nodes the builder's own rule refuses
	clod::CLodMeshCheck check = clod::CLodMeshCheck::Empty;
};

Outcome Check(clod::CLodGeometryStore& store, ClusterLODPrebuiltData data, uint64_t identity) {
	Outcome outcome;
	outcome.nodes = data.nodes.size();
	for (const ClusterLODNodeSkinningInfo& info : data.nodeSkinningInfos) {
		outcome.flagged += (info.flags & CLOD_NODE_SKINNING_FLAG_STATIC_PARTS) != 0u ? 1u : 0u;
		outcome.inconsistent += ClusterLODNodeSkinningInfoIsConsistent(info) ? 0u : 1u;
	}
	const clod::CLodMeshAsset asset{ std::optional<ClusterLODPrebuiltData>(std::move(data)) };
	std::lock_guard lock(store.AuthoringMutex());
	outcome.check = store.CheckMesh(asset, /*skinned*/ true, /*hasHostGeometry*/ true, identity);
	return outcome;
}

int TestStaticPartsUpload() {
	clod::CLodGeometryStore store;
	const Outcome whole = Check(store, SkinnedSheet(~0u), 1);
	const Outcome half = Check(store, SkinnedSheet(96u), 2);
	if (whole.nodes == 0u || whole.flagged != 0u || whole.inconsistent != 0u || whole.check != clod::CLodMeshCheck::Ok) {
		std::printf("CONTROL broken: the fully weighted sheet has %zu nodes, %zu flagged, %zu inconsistent, and the check gave %d (expected 0)\n", whole.nodes,
			whole.flagged, whole.inconsistent, static_cast<int>(whole.check));
		return kBroken;
	}
	if (half.flagged == 0u || half.inconsistent != 0u) {
		std::printf("CONTROL broken: the half weighted sheet has %zu flagged nodes (expected some) and %zu inconsistent (expected 0)\n", half.flagged, half.inconsistent);
		return kBroken;
	}
	std::puts("CONTROL ok");
	if (half.check != clod::CLodMeshCheck::Ok) {
		std::printf("BUG clodbuild-F1: expected the half weighted sheet to be accepted (0), got %d (Invalid is %d): %zu of its %zu nodes have the static-parts flag\n",
			static_cast<int>(half.check), static_cast<int>(clod::CLodMeshCheck::Invalid), half.flagged, half.nodes);
		return kBug;
	}
	std::puts("PASS clodbuild-F1");
	return kPass;
}

int Run() {
	Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter> warp;
	rhi::DevicePtr device;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) {
		std::puts("no WARP adapter");
		return kBroken;
	}
	rhi::DeviceCreateInfo create{};
	create.backend = rhi::Backend::D3D12;
	create.nativeAdapter = warp.Get();
	create.framesInFlight = 2;
	if (rhi::Failed(rhi::CreateD3D12Device(create, device)) || !device) {
		std::puts("no WARP device");
		return kBroken;
	}
	auto runtime = org::Runtime::Create({ .device = device.Get(), .backend = rhi::Backend::D3D12, .tasks = std::make_shared<InlineTaskService>() });
	InstallHost(device.Get());
	const org::runtime::ScopedActiveGraphServices active(runtime->Uploads().get(), runtime->Descriptors().get());
	// As RendererLifecycle.cpp: a buffer that grows copies its old contents through the policy's upload service.
	const auto policy = org::runtime::CreateDefaultUploadPolicyService(runtime->Uploads());
	policy->Initialize();
	org::runtime::SetActiveUploadPolicyService(policy.get());
	struct Reset { ~Reset() { org::runtime::SetActiveUploadPolicyService(nullptr); } } reset;
	return TestStaticPartsUpload();
}

} // namespace

int main() {
	int result = kBroken;
	try {
		result = Run();
	} catch (const std::exception& e) {
		std::printf("setup threw: %s\n", e.what());
	}
	std::fflush(stdout);
	return result;
}
