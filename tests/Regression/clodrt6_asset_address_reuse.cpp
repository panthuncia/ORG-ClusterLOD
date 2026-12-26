// Review round 6, 2026-12-26, area clodrt, F1: a new mesh whose asset lies where a freed mesh's asset lay must still be uploaded.
//
// CLodGeometryStore keys its registered meshes by the asset's address and never erases one, while it holds no reference to the asset.
// The host frees meshes (SARP's terrain on a worldspace change, a replaced scene), and the allocator gives the address out again.
// The device is WARP and gets no command list: it only backs the store's buffers. The memory of the freed asset is reused on purpose, so
// that the outcome does not depend on the heap. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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
using namespace org::clod; // the hierarchy types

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

ClusterLODPrebuiltData OneGroupData() {
	ClusterLODPrebuiltData data;
	ClusterLODGroup group{};
	group.bounds.radius = 1.0f;
	group.segmentCount = 1;
	group.meshletCount = 1;
	group.parentGroupId = -1;
	data.groups = { group };
	ClusterLODGroupSegment segment{};
	segment.refinedGroup = -1;
	segment.meshletCount = 1;
	data.segments = { segment };
	data.groupChunks.resize(1);
	ClusterLODNode node{};
	node.range.isGroup = CLOD_NODE_SEGMENT_LEAF;
	data.nodes = { node };
	data.lodNodeRanges = { { 0u, 1u } };
	data.lodLevelRoots = { 0u };
	data.maxDepth = 1;
	return data;
}

// An asset in the given memory, destroyed but not given back when the last reference goes.
std::shared_ptr<clod::CLodMeshAsset> AssetAt(void* memory) {
	auto* asset = new (memory) clod::CLodMeshAsset(std::optional<ClusterLODPrebuiltData>(OneGroupData()));
	return std::shared_ptr<clod::CLodMeshAsset>(asset, [](clod::CLodMeshAsset* a) { std::destroy_at(a); });
}

// What MeshManager::AddMesh does with a mesh that has geometry: the check, then the registration.
clod::CLodMeshCheck Add(clod::CLodGeometryStore& store, const std::shared_ptr<clod::CLodMeshAsset>& asset, uint64_t identity) {
	std::lock_guard lock(store.AuthoringMutex());
	const clod::CLodMeshCheck check = store.CheckMesh(*asset, false, true, identity);
	if (check != clod::CLodMeshCheck::Ok) return check;
	clod::CLodMeshRegistration registration;
	registration.asset = asset;
	registration.meshIdentity = identity;
	return store.RegisterMesh(registration) ? clod::CLodMeshCheck::Ok : clod::CLodMeshCheck::Invalid;
}

int TestAddressReuse() {
	alignas(clod::CLodMeshAsset) static std::byte first[sizeof(clod::CLodMeshAsset)];
	alignas(clod::CLodMeshAsset) static std::byte second[sizeof(clod::CLodMeshAsset)];
	clod::CLodGeometryStore store;

	auto freed = AssetAt(first);
	const std::weak_ptr<clod::CLodMeshAsset> watch = freed;
	const auto other = AssetAt(second);
	const auto firstAdd = Add(store, freed, 1), otherAdd = Add(store, other, 2);
	const auto again = Add(store, other, 2);
	freed.reset();
	if (firstAdd != clod::CLodMeshCheck::Ok || otherAdd != clod::CLodMeshCheck::Ok || again != clod::CLodMeshCheck::AlreadyUploaded) {
		std::printf("CONTROL broken: new assets gave %d and %d (expected 0), one added twice gave %d (expected %d)\n", static_cast<int>(firstAdd),
			static_cast<int>(otherAdd), static_cast<int>(again), static_cast<int>(clod::CLodMeshCheck::AlreadyUploaded));
		return kBroken;
	}
	if (!watch.expired()) {
		std::puts("PASS clodrt-F1: the store keeps a registered asset alive, so its address can't be given out again");
		return kPass;
	}
	std::puts("CONTROL ok");

	const auto fresh = AssetAt(first);
	const auto freshAdd = Add(store, fresh, 3);
	if (freshAdd != clod::CLodMeshCheck::Ok) {
		std::printf("BUG clodrt-F1: expected the new asset to be uploaded (0), got %d (AlreadyUploaded is %d): it is taken for the freed one\n",
			static_cast<int>(freshAdd), static_cast<int>(clod::CLodMeshCheck::AlreadyUploaded));
		return kBug;
	}
	std::puts("PASS clodrt-F1");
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
	return TestAddressReuse();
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
