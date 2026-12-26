// Review round 7, 2026-12-26, area clodrt, F2: the store must not hand out a template for an asset it refused to register.
//
// RegisterMesh fails for a hierarchy root whose part isn't registered (and for exhausted index space). CreateStaticTemplates then still
// returns a valid row for that asset, with CLod metadata row 0: whichever mesh came first is drawn in its place. The device is WARP and
// gets no command list: it only backs the store's buffers. Returns 0 pass, 1 bug, 2 broken control or setup.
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

#include <ORGModuleServices/Buffers/BufferView.h>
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

std::shared_ptr<clod::CLodMeshAsset> MakeAsset(ClusterLODPrebuiltData data) {
	return std::make_shared<clod::CLodMeshAsset>(std::optional<ClusterLODPrebuiltData>(std::move(data)));
}

// As MeshManager::AddMeshesBulk, then AddStaticMeshTemplatesBulk: a refused registration does not keep the mesh out of the second.
bool Register(clod::CLodGeometryStore& store, const std::shared_ptr<clod::CLodMeshAsset>& asset, uint64_t identity,
	std::vector<const clod::CLodMeshAsset*> parts = {}) {
	std::lock_guard lock(store.AuthoringMutex());
	clod::CLodMeshRegistration registration;
	registration.asset = asset;
	registration.meshIdentity = identity;
	registration.portalParts = std::move(parts);
	return store.RegisterMesh(registration);
}

clod::CLodTemplateRegistration Template(clod::CLodGeometryStore& store, const clod::CLodMeshAsset* asset) {
	clod::CLodStaticTemplateDesc desc;
	desc.asset = asset;
	const auto created = store.CreateStaticTemplates(std::span<const clod::CLodStaticTemplateDesc>(&desc, 1u));
	return created.empty() ? clod::CLodTemplateRegistration{} : created[0];
}

// The largest node range the store could still give out.
size_t LargestFreeNodeRange(const clod::CLodGeometryStore& store) {
	std::lock_guard lock(store.AuthoringMutex());
	size_t fits = 0;
	for (size_t step = size_t{ 1 } << 32; step != 0; step >>= 1) {
		clod::CLodMeshTableBytes bytes;
		bytes.nodes = fits + step;
		if (store.CanAllocate(bytes)) fits += step;
	}
	return fits;
}

int TestRefusedAsset() {
	clod::CLodGeometryStore store;
	{
		// The template table starts with room for one row, and CreateStaticTemplates only asks for more. Adding rows grows it.
		std::lock_guard lock(store.AuthoringMutex());
		std::vector<std::unique_ptr<org::BufferView>> rows;
		for (int i = 0; i < 8; ++i) rows.push_back(store.AddTemplateRow({}));
		for (const auto& row : rows) store.ReleaseTemplateRow(row.get());
	}
	const auto first = MakeAsset(OneGroupData());
	const auto missingPart = MakeAsset(OneGroupData()); // never registered
	ClusterLODPrebuiltData rootData = OneGroupData();
	ClusterLODAssemblyInstance portal{};
	portal.flags = CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL; // stackDepth 0: the first part
	portal.transformIndex = CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
	rootData.assemblyInstances = { portal };
	const auto root = MakeAsset(std::move(rootData));

	const bool firstRegistered = Register(store, first, 1);
	const auto firstTemplate = Template(store, first.get());
	const size_t freeBefore = LargestFreeNodeRange(store);
	const bool rootRegistered = Register(store, root, 2, { missingPart.get() });
	const size_t freeAfter = LargestFreeNodeRange(store);
	if (!firstRegistered || !firstTemplate.valid || rootRegistered || store.IsMeshRegistered(root.get())) {
		std::printf("CONTROL broken: first mesh registered %d (expected 1) with a valid template %d (expected 1), root without its part registered %d "
					"(expected 0)\n",
			firstRegistered, firstTemplate.valid, rootRegistered);
		return kBroken;
	}
	const auto rootTemplate = Template(store, root.get());
	if (rootTemplate.pendingResources) {
		std::puts("CONTROL broken: the template table has no room for a second row");
		return kBroken;
	}
	std::puts("CONTROL ok");

	if (rootTemplate.valid) {
		std::printf("BUG clodrt-F2: expected no valid template for the refused root, got template %u, which draws CLod metadata row 0\n",
			rootTemplate.meshTemplateIndex);
		return kBug;
	}
	if (freeBefore != freeAfter) {
		std::printf("BUG clodrt-F2: expected the refused root to keep no node range, got a largest free range of %zu bytes, before %zu\n", freeAfter,
			freeBefore);
		return kBug;
	}
	std::puts("PASS clodrt-F2");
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
	return TestRefusedAsset();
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
