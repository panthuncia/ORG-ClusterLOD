// A host that shuts down and starts again in the same process installs its services again (InstallCLodHostServices). The raster
// pipelines CLod hands out afterwards must come from the new host's pipeline service: the old ones were made on a device that is
// gone. That must hold too when the new service lies at the old one's address, as a member, a static or a reused heap block does
// (BasicRenderer's service is a static, so it always does).
// Expected value: CLodHost.h, "Installs the services CLod uses from now on ... a later install (a host replacing another)", and
// CLodRasterPipelines.cpp, "a host set later builds its own".
// CPU only: the services are fakes and nothing is compiled. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Runtime/CLodRasterPipelines.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>

namespace clod = org::clod;
namespace modules = org::modules;

namespace {

// A pipeline that knows which host's device it stands for.
class HostPipeline final : public modules::IPipelineSource {
public:
	explicit HostPipeline(int host) : m_host(host) {}
	std::shared_ptr<const org::PipelineStatePayload> Bound() const override { return nullptr; }
	const org::PipelineStatePayload* Peek() const noexcept override { return nullptr; }
	int Host() const { return m_host; }

private:
	int m_host = 0;
};

class HostPipelines final : public modules::IModulePipelineService {
public:
	explicit HostPipelines(int host) : m_host(host) {}
	bool RegisterShaderRoot(const modules::ShaderRootDesc&) override { return true; }
	modules::ModulePipeline DeclarePipeline(const modules::ComputePipelineDesc&) override { return Make(); }
	modules::ModulePipeline DeclarePipeline(const modules::GraphicsPipelineDesc&) override { return Make(); }
	modules::ModuleCommandSignature DeclareCommandSignature(const modules::CommandSignatureDesc&) override { return {}; }
	modules::ModulePipeline RequestPipeline(const modules::ComputePipelineDesc&) override { return Make(); }
	modules::ModulePipeline RequestPipeline(const modules::GraphicsPipelineDesc&) override { return Make(); }

private:
	modules::ModulePipeline Make() { return modules::ModulePipeline(std::make_shared<const HostPipeline>(m_host)); }
	int m_host = 0;
};

class NoFrames final : public clod::ICLodFrameSource {
public:
	std::shared_ptr<const clod::CLodFrame> ReadBuildSeed() const override { return nullptr; }
	clod::CLodRenderSize BuildRenderSize() const override { return {}; }
};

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

void Install(modules::DefaultModuleHost& host, HostPipelines& pipelines) {
	host.Provide<modules::IModulePipelineService>(&pipelines);
	clod::CLodHostServices services;
	services.moduleHost = &host;
	services.frameSource = std::make_shared<NoFrames>();
	services.taskRunner = std::make_shared<NoTasks>();
	services.device = [] { return rhi::Device{}; };
	services.publishedState = std::make_shared<NoPublishedState>();
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

int HostOf(const modules::ModulePipeline& pipeline) {
	const auto* source = static_cast<const HostPipeline*>(pipeline.Identity());
	return source ? source->Host() : 0;
}

modules::ModulePipeline Hardware() {
	return clod::CLodRequestHardwareRasterPipeline(clod::CLodRasterOutputKind::VisibilityBuffer, 0u, false);
}
modules::ModulePipeline Software() {
	return clod::CLodRequestSoftwareRasterPipeline(0u, clod::CLodRasterOutputKind::VisibilityBuffer);
}

int Run() {
	// Module hosts outlive the test: only the pipeline service is made again.
	static modules::DefaultModuleHost hosts[3];
	static HostPipelines elsewhere(3);
	static std::optional<HostPipelines> service;

	service.emplace(1);
	const void* const firstAddress = &*service;
	Install(hosts[0], *service);
	const auto first = Hardware();
	const bool firstHost = HostOf(first) == 1 && HostOf(Software()) == 1 && Hardware().Identity() == first.Identity();
	Install(hosts[2], elsewhere);
	if (!firstHost || HostOf(Hardware()) != 3 || HostOf(Software()) != 3) {
		std::printf("CONTROL broken: a host's raster pipelines do not come from its own service\n");
		return 2;
	}
	std::printf("CONTROL ok\n");

	// The first host goes and starts again.
	service.reset();
	service.emplace(2);
	if (&*service != firstAddress) {
		std::printf("CONTROL broken: the new service is not where the old one was\n");
		return 2;
	}
	Install(hosts[1], *service);
	const int hardware = HostOf(Hardware());
	const int software = HostOf(Software());
	if (hardware != 2 || software != 2) {
		std::printf("BUG restart pipelines: expected the raster pipelines of host 2, got hardware from host %d and software from host %d\n", hardware, software);
		return 1;
	}

	// A host that keeps its services and makes its device again: the kept pipelines go when it says so, and only then.
	const auto kept = Hardware();
	const auto keptSoftware = Software();
	if (Hardware().Identity() != kept.Identity() || Software().Identity() != keptSoftware.Identity()) {
		std::printf("BUG restart pipelines: a raster pipeline is made again for every request\n");
		return 1;
	}
	clod::ReleaseCLodPipelines();
	if (Hardware().Identity() == kept.Identity() || Software().Identity() == keptSoftware.Identity()) {
		std::printf("BUG restart pipelines: a raster pipeline survived ReleaseCLodPipelines\n");
		return 1;
	}
	std::printf("PASS restart pipelines\n");
	return 0;
}

} // namespace

int main() {
	try {
		return Run();
	} catch (const std::exception& error) {
		std::printf("CONTROL broken: %s\n", error.what());
		return 2;
	}
}
