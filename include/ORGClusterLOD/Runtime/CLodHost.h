#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodRuntime.h>

namespace org::modules {
	class IModuleHost;
	class IDebugPanelService;
	class IModulePipelineService;
	class IShaderInterfaceService;
	struct PipelineShaderDefine;
}
namespace org::runtime { class IDescriptorService; }
namespace org::services::memory { class MemoryShares; }
namespace org { class RenderPass; class RenderPassBuilder; }

// What CLod's runtime asks of its host, in one object the host installs before CLod runs (CLodHostServices), and the accessors
// CLod's code reads it through. Nothing here falls back to a particular host: a host that installed nothing gets an exception
// from the first accessor that needs a service. Every function here is safe to call from any thread.
namespace org::clod {

	// The prefix CLod's shaders are named and included under: its shader root.
	inline constexpr std::string_view kShaderPrefix = "CLodShaders/";
	// The prefix of the host's implementations of the module's HLSL interfaces (clod_*.hlsli): the module's shaders include them
	// under it, and the host registers it for the folder its implementations are in.
	inline constexpr std::string_view kHostShaderPrefix = "CLodHost/";

	class ICLodFrameSource;
	class ICLodInstanceChanges;
	class ICLodPublishedState;
	struct CLodDisplacementVariant;

	// What a host's measurement asks of streaming, as bits (CLodHostServices::streamingHold).
	enum CLodStreamingHold : uint32_t {
		CLodStreamingHoldNone = 0,
		CLodStreamingHoldService = 1u << 0,    // Streaming's service (loads, evictions) pauses.
		CLodStreamingHoldReadbacks = 1u << 1,  // No new feedback readbacks start, so sampled frames repeat exactly.
	};

	// How far the host's frames have come, counted from the host's start and never lower than before.
	struct CLodFrameProgress {
		uint64_t submitted = 0; // whose work was all handed to the queues
		uint64_t finished = 0;  // whose work, and that of all before them, has ended on every queue
	};

	struct CLodHostServices {
		// Required. The module host CLod reaches its services through (ORGModuleServices/Modules/):
		// - IModulePipelineService (required): the pipelines and command signatures CLod's passes declare;
		// - IShaderInterfaceService (required): the host's implementations of CLod's shader interfaces (CLodShaderInterfaces.h,
		//   clod.material and the optional ones), registered by the host;
		// - ISettingsService: CLod's settings (their declared defaults without it, CLodSettings.h);
		// - ITelemetryService: gauges and counters (dropped without it);
		// - IDebugPanelService: CLod's debug panels (CLod keeps its own without it);
		// - IFileReadService: disk streaming's reads.
		// The host must outlive its use.
		org::modules::IModuleHost* moduleHost = nullptr;
		// The folder the host staged CLod's shaders in (clod_stage_module_shaders), which CLod registers as its shader root
		// (kShaderPrefix) with the host's pipeline service at install. Empty: the host registered the root itself.
		std::filesystem::path shaderDirectory;
		// Required. What a frame-graph build declares from (ORGClusterLOD/Runtime/CLodFrame.h). Each frame's CLodFrame itself travels in
		// the frame's host data (ReadCLodFrame).
		std::shared_ptr<const ICLodFrameSource> frameSource;
		// Required. What CLod's CPU work runs on (CLodRuntime.h).
		std::shared_ptr<ICLodTaskRunner> taskRunner;
		// Required. The device CLod creates its objects on (timelines, the disk streaming pipeline).
		std::function<rhi::Device()> device;
		// Required. How streaming's residency bitset reaches frames, and the host's published buffers culling declares
		// (CLodPublishedState.h).
		std::shared_ptr<const ICLodPublishedState> publishedState;
		// Required, from any thread. What streaming takes away is not used again before the frames that may name it have finished. At
		// most one frame may be in the making that is not counted as submitted.
		std::function<CLodFrameProgress()> frameProgress;
		// The defines the host's implementations of CLod's shading interfaces compile with (clod.material.shade in the AVBOIT
		// shading pass and the deep visibility resolve), for a frame's host pipeline flags (CLodFrame::hostPipelineFlags). They are
		// part of the pipelines CLod requests, so they must depend on nothing but the flags. Empty: no defines.
		std::function<std::vector<org::modules::PipelineShaderDefine>(uint32_t hostPipelineFlags)> shadingDefines;
		// Required. A raster bucket's traits (CLodRasterBucketTrait bits, CLodRasterBucketTraits.h) for the host raster flags that
		// key it (CLodFrame::rasterBucketFlags). Part of the raster pipelines' keys: it must depend on nothing but the flags.
		std::function<uint32_t(uint32_t hostRasterFlags)> rasterBucketTraits;
		// The defines the host's implementation of clod.material compiles with for a raster bucket, beyond the traits' (CLod adds
		// PSO_ALPHA_TEST, PSO_DOUBLE_SIDED, PSO_GEOMETRIC_DISPLACEMENT and PSO_SKINNED itself). Same rule as rasterBucketTraits.
		// Empty: no defines.
		std::function<std::vector<org::modules::PipelineShaderDefine>(uint32_t hostRasterFlags)> rasterBucketDefines;
		// A CLodRasterBucketTraitShadingVariant bucket's geometry flags: the host raster flags whose pipelines draw it in every pass
		// but AVBOIT's (visibility, shadow, software and deep visibility raster). Same rule as rasterBucketTraits. Empty: the
		// flags themselves.
		std::function<uint32_t(uint32_t hostRasterFlags)> rasterBucketGeometryFlags;
		// The instance changes the shadow writer reads when its build gave none (CLodBuildContext::Inputs::movedShadowCasters): the
		// host's own query over this frame's moved shadow casters, made on the host's render thread. Empty: none.
		std::function<std::shared_ptr<const ICLodInstanceChanges>()> movedShadowCasters;
		// The descriptor service CLod allocates its own exact views from (ray tracing's TLAS view): the one the host's graphs
		// bind, so the views index the heap its shaders read. Required for ray tracing.
		std::shared_ptr<org::runtime::IDescriptorService> descriptors;
		// The process's memory shares, which the host updates. The page pool and the ray tracing caches report what they hold there and let idle
		// contents go sooner when memory is short. Empty: they keep idle contents for a fixed time.
		std::shared_ptr<org::services::memory::MemoryShares> memoryShares;
		// Debug defines the host adds to one of CLod's pipelines, by the pipeline's name ("CLod.ReyesPatchRaster.PSO"): telemetry
		// blocks in the host's implementations of CLod's shader interfaces, or CLod's own debug blocks the host reads back. Read
		// each time the pipeline is declared, so a debug setting takes effect at the next graph build. Empty: none.
		std::function<std::vector<org::modules::PipelineShaderDefine>(std::string_view pipelineName)> pipelineDebugDefines;
		// Read by streaming each frame: what of it the host's measurement (a GPU counter capture, deterministic sampling) holds,
		// as CLodStreamingHold bits. Empty: nothing.
		std::function<uint32_t()> streamingHold;
		// Read once a frame (TickCLodDisplacementVariants): the variant the host's clod.material.displacement implementation wants
		// to compile with now (CLodDisplacementVariants.h). Every pass that displaces Reyes patches builds it in the background and
		// switches to it once all of them have it. Empty, or a null result: no variant (id 0, no defines).
		std::function<std::shared_ptr<const CLodDisplacementVariant>()> displacementVariant;
		// The host's ray hit test (clod.material.ray, include/clodRayTracingHits.hlsli): the defines every pipeline that traces
		// CLod's ray tracing scene compiles with (CLodHostRayHitDefines), read each time such a pipeline is declared, so a change
		// takes effect at the next graph build the host asks for; and what those pipelines read for it beyond the interface's
		// list, declared by DeclareCLodRayTracing. Empty: no defines, nothing more.
		std::function<std::vector<org::modules::PipelineShaderDefine>()> rayHitDefines;
		std::function<void(org::RenderPassBuilder&)> declareRayHits;
	};

	// Installs the services CLod uses from now on. Throws std::invalid_argument when a required one is missing. Install before
	// CLod runs; a later install (a host replacing another) must happen while CLod is idle, and the services it replaces stay
	// readable until exit.
	void InstallCLodHostServices(CLodHostServices services);
	// Lets go of the raster pipelines and work graphs CLod keeps for the process: they were built on the host's device. A host
	// calls it before it destroys the device it gave CLod, with CLod idle, also when its services stay installed for the next
	// device. InstallCLodHostServices calls it too.
	void ReleaseCLodPipelines();
	bool CLodHostServicesInstalled();
	CLodFrameProgress CLodHostFrameProgress();
	// The installed services. Throws std::logic_error when none are installed.
	const CLodHostServices& InstalledCLodHostServices();

	// The installed module host; null when none is installed.
	org::modules::IModuleHost* CLodModuleHost();
	// The services CLod's code uses, from the installed host. Each throws std::logic_error when none are installed.
	org::modules::IModulePipelineService& CLodPipelineService();
	org::modules::IShaderInterfaceService& CLodShaderInterfaceService();
	// The host's debug panel service, or CLod's own (an ORGModuleServices DefaultDebugPanelService) when the host offers none.
	org::modules::IDebugPanelService& CLodDebugPanelService();
	const ICLodFrameSource& CLodFrameSource();
	const ICLodPublishedState& CLodPublishedState();
	// How many frames the host has in flight: ORG's (org::runtime::OpenRenderGraphSettings::numFramesInFlight), which the host
	// sets for ORG's own uploads. At least 1.
	uint32_t CLodFramesInFlight();
	// CLodHostServices::descriptors. Throws std::logic_error when none is installed.
	org::runtime::IDescriptorService& CLodDescriptorService();
	// CLodHostServices::pipelineDebugDefines for the pipeline; empty without a provider.
	std::vector<org::modules::PipelineShaderDefine> CLodHostPipelineDebugDefines(std::string_view pipelineName);
	// CLodHostServices::rayHitDefines; empty without a provider.
	std::vector<org::modules::PipelineShaderDefine> CLodHostRayHitDefines();
	// CLodHostServices::streamingHold's bits; none without a provider.
	uint32_t CLodHostStreamingHold();
	// CLodHostServices::shadingDefines for the flags; empty without a provider.
	std::vector<org::modules::PipelineShaderDefine> CLodHostShadingDefines(uint32_t hostPipelineFlags);
	// CLodHostServices::movedShadowCasters; null without a provider.
	std::shared_ptr<const ICLodInstanceChanges> CLodDefaultMovedShadowCasters();

	// The host's telemetry service's SetGauge / AddCounter / MaxGauge / Record / Enabled, by the same names; nothing (false)
	// when the host offers none. Profiling scopes and zones (BASIC_TELEMETRY_SCOPE, BT_ZONE_SCOPE) stay on BasicTelemetry.
	void CLodSetGauge(std::string_view name, int64_t value);
	void CLodAddCounter(std::string_view name, int64_t delta = 1);
	void CLodMaxGauge(std::string_view name, int64_t value);
	void CLodRecord(std::string_view name, uint64_t value);
	bool CLodTelemetryEnabled();

	// A setting's current value, through the host's settings service. None when there is no such setting, it is of another kind
	// or the host offers no settings. Integers of any width come back as int64_t, floats as double, enums as their integer.
	std::optional<bool> CLodTryGetBoolSetting(std::string_view name);
	std::optional<int64_t> CLodTryGetIntSetting(std::string_view name);
	std::optional<double> CLodTryGetFloatSetting(std::string_view name);
	std::optional<int64_t> CLodTryGetEnumSettingValue(std::string_view name);

	// What CLod reads its own settings with: the value as above, else the default CLod declares the setting with
	// (MakeCLodSettingDeclarations). So a host without a settings service, or a read before RegisterCLodSettings, gets the
	// declared defaults. Throws std::logic_error naming the setting when CLod declares none of that name and kind.
	bool CLodBoolSetting(std::string_view name);
	int64_t CLodIntSetting(std::string_view name);
	double CLodFloatSetting(std::string_view name);
	int64_t CLodEnumSettingValue(std::string_view name);

	// The same for a setting read again and again (each frame), through the host's ISettingsService::MakeSettingReader. A getter
	// made before the host has the setting returns the declared default until it does. Never empty; throws as above.
	std::function<bool()> CLodBoolSettingGetter(std::string_view name);
	std::function<int64_t()> CLodIntSettingGetter(std::string_view name);
	std::function<double()> CLodFloatSettingGetter(std::string_view name);
	std::function<int64_t()> CLodEnumSettingValueGetter(std::string_view name);

	// Typed forms of the enum reads. E must be the setting's own enum type: the integer is cast to it unchecked.
	template<class E>
	std::optional<E> CLodTryGetEnumSetting(std::string_view name) {
		static_assert(std::is_enum_v<E>, "CLodTryGetEnumSetting reads enum settings");
		const auto value = CLodTryGetEnumSettingValue(name);
		if (!value) return std::nullopt;
		return static_cast<E>(*value);
	}

	template<class E>
	E CLodEnumSetting(std::string_view name) {
		static_assert(std::is_enum_v<E>, "CLodEnumSetting reads enum settings");
		return static_cast<E>(CLodEnumSettingValue(name));
	}

	template<class E>
	std::function<E()> CLodEnumSettingGetter(std::string_view name) {
		static_assert(std::is_enum_v<E>, "CLodEnumSettingGetter reads enum settings");
		return [getter = CLodEnumSettingValueGetter(name)]() -> E { return static_cast<E>(getter()); };
	}

} // namespace org::clod
