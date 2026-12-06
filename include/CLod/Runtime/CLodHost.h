#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <CLod/Runtime/CLodRuntime.h>

namespace org::modules {
	class IModuleHost;
	class IDebugPanelService;
	class IModulePipelineService;
	class IShaderInterfaceService;
	struct PipelineShaderDefine;
}
namespace org::runtime { class IDescriptorService; }
namespace org { class RenderPass; }

// What CLod's runtime asks of its host, in one object the host installs before CLod runs (CLodHostServices), and the accessors
// CLod's code reads it through. Nothing here falls back to a particular host: a host that installed nothing gets an exception
// from the first accessor that needs a service. Every function here is safe to call from any thread.
namespace clod {

	class ICLodFrameSource;
	class ICLodInstanceChanges;
	class ICLodPublishedState;

	// What a host's measurement asks of streaming, as bits (CLodHostServices::streamingHold).
	enum CLodStreamingHold : uint32_t {
		CLodStreamingHoldNone = 0,
		CLodStreamingHoldService = 1u << 0,    // Streaming's service (loads, evictions) pauses.
		CLodStreamingHoldReadbacks = 1u << 1,  // No new feedback readbacks start, so sampled frames repeat exactly.
	};

	// What a CLod pass that runs the host's shading (the AVBOIT shading in hardware raster, the deep visibility resolve) knows
	// of the lighting its frame wants; the host writes it into its own root constant slots (CLodHostServices::writeShadingConstants).
	struct CLodShadingState {
		bool shadows = false;         // shadowed lights (the virtual shadow map)
		bool punctualLights = false;  // point and spot lights
	};

	struct CLodHostServices {
		// Required. The module host CLod reaches its services through (ORGModuleServices/Modules/):
		// - IModulePipelineService (required): the pipelines and command signatures CLod's passes declare;
		// - IShaderInterfaceService (required): the host's implementations of CLod's shader interfaces (CLodShaderInterfaces.h,
		//   clod.material.v1 and the optional ones), registered by the host;
		// - ISettingsService: CLod's settings (none without it);
		// - ITelemetryService: gauges and counters (dropped without it);
		// - IDebugPanelService: CLod's debug panels (CLod keeps its own without it);
		// - IFileReadService: disk streaming's reads.
		// The host must outlive its use.
		org::modules::IModuleHost* moduleHost = nullptr;
		// Required. Where CLod's passes read their frames from (CLod/Runtime/CLodFrame.h).
		std::shared_ptr<const ICLodFrameSource> frameSource;
		// Required. What CLod's CPU work runs on (CLodRuntime.h).
		std::shared_ptr<ICLodTaskRunner> taskRunner;
		// Required. The device CLod creates its objects on (timelines, the disk streaming pipeline).
		std::function<rhi::Device()> device;
		// Required. How streaming's residency bitset reaches frames, and the host's published buffers culling declares
		// (CLodPublishedState.h).
		std::shared_ptr<const ICLodPublishedState> publishedState;
		// The defines the host's implementations of CLod's shading interfaces compile with (the AVBOIT shading pass's oit.shading
		// and the deep visibility resolve's lighting), for a frame's host pipeline flags (CLodFrame::hostPipelineFlags). They are
		// part of the pipelines CLod requests, so they must depend on nothing but the flags. Empty: no defines.
		std::function<std::vector<org::modules::PipelineShaderDefine>(uint32_t hostPipelineFlags)> shadingDefines;
		// Required. A raster bucket's traits (CLodRasterBucketTrait bits, CLodRasterBucketTraits.h) for the host raster flags that
		// key it (CLodFrame::rasterBucketFlags). Part of the raster pipelines' keys: it must depend on nothing but the flags.
		std::function<uint32_t(uint32_t hostRasterFlags)> rasterBucketTraits;
		// The defines the host's implementation of clod.material.v1 compiles with for a raster bucket, beyond the traits' (CLod adds
		// PSO_ALPHA_TEST, PSO_DOUBLE_SIDED, PSO_GEOMETRIC_DISPLACEMENT and PSO_SKINNED itself). Same rule as rasterBucketTraits.
		// Empty: no defines.
		std::function<std::vector<org::modules::PipelineShaderDefine>(uint32_t hostRasterFlags)> rasterBucketDefines;
		// The instance changes the shadow writer reads when its build gave none (CLodBuildContext::Inputs::movedShadowCasters): the
		// host's own query over this frame's moved shadow casters, made on the host's render thread. Empty: none.
		std::function<std::shared_ptr<const ICLodInstanceChanges>()> movedShadowCasters;
		// The descriptor service CLod allocates its own exact views from (ray tracing's TLAS view): the one the host's graphs
		// bind, so the views index the heap its shaders read. Required for ray tracing.
		std::shared_ptr<org::runtime::IDescriptorService> descriptors;
		// Required. Makes the pass that builds a view's linear depth pyramid from its linear depth (the pyramid two-phase
		// occlusion culling reads). CLod schedules a new one after each raster phase; it runs on the compute queue.
		std::function<std::shared_ptr<org::RenderPass>()> makeLinearDepthDownsamplePass;
		// Debug defines the host adds to one of CLod's pipelines, by the pipeline's name ("CLod.ReyesPatchRaster.PSO"): telemetry
		// blocks in the host's implementations of CLod's shader interfaces, or CLod's own debug blocks the host reads back. Read
		// each time the pipeline is declared, so a debug setting takes effect at the next graph build. Empty: none.
		std::function<std::vector<org::modules::PipelineShaderDefine>(std::string_view pipelineName)> pipelineDebugDefines;
		// Read by streaming each frame: what of it the host's measurement (a GPU counter capture, deterministic sampling) holds,
		// as CLodStreamingHold bits. Empty: nothing.
		std::function<uint32_t()> streamingHold;
		// Writes the host's lighting constants for its shading interfaces (the AVBOIT shading pass's oit.shading and the deep
		// visibility resolve's lighting) into a pass's UintRootConstant block, before CLod writes its own slots. The host's slots
		// must not be ones CLod's passes use. Empty: none.
		std::function<void(std::span<uint32_t> miscConstants, const CLodShadingState& state)> writeShadingConstants;
	};

	// Installs the services CLod uses from now on. Throws std::invalid_argument when a required one is missing. Install before
	// CLod runs; a later install (a host replacing another) must happen while CLod is idle, and the services it replaces stay
	// readable until exit.
	void InstallCLodHostServices(CLodHostServices services);
	bool CLodHostServicesInstalled();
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
	// CLodHostServices::descriptors. Throws std::logic_error when none is installed.
	org::runtime::IDescriptorService& CLodDescriptorService();
	// CLodHostServices::makeLinearDepthDownsamplePass's pass. Throws std::logic_error when none is installed.
	std::shared_ptr<org::RenderPass> CLodMakeLinearDepthDownsamplePass();
	// CLodHostServices::pipelineDebugDefines for the pipeline; empty without a provider.
	std::vector<org::modules::PipelineShaderDefine> CLodHostPipelineDebugDefines(std::string_view pipelineName);
	// CLodHostServices::streamingHold's bits; none without a provider.
	uint32_t CLodHostStreamingHold();
	// CLodHostServices::writeShadingConstants; nothing without a provider.
	void CLodWriteHostShadingConstants(std::span<uint32_t> miscConstants, const CLodShadingState& state);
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

	// For a setting read again and again (each frame): the host's ISettingsService::MakeSettingReader, made once. Empty when
	// there is no such setting or the host offers no settings; a value of another kind reads as false / 0.
	std::function<bool()> CLodBoolSettingGetter(std::string_view name);
	std::function<int64_t()> CLodIntSettingGetter(std::string_view name);
	std::function<double()> CLodFloatSettingGetter(std::string_view name);
	std::function<int64_t()> CLodEnumSettingValueGetter(std::string_view name);

	// Typed forms of the two enum reads. E must be the setting's own enum type: the integer is cast to it unchecked.
	template<class E>
	std::optional<E> CLodTryGetEnumSetting(std::string_view name) {
		static_assert(std::is_enum_v<E>, "CLodTryGetEnumSetting reads enum settings");
		const auto value = CLodTryGetEnumSettingValue(name);
		if (!value) return std::nullopt;
		return static_cast<E>(*value);
	}

	template<class E>
	std::function<E()> CLodEnumSettingGetter(std::string_view name) {
		static_assert(std::is_enum_v<E>, "CLodEnumSettingGetter reads enum settings");
		auto getter = CLodEnumSettingValueGetter(name);
		if (!getter) return {};
		return [getter = std::move(getter)]() -> E { return static_cast<E>(getter()); };
	}

} // namespace clod
