// CLod's host services (ORGClusterLOD/Runtime/CLodHost.h): one installed CLodHostServices, read through the accessors, with no fallback to
// any particular host.
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Runtime/CLodRasterBucketTraits.h>
#include <ORGClusterLOD/Runtime/CLodSettings.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <ORGModuleServices/Modules/DebugPanelService.h>
#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGModuleServices/Modules/SettingsService.h>
#include <Render/Runtime/OpenRenderGraphSettings.h>
#include <ORGModuleServices/Modules/ShaderInterfaceService.h>
#include <ORGModuleServices/Modules/TelemetryService.h>

namespace org::clod {

	namespace {

		namespace modules = org::modules;

		// The services as installed, with the host's services looked up once.
		struct Installed {
			CLodHostServices services;
			modules::IModulePipelineService* pipelines = nullptr;
			modules::IShaderInterfaceService* shaderInterfaces = nullptr;
			modules::ISettingsService* settings = nullptr;
			modules::ITelemetryService* telemetry = nullptr;
			modules::IDebugPanelService* panels = nullptr;
		};

		// Readers load the pointer; every installed set stays alive until exit, so a reference an accessor returned stays valid
		// across a later install.
		std::atomic<const Installed*> g_installed{ nullptr };
		std::mutex g_installMutex;
		std::vector<std::unique_ptr<const Installed>>& Retained() {
			static std::vector<std::unique_ptr<const Installed>> retained;
			return retained;
		}

		const Installed* TryInstalled() { return g_installed.load(std::memory_order_acquire); }

		const Installed& Required() {
			if (const auto* installed = TryInstalled()) return *installed;
			throw std::logic_error("CLod's host services are not installed (org::clod::InstallCLodHostServices)");
		}

		// CLod's own panel service, for a host that offers none. Never destroyed before exit, so a registration that outlives a
		// host still points somewhere valid.
		modules::DefaultDebugPanelService& OwnDebugPanels() {
			static modules::DefaultDebugPanelService panels;
			return panels;
		}

		modules::ISettingsService* Settings() {
			const auto* installed = TryInstalled();
			return installed ? installed->settings : nullptr;
		}

		modules::ITelemetryService* Telemetry() {
			const auto* installed = TryInstalled();
			return installed ? installed->telemetry : nullptr;
		}

		std::optional<bool> ToBool(const modules::SettingValue& value) {
			if (const auto* b = std::get_if<bool>(&value)) return *b;
			return std::nullopt;
		}

		std::optional<int64_t> ToInt(const modules::SettingValue& value) {
			if (const auto* i = std::get_if<int64_t>(&value)) return *i;
			return std::nullopt;
		}

		std::optional<double> ToFloat(const modules::SettingValue& value) {
			if (const auto* d = std::get_if<double>(&value)) return *d;
			return std::nullopt;
		}

		template<class T, class Convert>
		std::optional<T> TryGet(std::string_view name, Convert convert) {
			auto* settings = Settings();
			if (!settings) return std::nullopt;
			const auto value = settings->GetSetting(name);
			return value ? convert(*value) : std::nullopt;
		}

		// The default CLod declares a setting with. A setting CLod reads and does not declare is a defect of CLod, which a host
		// could only meet as an unexplained failure, so the error names it.
		template<class T, class Convert>
		T DeclaredDefault(std::string_view name, Convert convert) {
			static const auto declared = [] {
				std::map<std::string, modules::SettingValue, std::less<>> defaults;
				for (const auto& decl : MakeCLodSettingDeclarations()) {
					if (const auto desc = ToModuleSettingDesc(decl)) defaults.emplace(desc->id, desc->defaultValue);
				}
				return defaults;
			}();
			if (const auto found = declared.find(name); found != declared.end()) {
				if (const auto value = convert(found->second)) return *value;
			}
			throw std::logic_error("CLod reads the setting '" + std::string(name) +
				"', which it does not declare with that type (org::clod::MakeCLodSettingDeclarations)");
		}

		template<class T, class Convert>
		T Get(std::string_view name, Convert convert) {
			const auto value = TryGet<T>(name, convert);
			return value ? *value : DeclaredDefault<T>(name, convert);
		}

		// The host's reader of one setting, made as soon as the host has the setting.
		class LateReader {
		public:
			explicit LateReader(std::string_view name) : m_name(name) { TryBind(); }

			std::optional<modules::SettingValue> operator()() {
				if (!m_bound.load(std::memory_order_acquire) && !TryBind()) return std::nullopt;
				return m_reader();
			}

		private:
			bool TryBind() {
				std::lock_guard lock(m_mutex);
				if (m_bound.load(std::memory_order_relaxed)) return true;
				auto* settings = Settings();
				if (!settings) return false;
				m_reader = settings->MakeSettingReader(m_name);
				if (!m_reader) return false;
				m_bound.store(true, std::memory_order_release);
				return true;
			}

			std::string m_name;
			std::mutex m_mutex;
			std::atomic<bool> m_bound{ false };
			modules::ISettingsService::SettingReader m_reader;
		};

		template<class T, class Convert>
		std::function<T()> Getter(std::string_view name, Convert convert) {
			return [reader = std::make_shared<LateReader>(name), convert, declared = DeclaredDefault<T>(name, convert)]() -> T {
				const auto value = (*reader)();
				const std::optional<T> converted = value ? convert(*value) : std::nullopt;
				return converted.value_or(declared);
			};
		}

	} // namespace

	void InstallCLodHostServices(CLodHostServices services) {
		auto installed = std::make_unique<Installed>();
		std::string missing;
		if (!services.moduleHost) missing += " moduleHost";
		if (!services.frameSource) missing += " frameSource";
		if (!services.taskRunner) missing += " taskRunner";
		if (!services.device) missing += " device";
		if (!services.publishedState) missing += " publishedState";
		if (!services.frameProgress) missing += " frameProgress";
		if (!services.rasterBucketTraits) missing += " rasterBucketTraits";
		if (services.moduleHost) {
			installed->pipelines = services.moduleHost->GetService<modules::IModulePipelineService>();
			installed->shaderInterfaces = services.moduleHost->GetService<modules::IShaderInterfaceService>();
			installed->settings = services.moduleHost->GetService<modules::ISettingsService>();
			installed->telemetry = services.moduleHost->GetService<modules::ITelemetryService>();
			installed->panels = services.moduleHost->GetService<modules::IDebugPanelService>();
			if (!installed->pipelines) missing += " IModulePipelineService";
			if (!installed->shaderInterfaces) missing += " IShaderInterfaceService";
		}
		if (!missing.empty()) throw std::invalid_argument("CLod's host services lack required services:" + missing);
		modules::RegisterModuleShaderRoot(*installed->pipelines, kShaderPrefix, services.shaderDirectory, { "CLod::", "CLodIn::", "CLodRt::" });
		installed->services = std::move(services);

		// What the replaced host's pipeline service built belongs to its device.
		ReleaseCLodPipelines();
		std::lock_guard lock(g_installMutex);
		g_installed.store(installed.get(), std::memory_order_release);
		Retained().push_back(std::move(installed));
	}

	bool CLodHostServicesInstalled() { return TryInstalled() != nullptr; }
	CLodFrameProgress CLodHostFrameProgress() { return Required().services.frameProgress(); }

	const CLodHostServices& InstalledCLodHostServices() { return Required().services; }

	org::modules::IModuleHost* CLodModuleHost() {
		const auto* installed = TryInstalled();
		return installed ? installed->services.moduleHost : nullptr;
	}

	org::modules::IModulePipelineService& CLodPipelineService() { return *Required().pipelines; }

	org::modules::IShaderInterfaceService& CLodShaderInterfaceService() { return *Required().shaderInterfaces; }

	org::modules::IDebugPanelService& CLodDebugPanelService() {
		if (const auto* installed = TryInstalled(); installed && installed->panels) return *installed->panels;
		return OwnDebugPanels();
	}

	const ICLodFrameSource& CLodFrameSource() { return *Required().services.frameSource; }

	const ICLodPublishedState& CLodPublishedState() { return *Required().services.publishedState; }

	uint32_t CLodFramesInFlight() { return (std::max)(org::runtime::GetOpenRenderGraphSettings().numFramesInFlight, 1u); }

	org::runtime::IDescriptorService& CLodDescriptorService() {
		const auto& descriptors = Required().services.descriptors;
		if (!descriptors) throw std::logic_error("CLod's host services have no descriptor service (CLodHostServices::descriptors)");
		return *descriptors;
	}

	std::vector<org::modules::PipelineShaderDefine> CLodHostPipelineDebugDefines(std::string_view pipelineName) {
		const auto& provider = Required().services.pipelineDebugDefines;
		return provider ? provider(pipelineName) : std::vector<org::modules::PipelineShaderDefine>{};
	}

	std::vector<org::modules::PipelineShaderDefine> CLodHostRayHitDefines() {
		const auto& provider = Required().services.rayHitDefines;
		return provider ? provider() : std::vector<org::modules::PipelineShaderDefine>{};
	}

	uint32_t CLodHostStreamingHold() {
		const auto& provider = Required().services.streamingHold;
		return provider ? provider() : CLodStreamingHoldNone;
	}

	std::vector<org::modules::PipelineShaderDefine> CLodHostShadingDefines(uint32_t hostPipelineFlags) {
		const auto& provider = Required().services.shadingDefines;
		return provider ? provider(hostPipelineFlags) : std::vector<org::modules::PipelineShaderDefine>{};
	}

	std::shared_ptr<const ICLodInstanceChanges> CLodDefaultMovedShadowCasters() {
		const auto& provider = Required().services.movedShadowCasters;
		return provider ? provider() : nullptr;
	}

	ICLodTaskRunner& CLodTaskRunner() { return *Required().services.taskRunner; }

	rhi::Device CLodDevice() { return Required().services.device(); }

	void CLodSetGauge(std::string_view name, int64_t value) {
		if (auto* telemetry = Telemetry()) telemetry->SetGauge(name, value);
	}

	void CLodAddCounter(std::string_view name, int64_t delta) {
		if (auto* telemetry = Telemetry()) telemetry->AddCounter(name, delta);
	}

	void CLodMaxGauge(std::string_view name, int64_t value) {
		if (auto* telemetry = Telemetry()) telemetry->MaxGauge(name, value);
	}

	void CLodRecord(std::string_view name, uint64_t value) {
		if (auto* telemetry = Telemetry()) telemetry->Record(name, value);
	}

	bool CLodTelemetryEnabled() {
		auto* telemetry = Telemetry();
		return telemetry && telemetry->Enabled();
	}

	std::optional<bool> CLodTryGetBoolSetting(std::string_view name) { return TryGet<bool>(name, ToBool); }
	std::optional<int64_t> CLodTryGetIntSetting(std::string_view name) { return TryGet<int64_t>(name, ToInt); }
	std::optional<double> CLodTryGetFloatSetting(std::string_view name) { return TryGet<double>(name, ToFloat); }
	std::optional<int64_t> CLodTryGetEnumSettingValue(std::string_view name) { return TryGet<int64_t>(name, ToInt); }

	bool CLodBoolSetting(std::string_view name) { return Get<bool>(name, ToBool); }
	int64_t CLodIntSetting(std::string_view name) { return Get<int64_t>(name, ToInt); }
	double CLodFloatSetting(std::string_view name) { return Get<double>(name, ToFloat); }
	int64_t CLodEnumSettingValue(std::string_view name) { return Get<int64_t>(name, ToInt); }

	std::function<bool()> CLodBoolSettingGetter(std::string_view name) { return Getter<bool>(name, ToBool); }
	std::function<int64_t()> CLodIntSettingGetter(std::string_view name) { return Getter<int64_t>(name, ToInt); }
	std::function<double()> CLodFloatSettingGetter(std::string_view name) { return Getter<double>(name, ToFloat); }
	std::function<int64_t()> CLodEnumSettingValueGetter(std::string_view name) { return Getter<int64_t>(name, ToInt); }

// CLodRasterBucketTraits.h: the installed services' raster bucket queries.
uint32_t CLodHostRasterBucketTraits(uint32_t hostRasterFlags)
{
	return org::clod::InstalledCLodHostServices().rasterBucketTraits(hostRasterFlags);
}

uint32_t CLodHostRasterBucketGeometryFlags(uint32_t hostRasterFlags)
{
	const auto& provider = org::clod::InstalledCLodHostServices().rasterBucketGeometryFlags;
	return provider ? provider(hostRasterFlags) : hostRasterFlags;
}

std::vector<org::modules::PipelineShaderDefine> CLodHostRasterBucketDefines(uint32_t hostRasterFlags)
{
	const auto& provider = org::clod::InstalledCLodHostServices().rasterBucketDefines;
	return provider ? provider(hostRasterFlags) : std::vector<org::modules::PipelineShaderDefine>{};
}

} // namespace org::clod
