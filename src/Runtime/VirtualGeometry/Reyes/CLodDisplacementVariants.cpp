// Host displacement variants (ORGClusterLOD/Runtime/CLodDisplacementVariants.h): the active variant, the displacing pipelines and
// participants registered for it, and the once-a-frame tick that builds the host's target in the background and switches to it.
#include <ORGClusterLOD/Runtime/CLodDisplacementVariants.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include <ORGClusterLOD/Runtime/CLodHost.h>

namespace org::clod {

	struct CLodDisplacingPipelineEntry {
		org::modules::ComputePipelineDesc desc; // without the variant's defines
		std::unordered_map<uint64_t, org::modules::ModulePipeline> variants;
	};

	namespace {

		struct Registry {
			std::mutex mutex;
			std::shared_ptr<const CLodDisplacementVariant> active = std::make_shared<const CLodDisplacementVariant>();
			std::atomic<uint64_t> activeId{ 0 };
			std::vector<std::weak_ptr<CLodDisplacingPipelineEntry>> pipelines;
			std::vector<ICLodDisplacementParticipant*> participants;
			bool started = false; // the first displacing pass took the host's target (AdoptInitialTargetLocked)
			uint64_t lastFrame = UINT64_MAX;
			uint64_t pendingId = 0; // the target last asked for, for the log
			uint64_t pendingTicks = 0; // ticks the target has waited, for the log
		};

		Registry& State() {
			static Registry registry;
			return registry;
		}

		// Before the first displacing pipeline or participant is made, the host's target is active at once: nothing has to be
		// rebuilt for it, and a graph build that makes the first passes waits for their pipelines anyway. Caller holds the mutex.
		void AdoptInitialTargetLocked(Registry& registry) {
			if (registry.started) return;
			registry.started = true;
			const auto& services = InstalledCLodHostServices();
			if (!services.displacementVariant) return;
			if (auto target = services.displacementVariant()) {
				registry.active = std::move(target);
				registry.activeId.store(registry.active->id, std::memory_order_release);
				spdlog::info("CLod: host displacement variant {:016x} active from the start", registry.active->id);
			}
		}

		bool SameDescription(const org::modules::ComputePipelineDesc& a, const org::modules::ComputePipelineDesc& b) {
			if (a.shader.path != b.shader.path || a.shader.entry != b.shader.entry || a.shader.target != b.shader.target || a.name != b.name
				|| a.defines.size() != b.defines.size()) {
				return false;
			}
			for (size_t i = 0; i < a.defines.size(); ++i) {
				if (a.defines[i].name != b.defines[i].name || a.defines[i].value != b.defines[i].value) return false;
			}
			return true;
		}

		// The entry's pipeline for a variant, requested (built in the background) when it has none. Caller holds the mutex.
		org::modules::ModulePipeline Requested(CLodDisplacingPipelineEntry& entry, const CLodDisplacementVariant& variant) {
			if (const auto found = entry.variants.find(variant.id); found != entry.variants.end() && found->second) return found->second;
			auto pipeline = CLodPipelineService().RequestPipeline(CLodWithDisplacementVariant(entry.desc, variant));
			entry.variants[variant.id] = pipeline;
			return pipeline;
		}

	} // namespace

	std::vector<org::modules::PipelineShaderDefine> CLodWithDisplacementVariant(std::vector<org::modules::PipelineShaderDefine> defines,
		const CLodDisplacementVariant& variant) {
		for (const auto& define : variant.defines) defines.push_back(define);
		return defines;
	}

	org::modules::ComputePipelineDesc CLodWithDisplacementVariant(org::modules::ComputePipelineDesc desc, const CLodDisplacementVariant& variant) {
		desc.defines = CLodWithDisplacementVariant(std::move(desc.defines), variant);
		return desc;
	}

	CLodDisplacingPipeline CLodDisplacingPipeline::Declare(org::modules::ComputePipelineDesc desc) {
		auto& state = State();
		std::scoped_lock lock(state.mutex);
		AdoptInitialTargetLocked(state);
		// One entry per description, shared by every pass (and graph) that declares it.
		std::shared_ptr<CLodDisplacingPipelineEntry> entry;
		std::erase_if(state.pipelines, [](const auto& weak) { return weak.expired(); });
		for (const auto& weak : state.pipelines) {
			auto existing = weak.lock();
			if (existing && SameDescription(existing->desc, desc)) {
				entry = std::move(existing);
				break;
			}
		}
		if (!entry) {
			entry = std::make_shared<CLodDisplacingPipelineEntry>();
			entry->desc = std::move(desc);
			state.pipelines.push_back(entry);
		}
		// Declared, not requested: the graph build that declares it waits for it, as for its other pipelines.
		const CLodDisplacementVariant& active = *state.active;
		auto& slot = entry->variants[active.id];
		if (!slot) slot = CLodPipelineService().DeclarePipeline(CLodWithDisplacementVariant(entry->desc, active));
		CLodDisplacingPipeline result;
		result.m_entry = std::move(entry);
		return result;
	}

	org::modules::ModulePipeline CLodDisplacingPipeline::Active() const {
		if (!m_entry) return {};
		auto& state = State();
		std::scoped_lock lock(state.mutex);
		return Requested(*m_entry, *state.active);
	}

	void RegisterCLodDisplacementParticipant(ICLodDisplacementParticipant* participant) {
		auto& state = State();
		std::scoped_lock lock(state.mutex);
		state.participants.push_back(participant);
	}

	void UnregisterCLodDisplacementParticipant(ICLodDisplacementParticipant* participant) {
		auto& state = State();
		std::scoped_lock lock(state.mutex);
		std::erase(state.participants, participant);
	}

	void TickCLodDisplacementVariants(uint64_t frameNumber) {
		auto& state = State();
		std::shared_ptr<const CLodDisplacementVariant> target;
		{
			std::scoped_lock lock(state.mutex);
			if (state.lastFrame == frameNumber) return;
			state.lastFrame = frameNumber;
		}
		const auto& services = InstalledCLodHostServices();
		if (services.displacementVariant) target = services.displacementVariant();
		if (!target) target = std::make_shared<const CLodDisplacementVariant>();

		std::scoped_lock lock(state.mutex);
		if (target->id == state.active->id) return;
		if (state.pendingId != target->id) {
			state.pendingId = target->id;
			spdlog::info("CLod: building host displacement variant {:016x} in the background ({} displacing pipelines, {} other "
				"participants); variant {:016x} serves until then", target->id, state.pipelines.size(), state.participants.size(),
				state.active->id);
		}
		bool ready = true;
		std::erase_if(state.pipelines, [](const auto& weak) { return weak.expired(); });
		for (const auto& weak : state.pipelines) {
			const auto entry = weak.lock();
			if (!entry) continue;
			const auto pipeline = Requested(*entry, *target);
			ready = ready && pipeline && pipeline.Ready();
		}
		// Every participant is asked, so all of them start building in the same tick.
		for (ICLodDisplacementParticipant* participant : state.participants) ready = participant->DisplacementVariantReady(*target) && ready;
		if (!ready) {
			if ((++state.pendingTicks % 600u) == 0u) {
				size_t built = 0, total = 0;
				for (const auto& weak : state.pipelines) {
					if (const auto entry = weak.lock()) {
						++total;
						const auto found = entry->variants.find(target->id);
						built += found != entry->variants.end() && found->second.Ready() ? 1u : 0u;
					}
				}
				spdlog::info("CLod: host displacement variant {:016x} still building after {} frames: {} of {} displacing pipelines built",
					target->id, state.pendingTicks, built, total);
			}
			return;
		}
		state.pendingTicks = 0;
		// Older variants' pipelines are dropped from the entries; the active one and the target stay.
		for (const auto& weak : state.pipelines) {
			if (const auto entry = weak.lock()) {
				std::erase_if(entry->variants, [&](const auto& pair) { return pair.first != target->id && pair.first != state.active->id; });
			}
		}
		spdlog::info("CLod: host displacement variant {:016x} active in every displacing pass", target->id);
		state.active = target;
		state.activeId.store(target->id, std::memory_order_release);
	}

	std::shared_ptr<const CLodDisplacementVariant> CLodActiveDisplacementVariant() {
		auto& state = State();
		std::scoped_lock lock(state.mutex);
		AdoptInitialTargetLocked(state);
		return state.active;
	}

	uint64_t CLodActiveDisplacementVariantId() { return State().activeId.load(std::memory_order_acquire); }

} // namespace org::clod
