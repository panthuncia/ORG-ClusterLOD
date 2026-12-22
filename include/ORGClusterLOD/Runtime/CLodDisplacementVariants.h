#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <ORGModuleServices/Modules/ModulePipelineService.h>

// Host displacement variants (docs/material/Materials_Cutover.md stage 4c2). The host's implementation of
// clod.material.displacement (CLodHost/clod_material_displacement.hlsli) may compile with defines that change while CLod runs:
// BasicRenderer's names the generated dispatch over the material programs that displace. Every pipeline that displaces Reyes
// patches compiles once per variant. CLod builds a new variant in the background and switches every displacing pipeline to it
// in the same frame, once all of them are built; until then the variant before it serves. The host reads which variant is
// active (CLodActiveDisplacementVariant) to decide what its materials displace with, so the passes and the host agree.
namespace org::clod {

	// One set of the host's displacement defines. id names the set (0: none, the host has no variants).
	struct CLodDisplacementVariant {
		uint64_t id = 0;
		std::vector<org::modules::PipelineShaderDefine> defines;
	};

	struct CLodDisplacingPipelineEntry;

	// A compute pipeline that displaces Reyes patches. Declare it in a pass's Declare (instead of the pipeline service's
	// DeclarePipeline) with its description less the variant's defines: it is declared for the active variant, so a graph build
	// waits for it as for any pipeline, and registered, so later variants build it in the background. Bind Active() in Record.
	class CLodDisplacingPipeline {
	public:
		CLodDisplacingPipeline() = default;
		static CLodDisplacingPipeline Declare(org::modules::ComputePipelineDesc desc);

		explicit operator bool() const noexcept { return static_cast<bool>(m_entry); }
		// The active variant's pipeline. Ready whenever the variant is active (it became active only once this was built), but a
		// pipeline declared after the switch: that one the graph build waited for.
		org::modules::ModulePipeline Active() const;

	private:
		std::shared_ptr<CLodDisplacingPipelineEntry> m_entry;
	};

	// Something besides pipelines that is built per variant: the work graph, which a pass builds itself. The ticker asks each
	// registered participant whether it has the target variant built; a participant starts its build when first asked, and
	// switches to the variant when it becomes active (CLodActiveDisplacementVariant), in its own Update.
	class ICLodDisplacementParticipant {
	public:
		virtual ~ICLodDisplacementParticipant() = default;
		virtual bool DisplacementVariantReady(const CLodDisplacementVariant& variant) = 0;
	};
	// A participant registers in its constructor and unregisters in its destructor. Thread-safe.
	void RegisterCLodDisplacementParticipant(ICLodDisplacementParticipant* participant);
	void UnregisterCLodDisplacementParticipant(ICLodDisplacementParticipant* participant);

	// Once per frame, before the frame's passes read the active variant (each displacing pass calls it at the top of its Update;
	// calls after the first for the same frame number do nothing): reads the host's target variant (CLodHostServices::
	// displacementVariant), asks every registered pipeline and participant for it, and makes it active when all are built.
	void TickCLodDisplacementVariants(uint64_t frameNumber);

	// The variant every displacing pass binds now. The first call (or the first displacing pipeline declared) takes the host's
	// target as it is then, with nothing to rebuild; later targets go through the tick. Id 0: the host names none.
	std::shared_ptr<const CLodDisplacementVariant> CLodActiveDisplacementVariant();
	// The id alone (for a host reading it on another thread).
	uint64_t CLodActiveDisplacementVariantId();

	// The defines a description is declared with for a variant: its own, then the variant's.
	org::modules::ComputePipelineDesc CLodWithDisplacementVariant(org::modules::ComputePipelineDesc desc, const CLodDisplacementVariant& variant);
	std::vector<org::modules::PipelineShaderDefine> CLodWithDisplacementVariant(std::vector<org::modules::PipelineShaderDefine> defines,
		const CLodDisplacementVariant& variant);

} // namespace org::clod
