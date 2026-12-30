#pragma once

namespace org { class RenderPassBuilder; }

// What CLod reads of the host's published state. A host publishes
// renderer state its own way (BasicRenderer: its state graph and published renderer states); CLod sees only these interfaces.
namespace org::clod {

	struct CLodPhase;

	// Required host service (CLodHostServices::publishedState).
	class ICLodPublishedState {
	public:
		virtual ~ICLodPublishedState() = default;
		// Declares, on a culling pass, the host's published buffers its draw lists for `phase` read (the draw lists themselves and
		// what they index), so the pass waits for their uploads. clodOnly: the draw lists of CLod geometry only.
		virtual void DeclareCullingInputs(org::RenderPassBuilder& builder, const CLodPhase& phase, bool clodOnly) const = 0;
	};

} // namespace org::clod
