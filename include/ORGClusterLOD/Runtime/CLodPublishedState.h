#pragma once

#include <cstdint>
#include <memory>

namespace org { class Buffer; class IResourceResolver; class RenderPassBuilder; }

// How CLod's state reaches frames through the host's published state, and what CLod reads of the host's. A host publishes
// renderer state its own way (BasicRenderer: its state graph and published renderer states); CLod sees only these interfaces.
namespace org::clod {

	struct CLodFrame;
	struct CLodPhase;

	// Where streaming hands a filled residency bitset to the host's publication (ICLodGeometryStorage::GetCLodResidencyStorages).
	// A storage never grows in place: a larger capacity is a new buffer, filled before it is handed over, so no frame binds a
	// bitset whose contents are undefined.
	class ICLodResidencyPublisher {
	public:
		virtual ~ICLodResidencyPublisher() = default;
		// Streaming worker: the buffer's fill completed on the GPU; it covers groups [0, capacity).
		virtual void PublishStorage(uint32_t capacity, std::shared_ptr<org::Buffer> nonResidentBits) = 0;
		// The largest capacity the host's geometry needs. Streaming grows its storage to cover it.
		virtual uint32_t RequestedCapacity() const noexcept = 0;
		// A streaming system services this publisher from now on.
		virtual void AttachProducer() noexcept = 0;
	};

	// The residency bitset as frames bind it: each frame the one its published geometry needs, before the first publication the
	// fallback.
	class ICLodNonResidentBitsBinding {
	public:
		virtual ~ICLodNonResidentBitsBinding() = default;
		// What streaming registers as CLod::StreamingNonResidentBits, in every graph.
		virtual std::shared_ptr<org::IResourceResolver> Resolver() const = 0;
		// The bitset the frame binds (its host publication's), or the fallback.
		virtual std::shared_ptr<org::Buffer> FrameBits(const CLodFrame& frame) const = 0;
	};

	// Required host service (CLodHostServices::publishedState).
	class ICLodPublishedState {
	public:
		virtual ~ICLodPublishedState() = default;
		// The binding of the bitsets streaming publishes, with `fallback` until the first. Made once per streaming system.
		virtual std::shared_ptr<ICLodNonResidentBitsBinding> BindNonResidentBits(std::shared_ptr<org::Buffer> fallback) const = 0;
		// Declares, on a culling pass, the host's published buffers its draw lists for `phase` read (the draw lists themselves and
		// what they index), so the pass waits for their uploads. clodOnly: the draw lists of CLod geometry only.
		virtual void DeclareCullingInputs(org::RenderPassBuilder& builder, const CLodPhase& phase, bool clodOnly) const = 0;
	};

} // namespace org::clod
