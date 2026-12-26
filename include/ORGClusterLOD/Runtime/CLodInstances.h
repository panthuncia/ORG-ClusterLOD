#pragma once

#include <cstdint>
#include <functional>
#include <span>

// CLod's instances: how CLod names a drawn instance, and how a host tells it about instance changes.
//
// An instance is a row of the host's draw records, which CLod reads only through the host scene shader interface
// (shaders/host/clod/clod_scene.hlsli: ClodHostLoadDrawRecord gives its mesh template and transform). The host owns the rows and
// their layout. The per-view draw lists over them come in through ICLodSceneSource (CLodSceneInput.h); per-frame transform
// changes come in through ICLodInstanceChanges below.
namespace org::clod {

	// An instance's row in the host's draw records. Visibility keys, culling and the shadow invalidation bitset all
	// name instances by it.
	using CLodInstanceHandle = uint32_t;
	inline constexpr CLodInstanceHandle kInvalidCLodInstance = 0xFFFFFFFFu;
	// No skinning slot, and no skinned assembly placement.
	inline constexpr uint32_t kCLodNoSkinSlot = 0xFFFFFFFFu;
	inline constexpr uint32_t kCLodNoAssemblyPlacement = 0xFFFFFFFFu;

	enum CLodInstanceFlags : uint32_t {
		CLodInstanceSkinned = 1u << 0,
		CLodInstanceShadowCaster = 1u << 1,
		// The object stopped moving: its transform changed last frame and not this frame (its previous transform is its current
		// one again). Its shadow pages are invalidated once more and it is drawn into them as a static caster.
		CLodInstanceSettled = 1u << 2,
	};

	// The instances of one host object whose transform or drawn shape changed, or that settled, with the flags they share.
	struct CLodInstanceChange {
		std::span<const CLodInstanceHandle> instances;
		uint32_t flags = 0;  // CLodInstanceFlags
		// How far, in object units, the drawn surface can reach outside the mesh's bounds: its material's displacement bound.
		float boundsPadding = 0.0f;
	};

	// Per-frame instance changes CLod's caches react to (virtual shadow page invalidation).
	class ICLodInstanceChanges {
	public:
		virtual ~ICLodInstanceChanges() = default;
		// Calls visit once per host object that casts shadows and whose transform changed this frame, in the host's order, and once
		// per such object the frame after its last change, with CLodInstanceSettled. A moved caster draws into the shadow map's
		// dynamic layer, which lasts one frame, while the static layer under it is rerendered without it; the settled frame
		// rerenders the static layer with it. A host that never reports settled casters loses their static shadows once they stop.
		// "Changed" is as the frame's GPU work sees it: CLod reads the transforms the frame binds, and invalidates the pages
		// under the bounds they give. A host whose bound transforms trail its writes keeps reporting a caster moved until the
		// frame binds its final transform (with the previous transform equal to it), and only then settled; reported settled
		// earlier, the pages under the new bounds are never invalidated and the static layer keeps them without the caster.
		// A caster whose drawn shape changes where it stands (a cutout or a displacement that follows time or a value) is reported the
		// same way: moved in every frame its shape differs from the last one's, then settled.
		// A caster that leaves (removed, its mesh replaced, or no longer casting) has no instances to report: the host enqueues its
		// last world bounds on the VSM's invalidation queue (org::vsm::InvalidationQueue) until its published draw set lacks it.
		// Called on the thread the host syncs its scene on, after that sync and before the host clears its change marks.
		virtual void ForEachMovedShadowCaster(const std::function<void(const CLodInstanceChange&)>& visit) const = 0;
	};

} // namespace org::clod
