#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>

namespace clod {

	// The phase a CLod pipeline draws for, by name ("GBufferPass", "ShadowMapsPass", ...; CLodRasterBucketTraits'
	// renderPhaseName): the key CLod looks its draw lists up by (ICLodSceneSource::FindDrawLists). A host keys its own
	// workloads however it likes and matches them by this name.
	struct CLodPhase {
		std::string name;

		CLodPhase() = default;
		explicit CLodPhase(std::string_view phaseName) : name(phaseName) {}

		bool Empty() const noexcept { return name.empty(); }
		friend bool operator==(const CLodPhase&, const CLodPhase&) = default;
	};

} // namespace clod

template <>
struct std::hash<clod::CLodPhase> {
	std::size_t operator()(const clod::CLodPhase& phase) const noexcept { return std::hash<std::string>{}(phase.name); }
};
