#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <string_view>

namespace org::clod {

	// The phase a CLod pipeline draws for, by name: the key CLod looks its draw lists up by (ICLodSceneSource::FindDrawLists)
	// and declares its culling inputs by (ICLodPublishedState::DeclareCullingInputs). A host keys its own workloads however it
	// likes and maps CLod's phases (below) onto them.
	struct CLodPhase {
		std::string name;

		CLodPhase() = default;
		explicit CLodPhase(std::string_view phaseName) : name(phaseName) {}

		bool Empty() const noexcept { return name.empty(); }
		friend bool operator==(const CLodPhase&, const CLodPhase&) = default;
	};

	// CLod's phases: the opaque visibility buffer variant (and the ray tracing view, which selects the same geometry), the
	// transparent variant and the shadow variant.
	inline constexpr std::string_view kCLodOpaquePhase = "clod.opaque";
	inline constexpr std::string_view kCLodTransparentPhase = "clod.transparent";
	inline constexpr std::string_view kCLodShadowPhase = "clod.shadow";

} // namespace org::clod

template <>
struct std::hash<org::clod::CLodPhase> {
	std::size_t operator()(const org::clod::CLodPhase& phase) const noexcept { return std::hash<std::string>{}(phase.name); }
};
