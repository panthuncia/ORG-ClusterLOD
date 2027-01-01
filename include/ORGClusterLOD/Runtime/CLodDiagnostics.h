#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace org { class Resource; }

// CLod's diagnostics API: what a host's tools (menus, telemetry dumps, pixel picks) may ask CLod, without CLod's ECS tags or
// internal headers. Four parts:
// - the buffers CLod publishes for readback, by variant and name (FindCLodDiagnosticBuffer, CLodDiagnosticBufferLookup);
// - the telemetry request toggle (SetCLodTelemetryRequested);
// - the description of what a visibility key names: its cluster, the cluster's group and meshes, and the material palette the
//   resolve walks (DescribeCLodVisKey and the two functions after it);
// - CLod's debug panels (Dear ImGui), registered with the host's debug panel service.
// The layouts of the telemetry buffers' contents are CLod's telemetry format (BasicRenderer/Extensions/VirtualGeometry/CLodTelemetry.h).
namespace org::clod {

	// The CLod extension (variant) that published a buffer.
	enum class CLodDiagnosticVariant : std::uint8_t {
		VisibilityBuffer,
		AlphaBlend,
		Shadow,
		RayTracing,
	};

	// The buffers CLod publishes for diagnostics.
	enum class CLodDiagnosticBuffer : std::uint8_t {
		WorkGraphTelemetry,              // CLodWorkGraphTelemetryBufferCount uints
		VisibleClusters,                 // packed visible cluster records
		VisibleClustersCounter,
		Phase1RasterIndirectArgs,        // hardware phase-1 raster arguments
		Phase1RasterHistogram,           // per-bucket cluster counts
		Phase1SwRasterHistogram,
		Phase1SwRasterIndirectArgs,
		Phase1SwVisibleClustersCounter,
		OcclusionReplayState,
		ReyesTelemetryPhase1,
		ReyesTelemetryPhase2,
		DeepVisibilityCounter,
		DeepVisibilityOverflowCounter,
		DeepVisibilityStats,
		VirtualShadowStats,
		VirtualShadowFrame,
	};

	// The buffer a variant published under that name and that is still alive, or null. Builds its lookup at each call: a
	// caller that asks every frame keeps a CLodDiagnosticBufferLookup instead.
	std::shared_ptr<org::Resource> FindCLodDiagnosticBuffer(CLodDiagnosticVariant variant, CLodDiagnosticBuffer buffer);

	struct CLodDiagnosticBufferName {
		CLodDiagnosticVariant variant = CLodDiagnosticVariant::VisibilityBuffer;
		CLodDiagnosticBuffer buffer = CLodDiagnosticBuffer::WorkGraphTelemetry;
	};

	// One name for a diagnostic buffer in every graph: each graph has its own buffers, so a tool that reads one again and again asks
	// its host for the name. The host finds the buffer of the graph it builds with CLodBuildContext::RecordedDiagnostic.
	std::string CLodDiagnosticBufferIdentifier(CLodDiagnosticVariant variant, CLodDiagnosticBuffer buffer);
	// What such a name stands for; nothing for any other text.
	std::optional<CLodDiagnosticBufferName> ParseCLodDiagnosticBufferIdentifier(std::string_view identifier);

	// The capacity, in clusters, of the variant's visible cluster buffer; 0 when it has none published.
	std::uint32_t FindCLodVisibleClusterCapacity(CLodDiagnosticVariant variant);

	// A FindCLodDiagnosticBuffer lookup made once and run again and again. Must be reset (assign {}) before the renderer that
	// holds CLod's directory goes. Default constructed, it finds nothing.
	class CLodDiagnosticBufferLookup {
	public:
		CLodDiagnosticBufferLookup();
		CLodDiagnosticBufferLookup(CLodDiagnosticVariant variant, CLodDiagnosticBuffer buffer);
		~CLodDiagnosticBufferLookup();
		CLodDiagnosticBufferLookup(CLodDiagnosticBufferLookup&& other) noexcept;
		CLodDiagnosticBufferLookup& operator=(CLodDiagnosticBufferLookup&& other) noexcept;
		CLodDiagnosticBufferLookup(const CLodDiagnosticBufferLookup&) = delete;
		CLodDiagnosticBufferLookup& operator=(const CLodDiagnosticBufferLookup&) = delete;

		std::shared_ptr<org::Resource> Find() const;

	private:
		struct Query;
		std::unique_ptr<Query> m_query;
	};

	// Who asks CLod to fill its work graph telemetry. Each requester owns one bit, and CLod fills the telemetry while any bit is
	// set: a menu that re-decides every frame cannot cancel a debug requester.
	enum class CLodTelemetryRequester : std::uint32_t {
		Menu = 1u << 0,
		VisibilityDebug = 1u << 1,
		VirtualShadowDebug = 1u << 2,
	};
	void SetCLodTelemetryRequested(CLodTelemetryRequester requester, bool requested);
	bool IsCLodTelemetryRequested();

	inline constexpr std::uint32_t kCLodDiagnosticInvalid = 0xFFFFFFFFu;

	// The part and its group that a cluster is of, by the page it was drawn from: as streaming placed the pages last, which can be some
	// frames after the draw. Any thread, and also after the geometry store that gave it (CLodGeometryStore::ClusterPlaces).
	struct CLodClusterPlace {
		std::uint32_t part = kCLodDiagnosticInvalid;   // the row in CLod::MeshMetadata
		std::uint32_t group = kCLodDiagnosticInvalid;  // in the part
		std::uint32_t groupPage = 0;                   // which of the group's pages it is in
		std::uint32_t depth = 0;                       // the group's: 0 at the finest level
	};
	class CLodClusterPlaces {
	public:
		virtual ~CLodClusterPlaces() = default;
		virtual CLodClusterPlace Find(std::uint32_t pageAddress, std::uint32_t localMeshlet) const = 0;
	};

	// CLod's readback tables a description walks, as raw rows (a span may be empty: that step then stops or is skipped).
	struct CLodVisKeyTables {
		std::span<const std::byte> visibleClusters;         // packed visible cluster records (uint4)
		std::span<const std::byte> visibleClusterSideBand;  // uint2 per visible cluster: assembly transform, palette index
		std::span<const std::byte> reyesDiceQueue;          // Reyes dice queue entries, for patch keys
		std::uint32_t reyesPatchIndexBase = kCLodDiagnosticInvalid;  // key clusters at or above this are dice queue entries
		const CLodClusterPlaces* places = nullptr;          // without it, clusters have no part and no group
		std::span<const std::byte> meshMetadata;            // per-mesh metadata rows
		std::span<const std::byte> meshTemplates;           // mesh template rows (CLodMeshTemplate)
		std::span<const std::byte> materialRecords;         // host material records by slot (palette rows among them)
	};

	// What a visibility key names, decoded as the resolve shaders decode it.
	struct CLodVisKeyDescription {
		bool hit = false;    // false for a cleared key
		std::string error;   // why the decode stopped early, when it did (empty when it reached the cluster)

		float depth = 0.0f;
		std::uint32_t keyCluster = 0;   // as written: a visible cluster, or a Reyes patch index above the base
		std::uint32_t keyTriangle = 0;  // triangle, or micro-triangle of a patch
		bool reyesPatch = false;
		std::uint32_t reyesPatchIndex = kCLodDiagnosticInvalid;
		std::uint32_t reyesDiceMaterialIndex = kCLodDiagnosticInvalid;
		std::uint32_t reyesDiceFlags = 0;

		std::uint32_t visibleCluster = kCLodDiagnosticInvalid;
		std::uint32_t triangle = 0;
		bool voxel = false;
		std::uint32_t drawRecord = kCLodDiagnosticInvalid;  // the host's draw record (instance) the cluster was drawn for
		std::uint32_t localMeshlet = 0;
		CLodClusterPlace place;
		bool hasSideBand = false;
		std::uint32_t assemblyTransform = kCLodDiagnosticInvalid;  // side band .x
		std::uint32_t sideBandPaletteIndex = kCLodDiagnosticInvalid;  // side band .y
	};
	CLodVisKeyDescription DescribeCLodVisKey(std::uint64_t key, const CLodVisKeyTables& tables);

	// The meshes behind a cluster: the draw's (through its CLod offsets row) and the part that the cluster is of (the same
	// unless an assembly portal reached it). Fields stay invalid / zero for rows the tables lack.
	struct CLodClusterMeshDescription {
		std::uint32_t drawMetadata = kCLodDiagnosticInvalid;
		std::uint64_t drawMeshIdentity = 0;
		std::uint32_t drawMaterialSlotCount = 0;
		std::uint32_t partMetadata = kCLodDiagnosticInvalid;
		std::uint64_t partMeshIdentity = 0;
		std::uint32_t partMaterialSlotCount = 0;
		std::uint32_t partVertexFlags = 0;
	};
	CLodClusterMeshDescription DescribeCLodClusterMeshes(std::uint32_t meshTemplateIndex, std::uint32_t part, const CLodVisKeyTables& tables);

	// A palette row as the host stored it (CLodMaterialPaletteEntry): the host's words, which the host names.
	struct CLodPaletteEntryDescription {
		std::uint32_t hostWords[3] = {};
	};

	// The palette row the resolve picks: a palette only when it has more than one row, the side band's index clamped to it;
	// otherwise (fromPalette false, or the row is missing from `palette`) the draw mesh's own material.
	struct CLodMaterialResolveDescription {
		bool fromPalette = false;
		std::uint32_t paletteIndexUsed = 0;
		std::vector<CLodPaletteEntryDescription> palette;  // the rows read, from paletteBase on
	};
	CLodMaterialResolveDescription DescribeCLodMaterialResolve(std::uint32_t paletteBase, std::uint32_t paletteCount,
		const CLodVisKeyDescription& key, const CLodVisKeyTables& tables);

} // namespace org::clod
