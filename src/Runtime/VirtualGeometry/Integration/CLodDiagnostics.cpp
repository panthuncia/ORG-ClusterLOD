#include <ORGClusterLOD/Runtime/CLodDiagnostics.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <utility>

#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>

#include "VirtualGeometry/GraphIntegration/CLodDiagnosticsRegistry.h"

// CLod publishes its diagnostic buffers in its diagnostics directory (PublishCLodResource, CLodDiagnosticsRegistry): each under
// its variant and buffer names. The lookups here ask that directory.
namespace org::clod {

	namespace {

		template<class T>
		bool Row(std::span<const std::byte> table, std::size_t index, T& out) {
			if ((index + 1u) * sizeof(T) > table.size()) {
				return false;
			}
			std::memcpy(&out, table.data() + index * sizeof(T), sizeof(T));
			return true;
		}

		// visibilityPacking.hlsli: 31 depth bits, 26 cluster bits, 7 triangle bits.
		constexpr std::uint32_t kTriangleBits = 7u, kClusterBits = 26u;
		constexpr std::uint32_t kVoxelFlag = 0x80000000u;

		constexpr std::string_view kDiagnosticPrefix = "CLod::Diagnostics/";

	} // namespace

	std::shared_ptr<org::Resource> FindCLodDiagnosticBuffer(CLodDiagnosticVariant variant, CLodDiagnosticBuffer buffer) {
		return CLodDiagnosticsRegistry::Instance().Find(variant, buffer);
	}

	std::string CLodDiagnosticBufferIdentifier(CLodDiagnosticVariant variant, CLodDiagnosticBuffer buffer) {
		return std::string(kDiagnosticPrefix) + std::to_string(static_cast<unsigned>(variant)) + "/" + std::to_string(static_cast<unsigned>(buffer));
	}

	std::optional<CLodDiagnosticBufferName> ParseCLodDiagnosticBufferIdentifier(std::string_view identifier) {
		if (!identifier.starts_with(kDiagnosticPrefix)) return std::nullopt;
		const char* const end = identifier.data() + identifier.size();
		unsigned variant = 0u, buffer = 0u;
		const auto first = std::from_chars(identifier.data() + kDiagnosticPrefix.size(), end, variant);
		if (first.ec != std::errc{} || first.ptr == end || *first.ptr != '/') return std::nullopt;
		const auto second = std::from_chars(first.ptr + 1, end, buffer);
		if (second.ec != std::errc{} || second.ptr != end || variant > static_cast<unsigned>(CLodDiagnosticVariant::RayTracing) ||
			buffer > static_cast<unsigned>(CLodDiagnosticBuffer::VirtualShadowFrame)) return std::nullopt;
		return CLodDiagnosticBufferName{ static_cast<CLodDiagnosticVariant>(variant), static_cast<CLodDiagnosticBuffer>(buffer) };
	}

	std::uint32_t FindCLodVisibleClusterCapacity(CLodDiagnosticVariant variant) {
		return CLodDiagnosticsRegistry::Instance().FindVisibleClusterCapacity(variant);
	}

	struct CLodDiagnosticBufferLookup::Query {
		CLodDiagnosticVariant variant;
		CLodDiagnosticBuffer buffer;
	};

	CLodDiagnosticBufferLookup::CLodDiagnosticBufferLookup() = default;

	CLodDiagnosticBufferLookup::CLodDiagnosticBufferLookup(CLodDiagnosticVariant variant, CLodDiagnosticBuffer buffer)
		: m_query(std::make_unique<Query>(Query{ variant, buffer })) {
	}

	CLodDiagnosticBufferLookup::~CLodDiagnosticBufferLookup() = default;
	CLodDiagnosticBufferLookup::CLodDiagnosticBufferLookup(CLodDiagnosticBufferLookup&& other) noexcept = default;
	CLodDiagnosticBufferLookup& CLodDiagnosticBufferLookup::operator=(CLodDiagnosticBufferLookup&& other) noexcept = default;

	std::shared_ptr<org::Resource> CLodDiagnosticBufferLookup::Find() const {
		if (!m_query) return {};
		return CLodDiagnosticsRegistry::Instance().Find(m_query->variant, m_query->buffer);
	}

	static_assert(static_cast<std::uint32_t>(CLodTelemetryRequester::Menu) == static_cast<std::uint32_t>(CLodWorkGraphTelemetryRequester::Menu));
	static_assert(static_cast<std::uint32_t>(CLodTelemetryRequester::VisibilityDebug) ==
		static_cast<std::uint32_t>(CLodWorkGraphTelemetryRequester::VisibilityDebug));
	static_assert(static_cast<std::uint32_t>(CLodTelemetryRequester::VirtualShadowDebug) ==
		static_cast<std::uint32_t>(CLodWorkGraphTelemetryRequester::VirtualShadowDebug));

	void SetCLodTelemetryRequested(CLodTelemetryRequester requester, bool requested) {
		SetCLodWorkGraphTelemetryRequested(static_cast<CLodWorkGraphTelemetryRequester>(requester), requested);
	}

	bool IsCLodTelemetryRequested() {
		return IsCLodWorkGraphTelemetryEnabled();
	}

	CLodVisKeyDescription DescribeCLodVisKey(std::uint64_t key, const CLodVisKeyTables& tables) {
		CLodVisKeyDescription description;
		if (key == ~std::uint64_t{ 0 }) {
			description.error = "no geometry (cleared visibility key)";
			return description;
		}
		description.hit = true;
		description.keyTriangle = static_cast<std::uint32_t>(key & ((1u << kTriangleBits) - 1u));
		description.keyCluster = static_cast<std::uint32_t>((key >> kTriangleBits) & ((1u << kClusterBits) - 1u));
		const std::uint32_t depthBits = static_cast<std::uint32_t>(key >> (kTriangleBits + kClusterBits)) << 1u;
		std::memcpy(&description.depth, &depthBits, sizeof(description.depth));

		description.visibleCluster = description.keyCluster;
		description.triangle = description.keyTriangle;
		if (description.keyCluster >= tables.reyesPatchIndexBase) {
			description.reyesPatch = true;
			description.reyesPatchIndex = description.keyCluster - tables.reyesPatchIndexBase;
			CLodReyesDiceQueueEntry dice{};
			if (!Row(tables.reyesDiceQueue, description.reyesPatchIndex, dice)) {
				description.error = "Reyes patch key outside the read dice queue";
				return description;
			}
			description.visibleCluster = dice.visibleClusterIndex;
			description.triangle = dice.sourcePrimitiveAndSplitConfig & 0xFFFFu;
			description.reyesDiceMaterialIndex = dice.materialIndex;
			description.reyesDiceFlags = dice.flags;
		}

		std::array<std::uint32_t, 4> cluster{};
		if (!Row(tables.visibleClusters, description.visibleCluster, cluster)) {
			description.error = "visible cluster outside the read buffer";
			return description;
		}
		const VisibleCluster decoded = DecodePackedVisibleCluster(reinterpret_cast<const std::byte*>(cluster.data()));
		description.drawRecord = decoded.instanceID;
		description.localMeshlet = decoded.localMeshletIndex;
		if (tables.places != nullptr) description.place = tables.places->Find(decoded.pageAddress, decoded.localMeshletIndex);
		description.voxel = (cluster[3] & kVoxelFlag) != 0u;

		std::array<std::uint32_t, 2> sideBand{};
		if (Row(tables.visibleClusterSideBand, description.visibleCluster, sideBand)) {
			description.hasSideBand = true;
			description.assemblyTransform = sideBand[0];
			description.sideBandPaletteIndex = sideBand[1];
		}
		return description;
	}

	CLodClusterMeshDescription DescribeCLodClusterMeshes(std::uint32_t meshTemplateIndex, std::uint32_t part, const CLodVisKeyTables& tables) {
		CLodClusterMeshDescription description;
		CLodMeshTemplate meshTemplate{};
		CLodMeshMetadata metadata{};
		if (Row(tables.meshTemplates, meshTemplateIndex, meshTemplate) && Row(tables.meshMetadata, meshTemplate.clodMeshMetadataIndex, metadata)) {
			description.drawMetadata = meshTemplate.clodMeshMetadataIndex;
			description.drawMeshIdentity = (static_cast<std::uint64_t>(metadata.meshIdentityHi) << 32u) | metadata.meshIdentityLo;
			description.drawMaterialSlotCount = metadata.materialSlotCount;
		}
		CLodMeshMetadata partMetadata{};
		if (Row(tables.meshMetadata, part, partMetadata)) {
			description.partMetadata = part;
			description.partMeshIdentity = (static_cast<std::uint64_t>(partMetadata.meshIdentityHi) << 32u) | partMetadata.meshIdentityLo;
			description.partMaterialSlotCount = partMetadata.materialSlotCount;
			description.partVertexFlags = partMetadata.vertexFlags;
		}
		return description;
	}

	CLodMaterialResolveDescription DescribeCLodMaterialResolve(std::uint32_t paletteBase, std::uint32_t paletteCount,
		const CLodVisKeyDescription& key, const CLodVisKeyTables& tables) {
		// CLodResolveMaterial: a palette only when it has more than one row; the side band's index, clamped.
		CLodMaterialResolveDescription description;
		if (paletteCount > 1u) {
			for (std::uint32_t slot = 0; slot < paletteCount; ++slot) {
				CLodMaterialPaletteEntry entry{};
				if (!Row(tables.materialRecords, paletteBase + slot, entry)) {
					break;
				}
				description.palette.push_back({ { entry.hostWords[0], entry.hostWords[1], entry.hostWords[2] } });
			}
			const std::uint32_t requested = key.hasSideBand ? key.sideBandPaletteIndex : 0u;
			description.paletteIndexUsed = (std::min)(requested, paletteCount - 1u);
			description.fromPalette = description.paletteIndexUsed < description.palette.size();
		}
		return description;
	}

} // namespace org::clod
