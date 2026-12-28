#pragma once

#include <ORGClusterLOD/CLodSourceTypes.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>

#include <span>
#include <cstdint>
#include <string>

namespace org::clod {

// Associates page-packing telemetry emitted by builders on the current thread
// with the logical asset being preprocessed. Telemetry is disabled unless
// ORGCLOD_PAGE_PACKING_TELEMETRY names an output CSV file.
void SetClusterLODPagePackingTelemetryContext(
	std::string sourceIdentifier,
	std::uint64_t referenceCount = 0);
void ClearClusterLODPagePackingTelemetryContext();

bool ValidateClusterLODPageRepresentations(
	const ClusterLODPrebuiltData& prebuiltData,
	const std::vector<std::vector<std::byte>>* meshPageBlobs,
	std::string* outError = nullptr);

ClusterLODPrebuildArtifacts BuildClusterLODArtifactsFromGeometry(
	const std::vector<std::byte>& vertices,
	unsigned int vertexSize,
	const std::vector<std::byte>* skinningVertices,
	unsigned int skinningVertexSize,
	const std::vector<uint32_t>& indices,
	const std::vector<org::clod::AttributeSetData>& attributeSets,
	unsigned int flags,
	const ClusterLODBuilderSettings& settings,
	const VoxelCoverageMaterialSampler* coverageMaterialSampler = nullptr,
	const ClusterLODMaterialAppearance* materialAppearance = nullptr);

ClusterLODPrebuildArtifacts BuildVoxelOnlyClusterLODArtifactsFromGeometry(
	const std::vector<std::byte>& vertices,
	unsigned int vertexSize,
	const std::vector<uint32_t>& indices,
	const ClusterLODBuilderSettings& settings,
	const std::optional<ClusterLODVoxelGridOverride>& gridOverride,
	uint32_t maxCubesPerCluster = CLOD_VOXEL_MAX_CUBES_PER_CLUSTER);

ClusterLODPrebuildArtifacts BuildVoxelOnlyClusterLODArtifactsFromGeometry(
	const std::vector<std::byte>& vertices,
	unsigned int vertexSize,
	const std::vector<uint32_t>& indices,
	const ClusterLODBuilderSettings& settings,
	uint32_t maxCubesPerCluster = CLOD_VOXEL_MAX_CUBES_PER_CLUSTER);

ClusterLODPrebuildArtifacts BuildVoxelOnlyClusterLODArtifactsFromPayload(
	const VoxelGroupPayload& payload,
	const ClusterLODBuilderSettings& settings,
	uint32_t maxCubesPerCluster = CLOD_VOXEL_MAX_CUBES_PER_CLUSTER);

} // namespace org::clod
