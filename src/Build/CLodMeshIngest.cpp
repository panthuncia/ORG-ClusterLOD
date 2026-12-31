// org::clod::MeshIngest's builds. The zone names keep the MeshIngestBuilder names they had before the type moved into CLod.

#include <ORGClusterLOD/CLodMeshIngest.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>
#include "Build/ClusterLODBuildState.h"

#include <tracy/Tracy.hpp>

namespace org::clod {

ClusterLODPrebuildArtifacts MeshIngest::BuildClusterLODArtifacts(
	const VoxelCoverageMaterialSampler* coverageMaterialSampler) const {
	ZoneScopedN("MeshIngestBuilder::BuildClusterLODArtifacts");
	TracyPlot("CLOD.Ingest.Vertices", static_cast<int64_t>(m_vertexSize != 0u ? m_vertices.size() / m_vertexSize : 0u));
	TracyPlot("CLOD.Ingest.Triangles", static_cast<int64_t>(m_indices.size() / 3u));
	const std::vector<std::byte>* skinningVertices = m_skinningVertices.empty() ? nullptr : &m_skinningVertices;
	const std::vector<std::byte>* vertices = &m_vertices;
	unsigned int vertexSize = m_vertexSize;
	VoxelCoverageMaterialSampler ofFurtherSet;
	std::vector<std::byte> withFurtherSet;
	if (coverageMaterialSampler == nullptr && m_coverageMaterial && m_coverageMaterial->sampler) {
		const uint32_t set = m_coverageMaterial->uvSet;
		const size_t count = m_vertexSize != 0u ? m_vertices.size() / m_vertexSize : 0u;
		if (set == 0u) {
			coverageMaterialSampler = &m_coverageMaterial->sampler;
		}
		else if (set < m_attributeSets.size() && m_attributeSets[set].values.size() == count) {
			// The builder renumbers the vertices of each group: the set travels behind their own data.
			vertexSize += static_cast<unsigned int>(sizeof(DirectX::XMFLOAT2));
			withFurtherSet.resize(count * vertexSize);
			for (size_t v = 0; v < count; ++v) {
				std::memcpy(withFurtherSet.data() + v * vertexSize, m_vertices.data() + v * m_vertexSize, m_vertexSize);
				std::memcpy(withFurtherSet.data() + v * vertexSize + m_vertexSize, &m_attributeSets[set].values[v], sizeof(DirectX::XMFLOAT2));
			}
			vertices = &withFurtherSet;
			ofFurtherSet = clod_detail::VoxelCoverageSamplerAt(m_coverageMaterial->sampler, m_vertexSize);
			coverageMaterialSampler = &ofFurtherSet;
		}
	}
	ClusterLODPrebuildArtifacts artifacts = BuildClusterLODArtifactsFromGeometry(
		*vertices,
		vertexSize,
		skinningVertices,
		m_skinningVertexSize,
		m_indices,
		m_attributeSets,
		m_flags,
		m_clusterLODBuilderSettings,
		coverageMaterialSampler,
		m_materialAppearance.get());
	RecordVertexFormat(artifacts.prebuiltData);
	return artifacts;
}

ClusterLODPrebuildArtifacts MeshIngest::BuildVoxelOnlyClusterLODArtifacts(uint32_t maxCubesPerCluster) const {
	ZoneScopedN("MeshIngestBuilder::BuildVoxelOnlyClusterLODArtifacts");
	ClusterLODPrebuildArtifacts artifacts = BuildVoxelOnlyClusterLODArtifactsFromGeometry(
		m_vertices,
		m_vertexSize,
		m_indices,
		m_clusterLODBuilderSettings,
		maxCubesPerCluster);
	RecordVertexFormat(artifacts.prebuiltData);
	return artifacts;
}

ClusterLODPrebuildArtifacts MeshIngest::BuildVoxelOnlyClusterLODArtifacts(
	const ClusterLODVoxelGridOverride& grid,
	uint32_t maxCubesPerCluster) const {
	ZoneScopedN("MeshIngestBuilder::BuildVoxelOnlyClusterLODArtifacts::Grid");
	ClusterLODPrebuildArtifacts artifacts = BuildVoxelOnlyClusterLODArtifactsFromGeometry(
		m_vertices,
		m_vertexSize,
		m_indices,
		m_clusterLODBuilderSettings,
		grid,
		maxCubesPerCluster);
	RecordVertexFormat(artifacts.prebuiltData);
	return artifacts;
}

VoxelGroupPayload MeshIngest::BuildVoxelOnlyPayload(const ClusterLODVoxelGridOverride& grid) const {
	return BuildVoxelOnlyPayload(grid, nullptr);
}

VoxelGroupPayload MeshIngest::BuildVoxelOnlyPayload(
	const ClusterLODVoxelGridOverride& grid,
	const VoxelCoverageMaterialSampler* coverageMaterialSampler) const {
	ZoneScopedN("MeshIngestBuilder::BuildVoxelOnlyPayload");
	VoxelSourceTriangleBVH coverageSourceTriangles;
	{
		ZoneScopedN("MeshIngestBuilder::BuildVoxelOnlyPayload::BuildCoverageBVH");
		coverageSourceTriangles.Build(
			&m_vertices,
			m_vertexSize,
			&m_indices,
			nullptr,
			0u,
			nullptr,
			m_clusterLODBuilderSettings.doubleSidedVoxelSourceNormals);
	}

	VoxelizeTrianglesInput voxelInput{};
	voxelInput.vertices = &m_vertices;
	voxelInput.vertexStrideBytes = m_vertexSize;
	voxelInput.triangleIndices = &m_indices;
	voxelInput.doubleSidedTriangles = m_clusterLODBuilderSettings.doubleSidedVoxelSourceNormals;
	voxelInput.coverageSourceTriangles = coverageSourceTriangles.IsValid() ? &coverageSourceTriangles : nullptr;
	voxelInput.coverageMaterialSampler = coverageMaterialSampler;
	voxelInput.aabbMin = grid.aabbMin;
	voxelInput.aabbMax = grid.aabbMax;
	voxelInput.voxelWidth = grid.voxelWidth;
	voxelInput.resolution = grid.resolution;
	voxelInput.raysPerCell = m_clusterLODBuilderSettings.voxelRaysPerCell;
	voxelInput.emitSourcePayload = false;
	return VoxelizeTrianglesDetailed(voxelInput).renderPayload;
}

ClusterLODPrebuildArtifacts MeshIngest::BuildVoxelOnlyClusterLODArtifactsFromPayload(
	const VoxelGroupPayload& payload,
	const ClusterLODBuilderSettings& settings,
	uint32_t maxCubesPerCluster) {
	ZoneScopedN("MeshIngestBuilder::BuildVoxelOnlyClusterLODArtifactsFromPayload");
	return ::org::clod::BuildVoxelOnlyClusterLODArtifactsFromPayload(payload, settings, maxCubesPerCluster);
}

} // namespace org::clod
