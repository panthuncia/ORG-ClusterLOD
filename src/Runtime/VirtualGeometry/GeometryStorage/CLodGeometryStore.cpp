#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>

#include "Resources/ResourceGroup.h"
#include <ORGModuleServices/Buffers/BufferView.h>
#include <ORGModuleServices/Buffers/DynamicBuffer.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGModuleServices/Modules/FileReadService.h>
#include <ORGModuleServices/Modules/ModuleHost.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Resources/Buffers/Buffer.h"
#include <mutex>
#include <BasicTelemetry/Telemetry.h>
#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace org::clod {

std::shared_ptr<org::Buffer> AcquireCLodFrameConstantsBuffer() {
	static std::mutex mutex;
	static std::weak_ptr<org::Buffer> cached;
	std::lock_guard lock(mutex);
	if (auto buffer = cached.lock()) return buffer;
	constexpr uint32_t size = (sizeof(CLodFrameConstants) + 255u) & ~255u;
	auto buffer = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, size, false);
	buffer->SetName("CLod Frame Constants");
	org::BufferBase::DescriptorRequirements views{};
	views.createCBV = true;
	views.cbvDesc = { .byteOffset = 0, .byteSize = size };
	buffer->SetDescriptorRequirements(views);
	buffer->RefreshDescriptorContents();
	org::memory::SetResourceUsageHint(*buffer, "Cluster LOD");
	cached = buffer;
	return buffer;
}

namespace {

size_t ReserveBytesWithImportHeadroom(size_t requestedBytes, size_t minimumHeadroomBytes) {
	if (requestedBytes == 0) {
		return 0;
	}
	return requestedBytes + std::max(requestedBytes * 3u, minimumHeadroomBytes);
}

// CLod disk streaming's file reads: the CLod module host's service, or none (disk streaming then reads through the cache
// format's CPU code).
org::modules::IFileReadService* ResolveCLodFileReadService() {
	org::modules::IModuleHost* host = org::clod::CLodModuleHost();
	return host ? host->GetService<org::modules::IFileReadService>() : nullptr;
}

uint32_t TotalPageMapEntries(const CLodMeshAsset& asset) {
	uint32_t totalPageMapEntries = 0;
	for (const auto& group : asset.Part().Groups()) {
		totalPageMapEntries = std::max(totalPageMapEntries, group.pageMapBase + group.pageCount);
	}
	return totalPageMapEntries;
}

// A registration's table ranges. They go back to their tables unless the registration completes, so a refused mesh keeps
// nothing and trying it again costs no space.
class RegistrationAllocations {
public:
	RegistrationAllocations() = default;
	RegistrationAllocations(const RegistrationAllocations&) = delete;
	RegistrationAllocations& operator=(const RegistrationAllocations&) = delete;
	~RegistrationAllocations() {
		for (const Range& range : m_ranges) range.buffer->DeallocateRange(range.offset, range.size);
	}

	std::unique_ptr<org::BufferView> Add(org::DynamicBuffer& buffer, const void* data, size_t size, size_t elementSize) {
		auto view = buffer.AddData(data, size, elementSize);
		if (view) m_ranges.push_back({ &buffer, static_cast<size_t>(view->GetOffset()), static_cast<size_t>(view->GetSize()) });
		return view;
	}
	void Commit() { m_ranges.clear(); }

private:
	struct Range {
		org::DynamicBuffer* buffer;
		size_t offset;
		size_t size;
	};
	std::vector<Range> m_ranges;
};

// The group in global indices, without error channels. RegisterMesh fills those in, and partIndex.
CLodGpuGroup MakeGpuGroup(const ClusterLODGroup& group, uint32_t groupsBase, uint32_t segmentsBase, uint32_t pageMapBase) {
	CLodGpuGroup gpu{};
	gpu.bounds = group.bounds;
	gpu.firstMeshlet = group.firstMeshlet;
	gpu.meshletCount = group.meshletCount;
	gpu.depth = group.depth;
	gpu.measuredGeometricError = group.bounds.error;
	gpu.firstSegment = group.firstSegment + segmentsBase;
	gpu.segmentCount = group.segmentCount;
	gpu.flags = group.flags;
	gpu.pageMapBase = group.pageMapBase + pageMapBase;
	gpu.pageCount = group.pageCount;
	gpu.parentGroupId = group.parentGroupId >= 0 ? group.parentGroupId + static_cast<int32_t>(groupsBase) : group.parentGroupId;
	gpu.maxParentError = group.maxParentError;
	gpu.representationError = group.representationError;
	gpu.branchGroupId = group.branchGroupId >= 0 ? group.branchGroupId + static_cast<int32_t>(groupsBase) : group.branchGroupId;
	return gpu;
}

}

void CLodMeshTableBytes::Add(const CLodMeshAsset& asset, bool skinned) {
	++meshes;
	groups += asset.Groups().size() * sizeof(CLodGpuGroup);
	segments += asset.Segments().size() * sizeof(ClusterLODGroupSegment);
	nodes += asset.Nodes().size() * sizeof(ClusterLODNode);
	if (skinned) {
		nodeSkinningInfos += asset.NodeSkinningInfos().size() * sizeof(ClusterLODNodeSkinningInfo);
		nodeBoneIndices += std::max<size_t>(asset.NodeBoneIndices().size(), 1u) * sizeof(uint32_t);
	}
	assemblyTransforms += asset.AssemblyTransforms().size() * sizeof(ClusterLODAssemblyTransform);
	assemblyMaterialBases += asset.AssemblyTransforms().size() * sizeof(uint32_t);
	linkTargets += asset.AssemblyInstances().size() * sizeof(uint32_t); // nearly always one per portal at most
	assemblyInstances += asset.AssemblyInstances().size() * sizeof(ClusterLODAssemblyInstance);
	assemblyBoneRemaps += asset.AssemblyBoneRemaps().size() * sizeof(ClusterLODAssemblyBoneRemap);
	assemblyBoneRemapIndices += asset.AssemblyBoneRemapIndices().size() * sizeof(uint32_t);
	levelInfos += asset.LodLevelRoots().size() * sizeof(CLodHierarchyLevelInfo);
	meshMetadata += sizeof(CLodMeshMetadata);
	pageMap += static_cast<size_t>(TotalPageMapEntries(asset)) * sizeof(GroupPageMapEntry);
}

size_t CLodMeshTableBytes::Total() const {
	return groups + segments + nodes + nodeSkinningInfos + nodeBoneIndices + assemblyTransforms + assemblyInstances +
		assemblyBoneRemaps + assemblyBoneRemapIndices + levelInfos + meshMetadata + pageMap;
}

CLodGeometryStore::CLodGeometryStore() {
	m_clodDiskStreaming = std::make_unique<org::clod::CLodDiskStreamingPipeline>(
		static_cast<org::clod::ICLodDiskStreamingStorage&>(*this),
		org::clod::CLodDevice(),
		ResolveCLodFileReadService());

	m_meshTemplates = org::DynamicBuffer::CreateShared(sizeof(CLodMeshTemplate), 1, "perMeshInstanceBuffers");

	// Cluster LOD data
	m_clodMeshMetadata = org::DynamicBuffer::CreateShared(sizeof(CLodMeshMetadata), 10000, "clodMeshMetadata");
	m_clodHierarchyLevelInfos = org::DynamicBuffer::CreateShared(sizeof(CLodHierarchyLevelInfo), 10000, "clodHierarchyLevelInfos");
	m_clusterLODGroups = org::DynamicBuffer::CreateShared(sizeof(CLodGpuGroup), 10000, "clusterLODGroups");
	m_clusterLODSegments = org::DynamicBuffer::CreateShared(sizeof(ClusterLODGroupSegment), 10000, "clusterLODSegments");
	m_clusterLODNodes = org::DynamicBuffer::CreateShared(sizeof(ClusterLODNode), 10000, "clusterLODNodes");
	m_clusterLODNodeSkinningInfos = org::DynamicBuffer::CreateShared(sizeof(ClusterLODNodeSkinningInfo), 10000, "clusterLODNodeSkinningInfos");
	m_clusterLODNodeBoneIndices = org::DynamicBuffer::CreateShared(sizeof(uint32_t), 10000, "clusterLODNodeBoneIndices");
	m_clusterLODAssemblyTransforms = org::DynamicBuffer::CreateShared(sizeof(ClusterLODAssemblyTransform), 10000, "clusterLODAssemblyTransforms");
	m_clusterLODAssemblyInstances = org::DynamicBuffer::CreateShared(sizeof(ClusterLODAssemblyInstance), 10000, "clusterLODAssemblyInstances");
	m_clusterLODAssemblyBoneRemaps = org::DynamicBuffer::CreateShared(sizeof(ClusterLODAssemblyBoneRemap), 10000, "clusterLODAssemblyBoneRemaps");
	m_clusterLODAssemblyBoneRemapIndices = org::DynamicBuffer::CreateShared(sizeof(uint32_t), 10000, "clusterLODAssemblyBoneRemapIndices");
	m_clodGroupPageMap = org::DynamicBuffer::CreateShared(sizeof(GroupPageMapEntry), 10000, "clodGroupPageMap");
	m_clodAssemblyMaterialBases = org::DynamicBuffer::CreateShared(sizeof(uint32_t), 10000, "clodAssemblyMaterialBases");
	m_clodLinkTargets = org::DynamicBuffer::CreateShared(sizeof(uint32_t), 10000, "clodLinkTargets");

	m_clodGroupPageMap->SetUploadPolicyTag(org::runtime::UploadPolicyTag::Coalesced);

	// Tag resources for memory statistics
	org::memory::SetResourceUsageHint(*m_meshTemplates, "PerMesh, PerMeshInstance, PerObject");
	org::memory::SetResourceUsageHint(*m_clodMeshMetadata, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clodHierarchyLevelInfos, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODGroups, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODSegments, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODNodes, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODNodeSkinningInfos, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODNodeBoneIndices, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODAssemblyTransforms, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODAssemblyInstances, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODAssemblyBoneRemaps, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clusterLODAssemblyBoneRemapIndices, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clodGroupPageMap, "Cluster LOD streaming");

	m_resources[org::clod::res::MeshTemplates] = m_meshTemplates;
	m_frameConstants = AcquireCLodFrameConstantsBuffer();
	m_resources[org::clod::res::Frame] = m_frameConstants;
	m_resources[org::clod::res::MeshMetadata] = m_clodMeshMetadata;
	m_resources[org::clod::res::LevelInfos] = m_clodHierarchyLevelInfos;
	m_resources[org::clod::res::Groups] = m_clusterLODGroups;
	m_resources[org::clod::res::Segments] = m_clusterLODSegments;
	m_resources[org::clod::res::Nodes] = m_clusterLODNodes;
	m_resources[org::clod::res::NodeSkinningInfos] = m_clusterLODNodeSkinningInfos;
	m_resources[org::clod::res::NodeBoneIndices] = m_clusterLODNodeBoneIndices;
	m_resources[org::clod::res::AssemblyTransforms] = m_clusterLODAssemblyTransforms;
	m_resources[org::clod::res::AssemblyInstances] = m_clusterLODAssemblyInstances;
	m_resources[org::clod::res::AssemblyBoneRemaps] = m_clusterLODAssemblyBoneRemaps;
	m_resources[org::clod::res::AssemblyBoneRemapIndices] = m_clusterLODAssemblyBoneRemapIndices;
	m_resources[org::clod::res::GroupPageMap] = m_clodGroupPageMap;
	m_resources[org::clod::res::AssemblyMaterialBases] = m_clodAssemblyMaterialBases;
	m_resources[org::clod::res::LinkTargets] = m_clodLinkTargets;

	// Page pool
	{
		PagePool::Config ppConfig;
		ppConfig.pinnedSlabSize = 4 * 1024 * 1024;  // Small per-class pinned growth
		// A cap, not a size: each class starts at one slab and grows only when the pages it would evict are in use; at the
		// cap, a slab of a class with a slab of slack changes class (CLodStreamingSystem::RequestSlabRebalance). A split
		// fixed at startup thrashed: the path-traced merged r100 scene streamed 550 MiB/s through one full class.
		uint32_t poolMiB = 2304;
		// Forced-leaf evaluation renders of one large asset can need more than the cap, and over it they evict their
		// own pages and fall back to coarser groups without saying so. See docs/clod-evaluation.md.
		if (const char* mib = std::getenv("ORGCLOD_PAGE_POOL_MIB")) {
			poolMiB = std::max(256u, static_cast<uint32_t>(std::strtoul(mib, nullptr, 10))); // less to test a full pool
		}
		ppConfig.numStreamingSlabs = static_cast<uint32_t>((uint64_t{ poolMiB } << 20u) / ppConfig.slabSize);
		ppConfig.debugName    = "CLodPagePool";
		m_clodPagePool = std::make_shared<PagePool>(ppConfig);
	}
	org::memory::SetResourceUsageHint(*m_clodPagePool->GetPageTableBuffer(), "Cluster LOD streaming");
	m_resources[org::clod::res::PageTable] = m_clodPagePool->GetPageTableBuffer();
	// Slab buffers are registered dynamically as they're allocated.
	// The PagePoolSlabBase descriptor is resolved per-pass from the first slab.
}

CLodGeometryStore::~CLodGeometryStore() = default;

std::vector<CLodStoreTable> CLodGeometryStore::PublishedTables() const {
	// GroupPageMap is mutable CLOD residency state, not immutable
	// mesh topology. CLodStreamingSystem owns its stable backing and updates it
	// through ticketed frame snapshots. Publishing alternate geometry backings for
	// it makes the upload stream write one resource while render passes resolve
	// another, and can leave captured copy offsets beyond the stale backing size.
	return {
		{ org::ResourceIdentifier{ org::clod::res::MeshTemplates }, m_meshTemplates, 2ull, uint32_t(sizeof(CLodMeshTemplate)) },
		{ org::ResourceIdentifier{ org::clod::res::MeshMetadata }, m_clodMeshMetadata, 5ull, uint32_t(sizeof(CLodMeshMetadata)) },
		{ org::ResourceIdentifier{ org::clod::res::LevelInfos }, m_clodHierarchyLevelInfos, 6ull, uint32_t(sizeof(CLodHierarchyLevelInfo)) },
		{ org::ResourceIdentifier{ org::clod::res::Groups }, m_clusterLODGroups, 7ull, uint32_t(sizeof(CLodGpuGroup)) },
		{ org::ResourceIdentifier{ org::clod::res::Segments }, m_clusterLODSegments, 8ull, uint32_t(sizeof(ClusterLODGroupSegment)) },
		{ org::ResourceIdentifier{ org::clod::res::Nodes }, m_clusterLODNodes, 9ull, uint32_t(sizeof(ClusterLODNode)) },
		{ org::ResourceIdentifier{ org::clod::res::NodeSkinningInfos }, m_clusterLODNodeSkinningInfos, 10ull, uint32_t(sizeof(ClusterLODNodeSkinningInfo)) },
		{ org::ResourceIdentifier{ org::clod::res::NodeBoneIndices }, m_clusterLODNodeBoneIndices, 11ull, uint32_t(sizeof(uint32_t)) },
		{ org::ResourceIdentifier{ org::clod::res::AssemblyTransforms }, m_clusterLODAssemblyTransforms, 12ull, uint32_t(sizeof(ClusterLODAssemblyTransform)) },
		{ org::ResourceIdentifier{ org::clod::res::AssemblyInstances }, m_clusterLODAssemblyInstances, 13ull, uint32_t(sizeof(ClusterLODAssemblyInstance)) },
		{ org::ResourceIdentifier{ org::clod::res::AssemblyBoneRemaps }, m_clusterLODAssemblyBoneRemaps, 14ull, uint32_t(sizeof(ClusterLODAssemblyBoneRemap)) },
		{ org::ResourceIdentifier{ org::clod::res::AssemblyBoneRemapIndices }, m_clusterLODAssemblyBoneRemapIndices, 15ull, uint32_t(sizeof(uint32_t)) },
		{ org::ResourceIdentifier{ org::clod::res::AssemblyMaterialBases }, m_clodAssemblyMaterialBases, 17ull, uint32_t(sizeof(uint32_t)) },
		{ org::ResourceIdentifier{ org::clod::res::LinkTargets }, m_clodLinkTargets, 18ull, uint32_t(sizeof(uint32_t)) },
	};
}

void CLodGeometryStore::SetDomainEventObserver(std::function<void(const org::clod::CLodStreamingDomainEvent&)> observer) {
	m_domainEventObserver = std::move(observer);
}

void CLodGeometryStore::SetDirectStorageEnabled(bool enabled) {
	m_clodDiskStreaming->SetDirectStorageEnabled(enabled);
}

uint64_t CLodGeometryStore::DiskStreamingGeneration() const {
	return m_clodDiskStreaming->Generation();
}

CLodMeshCheck CLodGeometryStore::CheckMesh(const CLodMeshAsset& asset, bool skinned, bool hasHostGeometry, uint64_t meshIdentity) const {
	// An asset is uploaded once: the upload releases the CPU hierarchy it is built from, so another would publish its
	// groups empty, and leak the first's buffer ranges and global indices.
	if (IsMeshRegistered(&asset)) {
		return CLodMeshCheck::AlreadyUploaded;
	}
	const auto& pageDiskLocators = asset.PageDiskLocators();
	const bool hasDiskBackedGroupChunks = !pageDiskLocators.empty() && asset.HasDiskStreamingSource();
	const CLodPartView part = asset.Part();
	const bool hasCLodHierarchy = asset.IsCLodMesh() &&
		!part.Groups().empty() &&
		!part.Segments().empty() &&
		!part.Nodes().empty();
	if (!hasHostGeometry && !(hasCLodHierarchy && hasDiskBackedGroupChunks)) {
		return CLodMeshCheck::Empty;
	}

	for (const auto& group : part.Groups()) {
		const uint64_t pageEnd = static_cast<uint64_t>(group.pageMapBase) + static_cast<uint64_t>(group.pageCount);
		if (pageEnd > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
			spdlog::warn("CLOD mesh page-map allocation exceeds uint32_t range; skipping mesh");
			return CLodMeshCheck::Invalid;
		}
	}
	const auto& nodeSkinningInfos = part.NodeSkinningInfos();
	const auto& nodeBoneIndices = part.NodeBoneIndices();
	const uint32_t nodeBoneLimit = asset.NodeBoneLimit();
	const bool requiresNodeSkinningSidecar = skinned;
	if (requiresNodeSkinningSidecar &&
		(nodeSkinningInfos.size() != part.Nodes().size() ||
		nodeSkinningInfos.size() > (std::numeric_limits<uint32_t>::max)() ||
		nodeBoneIndices.size() > (std::numeric_limits<uint32_t>::max)() ||
		nodeBoneLimit < 1u || nodeBoneLimit > CLOD_NODE_BONE_LIMIT_HARD_MAX)) {
		spdlog::error("MeshManager::AddMesh: invalid CLOD node skinning header for mesh globalID={} nodes={} infos={} limit={}",
			meshIdentity, part.Nodes().size(), nodeSkinningInfos.size(), nodeBoneLimit);
		return CLodMeshCheck::Invalid;
	}
	for (size_t nodeIndex = 0; requiresNodeSkinningSidecar && nodeIndex < nodeSkinningInfos.size(); ++nodeIndex) {
		const ClusterLODNodeSkinningInfo& info = nodeSkinningInfos[nodeIndex];
		const uint64_t boneEnd = static_cast<uint64_t>(info.boneListOffset) + info.boneCount;
		if (!ClusterLODNodeSkinningInfoIsConsistent(info) || info.boneCount > nodeBoneLimit || boneEnd > nodeBoneIndices.size()) {
			spdlog::error("MeshManager::AddMesh: invalid CLOD node skinning entry for mesh globalID={} node={} offset={} count={} flags=0x{:X}",
				meshIdentity, nodeIndex, info.boneListOffset, info.boneCount, info.flags);
			return CLodMeshCheck::Invalid;
		}
	}
	return CLodMeshCheck::Ok;
}

bool CLodGeometryStore::IsMeshRegistered(const CLodMeshAsset* asset) const {
	return FindSharedState(asset) != nullptr;
}

const CLodGeometryStore::RegisteredMesh* CLodGeometryStore::FindRegisteredMesh(const CLodMeshAsset* asset) const {
	if (asset == nullptr) {
		return nullptr;
	}
	const auto it = m_registeredMeshes.find(asset->Id());
	return it != m_registeredMeshes.end() ? &it->second : nullptr;
}

std::shared_ptr<CLodGeometryStore::CLodSharedStreamingState> CLodGeometryStore::FindSharedState(const CLodMeshAsset* asset) const {
	const RegisteredMesh* registered = FindRegisteredMesh(asset);
	return registered != nullptr ? registered->streaming : nullptr;
}

bool CLodGeometryStore::CanAllocate(const CLodMeshTableBytes& bytes) const {
	return m_clusterLODGroups->CanAllocateBytes(bytes.groups) &&
		m_clusterLODSegments->CanAllocateBytes(bytes.segments) &&
		m_clusterLODNodes->CanAllocateBytes(bytes.nodes) &&
		m_clusterLODNodeSkinningInfos->CanAllocateBytes(bytes.nodeSkinningInfos) &&
		m_clusterLODNodeBoneIndices->CanAllocateBytes(bytes.nodeBoneIndices) &&
		m_clusterLODAssemblyTransforms->CanAllocateBytes(bytes.assemblyTransforms) &&
		m_clodAssemblyMaterialBases->CanAllocateBytes(bytes.assemblyMaterialBases) &&
		m_clodLinkTargets->CanAllocateBytes(bytes.linkTargets) &&
		m_clusterLODAssemblyInstances->CanAllocateBytes(bytes.assemblyInstances) &&
		m_clusterLODAssemblyBoneRemaps->CanAllocateBytes(bytes.assemblyBoneRemaps) &&
		m_clusterLODAssemblyBoneRemapIndices->CanAllocateBytes(bytes.assemblyBoneRemapIndices) &&
		m_clodHierarchyLevelInfos->CanAllocateBytes(bytes.levelInfos) &&
		m_clodMeshMetadata->CanAllocateBytes(bytes.meshMetadata) &&
		m_clodGroupPageMap->CanAllocateBytes(bytes.pageMap);
}

void CLodGeometryStore::RequestReserve(const CLodMeshTableBytes& bytes) {
	m_clusterLODGroups->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.groups, 2ull * 1024ull * 1024ull));
	m_clusterLODSegments->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.segments, 512ull * 1024ull));
	m_clusterLODNodes->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.nodes, 2ull * 1024ull * 1024ull));
	m_clusterLODNodeSkinningInfos->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.nodeSkinningInfos, 512ull * 1024ull));
	m_clusterLODNodeBoneIndices->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.nodeBoneIndices, 512ull * 1024ull));
	m_clusterLODAssemblyTransforms->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyTransforms, 512ull * 1024ull));
	m_clodAssemblyMaterialBases->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyMaterialBases, 128ull * 1024ull));
	m_clodLinkTargets->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.linkTargets, 128ull * 1024ull));
	m_clusterLODAssemblyInstances->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyInstances, 512ull * 1024ull));
	m_clusterLODAssemblyBoneRemaps->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyBoneRemaps, 512ull * 1024ull));
	m_clusterLODAssemblyBoneRemapIndices->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyBoneRemapIndices, 512ull * 1024ull));
	m_clodHierarchyLevelInfos->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.levelInfos, 256ull * 1024ull));
	m_clodMeshMetadata->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.meshMetadata, 256ull * 1024ull));
	m_clodGroupPageMap->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.pageMap, 512ull * 1024ull));
}

void CLodGeometryStore::ReserveCpuShadows(const CLodMeshTableBytes& bytes) {
	m_clusterLODGroups->ReserveCpuShadowAdditionalBytes(bytes.groups);
	m_clusterLODSegments->ReserveCpuShadowAdditionalBytes(bytes.segments);
	m_clusterLODNodes->ReserveCpuShadowAdditionalBytes(bytes.nodes);
	m_clusterLODNodeSkinningInfos->ReserveCpuShadowAdditionalBytes(bytes.nodeSkinningInfos);
	m_clusterLODNodeBoneIndices->ReserveCpuShadowAdditionalBytes(bytes.nodeBoneIndices);
	m_clusterLODAssemblyTransforms->ReserveCpuShadowAdditionalBytes(bytes.assemblyTransforms);
	m_clodAssemblyMaterialBases->ReserveCpuShadowAdditionalBytes(bytes.assemblyMaterialBases);
	m_clodLinkTargets->ReserveCpuShadowAdditionalBytes(bytes.linkTargets);
	m_clusterLODAssemblyInstances->ReserveCpuShadowAdditionalBytes(bytes.assemblyInstances);
	m_clusterLODAssemblyBoneRemaps->ReserveCpuShadowAdditionalBytes(bytes.assemblyBoneRemaps);
	m_clusterLODAssemblyBoneRemapIndices->ReserveCpuShadowAdditionalBytes(bytes.assemblyBoneRemapIndices);
	m_clodHierarchyLevelInfos->ReserveCpuShadowAdditionalBytes(bytes.levelInfos);
	m_clodMeshMetadata->ReserveCpuShadowAdditionalBytes(bytes.meshMetadata);
	m_clodGroupPageMap->ReserveCpuShadowAdditionalBytes(bytes.pageMap);
}

void CLodGeometryStore::RequestTemplateReserve(size_t templateRows) {
	if (templateRows == 0) {
		return;
	}
	m_meshTemplates->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(templateRows * sizeof(CLodMeshTemplate), 256ull * 1024ull));
}

void CLodGeometryStore::PrepareContainers(std::span<const std::shared_ptr<CLodMeshAsset>> assets) {
	if (assets.empty()) {
		return;
	}
	ZoneScopedN("MeshManager::PrepareStaticMeshTemplateResourcesAsync::PrepareContainerPaths");
	BASIC_TELEMETRY_SCOPE("MeshManager::PrepareStaticMeshTemplateResourcesAsync::PrepareContainerPaths");
	std::vector<std::pair<const CLodMeshAsset*, PreparedCLodContainer>> preparedContainers;
	preparedContainers.reserve(assets.size());
	for (const auto& asset : assets) {
		BASIC_TELEMETRY_SCOPE("MeshManager::PrepareStaticMeshTemplateResourcesAsync::PrepareOneMappedContainer");
		const auto& pageDiskLocators = asset->PageDiskLocators();
		if (pageDiskLocators.empty() ||
			!asset->HasDiskStreamingSource() ||
			pageDiskLocators.size() > (std::numeric_limits<uint32_t>::max)()) {
			continue;
		}

		const auto cacheSource = asset->CacheSource();
		if (cacheSource.containerFileName.empty()) {
			continue;
		}

		std::wstring resolvedPath;
		{
			ZoneScopedN("MeshManager::PrepareStaticMeshTemplateResourcesAsync::ResolveContainerPath");
			BASIC_TELEMETRY_SCOPE("MeshManager::PrepareStaticMeshTemplateResourcesAsync::ResolveContainerPath");
			resolvedPath = CLodCache::ResolveContainerPath(cacheSource);
		}
		if (resolvedPath.empty()) {
			continue;
		}
		preparedContainers.emplace_back(
			asset.get(),
			PreparedCLodContainer{
				.asset = asset,
				.resolvedPath = std::move(resolvedPath),
				.lease = {},
				.pageCount = static_cast<uint32_t>(pageDiskLocators.size()),
			});
	}
	{
		ZoneScopedN("MeshManager::PrepareStaticMeshTemplateResourcesAsync::PublishMappedContainers");
		BASIC_TELEMETRY_SCOPE("MeshManager::PrepareStaticMeshTemplateResourcesAsync::PublishMappedContainers");
		std::lock_guard preparedLock(m_preparedCLodContainersMutex);
		for (auto it = m_preparedCLodContainers.begin(); it != m_preparedCLodContainers.end();) {
			if (it->second.asset.expired()) {
				it = m_preparedCLodContainers.erase(it);
			} else {
				++it;
			}
		}
		for (auto& [asset, container] : preparedContainers) {
			m_preparedCLodContainers.insert_or_assign(asset, std::move(container));
		}
	}
	TracyPlot(
		"MeshManager.StaticTemplate.PreparedMappedContainers",
		static_cast<int64_t>(preparedContainers.size()));
}

void CLodGeometryStore::RaiseActiveMaxTraversalDepth(uint32_t meshTraversalDepth) {
	uint32_t cachedDepth = m_clodActiveMaxTraversalDepth.load(std::memory_order_acquire);
	while (meshTraversalDepth > cachedDepth
		&& !m_clodActiveMaxTraversalDepth.compare_exchange_weak(
			cachedDepth,
			meshTraversalDepth,
			std::memory_order_release,
			std::memory_order_acquire)) {
	}
}

void CLodGeometryStore::ActivatePortalParts(const CLodSharedStreamingState& mesh) {
	for (const auto& part : mesh.portalParts) {
		if (part->activeInstanceCount++ == 0u && part->groupCount > 0u) {
			PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::ActiveRangeAdded, part);
		}
	}
}

void CLodGeometryStore::DeactivatePortalParts(const CLodSharedStreamingState& mesh) {
	for (const auto& part : mesh.portalParts) {
		if (part->activeInstanceCount == 0u || --part->activeInstanceCount != 0u) continue;
		if (part->groupCount > 0u) PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::ActiveRangeRemoved, part);
		part->basePinned = false;
	}
}

std::vector<CLodTemplateRegistration> CLodGeometryStore::CreateStaticTemplates(std::span<const CLodStaticTemplateDesc> descs) {
	std::lock_guard lock(m_authoringMutex);
	std::vector<CLodTemplateRegistration> registrations(descs.size());
	if (descs.empty()) {
		return registrations;
	}

	std::vector<CLodMeshTemplate> templateRows;
	std::vector<std::shared_ptr<CLodSharedStreamingState>> sharedStates;
	std::vector<size_t> rowDescs; // each row's index in descs
	templateRows.reserve(descs.size());
	sharedStates.reserve(descs.size());
	rowDescs.reserve(descs.size());
	for (size_t descIndex = 0; descIndex < descs.size(); ++descIndex) {
		std::shared_ptr<CLodSharedStreamingState> sharedState = FindSharedState(descs[descIndex].asset);
		if (!sharedState) {
			continue; // Stays invalid: there is no metadata row to name, and any other row is another mesh's.
		}
		CLodMeshTemplate row = descs[descIndex].row;
		row.clodMeshMetadataIndex = sharedState->clodMeshMetadataIndex;
		templateRows.push_back(row);
		sharedStates.push_back(std::move(sharedState));
		rowDescs.push_back(descIndex);
	}
	if (templateRows.empty()) {
		return registrations;
	}

	const auto templateBytes = templateRows.size() * sizeof(CLodMeshTemplate);
	{
		ZoneScopedN("MeshManager::AddStaticMeshTemplatesBulk::CheckAsyncCapacity");
		const bool capacityReady = m_meshTemplates->CanAllocateBytes(templateBytes);
		TracyPlot("MeshManager.StaticTemplate.AsyncCapacityReady", capacityReady ? int64_t{ 1 } : int64_t{ 0 });
		if (!capacityReady) {
			m_meshTemplates->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(templateBytes, 256ull * 1024ull));
			for (const size_t descIndex : rowDescs) {
				registrations[descIndex].pendingResources = true;
			}
			return registrations;
		}
	}

	std::pair<size_t, size_t> templateRange;
	{
		ZoneScopedN("MeshManager::AddStaticMeshTemplatesBulk::UploadInstanceRows");
		templateRange = m_meshTemplates->AddDataRange(
			templateRows.data(),
			templateRows.size(),
			sizeof(CLodMeshTemplate));
	}

	{
		ZoneScopedN("MeshManager::AddStaticMeshTemplatesBulk::BuildRegistrations");
		for (size_t rowIndex = 0; rowIndex < templateRows.size(); ++rowIndex) {
			const auto meshTemplateIndex = static_cast<uint32_t>(
				(templateRange.first + rowIndex * sizeof(CLodMeshTemplate)) / sizeof(CLodMeshTemplate));
			const size_t descIndex = rowDescs[rowIndex];

			registrations[descIndex].meshTemplateIndex = meshTemplateIndex;
			registrations[descIndex].clodMeshMetadataIndex = templateRows[rowIndex].clodMeshMetadataIndex;
			registrations[descIndex].valid = true;

			const auto& sharedState = sharedStates[rowIndex];
			const bool wasInactive = sharedState->activeInstanceCount == 0u;
			const bool pinsBase = !sharedState->basePinned;
			sharedState->activeInstanceCount++;
			sharedState->basePinned = true;
			if (wasInactive) {
				RaiseActiveMaxTraversalDepth(sharedState->maxTraversalDepth);
			}

			if (sharedState->groupCount > 0u) {
				CLodStreamingInstanceState state{};
				state.meshTemplateIndex = meshTemplateIndex;
				state.groupsBase = sharedState->groupsBase;
				state.groupCount = sharedState->groupCount;
				state.sharedMeshState = sharedState;
				m_clodStreamingStateByTemplate[state.meshTemplateIndex] = std::move(state);
				if (wasInactive || pinsBase) {
					PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::ActiveRangeAdded, sharedState);
				}
			}
			ActivatePortalParts(*sharedState);
		}
	}

	return registrations;
}

std::unique_ptr<org::BufferView> CLodGeometryStore::AddTemplateRow(const CLodMeshTemplate& row) {
	return m_meshTemplates->AddData(&row, sizeof(CLodMeshTemplate), sizeof(CLodMeshTemplate));
}

void CLodGeometryStore::WriteTemplateRow(uint32_t meshTemplateIndex, const CLodMeshTemplate& row) {
	m_meshTemplates->StageWriteRange(&row, sizeof(row), size_t{ meshTemplateIndex } * sizeof(row));
}

void CLodGeometryStore::ReleaseTemplateRow(const org::BufferView* view) {
	if (view != nullptr) {
		m_meshTemplates->Deallocate(view);
	}
}

CLodMeshActivation CLodGeometryStore::ActivateMesh(const CLodMeshAsset* asset) {
	CLodMeshActivation activation{};
	const auto sharedState = FindSharedState(asset);
	if (!sharedState) {
		return activation;
	}
	activation.registered = true;
	activation.wasInactive = sharedState->activeInstanceCount == 0u;
	sharedState->activeInstanceCount++;
	if (activation.wasInactive) {
		RaiseActiveMaxTraversalDepth(sharedState->maxTraversalDepth);
	}
	activation.clodMeshMetadataIndex = sharedState->clodMeshMetadataIndex;
	return activation;
}

bool CLodGeometryStore::TrackInstance(uint32_t meshTemplateIndex, const CLodMeshAsset* asset, bool wasInactive) {
	const auto sharedState = FindSharedState(asset);
	if (sharedState == nullptr || sharedState->groupCount == 0u) {
		return false;
	}
	CLodStreamingInstanceState state{};
	state.meshTemplateIndex = meshTemplateIndex;
	state.groupsBase = sharedState->groupsBase;
	state.groupCount = sharedState->groupCount;
	state.sharedMeshState = sharedState;

	m_clodStreamingStateByTemplate[state.meshTemplateIndex] = std::move(state);
	const bool pinsBase = !sharedState->basePinned;
	sharedState->basePinned = true;
	if (wasInactive || pinsBase) {
		PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::ActiveRangeAdded, sharedState);
	}
	ActivatePortalParts(*sharedState);
	return true;
}

void CLodGeometryStore::UntrackInstance(uint32_t meshTemplateIndex) {
	auto itState = m_clodStreamingStateByTemplate.find(meshTemplateIndex);
	if (itState == m_clodStreamingStateByTemplate.end()) {
		return;
	}
	auto sharedMeshState = itState->second.sharedMeshState;
	if (sharedMeshState != nullptr) DeactivatePortalParts(*sharedMeshState);
	if (sharedMeshState != nullptr && sharedMeshState->activeInstanceCount > 0u) {
		sharedMeshState->activeInstanceCount--;
		if (sharedMeshState->activeInstanceCount == 0u) {
			const uint32_t removedTraversalDepth = sharedMeshState->maxTraversalDepth;
			// Keep shared CLod template/range state alive after the last
			// instance leaves. CLodStreamingSystem owns delayed page
			// residency and page-map clearing for these global group
			// indices; deleting the range here can strand stale streaming
			// state until a later allocation reuses the same indices.
			// TODO: add an explicit streaming-system retire callback if
			// the asset cache starts evicting shared mesh assets.
			PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::ActiveRangeRemoved, sharedMeshState);
			sharedMeshState->basePinned = false;
			if (removedTraversalDepth >= m_clodActiveMaxTraversalDepth.load(std::memory_order_acquire)) {
				RecomputeCLodActiveMaxTraversalDepth();
			}
		}
	}
	m_clodStreamingStateByTemplate.erase(itState);
}

void CLodGeometryStore::UpdateTemplateRow(std::unique_ptr<org::BufferView>& view, CLodMeshTemplate& row) {
	if (!view || !view->GetBuffer()) {
		return;
	}
	view->GetBuffer()->UpdateView(view.get(), &row);
}

bool CLodGeometryStore::RegisterMesh(const CLodMeshRegistration& registration) {
	if (!registration.asset) {
		return false;
	}
	CLodMeshAsset& asset = *registration.asset;
	const uint32_t totalPageMapEntries = TotalPageMapEntries(asset);
	const auto& nodeSkinningInfos = asset.NodeSkinningInfos();
	const auto& nodeBoneIndices = asset.NodeBoneIndices();
	const bool requiresNodeSkinningSidecar = registration.skinned;
	RegistrationAllocations allocations;

	// Cluster LOD hierarchy data is shared per mesh; per-instance state stores only indirection/instance IDs.
	std::vector<CLodGpuGroup> gpuGroups(asset.Groups().size()); // filled below, and uploaded once the metadata row (the part) is known
	auto clusterLODGroupsView = allocations.Add(*m_clusterLODGroups, gpuGroups.data(), gpuGroups.size() * sizeof(CLodGpuGroup), sizeof(CLodGpuGroup));
	auto clusterLODSegmentsView = allocations.Add(*m_clusterLODSegments, asset.Segments().data(), asset.Segments().size() * sizeof(ClusterLODGroupSegment), sizeof(ClusterLODGroupSegment));
	
	auto clusterLODNodesView = allocations.Add(*m_clusterLODNodes, asset.Nodes().data(), asset.Nodes().size() * sizeof(ClusterLODNode), sizeof(ClusterLODNode));
	std::unique_ptr<org::BufferView> clusterLODNodeSkinningInfosView = nullptr;
	std::unique_ptr<org::BufferView> clusterLODNodeBoneIndicesView = nullptr;
	if (requiresNodeSkinningSidecar) {
		clusterLODNodeSkinningInfosView = allocations.Add(*m_clusterLODNodeSkinningInfos, nodeSkinningInfos.data(),
			nodeSkinningInfos.size() * sizeof(ClusterLODNodeSkinningInfo),
			sizeof(ClusterLODNodeSkinningInfo));
		const uint32_t emptyNodeBoneIndex = 0u;
		const bool hasNodeBoneIndices = !nodeBoneIndices.empty();
		clusterLODNodeBoneIndicesView = allocations.Add(*m_clusterLODNodeBoneIndices, hasNodeBoneIndices ? nodeBoneIndices.data() : &emptyNodeBoneIndex,
			(hasNodeBoneIndices ? nodeBoneIndices.size() : 1u) * sizeof(uint32_t),
			sizeof(uint32_t));
	}
	std::unique_ptr<org::BufferView> clusterLODAssemblyTransformsView = nullptr;
	if (!asset.AssemblyTransforms().empty()) {
		clusterLODAssemblyTransformsView = allocations.Add(*m_clusterLODAssemblyTransforms, asset.AssemblyTransforms().data(),
			asset.AssemblyTransforms().size() * sizeof(ClusterLODAssemblyTransform),
			sizeof(ClusterLODAssemblyTransform));
	}
	std::unique_ptr<org::BufferView> clusterLODAssemblyMaterialBasesView = nullptr;
	if (!asset.AssemblyTransforms().empty()) {
		// One per assembly transform: the palette offset of the placement that transform is of.
		std::vector<uint32_t> materialBases = asset.AssemblyTransformMaterialBases();
		materialBases.resize(asset.AssemblyTransforms().size(), 0u);
		clusterLODAssemblyMaterialBasesView = allocations.Add(*m_clodAssemblyMaterialBases, materialBases.data(), materialBases.size() * sizeof(uint32_t), sizeof(uint32_t));
	}
	std::unique_ptr<org::BufferView> clusterLODAssemblyInstancesView = nullptr;
	if (!asset.AssemblyInstances().empty()) {
		clusterLODAssemblyInstancesView = allocations.Add(*m_clusterLODAssemblyInstances, asset.AssemblyInstances().data(),
			asset.AssemblyInstances().size() * sizeof(ClusterLODAssemblyInstance),
			sizeof(ClusterLODAssemblyInstance));
	}
	std::unique_ptr<org::BufferView> clusterLODAssemblyBoneRemapIndicesView = nullptr;
	if (!asset.AssemblyBoneRemapIndices().empty()) {
		clusterLODAssemblyBoneRemapIndicesView = allocations.Add(*m_clusterLODAssemblyBoneRemapIndices, asset.AssemblyBoneRemapIndices().data(),
			asset.AssemblyBoneRemapIndices().size() * sizeof(uint32_t),
			sizeof(uint32_t));
	}
	std::unique_ptr<org::BufferView> clusterLODAssemblyBoneRemapsView = nullptr;
	if (!asset.AssemblyBoneRemaps().empty()) {
		std::vector<ClusterLODAssemblyBoneRemap> gpuBoneRemaps = asset.AssemblyBoneRemaps();
		const uint64_t globalRemapIndexBase = clusterLODAssemblyBoneRemapIndicesView != nullptr
			? clusterLODAssemblyBoneRemapIndicesView->GetOffset() / sizeof(uint32_t)
			: 0u;
		if (globalRemapIndexBase > (std::numeric_limits<uint32_t>::max)()) {
			spdlog::error("CLodGeometryStore::RegisterMesh: CLOD assembly bone-remap index base exceeds uint32_t range for mesh globalID={}", registration.meshIdentity);
			return false;
		}
		for (ClusterLODAssemblyBoneRemap& remap : gpuBoneRemaps) {
			if (remap.remapIndexBase == CLOD_ASSEMBLY_BONE_REMAP_SENTINEL) {
				continue;
			}
			const uint64_t rebasedIndex = globalRemapIndexBase + remap.remapIndexBase;
			if (rebasedIndex > (std::numeric_limits<uint32_t>::max)()) {
				spdlog::error("CLodGeometryStore::RegisterMesh: CLOD assembly bone-remap index exceeds uint32_t range for mesh globalID={}", registration.meshIdentity);
				return false;
			}
			// remapIndexBase is mesh-local in cached/prebuilt CLOD data, but the shader
			// indexes the globally aggregated remap-index buffer. Rebase exactly once at
			// upload so every shader consumer can use the stored index directly.
			remap.remapIndexBase = static_cast<uint32_t>(rebasedIndex);
		}
		clusterLODAssemblyBoneRemapsView = allocations.Add(*m_clusterLODAssemblyBoneRemaps, gpuBoneRemaps.data(),
			gpuBoneRemaps.size() * sizeof(ClusterLODAssemblyBoneRemap),
			sizeof(ClusterLODAssemblyBoneRemap));
	}
	if (!clusterLODGroupsView || !clusterLODSegmentsView || !clusterLODNodesView ||
		(requiresNodeSkinningSidecar && (!clusterLODNodeSkinningInfosView || !clusterLODNodeBoneIndicesView))) {
		spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical CLOD hierarchy views for mesh globalID={}", registration.meshIdentity);
		return false;
	}
	if ((!asset.AssemblyTransforms().empty() && !clusterLODAssemblyTransformsView) ||
		(!asset.AssemblyInstances().empty() && !clusterLODAssemblyInstancesView) ||
		(!asset.AssemblyBoneRemaps().empty() && !clusterLODAssemblyBoneRemapsView) ||
		(!asset.AssemblyBoneRemapIndices().empty() && !clusterLODAssemblyBoneRemapIndicesView)) {
		spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical CLOD assembly views for mesh globalID={}", registration.meshIdentity);
		return false;
	}

	// Create shared streaming state (once per mesh, before hierarchy CPU data is released)
	{
		ZoneScopedN("CLodGeometryStore::RegisterMesh::BuildSharedStreamingState");
		const uint32_t groupsBase = static_cast<uint32_t>(clusterLODGroupsView->GetOffset() / sizeof(CLodGpuGroup));
		const auto& groupChunkHints = asset.GroupChunkHints();
		const auto groups = asset.Part().Groups();
		std::vector<ClusterLODGroupChunk> baselineGroupChunks(groupChunkHints.size());
		std::vector<uint8_t> groupResidentFlags(groupChunkHints.size(), 1u);

		for (size_t groupIndex = 0; groupIndex < groupChunkHints.size(); ++groupIndex)
		{
			ClusterLODGroupChunk chunk{};
			const auto& hint = groupChunkHints[groupIndex];
			const uint32_t streamablePageCount = groupIndex < groups.size() ? groups[groupIndex].pageCount : hint.pageCount;
			chunk.groupVertexCount = hint.groupVertexCount;
			chunk.meshletCount = hint.meshletCount;
			chunk.meshletTrianglesByteCount = hint.meshletTrianglesByteCount;

			baselineGroupChunks[groupIndex] = chunk;

			// A group with streamable pages starts non-resident.
			if (streamablePageCount != 0u) {
				groupResidentFlags[groupIndex] = 0u;
			}
		}

		auto sharedState = std::make_shared<CLodSharedStreamingState>();
		sharedState->maxTraversalDepth = asset.MaxTraversalDepth();
		sharedState->vertexByteSize = registration.vertexByteSize;
		sharedState->cacheSource = asset.CacheSource();
		sharedState->pageDiskLocators = asset.PageDiskLocators();
		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::AcquirePreparedContainer");
			std::lock_guard preparedLock(m_preparedCLodContainersMutex);
			auto preparedIt = m_preparedCLodContainers.find(&asset);
			if (preparedIt != m_preparedCLodContainers.end()) {
				const auto preparedAsset = preparedIt->second.asset.lock();
				if (preparedAsset.get() == &asset &&
					preparedIt->second.pageCount == sharedState->pageDiskLocators.size()) {
					sharedState->resolvedContainerPath = std::move(preparedIt->second.resolvedPath);
					sharedState->mappedContainerLease = std::move(preparedIt->second.lease);
				}
				m_preparedCLodContainers.erase(preparedIt);
			}
		}
		if (sharedState->resolvedContainerPath.empty() &&
			!sharedState->cacheSource.containerFileName.empty()) {
			ZoneScopedN("CLodGeometryStore::RegisterMesh::ResolveContainerPathFallback");
			sharedState->resolvedContainerPath = CLodCache::ResolveContainerPath(sharedState->cacheSource);
		}
		// Opening every CLod container while static templates are admitted makes
		// thousands of meshes pay filesystem namespace and handle-creation costs
		// even when their pages are never streamed. The disk-streaming worker
		// acquires the mapped lease on first use; warm-state tracking only depends
		// on the locator table and can be initialized eagerly without a mapping.
		if (!sharedState->resolvedContainerPath.empty() &&
			!sharedState->pageDiskLocators.empty()) {
			ZoneScopedN("CLodGeometryStore::RegisterMesh::InitializeMappedPageWarmStates");
			sharedState->mappedPageWarmStateCount =
				static_cast<uint32_t>(
					sharedState->pageDiskLocators.size());
			sharedState->mappedPageWarmStates =
				std::make_unique<std::atomic<uint8_t>[]>(
					sharedState->mappedPageWarmStateCount);
			for (uint32_t pageIndex = 0u;
				pageIndex <
					sharedState->mappedPageWarmStateCount;
				++pageIndex) {
				sharedState->mappedPageWarmStates[pageIndex].store(
					0u, std::memory_order_relaxed);
			}
		}
		sharedState->groupChunkHints = asset.GroupChunkHints();

		// Move hierarchy data into the shared state before the mesh releases its CPU copies.
		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::CopyStreamingHierarchy");
			sharedState->groups = asset.Groups();
			sharedState->segments = asset.Segments();
			sharedState->groupPageReferences = asset.GroupPageReferences();
			sharedState->groupPageReferenceOffsets = asset.GroupPageReferenceOffsets();
		}

		// Cache parent-child mapping and error values for streaming snapshots.
		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::BuildParentChildMap");
			const auto& summary = asset.RuntimeSummary();
			sharedState->parentGroupByLocal = summary.parentGroupByLocal;
			sharedState->childrenByLocalParent.resize(sharedState->parentGroupByLocal.size());
			for (uint32_t childLocal = 0; childLocal < static_cast<uint32_t>(sharedState->parentGroupByLocal.size()); ++childLocal) {
				const int32_t parentLocal = sharedState->parentGroupByLocal[childLocal];
				if (parentLocal < 0) {
					continue;
				}
				const uint32_t parentLocalU32 = static_cast<uint32_t>(parentLocal);
				if (parentLocalU32 >= sharedState->childrenByLocalParent.size() || parentLocalU32 == childLocal) {
					continue;
				}
				sharedState->childrenByLocalParent[parentLocalU32].push_back(childLocal);
			}
			sharedState->voxelParentGroupByLocal = summary.voxelParentGroupByLocal;
			sharedState->voxelChildrenByLocalParent.resize(sharedState->voxelParentGroupByLocal.size());
			for (uint32_t childLocal = 0; childLocal < static_cast<uint32_t>(sharedState->voxelParentGroupByLocal.size()); ++childLocal) {
				const int32_t parentLocal = sharedState->voxelParentGroupByLocal[childLocal];
				if (parentLocal < 0 || static_cast<uint32_t>(parentLocal) >= sharedState->voxelChildrenByLocalParent.size() ||
					static_cast<uint32_t>(parentLocal) == childLocal) {
					continue;
				}
				sharedState->voxelChildrenByLocalParent[static_cast<uint32_t>(parentLocal)].push_back(childLocal);
			}
			sharedState->groupErrorByLocal = summary.groupErrorByLocal;
			sharedState->baseRanges = summary.baseRanges;
		}

		std::unique_ptr<org::BufferView> hierarchyLevelInfoView = nullptr;
		uint32_t hierarchyLevelInfoBase = 0;
		const auto& lodNodeRanges = asset.LodNodeRanges();
		const auto& lodLevelRoots = asset.LodLevelRoots();
		if (!lodLevelRoots.empty()) {
			std::vector<CLodHierarchyLevelInfo> levelInfos(lodLevelRoots.size());
			for (size_t levelIndex = 0; levelIndex < lodLevelRoots.size(); ++levelIndex) {
				const ClusterLODNodeRangeAlloc range = levelIndex < lodNodeRanges.size()
					? lodNodeRanges[levelIndex]
					: ClusterLODNodeRangeAlloc{};
				// Node indices are global on the GPU (see RebaseCLodHierarchyForUpload).
				levelInfos[levelIndex].topNode = lodLevelRoots[levelIndex] +
					static_cast<uint32_t>(clusterLODNodesView->GetOffset() / sizeof(ClusterLODNode));
				levelInfos[levelIndex].nodeRangeOffset = range.offset +
					static_cast<uint32_t>(clusterLODNodesView->GetOffset() / sizeof(ClusterLODNode));
				levelInfos[levelIndex].nodeRangeCount = range.count;
			}
			hierarchyLevelInfoView = allocations.Add(*m_clodHierarchyLevelInfos, levelInfos.data(),
				levelInfos.size() * sizeof(CLodHierarchyLevelInfo),
				sizeof(CLodHierarchyLevelInfo));
			if (!hierarchyLevelInfoView) {
				spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical hierarchy level info view for mesh globalID={}", registration.meshIdentity);
				return false;
			}
			if (hierarchyLevelInfoView != nullptr) {
				hierarchyLevelInfoBase = static_cast<uint32_t>(hierarchyLevelInfoView->GetOffset() / sizeof(CLodHierarchyLevelInfo));
			}
		}

		// Allocate a contiguous range in the GroupPageMap buffer.
		std::unique_ptr<org::BufferView> pageMapView = nullptr;
		uint32_t pageMapGlobalBase = 0;
		if (totalPageMapEntries > 0) {
			ZoneScopedN("CLodGeometryStore::RegisterMesh::InitializePageMap");
			std::vector<GroupPageMapEntry> initialPageMapEntries(totalPageMapEntries); // zero-init
			pageMapView = allocations.Add(*m_clodGroupPageMap, initialPageMapEntries.data(),
				totalPageMapEntries * sizeof(GroupPageMapEntry),
				sizeof(GroupPageMapEntry));
			if (!pageMapView) {
				spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical page-map view for mesh globalID={}", registration.meshIdentity);
				return false;
			}
			if (pageMapView) {
				pageMapGlobalBase = static_cast<uint32_t>(pageMapView->GetOffset() / sizeof(GroupPageMapEntry));
			}
		}

		const uint64_t nodeSkinningInfoBase64 = requiresNodeSkinningSidecar
			? clusterLODNodeSkinningInfosView->GetOffset() / sizeof(ClusterLODNodeSkinningInfo)
			: 0u;
		const uint64_t nodeBoneIndexBase64 = requiresNodeSkinningSidecar
			? clusterLODNodeBoneIndicesView->GetOffset() / sizeof(uint32_t)
			: 0u;
		if (nodeSkinningInfoBase64 > (std::numeric_limits<uint32_t>::max)() ||
			nodeBoneIndexBase64 > (std::numeric_limits<uint32_t>::max)()) {
			spdlog::error("CLodGeometryStore::RegisterMesh: CLOD node skinning global base exceeds uint32_t range for mesh globalID={}", registration.meshIdentity);
			return false;
		}
		// The GPU copies of the hierarchy name groups, segments, nodes, page-map slots and assembly instances by
		// global index, so traversal follows them without any per-mesh base. The CPU copies (streaming, ray
		// tracing) stay mesh-local.
		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::RebaseHierarchyForUpload");
			const uint32_t segmentsBase = static_cast<uint32_t>(clusterLODSegmentsView->GetOffset() / sizeof(ClusterLODGroupSegment));
			const uint32_t nodesBase = static_cast<uint32_t>(clusterLODNodesView->GetOffset() / sizeof(ClusterLODNode));
			const uint32_t assemblyInstanceBase = clusterLODAssemblyInstancesView != nullptr
				? static_cast<uint32_t>(clusterLODAssemblyInstancesView->GetOffset() / sizeof(ClusterLODAssemblyInstance)) : 0u;
			const uint32_t assemblyTransformBase = clusterLODAssemblyTransformsView != nullptr
				? static_cast<uint32_t>(clusterLODAssemblyTransformsView->GetOffset() / sizeof(ClusterLODAssemblyTransform)) : 0u;
			const uint64_t groupEnd = static_cast<uint64_t>(groupsBase) + asset.Groups().size();
			const uint64_t nodeEnd = static_cast<uint64_t>(nodesBase) + asset.Nodes().size();
			if (groupEnd > CLodMaxGlobalGroups || nodeEnd > CLodMaxGlobalNodes ||
				static_cast<uint64_t>(pageMapGlobalBase) + totalPageMapEntries > CLodMaxGlobalPageMapEntries) {
				spdlog::error(
					"CLodGeometryStore::RegisterMesh: global CLOD index space exhausted for mesh globalID={} (groups end {} of {}, nodes end {} of {}, page map end {} of {})",
					registration.meshIdentity, groupEnd, CLodMaxGlobalGroups, nodeEnd, CLodMaxGlobalNodes,
					static_cast<uint64_t>(pageMapGlobalBase) + totalPageMapEntries, CLodMaxGlobalPageMapEntries);
				return false;
			}

			for (size_t index = 0; index < gpuGroups.size(); ++index) {
				gpuGroups[index] = MakeGpuGroup(asset.Groups()[index], groupsBase, segmentsBase, pageMapGlobalBase);
			}
			std::vector<ClusterLODGroupSegment> gpuSegments = asset.Segments();
			for (ClusterLODGroupSegment& segment : gpuSegments) {
				if (segment.refinedGroup >= 0) segment.refinedGroup += static_cast<int32_t>(groupsBase);
				segment.pageIndex += pageMapGlobalBase;
			}
			std::vector<ClusterLODNode> gpuNodes = asset.Nodes();
			// Error channels (stage 3, docs/clod-simplification-validation.md): a leaf carries its group's measured geometric and
			// appearance errors, and its nodes their subtree's. A mesh built without them (or one whose boundaries come from
			// voxels, forks, merges or assemblies) keeps what MakeGpuGroup gave its groups: the geometric channel equals the
			// quadric error and the appearance channel is 0, so every selection rule draws exactly what the quadric error does.
			{
				const auto& groups = asset.Groups();
				bool channels = asset.AssemblyInstances().empty() && registration.portalParts.empty() &&
					std::any_of(gpuNodes.begin(), gpuNodes.end(), [](const ClusterLODNode& node) {
						return (node.traversalMetric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u;
					});
				for (const ClusterLODGroup& group : groups) {
					if ((group.flags & (CLOD_GROUP_FLAG_IS_VOXEL | CLOD_GROUP_FLAG_HAS_PORTALS | CLOD_GROUP_FLAG_IS_ASSEMBLY_VOXEL |
							CLOD_GROUP_BRANCH_FLAGS)) != 0u) {
						channels = false;
					}
				}
				for (ClusterLODNode& node : gpuNodes) {
					ClusterLODTraversalMetric& metric = node.traversalMetric;
					if (!channels || (metric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) == 0u) {
						metric.maxMeasuredGeometricError = metric.maxQuadricError;
						metric.maxAppearanceError = 0.0f;
						metric.channelFlags = 0u;
					}
					else if (node.range.kind == CLOD_NODE_SEGMENT_LEAF && node.range.ownerGroupId < gpuGroups.size()) {
						gpuGroups[node.range.ownerGroupId].measuredGeometricError = metric.maxMeasuredGeometricError;
						gpuGroups[node.range.ownerGroupId].appearanceError = metric.maxAppearanceError;
					}
				}
			}
			for (ClusterLODNode& node : gpuNodes) {
				switch (node.range.kind) {
				case CLOD_NODE_INTERNAL:
					node.range.indexOrOffset += nodesBase;
					continue;
				case CLOD_NODE_SEGMENT_LEAF:
					node.range.indexOrOffset += segmentsBase;
					break;
				case CLOD_NODE_PORTAL:
					node.range.indexOrOffset += assemblyInstanceBase;
					break;
				default: // voxel leaf: indexOrOffset is the first section segment within its group
					break;
				}
				node.range.ownerGroupId += groupsBase;
				if (node.range.countMinusOne != 0u) node.range.countMinusOne += groupsBase; // refined group + 1
			}
			m_clusterLODSegments->UpdateView(clusterLODSegmentsView.get(), gpuSegments.data());
			m_clusterLODNodes->UpdateView(clusterLODNodesView.get(), gpuNodes.data());
			if (clusterLODAssemblyInstancesView) {
				std::vector<ClusterLODAssemblyInstance> gpuInstances = asset.AssemblyInstances();
				const auto& portalParts = registration.portalParts;
				for (ClusterLODAssemblyInstance& instance : gpuInstances) {
					if ((instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u) {
						const RegisteredMesh* part = instance.stackDepth < portalParts.size()
							? FindRegisteredMesh(portalParts[instance.stackDepth]) : nullptr;
						if (part == nullptr || part->nodesView == nullptr) {
							spdlog::error("CLodGeometryStore::RegisterMesh: hierarchy root globalID={} names part {} before it is registered",
								registration.meshIdentity, instance.stackDepth);
							return false;
						}
						// A portal replaces the traversal's assembly transform instead of composing with it, so a part's own
						// portals would draw in the wrong place: merging embeds merged meshes instead (ClusterLODMergeHierarchy.h).
						if (part->hasPortalParts) {
							spdlog::error("CLodGeometryStore::RegisterMesh: hierarchy root globalID={} opens part {}, which has portals of its own",
								registration.meshIdentity, instance.stackDepth);
							return false;
						}
						instance.targetNode += static_cast<uint32_t>(part->nodesView->GetOffset() / sizeof(ClusterLODNode));
						instance.stackDepth = 1u;
					} else {
						instance.targetNode += nodesBase;
					}
					if (instance.transformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL) instance.transformIndex += assemblyTransformBase;
				}
				m_clusterLODAssemblyInstances->UpdateView(clusterLODAssemblyInstancesView.get(), gpuInstances.data());
			}
		}

		CLodMeshMetadata clodMeshMetadata{};
		clodMeshMetadata.groupsBase = groupsBase;
		clodMeshMetadata.vertexFlags = registration.vertexFlags;
		clodMeshMetadata.vertexByteSize = registration.vertexByteSize;
		clodMeshMetadata.numVertices = registration.numVertices;
		clodMeshMetadata.meshFlags = registration.portalParts.empty() ? 0u : CLOD_MESH_FLAG_PART_PORTAL_ROOT;
		{
			// What it takes to know an instance selects exactly the coarsest level, without traversing it.
			const auto& groups = asset.Groups();
			float minimum[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
			float maximum[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
			float refineError = -1.0f;
			float coarsestMinError = FLT_MAX;
			for (const ClusterLODGroup& group : groups) {
				// The ray tracing view takes the triangle branch of a forked DAG.
				if ((ClusterLODGroupBranches(group.flags) & CLOD_BRANCH_TRIANGLE) == 0u) continue;
				for (int axis = 0; axis < 3; ++axis) {
					const float center = group.bounds.center[axis];
					minimum[axis] = (std::min)(minimum[axis], center);
					maximum[axis] = (std::max)(maximum[axis], center);
				}
				if (group.parentGroupId >= 0) refineError = (std::max)(refineError, group.bounds.error);
				else if (group.pageCount != 0u) coarsestMinError = (std::min)(coarsestMinError, group.bounds.error);
				// A portal places its part's clusters under its own transform, not the draw's, so another draw cannot take them
				// over as its coarsest level: 0 makes every instance traverse.
				if (group.parentGroupId < 0 && (group.flags & CLOD_GROUP_FLAG_HAS_PORTALS) != 0u) coarsestMinError = 0.0f;
			}
			const float center[3] = { (minimum[0] + maximum[0]) * 0.5f, (minimum[1] + maximum[1]) * 0.5f, (minimum[2] + maximum[2]) * 0.5f };
			float radius = 0.0f;
			for (const ClusterLODGroup& group : groups) {
				if ((ClusterLODGroupBranches(group.flags) & CLOD_BRANCH_TRIANGLE) == 0u) continue;
				const float dx = group.bounds.center[0] - center[0];
				const float dy = group.bounds.center[1] - center[1];
				const float dz = group.bounds.center[2] - center[2];
				radius = (std::max)(radius, std::sqrt(dx * dx + dy * dy + dz * dz) + group.bounds.radius);
			}
			clodMeshMetadata.coarseCutSphere[0] = center[0];
			clodMeshMetadata.coarseCutSphere[1] = center[1];
			clodMeshMetadata.coarseCutSphere[2] = center[2];
			clodMeshMetadata.coarseCutSphere[3] = radius;
			clodMeshMetadata.coarseCutRefineError = refineError;
			clodMeshMetadata.coarseCutMinError = coarsestMinError;
		}
		clodMeshMetadata.segmentsBase = static_cast<uint32_t>(clusterLODSegmentsView->GetOffset() / sizeof(ClusterLODGroupSegment));
		clodMeshMetadata.lodNodesBase = static_cast<uint32_t>(clusterLODNodesView->GetOffset() / sizeof(ClusterLODNode));
		clodMeshMetadata.topNode = asset.RootNodeIndex() +
			static_cast<uint32_t>(clusterLODNodesView->GetOffset() / sizeof(ClusterLODNode)); // global
		clodMeshMetadata.groupChunkTableBase = 0u;  // Unused: the group chunks stay on the CPU.
		clodMeshMetadata.groupChunkTableCount = static_cast<uint32_t>(baselineGroupChunks.size());
		clodMeshMetadata.pageMapBase = pageMapGlobalBase;
		clodMeshMetadata.lodLevelInfoBase = hierarchyLevelInfoBase;
		clodMeshMetadata.lodLevelCount = static_cast<uint32_t>(lodLevelRoots.size());
		clodMeshMetadata.maxDepth = asset.MaxDepth();
		clodMeshMetadata.assemblyTransformBase = clusterLODAssemblyTransformsView != nullptr
			? static_cast<uint32_t>(clusterLODAssemblyTransformsView->GetOffset() / sizeof(ClusterLODAssemblyTransform))
			: 0u;
		clodMeshMetadata.assemblyTransformCount = static_cast<uint32_t>(asset.AssemblyTransforms().size());
		clodMeshMetadata.assemblyInstanceBase = clusterLODAssemblyInstancesView != nullptr
			? static_cast<uint32_t>(clusterLODAssemblyInstancesView->GetOffset() / sizeof(ClusterLODAssemblyInstance))
			: 0u;
		clodMeshMetadata.assemblyInstanceCount = static_cast<uint32_t>(asset.AssemblyInstances().size());
		clodMeshMetadata.assemblyBoneRemapBase = clusterLODAssemblyBoneRemapsView != nullptr
			? static_cast<uint32_t>(clusterLODAssemblyBoneRemapsView->GetOffset() / sizeof(ClusterLODAssemblyBoneRemap))
			: 0u;
		clodMeshMetadata.assemblyBoneRemapCount = static_cast<uint32_t>(asset.AssemblyBoneRemaps().size());
		clodMeshMetadata.nodeSkinningInfoBase = static_cast<uint32_t>(nodeSkinningInfoBase64);
		clodMeshMetadata.nodeSkinningInfoCount = requiresNodeSkinningSidecar
			? static_cast<uint32_t>(asset.NodeSkinningInfos().size())
			: 0u;
		clodMeshMetadata.nodeBoneIndexBase = static_cast<uint32_t>(nodeBoneIndexBase64);
		clodMeshMetadata.nodeBoneIndexCount = requiresNodeSkinningSidecar
			? static_cast<uint32_t>(asset.NodeBoneIndices().size())
			: 0u;
		clodMeshMetadata.nodeBoneLimit = requiresNodeSkinningSidecar ? asset.NodeBoneLimit() : 0u;
		const uint64_t meshIdentity = registration.meshIdentity;
		clodMeshMetadata.meshIdentityLo = static_cast<uint32_t>(meshIdentity);
		clodMeshMetadata.meshIdentityHi = static_cast<uint32_t>(meshIdentity >> 32u);
		clodMeshMetadata.materialSlotCount = asset.MaterialSlotCount();
		sharedState->ownedMeshMetadataView = allocations.Add(*m_clodMeshMetadata, &clodMeshMetadata, sizeof(CLodMeshMetadata), sizeof(CLodMeshMetadata));
		if (!sharedState->ownedMeshMetadataView) {
			spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical mesh metadata view for mesh globalID={}", registration.meshIdentity);
			return false;
		}
		if (sharedState->ownedMeshMetadataView != nullptr) {
			sharedState->clodMeshMetadataIndex = static_cast<uint32_t>(sharedState->ownedMeshMetadataView->GetOffset() / sizeof(CLodMeshMetadata));
		}
		// Every group names its part (this metadata row): whatever reaches a group (a portal, a run record) finds the part's
		// tables from it, so no traversal record has to name a part.
		for (CLodGpuGroup& group : gpuGroups) group.partIndex = sharedState->clodMeshMetadataIndex;
		sharedState->groupsBase = groupsBase;
		if (!ResolveLinkTargets(registration, *sharedState)) {
			return false;
		}
		if (!sharedState->linkTargetsByLocal.empty()) {
			std::vector<uint32_t> words;
			std::vector<std::pair<uint32_t, uint32_t>> firsts; // group, its first word
			for (const auto& [group, targets] : sharedState->linkTargetsByLocal) {
				firsts.emplace_back(group, static_cast<uint32_t>(words.size()));
				for (const auto& target : targets) words.push_back(target.group | (target.branches << CLodLinkTargetBranchShift));
				// Nothing behind the portals: one target that no view needs.
				if (targets.empty()) words.push_back(0u);
				words.back() |= CLodLinkTargetLastBit;
			}
			sharedState->ownedLinkTargetsView = allocations.Add(*m_clodLinkTargets, words.data(), words.size() * sizeof(uint32_t), sizeof(uint32_t));
			if (!sharedState->ownedLinkTargetsView) {
				spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate link targets for mesh globalID={}", registration.meshIdentity);
				return false;
			}
			const uint32_t base = static_cast<uint32_t>(sharedState->ownedLinkTargetsView->GetOffset() / sizeof(uint32_t));
			for (const auto& [group, first] : firsts) gpuGroups[group].firstSegment = base + first;
		}
		m_clusterLODGroups->UpdateView(clusterLODGroupsView.get(), gpuGroups.data());
		sharedState->ownedAssemblyMaterialBasesView = std::move(clusterLODAssemblyMaterialBasesView);
		{
			const auto& nodes = asset.Nodes();
			const auto& lodLevelRootsForLog = asset.LodLevelRoots();
			const uint32_t topNode = asset.RootNodeIndex();
			const ClusterLODNode* root = topNode < nodes.size() ? &nodes[topNode] : nullptr;
			spdlog::debug(
				"CLOD mesh upload root: mesh={} groups={} nodes={} topNode={} rootKind={} rootChildren={} rootError={} rootCullSphere=({},{},{},{}) rootLodSphere=({},{},{},{}) lodLevels={} maxDepth={} maxTraversalDepth={}",
				registration.meshIdentity,
				asset.Groups().size(),
				nodes.size(),
				topNode,
				root != nullptr ? root->range.kind : 0xFFFFFFFFu,
				(root != nullptr && root->range.kind == CLOD_NODE_INTERNAL) ? (root->range.countMinusOne + 1u) : 0u,
				root != nullptr ? root->traversalMetric.maxQuadricError : 0.0f,
				root != nullptr ? root->traversalMetric.cullingSphere.x : 0.0f,
				root != nullptr ? root->traversalMetric.cullingSphere.y : 0.0f,
				root != nullptr ? root->traversalMetric.cullingSphere.z : 0.0f,
				root != nullptr ? root->traversalMetric.cullingSphere.w : 0.0f,
				root != nullptr ? root->traversalMetric.lodBoundingSphere.x : 0.0f,
				root != nullptr ? root->traversalMetric.lodBoundingSphere.y : 0.0f,
				root != nullptr ? root->traversalMetric.lodBoundingSphere.z : 0.0f,
				root != nullptr ? root->traversalMetric.lodBoundingSphere.w : 0.0f,
				lodLevelRootsForLog.size(),
				asset.MaxDepth(),
				asset.MaxTraversalDepth());
			for (uint32_t levelIndex = 0u; levelIndex < std::min<uint32_t>(static_cast<uint32_t>(lodLevelRootsForLog.size()), 8u); ++levelIndex)
			{
				const uint32_t levelRootNode = lodLevelRootsForLog[levelIndex];
				const ClusterLODNode* levelRoot = levelRootNode < nodes.size() ? &nodes[levelRootNode] : nullptr;
				spdlog::debug(
					"CLOD mesh upload lod root: mesh={} level={} node={} kind={} children={} error={} lodRadius={}",
					registration.meshIdentity,
					levelIndex,
					levelRootNode,
					levelRoot != nullptr ? levelRoot->range.kind : 0xFFFFFFFFu,
					(levelRoot != nullptr && levelRoot->range.kind == CLOD_NODE_INTERNAL) ? (levelRoot->range.countMinusOne + 1u) : 0u,
					levelRoot != nullptr ? levelRoot->traversalMetric.maxQuadricError : 0.0f,
					levelRoot != nullptr ? levelRoot->traversalMetric.lodBoundingSphere.w : 0.0f);
			}
		}
		sharedState->groupsBase = groupsBase;
		sharedState->groupCount = static_cast<uint32_t>(baselineGroupChunks.size());
		sharedState->baselineGroupChunks = std::move(baselineGroupChunks);
		sharedState->groupResidentFlags = std::move(groupResidentFlags);
		sharedState->ownedPageMapView = std::move(pageMapView);
		sharedState->pageMapGlobalBase = pageMapGlobalBase;
		sharedState->totalPageMapEntries = totalPageMapEntries;
		sharedState->pageMapEntriesCPU.resize(totalPageMapEntries);
		sharedState->residentGroupAllocations.resize(sharedState->groupCount);

		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::PublishSharedStreamingState");
			auto& registered = m_registeredMeshes[asset.Id()].streaming;
			if (registered != nullptr && registered != sharedState) {
				// Unreachable while CheckMesh refuses assets uploaded before; kept so a state is never left in the index.
				m_clodGroupRangeIndex.Remove(registered->groupsBase, registered->groupsBase + registered->groupCount, registered.get());
			}
			registered = sharedState;
			if (sharedState->groupCount != 0u) {
				m_clodGroupRangeIndex.Insert({ sharedState->groupsBase, sharedState->groupsBase + sharedState->groupCount, sharedState });
			}
			PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::SharedMeshAdded, sharedState);
		}
	}

	{
		RegisteredMesh& registered = m_registeredMeshes[asset.Id()];
		registered.groupsView = std::move(clusterLODGroupsView);
		registered.segmentsView = std::move(clusterLODSegmentsView);
		registered.nodesView = std::move(clusterLODNodesView);
		registered.nodeSkinningInfosView = std::move(clusterLODNodeSkinningInfosView);
		registered.nodeBoneIndicesView = std::move(clusterLODNodeBoneIndicesView);
		registered.assemblyTransformsView = std::move(clusterLODAssemblyTransformsView);
		registered.assemblyInstancesView = std::move(clusterLODAssemblyInstancesView);
		registered.assemblyBoneRemapsView = std::move(clusterLODAssemblyBoneRemapsView);
		registered.assemblyBoneRemapIndicesView = std::move(clusterLODAssemblyBoneRemapIndicesView);
		registered.hasPortalParts = !registration.portalParts.empty();
		if (registered.streaming) {
			for (const CLodMeshAsset* part : registration.portalParts) {
				if (auto state = part ? FindSharedState(part) : nullptr) registered.streaming->portalParts.push_back(std::move(state));
			}
		}
	}
	allocations.Commit();
	{
		ZoneScopedN("MeshManager::AddMesh::ReleaseCpuData");
		asset.ReleaseChunkUploadData();
		asset.ReleaseHierarchyCpuData();
		asset.ReleaseGroupChunkMetadataCpuData();
	}

	return true;
}

bool CLodGeometryStore::ResolveLinkTargets(const CLodMeshRegistration& registration, CLodSharedStreamingState& state) const {
	const CLodPartView part = registration.asset->Part();
	const auto groupPortals = part.GroupPortals();
	if (groupPortals.empty()) {
		return true;
	}
	ZoneScopedN("CLodGeometryStore::ResolveLinkTargets");

	// What a portal enters: its groups in a branch, those with the largest errors first, so that what a portal needs is a prefix.
	struct Entered {
		uint32_t local = 0;
		float error = 0.0f; // of what replaces the group; the largest float when nothing does
	};
	struct Target {
		const CLodSharedStreamingState* state = nullptr;
		std::vector<Entered> triangle; // or both branches, without forks
		std::vector<Entered> voxel;
		bool forked = false;
	};
	const auto makeTarget = [](const CLodSharedStreamingState& entered, std::span<const uint32_t> locals) {
		Target target;
		target.state = &entered;
		target.forked = !entered.voxelParentGroupByLocal.empty();
		const auto append = [&](std::vector<Entered>& out, uint32_t branch, const std::vector<int32_t>& parents) {
			for (const uint32_t local : locals) {
				if ((ClusterLODGroupBranches(entered.groups[local].flags) & branch) == 0u) continue;
				const uint32_t first = ClusterLODFirstUsedWith(entered.groups, parents, local);
				const ClusterLODGroup& group = entered.groups[first];
				float error = group.bounds.error;
				if (branch == CLOD_BRANCH_VOXEL && group.branchGroupId >= 0 && static_cast<size_t>(group.branchGroupId) < entered.groups.size()) {
					error = entered.groups[static_cast<size_t>(group.branchGroupId)].bounds.error;
				}
				if (first >= parents.size() || parents[first] < 0) error = FLT_MAX;
				out.push_back({ local, error });
			}
			std::stable_sort(out.begin(), out.end(), [](const Entered& a, const Entered& b) { return a.error > b.error; });
		};
		append(target.triangle, CLOD_BRANCH_TRIANGLE, entered.parentGroupByLocal);
		if (target.forked) append(target.voxel, CLOD_BRANCH_VOXEL, entered.voxelParentGroupByLocal);
		return target;
	};

	const auto portals = part.Portals();
	const auto entryErrors = part.PortalEntryErrors();
	const auto nodes = part.Nodes();
	// By where the portals lead: a part of this mesh by its node, another mesh by its place in portalParts.
	std::unordered_map<uint64_t, Target> targets;
	const auto targetKey = [](const ClusterLODAssemblyInstance& portal) {
		return (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u
			? (uint64_t{ 1u } << 32u) | portal.stackDepth : uint64_t{ portal.targetNode };
	};
	// Each group's targets, each with the smallest error a portal of the group enters it at.
	std::unordered_map<uint32_t, std::unordered_map<uint64_t, float>> entered;
	for (const auto& [group, portalIndex] : groupPortals) {
		const ClusterLODAssemblyInstance portal = portals[portalIndex];
		const uint64_t key = targetKey(portal);
		const float entryError = portalIndex < entryErrors.size() ? entryErrors[portalIndex] : FLT_MAX;
		const auto [smallest, added] = entered[group].try_emplace(key, entryError);
		if (!added) smallest->second = std::min(smallest->second, entryError);
		if (targets.contains(key)) continue;

		std::vector<uint32_t> locals;
		if ((portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u) {
			const RegisteredMesh* other = portal.stackDepth < registration.portalParts.size()
				? FindRegisteredMesh(registration.portalParts[portal.stackDepth]) : nullptr;
			if (other == nullptr || other->streaming == nullptr) {
				spdlog::error("CLodGeometryStore: hierarchy root globalID={} names part {} before it is registered", registration.meshIdentity, portal.stackDepth);
				return false;
			}
			locals.resize(other->streaming->groups.size());
			std::iota(locals.begin(), locals.end(), 0u);
			targets.emplace(key, makeTarget(*other->streaming, locals));
			continue;
		}
		// Behind a further portal is that portal's group's to ask for.
		std::vector<uint32_t> stack{ portal.targetNode };
		while (!stack.empty()) {
			const uint32_t nodeIndex = stack.back();
			stack.pop_back();
			if (nodeIndex >= nodes.size()) continue;
			const ClusterLODNode node = nodes[nodeIndex];
			if (node.range.kind == CLOD_NODE_INTERNAL) {
				for (uint32_t child = 0u; child <= node.range.countMinusOne; ++child) stack.push_back(node.range.indexOrOffset + child);
			} else if (node.range.ownerGroupId < state.groups.size()) {
				locals.push_back(node.range.ownerGroupId);
			}
		}
		std::sort(locals.begin(), locals.end());
		locals.erase(std::unique(locals.begin(), locals.end()), locals.end());
		targets.emplace(key, makeTarget(state, locals));
	}

	// Of the groups a portal needs, only those no other one implies: a resident group's coarser groups are resident. A group whose
	// two branches have different parents implies neither, because streaming keeps the parents of the active branches only.
	std::vector<std::pair<uint32_t, uint32_t>> found; // group (global), branches
	std::unordered_set<uint32_t> resolved;
	const auto append = [&](const Target& target, const std::vector<Entered>& groups, float entryError, uint32_t branches, const auto& resolve) {
		if (branches == 0u) return;
		const CLodSharedStreamingState& entered = *target.state;
		const bool voxel = target.forked && branches == CLOD_BRANCH_VOXEL;
		const auto& parents = voxel ? entered.voxelParentGroupByLocal : entered.parentGroupByLocal;
		std::unordered_set<uint32_t> needed;
		std::unordered_set<uint32_t> implied;
		for (const Entered& candidate : groups) {
			if (candidate.error <= entryError && candidate.error != FLT_MAX) break;
			if ((entered.groups[candidate.local].flags & CLOD_GROUP_FLAG_HAS_PORTALS) == 0u) {
				needed.insert(candidate.local);
				continue;
			}
			// A link group behind the portal needs its own targets in.
			if (&entered == &state) resolve(candidate.local, resolve);
			const auto links = entered.linkTargetsByLocal.find(candidate.local);
			if (links == entered.linkTargetsByLocal.end()) continue;
			for (const auto& link : links->second) {
				if ((link.branches & branches) != 0u) found.emplace_back(link.group, link.branches & branches);
			}
		}
		for (const uint32_t local : needed) {
			if (target.forked && entered.parentGroupByLocal[local] != entered.voxelParentGroupByLocal[local]) continue;
			if (local < parents.size() && parents[local] >= 0) implied.insert(static_cast<uint32_t>(parents[local]));
		}
		for (const uint32_t local : needed) {
			if (!implied.contains(local)) found.emplace_back(entered.groupsBase + local, branches);
		}
	};
	const auto resolve = [&](uint32_t group, const auto& self) -> void {
		if (!resolved.insert(group).second) return;
		const auto groupTargets = entered.find(group);
		if (groupTargets == entered.end()) return;
		std::vector<std::pair<uint32_t, uint32_t>> outer;
		outer.swap(found);
		const uint32_t groupBranches = ClusterLODGroupBranches(state.groups[group].flags);
		for (const auto& [key, entryError] : groupTargets->second) {
			const Target& target = targets.at(key);
			const uint32_t triangleBranches = groupBranches & (target.forked ? CLOD_BRANCH_TRIANGLE : CLOD_BRANCH_ALL);
			append(target, target.triangle, entryError, triangleBranches, self);
			if (target.forked) append(target, target.voxel, entryError, groupBranches & CLOD_BRANCH_VOXEL, self);
		}
		std::sort(found.begin(), found.end());
		auto& links = state.linkTargetsByLocal[group];
		for (const auto& [targetGroup, branches] : found) {
			if (!links.empty() && links.back().group == targetGroup) links.back().branches |= branches;
			else links.push_back({ targetGroup, branches });
		}
		found.swap(outer);
	};
	for (const auto& [group, _] : entered) resolve(group, resolve);
	return true;
}

void CLodGeometryStore::InvalidateCLodDiskStreamingPipeline() {
	std::lock_guard publicationLock(m_authoringMutex);
	m_clodDiskStreaming->Invalidate();
}

void CLodGeometryStore::RecomputeCLodActiveMaxTraversalDepth()
{
	std::lock_guard publicationLock(m_authoringMutex);
	uint32_t maxTraversalDepth = 0u;
	for (const auto& [_, registered] : m_registeredMeshes) {
		const auto& sharedState = registered.streaming;
		if (sharedState == nullptr || sharedState->activeInstanceCount == 0u) {
			continue;
		}

		maxTraversalDepth = std::max(maxTraversalDepth, sharedState->maxTraversalDepth);
	}

	m_clodActiveMaxTraversalDepth.store(maxTraversalDepth, std::memory_order_release);
}

void CLodGeometryStore::ProcessCLodDiskStreamingIO() {
	m_clodDiskStreaming->ProcessIO();
}



CLodGeometryStore::CLodGroupRangeIndex::~CLodGroupRangeIndex() {
	for (auto& block : m_blocks) {
		delete block.load(std::memory_order_relaxed);
	}
}

CLodGeometryStore::CLodGroupRangeIndex::ChunkSlot* CLodGeometryStore::CLodGroupRangeIndex::WritableSlot(uint32_t chunk) {
	const uint32_t blockIndex = chunk >> kBlockShift;
	if (blockIndex >= kBlockCount) {
		return nullptr;
	}
	Block* block = m_blocks[blockIndex].load(std::memory_order_acquire);
	if (block == nullptr) {
		// Only writers create blocks, and they are serialized.
		block = new Block();
		m_blocks[blockIndex].store(block, std::memory_order_release);
	}
	return &block->chunks[chunk & ((1u << kBlockShift) - 1u)];
}

const CLodGeometryStore::CLodGroupRangeIndex::ChunkSlot* CLodGeometryStore::CLodGroupRangeIndex::ReadableSlot(uint32_t chunk) const {
	const uint32_t blockIndex = chunk >> kBlockShift;
	if (blockIndex >= kBlockCount) {
		return nullptr;
	}
	const Block* block = m_blocks[blockIndex].load(std::memory_order_acquire);
	return block != nullptr ? &block->chunks[chunk & ((1u << kBlockShift) - 1u)] : nullptr;
}

template <typename Edit>
void CLodGeometryStore::CLodGroupRangeIndex::EditChunks(uint32_t begin, uint32_t end, Edit&& edit) {
	if (end <= begin) {
		return;
	}
	for (uint32_t chunk = begin >> kChunkShift; chunk <= ((end - 1u) >> kChunkShift); ++chunk) {
		ChunkSlot* slot = WritableSlot(chunk);
		if (slot == nullptr) {
			spdlog::error("CLod group range index: groups [{}, {}) are past its {} groups", begin, end, uint64_t(kBlockCount) << (kBlockShift + kChunkShift));
			return;
		}
		const std::shared_ptr<const Chunk> current = slot->load(std::memory_order_acquire);
		auto next = current ? std::make_shared<Chunk>(*current) : std::make_shared<Chunk>();
		edit(*next);
		slot->store(std::shared_ptr<const Chunk>(std::move(next)), std::memory_order_release);
	}
}

void CLodGeometryStore::CLodGroupRangeIndex::Insert(const CLodSharedStreamingRange& range) {
	EditChunks(range.begin, range.end, [&](Chunk& chunk) {
		const auto at = std::upper_bound(chunk.begin(), chunk.end(), range.begin, [](uint32_t value, const CLodSharedStreamingRange& entry) {
			return value < entry.begin;
		});
		chunk.insert(at, range);
	});
}

void CLodGeometryStore::CLodGroupRangeIndex::Remove(uint32_t begin, uint32_t end, const CLodSharedStreamingState* state) {
	EditChunks(begin, end, [&](Chunk& chunk) {
		std::erase_if(chunk, [&](const CLodSharedStreamingRange& entry) {
			return entry.begin == begin && entry.end == end && entry.state.get() == state;
		});
	});
}

std::shared_ptr<CLodGeometryStore::CLodSharedStreamingState> CLodGeometryStore::CLodGroupRangeIndex::Find(uint32_t groupGlobalIndex, uint32_t& outGroupLocalIndex) const {
	outGroupLocalIndex = 0u;
	const ChunkSlot* slot = ReadableSlot(groupGlobalIndex >> kChunkShift);
	if (slot == nullptr) {
		return nullptr;
	}
	const std::shared_ptr<const Chunk> chunk = slot->load(std::memory_order_acquire);
	if (!chunk || chunk->empty()) {
		return nullptr;
	}
	auto it = std::upper_bound(chunk->begin(), chunk->end(), groupGlobalIndex, [](uint32_t value, const CLodSharedStreamingRange& entry) {
		return value < entry.begin;
	});
	if (it == chunk->begin()) {
		return nullptr;
	}
	--it;
	if (groupGlobalIndex >= it->end || it->state == nullptr) {
		return nullptr;
	}
	outGroupLocalIndex = groupGlobalIndex - it->begin;
	return it->state;
}

void CLodGeometryStore::PublishCLodStreamingDomainEvent(org::clod::CLodStreamingDomainEvent event) {
	if (event.groupCount == 0u && event.kind != org::clod::CLodStreamingDomainEventKind::FullReset) {
		return;
	}

	const auto publicationEvent = event;
	{
		std::lock_guard lock(m_clodStreamingDomainEventsMutex);
		m_clodStreamingDomainEvents.push_back(std::move(event));
	}
	m_clodStreamingDomainEventGeneration.fetch_add(1u, std::memory_order_release);
	if (m_domainEventObserver) {
		m_domainEventObserver(publicationEvent);
	}
}

namespace {
	void AppendGlobalRanges(
		std::vector<CLodActiveGroupRange>& out,
		std::span<const ClusterLODRuntimeSummary::GroupRange> localRanges,
		uint32_t groupsBase,
		uint32_t groupCount) {
		for (const auto& localRange : localRanges) {
			if (localRange.groupCount == 0u || localRange.firstGroup >= groupCount) {
				continue;
			}
			CLodActiveGroupRange range{};
			range.groupsBase = groupsBase + localRange.firstGroup;
			range.groupCount = std::min<uint32_t>(localRange.groupCount, groupCount - localRange.firstGroup);
			range.branches = localRange.branches;
			out.push_back(range);
		}
	}
}

void CLodGeometryStore::PublishCLodStreamingDomainEventForSharedState(
	org::clod::CLodStreamingDomainEventKind kind,
	const std::shared_ptr<CLodSharedStreamingState>& sharedState) {
	if (sharedState == nullptr || sharedState->groupCount == 0u) {
		return;
	}

	org::clod::CLodStreamingDomainEvent event{};
	event.kind = kind;
	event.groupsBase = sharedState->groupsBase;
	event.groupCount = sharedState->groupCount;
	event.maxTraversalDepth = sharedState->maxTraversalDepth;
	if (sharedState->basePinned) {
		AppendGlobalRanges(event.baseRanges, sharedState->baseRanges, sharedState->groupsBase, sharedState->groupCount);
	}
	PublishCLodStreamingDomainEvent(std::move(event));
}

void CLodGeometryStore::DrainCLodStreamingDomainEvents(std::vector<org::clod::CLodStreamingDomainEvent>& outEvents, uint64_t& outGeneration) {
	outEvents.clear();
	{
		std::lock_guard lock(m_clodStreamingDomainEventsMutex);
		outEvents.swap(m_clodStreamingDomainEvents);
	}
	outGeneration = m_clodStreamingDomainEventGeneration.load(std::memory_order_acquire);
}

bool CLodGeometryStore::TryGetCLodParentGroup(uint32_t groupGlobalIndex, uint32_t& outParentGlobalIndex) const {
	uint32_t localIndex = 0u;
	auto sharedState = const_cast<CLodGeometryStore*>(this)->FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localIndex);
	if (sharedState == nullptr || localIndex >= sharedState->parentGroupByLocal.size()) {
		return false;
	}

	const bool voxelParents = (GetCLodActiveBranches() & CLOD_BRANCH_VOXEL) != 0u &&
		localIndex < sharedState->voxelParentGroupByLocal.size();
	const int32_t parentLocal = voxelParents
		? sharedState->voxelParentGroupByLocal[localIndex]
		: sharedState->parentGroupByLocal[localIndex];
	if (parentLocal < 0) {
		return false;
	}

	const uint32_t parentLocalU32 = static_cast<uint32_t>(parentLocal);
	if (parentLocalU32 >= sharedState->groupCount || parentLocalU32 == localIndex) {
		return false;
	}

	outParentGlobalIndex = sharedState->groupsBase + parentLocalU32;
	return true;
}

void CLodGeometryStore::GetCLodChildGroups(uint32_t parentGroupGlobalIndex, std::vector<uint32_t>& outChildGroups) const {
	outChildGroups.clear();

	uint32_t localIndex = 0u;
	auto sharedState = const_cast<CLodGeometryStore*>(this)->FindCLodSharedStreamingStateByGlobalGroup(parentGroupGlobalIndex, localIndex);
	if (sharedState == nullptr || localIndex >= sharedState->childrenByLocalParent.size()) {
		return;
	}

	const bool voxelChildren = (GetCLodActiveBranches() & CLOD_BRANCH_VOXEL) != 0u &&
		localIndex < sharedState->voxelChildrenByLocalParent.size();
	const auto& localChildren = voxelChildren
		? sharedState->voxelChildrenByLocalParent[localIndex]
		: sharedState->childrenByLocalParent[localIndex];
	outChildGroups.reserve(localChildren.size());
	for (uint32_t childLocal : localChildren) {
		if (childLocal < sharedState->groupCount) {
			outChildGroups.push_back(sharedState->groupsBase + childLocal);
		}
	}
}

std::vector<uint32_t> CLodGeometryStore::GetCLodGroupMeshPageIndices(const CLodSharedStreamingState& state, uint32_t groupLocalIndex) const {
	std::vector<uint32_t> meshPageIndices;
	if (groupLocalIndex >= state.groups.size()) {
		return meshPageIndices;
	}

	if (groupLocalIndex + 1u < state.groupPageReferenceOffsets.size()) {
		const uint32_t refBegin = state.groupPageReferenceOffsets[groupLocalIndex];
		const uint32_t refEnd = state.groupPageReferenceOffsets[groupLocalIndex + 1u];
		if (refBegin <= refEnd && refEnd <= state.groupPageReferences.size()) {
			meshPageIndices.assign(state.groupPageReferences.begin() + refBegin, state.groupPageReferences.begin() + refEnd);
		}
	}

	const ClusterLODGroup& group = state.groups[groupLocalIndex];
	if (meshPageIndices.empty() && group.pageCount > 0u) {
		meshPageIndices.reserve(group.pageCount);
		for (uint32_t pageIndex = 0; pageIndex < group.pageCount; ++pageIndex) {
			meshPageIndices.push_back(group.pageMapBase + pageIndex);
		}
	}
	return meshPageIndices;
}

std::vector<uint32_t> CLodGeometryStore::GetCLodGroupPageMapOffsets(const CLodSharedStreamingState& state, uint32_t groupLocalIndex) const {
	std::vector<uint32_t> pageMapOffsets;
	if (groupLocalIndex >= state.groups.size()) {
		return pageMapOffsets;
	}

	const ClusterLODGroup& group = state.groups[groupLocalIndex];
	const std::vector<uint32_t> meshPageIndices = GetCLodGroupMeshPageIndices(state, groupLocalIndex);
	const uint32_t pageCount = !meshPageIndices.empty()
		? static_cast<uint32_t>(meshPageIndices.size())
		: group.pageCount;
	if (pageCount == 0u) {
		return pageMapOffsets;
	}
	if (group.pageCount != pageCount) {
		spdlog::warn(
			"CLod streaming: group {} has page-map count {} but {} streamable mesh pages",
			state.groupsBase + groupLocalIndex,
			group.pageCount,
			pageCount);
	}

	pageMapOffsets.reserve(pageCount);
	for (uint32_t pageOffset = 0u; pageOffset < pageCount; ++pageOffset) {
		pageMapOffsets.push_back(group.pageMapBase + pageOffset);
	}
	return pageMapOffsets;
}

bool CLodGeometryStore::ResolveCLodDiskReadGroup(uint32_t groupGlobalIndex, org::clod::CLodDiskReadGroup& out) {
	uint32_t localIndex = 0u;
	auto sharedState = FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localIndex);
	if (sharedState == nullptr) {
		return false;
	}

	if (localIndex >= sharedState->groupChunkHints.size() ||
		localIndex >= sharedState->residentGroupAllocations.size()) {
		return false;
	}

	const auto& sourceChunk = sharedState->groupChunkHints[localIndex];
	const auto& residentAllocations = sharedState->residentGroupAllocations[localIndex];
	const bool hasRequiredAllocations =
		IsCLodGroupResident(*sharedState, localIndex) &&
		(!residentAllocations.pageAllocations.empty() || sourceChunk.pageCount == 0u);
	if (hasRequiredAllocations || sharedState->cacheSource.containerFileName.empty()) {
		return false;
	}

	const auto& pageDiskLocators = sharedState->pageDiskLocators;
	if (localIndex >= sharedState->groups.size() ||
		pageDiskLocators.empty()) {
		return false;
	}
	const ClusterLODGroup& group = sharedState->groups[localIndex];
	std::vector<uint32_t> meshPageIndices = GetCLodGroupMeshPageIndices(*sharedState, localIndex);
	if (std::any_of(meshPageIndices.begin(), meshPageIndices.end(), [&](uint32_t pageIndex) { return pageIndex >= pageDiskLocators.size(); })) {
		return false;
	}

	out.groupLocalIndex = localIndex;
	out.groupsBase = sharedState->groupsBase;
	out.pageMapBase = group.pageMapBase;
	out.meshPageIndices = std::move(meshPageIndices);
	out.source = std::move(sharedState);
	return true;
}

bool CLodGeometryStore::GetCLodCompletionTarget(uint32_t groupGlobalIndex, org::clod::CLodDiskCompletionTarget& out) {
	uint32_t localIndex = 0u;
	auto sharedState = FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localIndex);
	if (sharedState == nullptr) {
		return false;
	}
	if (localIndex >= sharedState->baselineGroupChunks.size() ||
		localIndex >= sharedState->residentGroupAllocations.size() ||
		localIndex >= sharedState->groups.size()) {
		return false;
	}
	out.groupLocalIndex = localIndex;
	out.groupsBase = sharedState->groupsBase;
	out.baselineChunk = sharedState->baselineGroupChunks[localIndex];
	out.source = std::move(sharedState);
	return true;
}

void CLodGeometryStore::DrainCompletedCLodDiskStreamingGroups(std::vector<org::clod::CLodDiskStreamingCompletion>& outCompletions) {
	m_clodDiskStreaming->DrainCompletions(outCompletions);
}

bool CLodGeometryStore::FreeCLodGroupEviction(uint32_t groupGlobalIndex) {
	return EvictCLodGroupResidency(groupGlobalIndex, false);
}

bool CLodGeometryStore::EvictCLodGroupResidency(uint32_t groupGlobalIndex, bool clearPageMapEntries) {
	uint32_t localIndex = 0u;
	auto sharedState = FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localIndex);
	if (sharedState == nullptr) {
		return false;
	}

	std::lock_guard<std::mutex> residencyLock(m_clodResidencyMutex);
	const bool evicted = ApplyCLodGroupEviction(*sharedState, localIndex, clearPageMapEntries);
	return evicted;
}

void CLodGeometryStore::MarkCLodGroupUnloadable(uint32_t groupGlobalIndex) {
	uint32_t localIndex = 0u;
	auto sharedState = FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localIndex);
	if (sharedState == nullptr) {
		return;
	}

	std::lock_guard<std::mutex> residencyLock(m_clodResidencyMutex);
	const auto pageMapOffsets = GetCLodGroupPageMapOffsets(*sharedState, localIndex);
	if (IsCLodGroupResident(*sharedState, localIndex) || pageMapOffsets.empty() ||
		pageMapOffsets.front() >= sharedState->pageMapEntriesCPU.size()) {
		return;
	}
	GroupPageMapEntry& entry = sharedState->pageMapEntriesCPU[pageMapOffsets.front()];
	entry = GroupPageMapEntry{};
	entry.slabByteOffset = CLOD_PAGE_MAP_UNLOADABLE_BYTE_OFFSET;
	UploadCLodGroupPageMapRange(*sharedState, pageMapOffsets.front(), std::span<const GroupPageMapEntry>(&entry, 1));
}

bool CLodGeometryStore::CommitCLodGroupResidency(
	uint32_t groupGlobalIndex,
	const ClusterLODGroupChunk& chunk,
	std::span<const uint32_t> meshPageIndices,
	std::span<const GroupPageMapEntry> pageMapEntries,
	std::span<const PagePool::PageAllocation> pageAllocations,
	uint64_t streamedBytes) {
	uint32_t localIndex = 0u;
	auto sharedState = FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localIndex);
	if (sharedState == nullptr ||
		localIndex >= sharedState->baselineGroupChunks.size() ||
		localIndex >= sharedState->residentGroupAllocations.size() ||
		localIndex >= sharedState->groupResidentFlags.size()) {
		return false;
	}

	const auto expectedMeshPageIndices = GetCLodGroupMeshPageIndices(*sharedState, localIndex);
	const auto expectedPageMapOffsets = GetCLodGroupPageMapOffsets(*sharedState, localIndex);
	if (meshPageIndices.size() != expectedMeshPageIndices.size() ||
		pageMapEntries.size() != expectedMeshPageIndices.size() ||
		pageAllocations.size() != expectedMeshPageIndices.size() ||
		expectedPageMapOffsets.size() != expectedMeshPageIndices.size()) {
		spdlog::warn(
			"CLod streaming: refusing to commit group {} residency because payload page counts do not match expected group pages (meshPages={}, pageMapEntries={}, allocations={}, pageMapOffsets={}, expected={})",
			groupGlobalIndex,
			meshPageIndices.size(),
			pageMapEntries.size(),
			pageAllocations.size(),
			expectedPageMapOffsets.size(),
			expectedMeshPageIndices.size());
		return false;
	}
	if (!expectedMeshPageIndices.empty() && sharedState->ownedPageMapView == nullptr) {
		spdlog::warn(
			"CLod streaming: refusing to commit group {} residency because the mesh page-map view is missing",
			groupGlobalIndex);
		return false;
	}

	for (size_t i = 0; i < expectedMeshPageIndices.size(); ++i) {
		if (meshPageIndices[i] != expectedMeshPageIndices[i] ||
			expectedPageMapOffsets[i] >= sharedState->pageMapEntriesCPU.size() ||
			!pageAllocations[i].IsValid() ||
			pageMapEntries[i].slabDescriptorIndex == 0u) {
			spdlog::warn(
				"CLod streaming: refusing to commit group {} residency because page {} is not fully renderable",
				groupGlobalIndex,
				i);
			return false;
		}
		if (m_clodPagePool != nullptr) {
			const uint32_t expectedSlabDescriptor = m_clodPagePool->GetSlabDescriptorIndex(pageAllocations[i]);
			const uint32_t expectedSlabByteOffset =
				static_cast<uint32_t>(m_clodPagePool->PageToSlabByteOffset(pageAllocations[i].firstPageID));
			if (pageMapEntries[i].slabDescriptorIndex != expectedSlabDescriptor ||
				pageMapEntries[i].slabByteOffset != expectedSlabByteOffset) {
				spdlog::warn(
					"CLod streaming: refusing to commit group {} residency because page {} map entry points at descriptor/offset {}:{} but allocation page {} resolves to {}:{}",
					groupGlobalIndex,
					i,
					pageMapEntries[i].slabDescriptorIndex,
					pageMapEntries[i].slabByteOffset,
					pageAllocations[i].firstPageID,
					expectedSlabDescriptor,
					expectedSlabByteOffset);
				return false;
			}
		}
	}

	std::lock_guard<std::mutex> residencyLock(m_clodResidencyMutex);

	auto& residentAllocations = sharedState->residentGroupAllocations[localIndex];
	const bool wasResident = IsCLodGroupResident(*sharedState, localIndex);
	const uint32_t previousAllocationCount = static_cast<uint32_t>(residentAllocations.pageAllocations.size());
	uint64_t previousAllocationBytes = 0u;
	if (m_clodPagePool != nullptr) {
		for (const PagePool::PageAllocation& allocation : residentAllocations.pageAllocations) {
			previousAllocationBytes += m_clodPagePool->GetPageSize(allocation.firstPageID);
		}
	}

	residentAllocations.Reset();
	residentAllocations.pageAllocations.assign(pageAllocations.begin(), pageAllocations.end());

	if (sharedState->ownedPageMapView) {
		for (size_t i = 0; i < meshPageIndices.size(); ++i) {
			const uint32_t pageMapOffset = expectedPageMapOffsets[i];
			if (pageMapOffset < sharedState->pageMapEntriesCPU.size()) {
				auto ownedEntry = pageMapEntries[i];
				ownedEntry.ownerMeshMetadataIndex = sharedState->clodMeshMetadataIndex;
				ownedEntry.ownerPageMapBase = sharedState->pageMapGlobalBase;
				sharedState->pageMapEntriesCPU[pageMapOffset] = ownedEntry;
			}
		}
		for (size_t i = 0; i < expectedPageMapOffsets.size(); ++i) {
			const auto pageMapOffset = expectedPageMapOffsets[i];
			if (pageMapOffset < sharedState->pageMapEntriesCPU.size()) {
				UploadCLodGroupPageMapRange(*sharedState, pageMapOffset,
					std::span<const GroupPageMapEntry>(
						&sharedState->pageMapEntriesCPU[pageMapOffset], 1));
			}
		}
	}

	sharedState->baselineGroupChunks[localIndex] = chunk;
	sharedState->groupResidentFlags[localIndex] = 1u;

	if (!wasResident) {
		m_debugResidentGroups.fetch_add(1u, std::memory_order_relaxed);
	}
	if (streamedBytes != 0u) {
		m_debugTotalStreamedBytes.fetch_add(streamedBytes, std::memory_order_relaxed);
	}
	const uint32_t newAllocationCount = static_cast<uint32_t>(residentAllocations.pageAllocations.size());
	uint64_t newAllocationBytes = 0u;
	if (m_clodPagePool != nullptr) {
		for (const PagePool::PageAllocation& allocation : residentAllocations.pageAllocations) {
			newAllocationBytes += m_clodPagePool->GetPageSize(allocation.firstPageID);
		}
	}
	if (newAllocationBytes >= previousAllocationBytes) {
		m_debugResidentAllocationBytes.fetch_add(
			newAllocationBytes - previousAllocationBytes,
			std::memory_order_relaxed);
	} else {
		const uint64_t difference = previousAllocationBytes - newAllocationBytes;
		const uint64_t previous =
			m_debugResidentAllocationBytes.load(std::memory_order_relaxed);
		m_debugResidentAllocationBytes.store(
			previous >= difference ? previous - difference : 0u,
			std::memory_order_relaxed);
	}
	if (newAllocationCount >= previousAllocationCount) {
		m_debugResidentAllocations.fetch_add(newAllocationCount - previousAllocationCount, std::memory_order_relaxed);
	} else {
		const uint32_t diff = previousAllocationCount - newAllocationCount;
		const uint32_t prev = m_debugResidentAllocations.load(std::memory_order_relaxed);
		m_debugResidentAllocations.store(prev >= diff ? prev - diff : 0u, std::memory_order_relaxed);
	}
	return true;
}

bool CLodGeometryStore::IsCLodGroupDiskIOQueued(uint32_t groupGlobalIndex) const {
	return m_clodDiskStreaming->IsGroupQueued(groupGlobalIndex);
}

bool CLodGeometryStore::HasPendingCLodDirectStorageLaunches() const {
	return m_clodDiskStreaming->HasPendingGpuReadLaunches();
}

bool CLodGeometryStore::HasPendingCLodDirectStorageUploads() const {
	return m_clodDiskStreaming->HasPendingGpuReadUploads();
}

std::pair<std::size_t, std::size_t> CLodGeometryStore::GetPendingCLodDirectStorageCounts() const {
	return m_clodDiskStreaming->GetPendingGpuReadCounts();
}

void CLodGeometryStore::SetCLodStreamingUploadFunction(PagePool::UploadFn fn) {
	m_clodStreamingUploadFn = std::move(fn);
	if (m_clodPagePool != nullptr) {
		m_clodPagePool->SetUploadFunction(m_clodStreamingUploadFn);
	}
}

void CLodGeometryStore::SetCLodStreamingWakeFunction(std::function<void()> fn) {
	m_clodDiskStreaming->SetWakeFunction(std::move(fn));
}

bool CLodGeometryStore::LaunchPendingCLodDirectStorageUploads(rhi::Timeline waitTimeline, uint64_t waitValue) {
	return m_clodDiskStreaming->LaunchPendingGpuReads(waitTimeline, waitValue);
}

bool CLodGeometryStore::QueueCLodGroupDiskIO(uint32_t groupGlobalIndex, const std::vector<bool>& segmentNeedsFetch, const std::vector<uint32_t>& preAllocatedPages, uint32_t priority, const CLodCache::GroupPayloadLayoutMetadata* prefetchedLayout) {
	return m_clodDiskStreaming->Queue(groupGlobalIndex, segmentNeedsFetch, preAllocatedPages, priority, prefetchedLayout);
}

uint32_t CLodGeometryStore::QueueCLodGroupDiskIOBatch(const std::vector<org::clod::CLodGroupDiskIOBatchRequest>& requests, std::vector<bool>* outQueuedByRequest) {
	return m_clodDiskStreaming->QueueBatch(requests, outQueuedByRequest);
}

bool CLodGeometryStore::TryGetCLodGroupPayloadLayout(uint32_t groupGlobalIndex, CLodCache::GroupPayloadLayoutMetadata& outLayout, std::string* outMessage) {
	outLayout.Clear();
	if (outMessage) {
		outMessage->clear();
	}

	uint32_t groupLocalIndex = 0u;
	auto sharedState = FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, groupLocalIndex);
	if (sharedState == nullptr) {
		if (outMessage) {
			*outMessage = "streaming state not found for group";
		}
		return false;
	}

	if (sharedState->cacheSource.containerFileName.empty()) {
		if (outMessage) {
			*outMessage = "mesh has no CLod disk streaming source";
		}
		return false;
	}

	const auto& pageDiskLocators = sharedState->pageDiskLocators;
	if (groupLocalIndex >= sharedState->groups.size() ||
		pageDiskLocators.empty()) {
		if (outMessage) {
			*outMessage = "mesh page disk locator missing";
		}
		return false;
	}
	std::vector<uint32_t> meshPageIndices = GetCLodGroupMeshPageIndices(*sharedState, groupLocalIndex);
	if (std::any_of(meshPageIndices.begin(), meshPageIndices.end(), [&](uint32_t pageIndex) { return pageIndex >= pageDiskLocators.size(); })) {
		if (outMessage) {
			*outMessage = "mesh page disk locator missing";
		}
		return false;
	}

	uint32_t pageCount = 0u;
	if (!CLodCache::ReadContainerPageCount(sharedState->cacheSource, pageCount)) {
		if (outMessage) {
			*outMessage = "failed to open CLod container";
		}
		return false;
	}

	if (pageCount != pageDiskLocators.size()) {
		if (outMessage) {
			*outMessage = "mesh page locator count does not match CLod container";
		}
		return false;
	}

	if (!CLodCache::GetMeshPagePayloadLayout(
		std::span<const ClusterLODGroupDiskLocator>(pageDiskLocators.data(), pageDiskLocators.size()),
		std::span<const uint32_t>(meshPageIndices.data(), meshPageIndices.size()),
		outLayout)) {
		if (outMessage) {
			*outMessage = "failed to read CLod mesh page payload layout";
		}
		return false;
	}
	outLayout.groupChunkMetadata = groupLocalIndex < sharedState->baselineGroupChunks.size()
		? std::optional<ClusterLODGroupChunk>(sharedState->baselineGroupChunks[groupLocalIndex])
		: std::nullopt;

	if (outMessage) {
		*outMessage = "read CLod group payload layout";
	}
	return true;
}

org::clod::CLodGroupStreamingInfo CLodGeometryStore::GetCLodGroupStreamingInfo(uint32_t groupGlobalIndex) const {
	org::clod::CLodGroupStreamingInfo info{};

	uint32_t localIndex = 0u;
	auto sharedState = const_cast<CLodGeometryStore*>(this)->FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localIndex);
	if (sharedState == nullptr) {
		return info;
	}

	if (localIndex >= sharedState->groupChunkHints.size()) {
		return info;
	}

	info.hint = sharedState->groupChunkHints[localIndex];
	info.groupsBase = sharedState->groupsBase;
	if (localIndex < sharedState->groups.size()) {
		const ClusterLODGroup& group = sharedState->groups[localIndex];
		info.group = group;
		info.pageMapBase = group.pageMapBase;
		info.meshPageIndices = GetCLodGroupMeshPageIndices(*sharedState, localIndex);
		info.meshPageBlobSizes.reserve(info.meshPageIndices.size());
		for (uint32_t meshPageIndex : info.meshPageIndices) {
			info.meshPageBlobSizes.push_back(
				meshPageIndex < sharedState->pageDiskLocators.size()
					? sharedState->pageDiskLocators[meshPageIndex].blobSizeBytes
					: 0u);
		}
		info.pageCount = static_cast<uint32_t>(info.meshPageIndices.size());
		const uint32_t firstSegment = group.firstSegment;
		const uint32_t segmentCount = group.segmentCount;
		if (firstSegment < sharedState->segments.size()) {
			const uint32_t clampedSegmentCount = std::min<uint32_t>(
				segmentCount,
				static_cast<uint32_t>(sharedState->segments.size() - firstSegment));
			info.segments.assign(
				sharedState->segments.begin() + firstSegment,
				sharedState->segments.begin() + firstSegment + clampedSegmentCount);
			info.referencedPageSegments.reserve(info.segments.size());
			for (uint32_t segmentOffset = 0u; segmentOffset < static_cast<uint32_t>(info.segments.size()); ++segmentOffset) {
				const ClusterLODGroupSegment& segment = info.segments[segmentOffset];
				if (segment.meshletCount == 0u || segment.pageIndex < group.pageMapBase) {
					continue;
				}
				const uint32_t localPageIndex = segment.pageIndex - group.pageMapBase;
				if (localPageIndex >= static_cast<uint32_t>(info.meshPageIndices.size())) {
					continue;
				}

				org::clod::CLodGroupStreamingInfo::ReferencedPageSegment referenced{};
				referenced.meshPageIndex = info.meshPageIndices[localPageIndex];
				referenced.sourceGroupLocalIndex = localIndex;
				referenced.sourceGroupGlobalIndex = sharedState->groupsBase + localIndex;
				referenced.segmentGlobalIndex = firstSegment + segmentOffset;
				referenced.segment = segment;
				info.referencedPageSegments.push_back(referenced);
			}
		}
	}
	info.vertexByteSize = sharedState->vertexByteSize;
	info.valid = true;
	return info;
}

void CLodGeometryStore::ZeroCLodGroupChunkCounts(ClusterLODGroupChunk& chunk) {
	chunk.groupVertexCount = 0;
	chunk.meshletCount = 0;
	chunk.meshletTrianglesByteCount = 0;
}

bool CLodGeometryStore::IsCLodGroupResident(const CLodSharedStreamingState& state, uint32_t groupLocalIndex) const {
	if (groupLocalIndex >= state.groupResidentFlags.size()) {
		return false;
	}
	if (groupLocalIndex < state.groups.size() &&
		state.groups[groupLocalIndex].pageCount != 0u &&
		(groupLocalIndex >= state.residentGroupAllocations.size() ||
			state.residentGroupAllocations[groupLocalIndex].pageAllocations.empty())) {
		return false;
	}
	return state.groupResidentFlags[groupLocalIndex] != 0u;
}

bool CLodGeometryStore::IsCLodMeshPageReferencedByResidentGroup(const CLodSharedStreamingState& state, uint32_t meshPageIndex) const {
	const size_t groupCount = std::min(state.groups.size(), state.groupResidentFlags.size());
	for (size_t groupLocalIndex = 0; groupLocalIndex < groupCount; ++groupLocalIndex) {
		if (state.groupResidentFlags[groupLocalIndex] == 0u) {
			continue;
		}

		const std::vector<uint32_t> meshPageIndices = GetCLodGroupMeshPageIndices(
			state,
			static_cast<uint32_t>(groupLocalIndex));
		if (std::find(meshPageIndices.begin(), meshPageIndices.end(), meshPageIndex) != meshPageIndices.end()) {
			return true;
		}
	}
	return false;
}

void CLodGeometryStore::DeallocateCLodGroupChunkAllocations(CLodSharedStreamingState& state, uint32_t groupLocalIndex) {
	if (groupLocalIndex >= state.residentGroupAllocations.size()) {
		return;
	}

	auto& residentAllocations = state.residentGroupAllocations[groupLocalIndex];

	// Page ownership is managed by CLodStreamingSystem's page LRU.
	// We only clear metadata here, the pages themselves are returned to the
	// LRU by the streaming system when it evicts the group.

	if (groupLocalIndex < state.baselineGroupChunks.size()) {
		auto& chunk = state.baselineGroupChunks[groupLocalIndex];
		ZeroCLodGroupChunkCounts(chunk);
	}

	residentAllocations.Reset();
}

void CLodGeometryStore::ReleaseAllCLodGroupChunkAllocations(CLodSharedStreamingState& state) {
	for (uint32_t groupLocalIndex = 0u; groupLocalIndex < state.groupCount; ++groupLocalIndex) {
		DeallocateCLodGroupChunkAllocations(state, groupLocalIndex);
	}
}

void CLodGeometryStore::UploadCLodGroupPageMapRange(
	CLodSharedStreamingState& state,
	uint32_t pageMapOffset,
	std::span<const GroupPageMapEntry> pageMapEntries) {
	if (state.ownedPageMapView == nullptr || pageMapEntries.empty()) {
		return;
	}

	const size_t byteOffset =
		state.ownedPageMapView->GetOffset() + static_cast<size_t>(pageMapOffset) * sizeof(GroupPageMapEntry);
	const size_t byteSize = pageMapEntries.size_bytes();
	if (m_clodStreamingUploadFn) {
		m_clodGroupPageMap->RetainExternalUpload(
			pageMapEntries.data(), byteSize, byteOffset);
		m_clodStreamingUploadFn(
			pageMapEntries.data(),
			byteSize,
			org::runtime::UploadTarget::FromShared(m_clodGroupPageMap),
			byteOffset);
		return;
	}

	auto bulkWrite = m_clodGroupPageMap->BeginBulkWrite();
	if (bulkWrite.data != nullptr && byteOffset + byteSize <= bulkWrite.capacity) {
		std::memcpy(bulkWrite.data + byteOffset, pageMapEntries.data(), byteSize);
		m_clodGroupPageMap->EndBulkWrite(byteOffset, byteSize);
		return;
	}

	if (m_clodStreamingUploadFn) {
		m_clodGroupPageMap->RetainExternalUpload(
			state.pageMapEntriesCPU.data(),
			state.pageMapEntriesCPU.size() * sizeof(GroupPageMapEntry),
			state.ownedPageMapView->GetOffset());
		m_clodStreamingUploadFn(
			state.pageMapEntriesCPU.data(),
			state.pageMapEntriesCPU.size() * sizeof(GroupPageMapEntry),
			org::runtime::UploadTarget::FromShared(m_clodGroupPageMap),
			state.ownedPageMapView->GetOffset());
	} else {
		m_clodGroupPageMap->UpdateView(state.ownedPageMapView.get(), state.pageMapEntriesCPU.data());
	}
}

bool CLodGeometryStore::ApplyCLodGroupEviction(CLodSharedStreamingState& state, uint32_t groupLocalIndex, bool clearPageMapEntries) {
	if (groupLocalIndex >= state.groupCount || groupLocalIndex >= state.baselineGroupChunks.size()) {
		return false;
	}

	if (groupLocalIndex >= state.groupResidentFlags.size()) {
		return false;
	}

	std::vector<uint32_t> pageMapOffsets;
	if (clearPageMapEntries) {
		pageMapOffsets = GetCLodGroupPageMapOffsets(state, groupLocalIndex);
	}

	auto clearUnreferencedPageMapEntries = [&]() {
		if (!clearPageMapEntries || state.ownedPageMapView == nullptr) {
			return;
		}

		const GroupPageMapEntry zeroEntry{};
		for (uint32_t pageOffset = 0u; pageOffset < static_cast<uint32_t>(pageMapOffsets.size()); ++pageOffset) {
			const uint32_t pageMapOffset = pageMapOffsets[pageOffset];
			if (pageMapOffset >= state.pageMapEntriesCPU.size()) {
				continue;
			}
			state.pageMapEntriesCPU[pageMapOffset] = zeroEntry;
			UploadCLodGroupPageMapRange(state, pageMapOffset, std::span<const GroupPageMapEntry>(&zeroEntry, 1));
		}
	};

	if (!IsCLodGroupResident(state, groupLocalIndex)) {
		clearUnreferencedPageMapEntries();
		return true; // Already non-resident.
	}

	state.groupResidentFlags[groupLocalIndex] = 0u;
	{
		uint32_t prev = m_debugResidentGroups.load(std::memory_order_relaxed);
		if (prev > 0u) m_debugResidentGroups.store(prev - 1u, std::memory_order_relaxed);
	}
	// Subtract allocation stats before deallocation zeroes the views.
	if (groupLocalIndex < state.residentGroupAllocations.size()) {
		auto& allocs = state.residentGroupAllocations[groupLocalIndex];
		const uint32_t ac = static_cast<uint32_t>(allocs.pageAllocations.size());
		uint64_t allocationBytes = 0u;
		if (m_clodPagePool != nullptr) {
			for (const PagePool::PageAllocation& allocation : allocs.pageAllocations) {
				allocationBytes += m_clodPagePool->GetPageSize(allocation.firstPageID);
			}
		}
		{
			uint32_t prevAllocs = m_debugResidentAllocations.load(std::memory_order_relaxed);
			m_debugResidentAllocations.store((prevAllocs >= ac) ? (prevAllocs - ac) : 0u, std::memory_order_relaxed);
		}
		const uint64_t previousBytes =
			m_debugResidentAllocationBytes.load(std::memory_order_relaxed);
		m_debugResidentAllocationBytes.store(
			previousBytes >= allocationBytes ? previousBytes - allocationBytes : 0u,
			std::memory_order_relaxed);
	}
	DeallocateCLodGroupChunkAllocations(state, groupLocalIndex);
	clearUnreferencedPageMapEntries();
	return true;
}

void CLodGeometryStore::GetCLodActiveUniqueAssetGroupRanges(std::vector<org::clod::CLodActiveGroupRange>& outRanges, uint32_t& outMaxGroupIndex) const {
	org::clod::CLodStreamingDomainSnapshot snapshot;
	GetCLodStreamingDomainSnapshot(snapshot);
	outRanges = std::move(snapshot.activeRanges);
	outMaxGroupIndex = snapshot.maxGroupIndex;
}

void CLodGeometryStore::GetCLodCoarsestUniqueAssetGroupRanges(std::vector<org::clod::CLodActiveGroupRange>& outRanges) const {
	org::clod::CLodStreamingDomainSnapshot snapshot;
	GetCLodStreamingDomainSnapshot(snapshot);
	outRanges = std::move(snapshot.baseRanges);
}

void CLodGeometryStore::GetCLodStreamingDomainSnapshot(org::clod::CLodStreamingDomainSnapshot& outSnapshot) const {
	std::lock_guard publicationLock(m_authoringMutex);
	outSnapshot.activeRanges.clear();
	outSnapshot.baseRanges.clear();
	outSnapshot.maxGroupIndex = 0;

	// From the shared states, as the domain events: a portal part is active without a tracked instance of its own.
	for (const auto& [_, registered] : m_registeredMeshes) {
		const auto& state = registered.streaming;
		if (state == nullptr || state->activeInstanceCount == 0u || state->groupCount == 0u) {
			continue;
		}

		org::clod::CLodActiveGroupRange activeRange{};
		activeRange.groupsBase = state->groupsBase;
		activeRange.groupCount = state->groupCount;
		outSnapshot.activeRanges.push_back(activeRange);
		outSnapshot.maxGroupIndex = std::max(outSnapshot.maxGroupIndex, state->groupsBase + state->groupCount);

		if (state->basePinned) {
			AppendGlobalRanges(outSnapshot.baseRanges, state->baseRanges, state->groupsBase, state->groupCount);
		}
	}
}

org::clod::CLodStreamingDebugStats CLodGeometryStore::GetCLodStreamingDebugStats() const {
	org::clod::CLodStreamingDebugStats stats{};
	stats.residentGroups = m_debugResidentGroups.load(std::memory_order_relaxed);
	stats.residentAllocations = m_debugResidentAllocations.load(std::memory_order_relaxed);
	stats.residentAllocationBytes =
		m_debugResidentAllocationBytes.load(std::memory_order_relaxed);
	stats.totalStreamedBytes = m_debugTotalStreamedBytes.load(std::memory_order_relaxed);
	m_clodDiskStreaming->FillDebugStats(stats);

	return stats;
}

bool CLodGeometryStore::GetCLodRayTracingGroup(uint32_t groupGlobalIndex, org::clod::CLodRayTracingGroupLookup& out) const {
	uint32_t localGroupIndex = 0u;
	const auto state = FindCLodSharedStreamingStateByGlobalGroup(groupGlobalIndex, localGroupIndex);
	if (state == nullptr) {
		return false;
	}

	std::lock_guard<std::mutex> residencyLock(m_clodResidencyMutex);
	if (localGroupIndex >= state->groups.size()
		|| localGroupIndex >= state->residentGroupAllocations.size()
		|| localGroupIndex >= state->baselineGroupChunks.size()
		|| !IsCLodGroupResident(*state, localGroupIndex)) {
		return false;
	}
	const ClusterLODGroup& group = state->groups[localGroupIndex];
	out.pagePool = m_clodPagePool;
	out.owner = state;
	out.containerPath = state->resolvedContainerPath;
	out.group.groupGlobalIndex = groupGlobalIndex;
	out.group.groupLocalIndex = localGroupIndex;
	out.group.group = group;
	out.group.chunk = state->baselineGroupChunks[localGroupIndex];
	out.group.pageAllocations = state->residentGroupAllocations[localGroupIndex].pageAllocations;
	out.group.segments.clear();
	if (group.firstSegment < state->segments.size()) {
		const uint32_t segmentCount = std::min<uint32_t>(group.segmentCount, static_cast<uint32_t>(state->segments.size() - group.firstSegment));
		out.group.segments.assign(state->segments.begin() + group.firstSegment, state->segments.begin() + group.firstSegment + segmentCount);
	}
	return true;
}

} // namespace org::clod
