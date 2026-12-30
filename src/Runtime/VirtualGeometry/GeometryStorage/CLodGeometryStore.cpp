#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>

#include "Resources/ResourceGroup.h"
#include "VirtualGeometry/GeometryStorage/CLodGeometryStoreInternals.h"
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
CLodGpuGroup MakeGpuGroup(const ClusterLODGroup& group, uint32_t entry, uint32_t groupsBase, uint32_t segmentsBase, uint32_t pageMapBase) {
	CLodGpuGroup gpu{};
	gpu.bounds = group.bounds;
	gpu.firstMeshlet = group.firstMeshlet;
	gpu.meshletCount = group.meshletCount;
	gpu.entry = static_cast<uint16_t>(entry == CLodPartPages::kNoEntry ? 0u : entry);
	gpu.depth = static_cast<uint16_t>(std::clamp<int64_t>(group.depth, 0, 0xFFFF));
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
	assemblyPlacements += asset.AssemblyTransforms().size() * sizeof(CLodAssemblyPlacement);
	linkTargets += asset.AssemblyInstances().size() * sizeof(uint32_t); // nearly always one per portal at most
	groups += asset.ExternalParts().size() * sizeof(CLodGpuGroup); // the groups that stand for missing parts
	assemblyInstances += asset.AssemblyInstances().size() * sizeof(ClusterLODAssemblyInstance);
	assemblyBoneRemapIndices += asset.AssemblyBoneRemapIndices().size() * sizeof(uint32_t);
	levelInfos += asset.LodLevelRoots().size() * sizeof(CLodHierarchyLevelInfo);
	meshMetadata += sizeof(CLodMeshMetadata);
	rootPages += sizeof(uint32_t);
	pageMap += static_cast<size_t>(TotalPageMapEntries(asset)) * sizeof(GroupPageMapEntry);
}

size_t CLodMeshTableBytes::Total() const {
	return groups + segments + nodes + nodeSkinningInfos + nodeBoneIndices + assemblyTransforms + assemblyPlacements + assemblyInstances +
		assemblyBoneRemapIndices + linkTargets + levelInfos + meshMetadata + rootPages + pageMap;
}

CLodGeometryStore::CLodGeometryStore() {
	m_pageOwners = std::make_shared<PageOwners>();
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
	m_clusterLODAssemblyBoneRemapIndices = org::DynamicBuffer::CreateShared(sizeof(uint32_t), 10000, "clusterLODAssemblyBoneRemapIndices");
	m_clodGroupPageMap = org::DynamicBuffer::CreateShared(sizeof(GroupPageMapEntry), 10000, "clodGroupPageMap");
	// Written in place, so it never grows: a row can be written before a larger buffer is published.
	m_clodRootPages = org::DynamicBuffer::CreateShared(sizeof(uint32_t), kMaxCLodParts, "clodRootPages");
	m_clodAssemblyPlacements = org::DynamicBuffer::CreateShared(sizeof(CLodAssemblyPlacement), 10000, "clodAssemblyPlacements");
	m_clodLinkTargets = org::DynamicBuffer::CreateShared(sizeof(uint32_t), 10000, "clodLinkTargets");

	m_clodGroupPageMap->SetUploadPolicyTag(org::runtime::UploadPolicyTag::Coalesced);
	m_clodRootPages->SetUploadPolicyTag(org::runtime::UploadPolicyTag::Coalesced);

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
	org::memory::SetResourceUsageHint(*m_clusterLODAssemblyBoneRemapIndices, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clodGroupPageMap, "Cluster LOD streaming");
	org::memory::SetResourceUsageHint(*m_clodRootPages, "Cluster LOD streaming");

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
	m_resources[org::clod::res::AssemblyBoneRemapIndices] = m_clusterLODAssemblyBoneRemapIndices;
	m_resources[org::clod::res::GroupPageMap] = m_clodGroupPageMap;
	m_resources[org::clod::res::RootPages] = m_clodRootPages;
	m_resources[org::clod::res::AssemblyPlacements] = m_clodAssemblyPlacements;
	m_resources[org::clod::res::LinkTargets] = m_clodLinkTargets;

	// Page pool
	{
		PagePool::Config ppConfig;
		// Limits, not sizes: slabs get memory when pages need them. A class takes another slab when the pages it would evict are in use; at
		// the limit, a slab of a class with a slab of slack changes class (PagePool::MoveSlabTo). A split fixed at startup thrashed: the
		// path-traced merged r100 scene streamed 550 MiB/s through one full class.
		constexpr uint32_t kDefaultPoolMiB = 2304u;
		uint32_t poolMiB = kDefaultPoolMiB;
		// Forced-leaf evaluation renders of one large asset can need more than the cap, and over it they evict their
		// own pages and fall back to coarser groups without saying so. See docs/clod-evaluation.md.
		if (const char* mib = std::getenv("ORGCLOD_PAGE_POOL_MIB")) {
			poolMiB = std::max(256u, static_cast<uint32_t>(std::strtoul(mib, nullptr, 10))); // less to test a full pool
		}
		// Pinned pages have the last of the four buffers.
		constexpr uint32_t kMostMiB = static_cast<uint32_t>(((PagePool::kMaxBuffers - 1u) * PagePool::kMaxBufferBytes) >> 20u);
		if (poolMiB > kMostMiB) {
			spdlog::warn("CLod page pool: {} MiB asked for, {} is the most", poolMiB, kMostMiB);
			poolMiB = kMostMiB;
		}
		ppConfig.streamingBytes = uint64_t{ poolMiB } << 20u;
		ppConfig.pinnedBytes = PagePool::kMaxBufferBytes;
		m_clodPagePool = std::make_shared<PagePool>(ppConfig);
	}
}

CLodGeometryStore::~CLodGeometryStore() {
	StopPartLoads();
}

std::vector<CLodStoreTable> CLodGeometryStore::PublishedTables() const {
	// GroupPageMap and RootPages are mutable CLOD residency state, not immutable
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
		{ org::ResourceIdentifier{ org::clod::res::AssemblyBoneRemapIndices }, m_clusterLODAssemblyBoneRemapIndices, 15ull, uint32_t(sizeof(uint32_t)) },
		{ org::ResourceIdentifier{ org::clod::res::AssemblyPlacements }, m_clodAssemblyPlacements, 17ull, uint32_t(sizeof(CLodAssemblyPlacement)) },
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
		m_clodAssemblyPlacements->CanAllocateBytes(bytes.assemblyPlacements) &&
		m_clodLinkTargets->CanAllocateBytes(bytes.linkTargets) &&
		m_clusterLODAssemblyInstances->CanAllocateBytes(bytes.assemblyInstances) &&
		m_clusterLODAssemblyBoneRemapIndices->CanAllocateBytes(bytes.assemblyBoneRemapIndices) &&
		m_clodHierarchyLevelInfos->CanAllocateBytes(bytes.levelInfos) &&
		m_clodMeshMetadata->CanAllocateBytes(bytes.meshMetadata) &&
		m_clodRootPages->CanAllocateBytes(bytes.rootPages) &&
		m_clodGroupPageMap->CanAllocateBytes(bytes.pageMap);
}

void CLodGeometryStore::RequestReserve(const CLodMeshTableBytes& bytes) {
	m_clusterLODGroups->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.groups, 2ull * 1024ull * 1024ull));
	m_clusterLODSegments->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.segments, 512ull * 1024ull));
	m_clusterLODNodes->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.nodes, 2ull * 1024ull * 1024ull));
	m_clusterLODNodeSkinningInfos->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.nodeSkinningInfos, 512ull * 1024ull));
	m_clusterLODNodeBoneIndices->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.nodeBoneIndices, 512ull * 1024ull));
	m_clusterLODAssemblyTransforms->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyTransforms, 512ull * 1024ull));
	m_clodAssemblyPlacements->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyPlacements, 128ull * 1024ull));
	m_clodLinkTargets->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.linkTargets, 128ull * 1024ull));
	m_clusterLODAssemblyInstances->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyInstances, 512ull * 1024ull));
	m_clusterLODAssemblyBoneRemapIndices->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.assemblyBoneRemapIndices, 512ull * 1024ull));
	m_clodHierarchyLevelInfos->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.levelInfos, 256ull * 1024ull));
	m_clodMeshMetadata->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.meshMetadata, 256ull * 1024ull));
	m_clodRootPages->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.rootPages, 16ull * 1024ull));
	m_clodGroupPageMap->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.pageMap, 512ull * 1024ull));
}

void CLodGeometryStore::ReserveCpuShadows(const CLodMeshTableBytes& bytes) {
	m_clusterLODGroups->ReserveCpuShadowAdditionalBytes(bytes.groups);
	m_clusterLODSegments->ReserveCpuShadowAdditionalBytes(bytes.segments);
	m_clusterLODNodes->ReserveCpuShadowAdditionalBytes(bytes.nodes);
	m_clusterLODNodeSkinningInfos->ReserveCpuShadowAdditionalBytes(bytes.nodeSkinningInfos);
	m_clusterLODNodeBoneIndices->ReserveCpuShadowAdditionalBytes(bytes.nodeBoneIndices);
	m_clusterLODAssemblyTransforms->ReserveCpuShadowAdditionalBytes(bytes.assemblyTransforms);
	m_clodAssemblyPlacements->ReserveCpuShadowAdditionalBytes(bytes.assemblyPlacements);
	m_clodLinkTargets->ReserveCpuShadowAdditionalBytes(bytes.linkTargets);
	m_clusterLODAssemblyInstances->ReserveCpuShadowAdditionalBytes(bytes.assemblyInstances);
	m_clusterLODAssemblyBoneRemapIndices->ReserveCpuShadowAdditionalBytes(bytes.assemblyBoneRemapIndices);
	m_clodHierarchyLevelInfos->ReserveCpuShadowAdditionalBytes(bytes.levelInfos);
	m_clodMeshMetadata->ReserveCpuShadowAdditionalBytes(bytes.meshMetadata);
	m_clodRootPages->ReserveCpuShadowAdditionalBytes(bytes.rootPages);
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

void CLodGeometryStore::ActivatePortalParts(CLodSharedStreamingState& mesh) {
	++mesh.portalActivations;
	for (const auto& part : mesh.portalParts) {
		if (part->activeInstanceCount++ == 0u && part->groupCount > 0u) {
			PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::ActiveRangeAdded, part);
		}
	}
}

void CLodGeometryStore::DeactivatePortalParts(CLodSharedStreamingState& mesh) {
	if (mesh.portalActivations != 0u) --mesh.portalActivations;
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
	if (AdoptLoadedPart(registration)) {
		return true;
	}
	const auto named = m_portalParts.find(CLodEntryKey(registration.asset->CacheSource()));
	return RegisterMeshAs(registration, named != m_portalParts.end() ? named->second.get() : nullptr);
}

bool CLodGeometryStore::RegisterMeshAs(const CLodMeshRegistration& registration, PortalPart* named) {
	CLodMeshAsset& asset = *registration.asset;
	const auto& assemblyInstances = asset.AssemblyInstances();
	const bool opensParts = !registration.portalParts.empty() || std::ranges::any_of(assemblyInstances, [](const ClusterLODAssemblyInstance& instance) {
		return (instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
	});
	if (opensParts || (named != nullptr && named->standInPartView == nullptr)) named = nullptr; // no part of others, or its number is taken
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
	std::unique_ptr<org::BufferView> clodAssemblyPlacementsView = nullptr;
	if (!asset.AssemblyTransforms().empty()) {
		const auto& materialBases = asset.AssemblyTransformMaterialBases();
		const auto& boneRemaps = asset.AssemblyBoneRemaps();
		// The asset's remaps count into its own indices, the rows into the store's.
		const uint64_t remapIndexBase = clusterLODAssemblyBoneRemapIndicesView != nullptr
			? clusterLODAssemblyBoneRemapIndicesView->GetOffset() / sizeof(uint32_t)
			: 0u;
		if (remapIndexBase + asset.AssemblyBoneRemapIndices().size() > (std::numeric_limits<uint32_t>::max)()) {
			spdlog::error("CLodGeometryStore::RegisterMesh: bone remap indices exceed 32 bits for mesh globalID={}", registration.meshIdentity);
			return false;
		}
		std::vector<CLodAssemblyPlacement> placements(asset.AssemblyTransforms().size());
		for (size_t transform = 0; transform < placements.size(); ++transform) {
			if (transform < materialBases.size()) placements[transform].materialBase = materialBases[transform];
			if (transform < boneRemaps.size() && boneRemaps[transform].remapIndexBase != CLOD_ASSEMBLY_BONE_REMAP_SENTINEL) {
				placements[transform].boneRemapBase = static_cast<uint32_t>(remapIndexBase + boneRemaps[transform].remapIndexBase);
				placements[transform].boneRemapCount = boneRemaps[transform].remapIndexCount;
			}
		}
		clodAssemblyPlacementsView = allocations.Add(*m_clodAssemblyPlacements, placements.data(),
			placements.size() * sizeof(CLodAssemblyPlacement), sizeof(CLodAssemblyPlacement));
	}
	if (!clusterLODGroupsView || !clusterLODSegmentsView || !clusterLODNodesView ||
		(requiresNodeSkinningSidecar && (!clusterLODNodeSkinningInfosView || !clusterLODNodeBoneIndicesView))) {
		spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical CLOD hierarchy views for mesh globalID={}", registration.meshIdentity);
		return false;
	}
	if ((!asset.AssemblyTransforms().empty() && !clusterLODAssemblyTransformsView) ||
		(!asset.AssemblyInstances().empty() && !clusterLODAssemblyInstancesView) ||
		(!asset.AssemblyTransforms().empty() && !clodAssemblyPlacementsView) ||
		(!asset.AssemblyBoneRemapIndices().empty() && !clusterLODAssemblyBoneRemapIndicesView)) {
		spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical CLOD assembly views for mesh globalID={}", registration.meshIdentity);
		return false;
	}

	// Create shared streaming state (once per mesh, before hierarchy CPU data is released)
	{
		ZoneScopedN("CLodGeometryStore::RegisterMesh::BuildSharedStreamingState");
		const uint32_t groupsBase = static_cast<uint32_t>(clusterLODGroupsView->GetOffset() / sizeof(CLodGpuGroup));
		const uint32_t groupCount = static_cast<uint32_t>(asset.GroupChunkHints().size());
		auto sharedState = std::make_shared<CLodSharedStreamingState>();
		sharedState->maxTraversalDepth = asset.MaxTraversalDepth();
		sharedState->vertexByteSize = registration.vertexByteSize;
		sharedState->vertexFlags = registration.vertexFlags;
		sharedState->skinned = registration.skinned;
		sharedState->hasVoxels = asset.VoxelPageCount() != 0u;
		sharedState->groupsBase = groupsBase;
		sharedState->nodesBase = static_cast<uint32_t>(clusterLODNodesView->GetOffset() / sizeof(ClusterLODNode));
		sharedState->cacheSource = asset.CacheSource();
		sharedState->pageDiskLocators = asset.PageDiskLocators();
		sharedState->partPages = asset.PartPages();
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
		if (!sharedState->resolvedContainerPath.empty() && sharedState->partPages != nullptr) {
			ZoneScopedN("CLodGeometryStore::RegisterMesh::InitializeMappedPageWarmStates");
			sharedState->mappedPageWarmStateCount = sharedState->partPages->EntryCount();
			sharedState->mappedPageWarmStates = std::make_unique<std::atomic<uint8_t>[]>(sharedState->mappedPageWarmStateCount); // zeros
		}

		// Move hierarchy data into the shared state before the mesh releases its CPU copies.
		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::CopyStreamingHierarchy");
			sharedState->groups = asset.Groups();
			sharedState->segments = asset.Segments();
		}

		// Cache parent-child mapping and error values for streaming snapshots.
		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::BuildParentChildMap");
			const auto& summary = asset.RuntimeSummary();
			sharedState->parents = summary.parents;
			sharedState->voxelParents = summary.voxelParents;
			sharedState->baseRanges = summary.baseRanges;
		}
		if (!MakePortalLinks(registration, *sharedState)) {
			return false;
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
		std::unique_ptr<org::BufferView> rootPageView = nullptr;
		uint32_t pageMapGlobalBase = 0;
		if (totalPageMapEntries > 0) {
			ZoneScopedN("CLodGeometryStore::RegisterMesh::InitializePageMap");
			std::vector<GroupPageMapEntry> initialPageMapEntries(totalPageMapEntries); // zero-init
			pageMapView = allocations.Add(*m_clodGroupPageMap, initialPageMapEntries.data(),
				totalPageMapEntries * sizeof(GroupPageMapEntry),
				sizeof(GroupPageMapEntry));
			constexpr uint32_t kNotIn = 0u;
			if (named == nullptr) rootPageView = allocations.Add(*m_clodRootPages, &kNotIn, sizeof(kNotIn), sizeof(kNotIn));
			if (!pageMapView || (named == nullptr && !rootPageView)) {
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
				const uint32_t entry = asset.PartPages() != nullptr && index < asset.PartPages()->entryOfGroup.size() ? asset.PartPages()->entryOfGroup[index] : 0u;
				gpuGroups[index] = MakeGpuGroup(asset.Groups()[index], entry, groupsBase, segmentsBase, pageMapGlobalBase);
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
				bool channels = asset.AssemblyInstances().empty() && !opensParts &&
					std::any_of(gpuNodes.begin(), gpuNodes.end(), [](const ClusterLODNode& node) {
						return (node.traversalMetric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u;
					});
				for (const ClusterLODGroup& group : groups) {
					if ((group.flags & (CLOD_GROUP_FLAG_IS_VOXEL | CLOD_GROUP_FLAG_HAS_PORTALS |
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
				for (ClusterLODAssemblyInstance& instance : gpuInstances) {
					if (instance.transformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL) instance.transformIndex += assemblyTransformBase;
					if ((instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u) {
						const auto& part = sharedState->portalLinks->parts[instance.stackDepth];
						if (part->state == nullptr) {
							sharedState->portalLinks->portals.push_back({ static_cast<uint32_t>(assemblyInstanceBase + (&instance - gpuInstances.data())),
								instance.stackDepth, instance });
							instance.stackDepth = CLOD_PORTAL_PART_NOT_LOADED;
						} else {
							instance.targetNode += part->state->nodesBase;
							instance.stackDepth = 1u;
						}
					} else {
						instance.targetNode += nodesBase;
					}
				}
				m_clusterLODAssemblyInstances->UpdateView(clusterLODAssemblyInstancesView.get(), gpuInstances.data());
			}
		}

		CLodMeshMetadata clodMeshMetadata{};
		clodMeshMetadata.groupsBase = groupsBase;
		clodMeshMetadata.vertexFlags = registration.vertexFlags;
		clodMeshMetadata.vertexByteSize = registration.vertexByteSize;
		clodMeshMetadata.numVertices = registration.numVertices;
		clodMeshMetadata.meshFlags = opensParts ? CLOD_MESH_FLAG_PART_PORTAL_ROOT : 0u;
		if (requiresNodeSkinningSidecar && !asset.NodeSkinningInfos().empty()) clodMeshMetadata.meshFlags |= CLOD_MESH_FLAG_NODE_SKINNING;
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
		clodMeshMetadata.groupChunkTableCount = groupCount;
		clodMeshMetadata.pageMapBase = pageMapGlobalBase;
		const auto* rootPage = named != nullptr && totalPageMapEntries > 0 ? named->standInRootPageView.get() : rootPageView.get();
		clodMeshMetadata.rootPageSlot = rootPage != nullptr ? static_cast<uint32_t>(rootPage->GetOffset() / sizeof(uint32_t)) + 1u : 0u;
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
		sharedState->metadata = clodMeshMetadata;
		if (named != nullptr) {
			sharedState->clodMeshMetadataIndex = named->standInPart;
		} else if (sharedState->ownedMeshMetadataView = allocations.Add(*m_clodMeshMetadata, &clodMeshMetadata, sizeof(CLodMeshMetadata), sizeof(CLodMeshMetadata));
				   !sharedState->ownedMeshMetadataView) {
			spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate logical mesh metadata view for mesh globalID={}", registration.meshIdentity);
			return false;
		}
		if (sharedState->ownedMeshMetadataView != nullptr) {
			sharedState->clodMeshMetadataIndex = static_cast<uint32_t>(sharedState->ownedMeshMetadataView->GetOffset() / sizeof(CLodMeshMetadata));
		}
		if (sharedState->clodMeshMetadataIndex >= kMaxCLodParts) { // CLodPackEntryName
			spdlog::error("CLodGeometryStore::RegisterMesh: no part number is left for mesh globalID={}", registration.meshIdentity);
			return false;
		}
		// Every group names its part (this metadata row): whatever reaches a group (a portal, a run record) finds the part's
		// tables from it, so no traversal record has to name a part.
		for (CLodGpuGroup& group : gpuGroups) group.partIndex = sharedState->clodMeshMetadataIndex;
		if (sharedState->portalLinks != nullptr) {
			std::vector<uint32_t> linkGroups;
			for (const auto& [group, _] : sharedState->portalLinks->entered) linkGroups.push_back(group);
			ResolveLinkTargets(*sharedState, linkGroups);
			std::vector<std::pair<uint32_t, uint32_t>> firstWords;
			if (!WriteLinkTargets(*sharedState, linkGroups, firstWords)) {
				spdlog::error("CLodGeometryStore::RegisterMesh: failed to allocate link targets for mesh globalID={}", registration.meshIdentity);
				return false;
			}
			for (const auto& [group, first] : firstWords) {
				gpuGroups[group].firstSegment = first;
				if (sharedState->portalLinks->missing != 0u) sharedState->portalLinks->rows.emplace(group, gpuGroups[group]);
			}
		}
		m_clusterLODGroups->UpdateView(clusterLODGroupsView.get(), gpuGroups.data());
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
		sharedState->groupCount = groupCount;
		sharedState->ownedPageMapView = std::move(pageMapView);
		sharedState->ownedRootPageView = std::move(rootPageView);
		if (named != nullptr) {
			// Nothing can fail from here on.
			sharedState->ownedMeshMetadataView = std::move(named->standInPartView);
			if (totalPageMapEntries > 0) sharedState->ownedRootPageView = std::move(named->standInRootPageView);
			m_clodMeshMetadata->StageWriteRange(&clodMeshMetadata, sizeof(clodMeshMetadata), size_t{ named->standInPart } * sizeof(clodMeshMetadata));
		}
		sharedState->pageMapGlobalBase = pageMapGlobalBase;
		sharedState->totalPageMapEntries = totalPageMapEntries;

		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::PublishSharedStreamingState");
			auto& registered = m_registeredMeshes[asset.Id()].streaming;
			if (registered != nullptr && registered != sharedState) {
				// Unreachable while CheckMesh refuses assets uploaded before; kept so a state is never left in the index.
				m_clodGroupRangeIndex.Remove(registered->groupsBase, registered->groupsBase + registered->groupCount, registered.get());
				m_clodPartIndex.Remove(registered->clodMeshMetadataIndex, registered->clodMeshMetadataIndex + 1u, registered.get());
			}
			registered = sharedState;
			if (sharedState->groupCount != 0u) {
				m_clodGroupRangeIndex.Insert({ sharedState->groupsBase, sharedState->groupsBase + sharedState->groupCount, sharedState });
				m_clodPartIndex.Insert({ sharedState->clodMeshMetadataIndex, sharedState->clodMeshMetadataIndex + 1u, sharedState });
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
		registered.assemblyPlacementsView = std::move(clodAssemblyPlacementsView);
		registered.assemblyInstancesView = std::move(clusterLODAssemblyInstancesView);
		registered.assemblyBoneRemapIndicesView = std::move(clusterLODAssemblyBoneRemapIndicesView);
		registered.hasPortalParts = opensParts;
		if (const auto& state = registered.streaming; state->portalLinks != nullptr) {
			for (const auto& part : state->portalLinks->parts) {
				if (part == nullptr) continue;
				if (part->state != nullptr) state->portalParts.push_back(part->state);
				else if (!part->failed && (part->waitingRoots.empty() || part->waitingRoots.back().lock() != state)) part->waitingRoots.push_back(state);
			}
			if (state->portalLinks->missing == 0u) state->portalLinks.reset();
		}
		if (const std::string entry = CLodEntryKey(asset.CacheSource()); !entry.empty() && !opensParts) {
			m_statesByEntry.try_emplace(entry, registered.streaming);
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
	for (uint32_t chunk = begin >> m_chunkShift; chunk <= ((end - 1u) >> m_chunkShift); ++chunk) {
		ChunkSlot* slot = WritableSlot(chunk);
		if (slot == nullptr) {
			spdlog::error("CLod group range index: groups [{}, {}) are past its {} groups", begin, end, uint64_t(kBlockCount) << (kBlockShift + m_chunkShift));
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
	const ChunkSlot* slot = ReadableSlot(groupGlobalIndex >> m_chunkShift);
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

CLodStreamedPart CLodGeometryStore::StreamedPart(const CLodSharedStreamingState& state) const {
	CLodStreamedPart part;
	part.part = state.clodMeshMetadataIndex;
	part.pages = state.cacheSource.containerFileName.empty() ? nullptr : state.partPages;
	part.groupsBase = state.groupsBase;
	part.groupCount = state.groupCount;
	part.keepBase = state.basePinned;
	if (state.basePinned && part.pages != nullptr) AppendEarlyPages(part.earlyPages, state);
	part.references = state.references;
	return part;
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
	if (sharedState->basePinned) AppendGlobalRanges(event.baseRanges, sharedState->baseRanges, sharedState->groupsBase, sharedState->groupCount);
	event.streamed = StreamedPart(*sharedState);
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

void CLodGeometryStore::GetCLodParentGroups(uint32_t groupGlobalIndex, std::vector<uint32_t>& outParentGroups) const {
	outParentGroups.clear();
	uint32_t localIndex = 0u;
	const auto state = m_clodGroupRangeIndex.Find(groupGlobalIndex, localIndex);
	if (state == nullptr) {
		return;
	}
	const bool voxel = (GetCLodActiveBranches() & CLOD_BRANCH_VOXEL) != 0u && !state->voxelParents.Empty();
	for (const uint32_t local : (voxel ? state->voxelParents : state->parents).Of(localIndex)) {
		outParentGroups.push_back(state->groupsBase + local);
	}
}

std::shared_ptr<CLodGeometryStore::CLodSharedStreamingState> CLodGeometryStore::FindPart(uint32_t part) const {
	uint32_t unused = 0u;
	return m_clodPartIndex.Find(part, unused);
}

std::shared_ptr<CLodMeshDiskSource> CLodGeometryStore::FindCLodDiskSource(uint32_t part) {
	auto state = FindPart(part);
	return state != nullptr && !state->cacheSource.containerFileName.empty() ? state : nullptr;
}

void CLodGeometryStore::DrainCompletedCLodPageReads(std::vector<CLodPageReadCompletion>& outCompletions) {
	m_clodDiskStreaming->DrainCompletions(outCompletions);
}

void CLodGeometryStore::QueueCLodPageReads(std::vector<CLodPageReadRequest> requests, std::vector<bool>& accepted) {
	m_clodDiskStreaming->Queue(std::move(requests), accepted);
}

// Which page of which part is at an address of the pool.
class CLodGeometryStore::PageOwners final : public CLodClusterPlaces {
public:
	// The pages from entry on, or none of those that were there from it on.
	void Set(const std::shared_ptr<CLodSharedStreamingState>& state, uint32_t part, uint32_t entry, std::span<const uint32_t> addresses) {
		std::lock_guard lock(m_mutex);
		for (uint32_t page = 0; page < addresses.size(); ++page) {
			const uint32_t name = CLodPackEntryName(entry + page, part);
			if (const auto known = m_addresses.find(name); known != m_addresses.end()) {
				if (const auto owner = m_owners.find(known->second); owner != m_owners.end() && owner->second.name == name) m_owners.erase(owner);
				m_addresses.erase(known);
			}
			if (addresses[page] == 0u) continue;
			m_addresses.emplace(name, addresses[page]);
			m_owners[addresses[page]] = { name, state };
		}
	}

	CLodClusterPlace Find(uint32_t pageAddress, uint32_t localMeshlet) const override {
		Owner owner;
		{
			std::lock_guard lock(m_mutex);
			const auto found = m_owners.find(pageAddress);
			if (found == m_owners.end()) return {};
			owner = found->second;
		}
		CLodClusterPlace place{ .part = CLodEntryNamePart(owner.name) };
		const auto state = owner.state.lock();
		if (state == nullptr) return place;
		// A group is listed at its first page, and its pages follow each other.
		constexpr uint32_t kMostPagesBack = 64u;
		const uint32_t entry = CLodEntryNameEntry(owner.name);
		for (uint32_t back = 0; back <= std::min(entry, kMostPagesBack); ++back) {
			for (const uint32_t index : state->partPages->Groups(entry - back)) {
				const ClusterLODGroup& group = state->groups[index];
				if (back >= group.pageCount) continue;
				const size_t end = std::min<size_t>(size_t{ group.firstSegment } + group.segmentCount, state->segments.size());
				for (size_t s = group.firstSegment; s < end; ++s) {
					const ClusterLODGroupSegment& segment = state->segments[s];
					if (segment.pageIndex != group.pageMapBase + back || localMeshlet - segment.firstMeshletInPage >= segment.meshletCount) continue;
					place.group = index;
					place.groupPage = back;
					place.depth = static_cast<uint32_t>(std::max(group.depth, 0));
					return place;
				}
			}
		}
		return place;
	}

private:
	struct Owner {
		uint32_t name = 0; // CLodPackEntryName
		std::weak_ptr<const CLodSharedStreamingState> state;
	};
	mutable std::mutex m_mutex;
	std::unordered_map<uint32_t, Owner> m_owners;       // by address
	std::unordered_map<uint32_t, uint32_t> m_addresses; // by name
};

std::shared_ptr<const CLodClusterPlaces> CLodGeometryStore::ClusterPlaces() const {
	return m_pageOwners;
}

void CLodGeometryStore::SetCLodRootPageAddress(uint32_t part, uint32_t address) {
	const auto state = FindPart(part);
	if (state == nullptr || state->ownedRootPageView == nullptr) return;
	UploadInPlace(m_clodRootPages, &address, sizeof(address), state->ownedRootPageView->GetOffset());
}

void CLodGeometryStore::SetCLodPageAddresses(uint32_t part, uint32_t entry, std::span<const uint32_t> addresses) {
	const auto state = FindPart(part);
	if (state == nullptr || state->partPages == nullptr || state->ownedPageMapView == nullptr || entry >= state->partPages->EntryCount()) return;
	m_pageOwners->Set(state, part, entry, addresses);
	std::vector<GroupPageMapEntry> rows;
	for (const uint32_t local : state->partPages->Groups(entry)) {
		const ClusterLODGroup& group = state->groups[local];
		// Without addresses the group will not be loaded, which its first entry says.
		const uint32_t count = addresses.empty() ? 1u : std::min(group.pageCount, static_cast<uint32_t>(addresses.size()));
		if (uint64_t{ group.pageMapBase } + count > state->totalPageMapEntries) continue;
		rows.assign(count, {});
		for (uint32_t page = 0; page < count; ++page) {
			if (addresses.empty()) {
				rows[page].state = CLOD_PAGE_MAP_UNLOADABLE;
				continue;
			}
			rows[page].pageAddress = addresses[page];
			rows[page].ownerMeshMetadataIndex = state->clodMeshMetadataIndex;
			rows[page].ownerPageMapBase = state->pageMapGlobalBase;
		}
		UploadInPlace(m_clodGroupPageMap, rows.data(), rows.size() * sizeof(rows[0]), size_t{ state->pageMapGlobalBase + group.pageMapBase } * sizeof(rows[0]));
	}
}

void CLodGeometryStore::UploadInPlace(const std::shared_ptr<org::DynamicBuffer>& table, const void* data, size_t bytes, size_t offset) {
	if (m_clodStreamingUploadFn) {
		table->RetainExternalUpload(data, bytes, offset);
		m_clodStreamingUploadFn(data, bytes, org::runtime::UploadTarget::FromShared(table), offset);
		return;
	}
	auto bulkWrite = table->BeginBulkWrite();
	if (bulkWrite.data != nullptr && offset + bytes <= bulkWrite.capacity) {
		std::memcpy(bulkWrite.data + offset, data, bytes);
		table->EndBulkWrite(offset, bytes);
	}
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
}

void CLodGeometryStore::SetCLodStreamingWakeFunction(std::function<void()> fn) {
	{
		std::lock_guard lock(m_partLoadsMutex);
		m_partWake = fn;
	}
	m_clodDiskStreaming->SetWakeFunction(std::move(fn));
}

bool CLodGeometryStore::LaunchPendingCLodDirectStorageUploads(rhi::Timeline waitTimeline, uint64_t waitValue) {
	return m_clodDiskStreaming->LaunchPendingGpuReads(waitTimeline, waitValue);
}

void CLodGeometryStore::GetCLodStreamingDomainSnapshot(org::clod::CLodStreamingDomainSnapshot& outSnapshot) const {
	std::lock_guard publicationLock(m_authoringMutex);
	outSnapshot.activeRanges.clear();
	outSnapshot.streamedParts.clear();
	outSnapshot.maxGroupIndex = 0;

	// From the shared states, as the domain events: a portal part is active without a tracked instance of its own.
	for (const auto& [_, registered] : m_registeredMeshes) {
		const auto& state = registered.streaming;
		if (state == nullptr || registered.adopted || state->activeInstanceCount == 0u || state->groupCount == 0u) {
			continue;
		}

		org::clod::CLodActiveGroupRange activeRange{};
		activeRange.groupsBase = state->groupsBase;
		activeRange.groupCount = state->groupCount;
		outSnapshot.activeRanges.push_back(activeRange);
		outSnapshot.maxGroupIndex = std::max(outSnapshot.maxGroupIndex, state->groupsBase + state->groupCount);

		outSnapshot.streamedParts.push_back(StreamedPart(*state));
	}
	outSnapshot.parts.clear();
	for (const auto& [_, part] : m_portalParts) {
		if (part->standInGroup == UINT32_MAX) continue;
		auto& listed = outSnapshot.parts.emplace_back();
		listed.standInGroup = part->standInGroup;
		listed.standInPart = part->standInPart;
		listed.loaded = part->state != nullptr;
		listed.failed = part->failed;
		outSnapshot.maxGroupIndex = std::max(outSnapshot.maxGroupIndex, part->standInGroup + 1u);
	}
}

org::clod::CLodStreamingDebugStats CLodGeometryStore::GetCLodStreamingDebugStats() const {
	org::clod::CLodStreamingDebugStats stats{};
	m_clodDiskStreaming->FillDebugStats(stats);

	return stats;
}

bool CLodGeometryStore::GetCLodRayTracingRun(uint32_t part, uint32_t partGroup, uint32_t entry, uint32_t clusters,
	org::clod::CLodRayTracingRun& out) const {
	const auto state = FindPart(part);
	if (state == nullptr || state->partPages == nullptr || partGroup >= state->groups.size()) {
		return false;
	}
	const uint32_t firstCluster = clusters & 0xFFFFu;
	out.groupClusters = 0u;
	out.groupOrdinals.assign(clusters >> 16u, UINT32_MAX);
	out.containerPath = state->resolvedContainerPath;

	const ClusterLODGroup& group = state->groups[partGroup];
	const uint32_t firstEntry = state->partPages->entryOfGroup[partGroup]; // the group's pages follow each other
	const size_t segmentEnd = std::min<size_t>(size_t{ group.firstSegment } + group.segmentCount, state->segments.size());
	for (size_t index = group.firstSegment; index < segmentEnd; ++index) {
		const ClusterLODGroupSegment& segment = state->segments[index];
		if (firstEntry != CLodPartPages::kNoEntry && segment.pageIndex >= group.pageMapBase && firstEntry + (segment.pageIndex - group.pageMapBase) == entry) {
			for (uint32_t cluster = 0u; cluster < segment.meshletCount; ++cluster) {
				const uint32_t inRun = segment.firstMeshletInPage + cluster - firstCluster;
				if (inRun < out.groupOrdinals.size()) out.groupOrdinals[inRun] = out.groupClusters + cluster;
			}
		}
		out.groupClusters += segment.meshletCount;
	}
	return !out.groupOrdinals.empty() && std::ranges::find(out.groupOrdinals, UINT32_MAX) == out.groupOrdinals.end();
}

} // namespace org::clod
