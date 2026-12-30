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

bool HasPages(const CLodMeshAsset& asset) {
	return std::ranges::any_of(asset.Part().Groups(), [](const ClusterLODGroup& group) { return group.pageCount != 0u; });
}

}

void CLodMeshTableBytes::AddMesh() {
	++meshes;
	meshMetadata += sizeof(CLodMeshMetadata);
	rootPages += sizeof(uint32_t);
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
	// Written in place, so it never grows: a row can be written before a larger buffer is published.
	m_clodRootPages = org::DynamicBuffer::CreateShared(sizeof(uint32_t), kMaxCLodParts, "clodRootPages");

	m_clodRootPages->SetUploadPolicyTag(org::runtime::UploadPolicyTag::Coalesced);

	// Tag resources for memory statistics
	org::memory::SetResourceUsageHint(*m_meshTemplates, "PerMesh, PerMeshInstance, PerObject");
	org::memory::SetResourceUsageHint(*m_clodMeshMetadata, "Cluster LOD data");
	org::memory::SetResourceUsageHint(*m_clodRootPages, "Cluster LOD streaming");

	m_resources[org::clod::res::MeshTemplates] = m_meshTemplates;
	m_frameConstants = AcquireCLodFrameConstantsBuffer();
	m_resources[org::clod::res::Frame] = m_frameConstants;
	m_resources[org::clod::res::MeshMetadata] = m_clodMeshMetadata;
	m_resources[org::clod::res::RootPages] = m_clodRootPages;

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
		// 0: page sizes of powers of two only, as before 2026-12-30. 1: half steps for pinned pages only. In both, large slabs for all streaming
		// pages. For a comparison, to go after it.
		if (const char* classes = std::getenv("ORGCLOD_PAGE_CLASSES"); classes != nullptr && (classes[0] == '0' || classes[0] == '1')) {
			ppConfig.classes[0] = PagePool::PowersOfTwo(ppConfig.pageSizes);
			if (classes[0] == '0') ppConfig.classes[1] = ppConfig.classes[0];
			ppConfig.smallSlabSize = ppConfig.slabSize;
		}
		m_clodPagePool = std::make_shared<PagePool>(ppConfig);
	}
}

CLodGeometryStore::~CLodGeometryStore() {
	StopPartLoads();
}

std::vector<CLodStoreTable> CLodGeometryStore::PublishedTables() const {
	// RootPages is mutable CLOD residency state, not immutable
	// mesh topology. CLodStreamingSystem owns its stable backing and updates it
	// through ticketed frame snapshots. Publishing alternate geometry backings for
	// it makes the upload stream write one resource while render passes resolve
	// another, and can leave captured copy offsets beyond the stale backing size.
	return {
		{ org::ResourceIdentifier{ org::clod::res::MeshTemplates }, m_meshTemplates, 2ull, uint32_t(sizeof(CLodMeshTemplate)) },
		{ org::ResourceIdentifier{ org::clod::res::MeshMetadata }, m_clodMeshMetadata, 5ull, uint32_t(sizeof(CLodMeshMetadata)) },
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
	// The upload releases the CPU hierarchy it is built from: without it the groups would be published empty.
	if (IsMeshRegistered(&asset) || (asset.IsCLodMesh() && asset.Groups().empty())) {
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

std::shared_ptr<CLodGeometryStore::CLodSharedStreamingState> CLodGeometryStore::FindSharedState(const CLodMeshAsset* asset) const {
	if (asset == nullptr) {
		return nullptr;
	}
	const auto it = m_registeredMeshes.find(asset->Id());
	return it != m_registeredMeshes.end() ? it->second : nullptr;
}

bool CLodGeometryStore::CanAllocate(const CLodMeshTableBytes& bytes) const {
	CollectGoneParts();
	const size_t rows = bytes.meshes - std::min(bytes.meshes, m_freePartNumbers.size());
	return rows == 0u || (m_clodMeshMetadata->CanAllocateBytes(rows * sizeof(CLodMeshMetadata)) && m_clodRootPages->CanAllocateBytes(rows * sizeof(uint32_t)));
}

// ---- Part numbers

void CLodGeometryStore::CollectGoneParts() const {
	std::vector<uint32_t> gone;
	{
		std::lock_guard lock(m_gonePartsMutex);
		gone.swap(m_goneParts);
	}
	m_freePartNumbers.append_range(gone);
}

std::optional<uint32_t> CLodGeometryStore::TakePartNumber() {
	CollectGoneParts();
	if (!m_freePartNumbers.empty()) {
		const uint32_t part = m_freePartNumbers.front();
		m_freePartNumbers.pop_front();
		return part;
	}
	const auto row = m_clodMeshMetadata->AddData(nullptr, sizeof(CLodMeshMetadata), sizeof(CLodMeshMetadata));
	if (row == nullptr) return std::nullopt;
	const uint64_t part = row->GetOffset() / sizeof(CLodMeshMetadata);
	constexpr uint32_t kNotIn = 0u;
	const auto word = part < kMaxCLodParts ? m_clodRootPages->AddData(&kNotIn, sizeof(kNotIn), sizeof(kNotIn)) : nullptr; // CLodPackEntryName
	if (word == nullptr || word->GetOffset() / sizeof(uint32_t) != part) {
		if (word != nullptr) {
			spdlog::error("CLodGeometryStore: part {} has the root page word of part {}", part, word->GetOffset() / sizeof(uint32_t));
			m_clodRootPages->Deallocate(word.get());
		}
		m_clodMeshMetadata->Deallocate(row.get());
		return std::nullopt;
	}
	++m_partNumbers;
	return static_cast<uint32_t>(part);
}

void CLodGeometryStore::ReleasePartNumber(uint32_t part, std::shared_ptr<const CLodPartPages> pages) {
	CLodStreamingDomainEvent event;
	event.kind = CLodStreamingDomainEventKind::PartForgotten;
	event.streamed.part = part;
	event.streamed.pages = std::move(pages);
	PublishCLodStreamingDomainEvent(std::move(event));
}

void CLodGeometryStore::SetCLodPartGone(uint32_t part) {
	if (part >= kMaxCLodParts) return;
	m_partStates[part].store(nullptr, std::memory_order_release);
	std::lock_guard lock(m_gonePartsMutex);
	m_goneParts.push_back(part);
}

void CLodGeometryStore::WritePartRow(uint32_t part, const CLodMeshMetadata& row) {
	m_clodMeshMetadata->StageWriteRange(&row, sizeof(row), size_t{ part } * sizeof(row));
}

CLodGeometryStore::Counts CLodGeometryStore::GetCounts() const {
	std::lock_guard lock(m_authoringMutex);
	CollectGoneParts();
	return { .registered = static_cast<uint32_t>(m_parts.size()), .named = static_cast<uint32_t>(m_portalParts.size()),
		.numbersInUse = m_partNumbers - static_cast<uint32_t>(m_freePartNumbers.size()), .numbers = m_partNumbers };
}

bool CLodGeometryStore::ForgetMesh(uint64_t asset) {
	const auto found = m_registeredMeshes.find(asset);
	if (found == m_registeredMeshes.end() || found->second->templates != 0u) return false;
	const auto mesh = std::move(found->second);
	m_registeredMeshes.erase(found);
	mesh->hasHostMesh = false;
	UnregisterUnused(mesh);
	return true;
}

void CLodGeometryStore::UnregisterUnused(const std::shared_ptr<CLodSharedStreamingState>& mesh) {
	if (mesh->hasHostMesh || mesh->namedParts != 0u || mesh->openingRoots != 0u || mesh->IsActive()) return;
	const auto found = m_parts.find(mesh->clodMeshMetadataIndex);
	if (found == m_parts.end() || found->second != mesh) return;
	m_parts.erase(found);
	if (const auto entry = m_statesByEntry.find(CLodEntryKey(mesh->cacheSource)); entry != m_statesByEntry.end() && entry->second == mesh) m_statesByEntry.erase(entry);
	ForgetPartSource(mesh->metadata);
	UnlinkPortalParts(mesh);
	ReleasePartNumber(mesh->clodMeshMetadataIndex, mesh->partPages);
}

void CLodGeometryStore::RequestReserve(const CLodMeshTableBytes& bytes) {
	m_clodMeshMetadata->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.meshMetadata, 256ull * 1024ull));
	m_clodRootPages->RequestAsyncReserveBytes(ReserveBytesWithImportHeadroom(bytes.rootPages, 16ull * 1024ull));
}

void CLodGeometryStore::ReserveCpuShadows(const CLodMeshTableBytes& bytes) {
	m_clodMeshMetadata->ReserveCpuShadowAdditionalBytes(bytes.meshMetadata);
	m_clodRootPages->ReserveCpuShadowAdditionalBytes(bytes.rootPages);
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

void CLodGeometryStore::PublishUses(const std::shared_ptr<CLodSharedStreamingState>& mesh, bool wasActive, bool keptBase) {
	if (!mesh->IsActive()) {
		mesh->keepsBase = false;
		if (wasActive) PublishCLodStreamingDomainEventForSharedState(CLodStreamingDomainEventKind::PartDeactivated, mesh);
	} else if (!wasActive || mesh->keepsBase != keptBase) {
		++mesh->activation;
		PublishCLodStreamingDomainEventForSharedState(CLodStreamingDomainEventKind::PartActivated, mesh);
	}
}

void CLodGeometryStore::AddTemplate(uint32_t meshTemplateIndex, const std::shared_ptr<CLodSharedStreamingState>& mesh) {
	m_meshOfTemplate[meshTemplateIndex] = mesh;
	m_activeMeshletCount += mesh->meshlets;
	++m_templatesByDepth[mesh->maxTraversalDepth];
	PublishMaxTraversalDepth();
	const bool wasActive = mesh->IsActive(), keptBase = mesh->keepsBase;
	++mesh->templates;
	mesh->keepsBase = true;
	PublishUses(mesh, wasActive, keptBase);
	for (const auto& part : mesh->portalParts) {
		const bool partWasActive = part->IsActive();
		++part->portalUses;
		PublishUses(part, partWasActive, part->keepsBase);
	}
}

void CLodGeometryStore::RemoveTemplate(uint32_t meshTemplateIndex) {
	const auto found = m_meshOfTemplate.find(meshTemplateIndex);
	if (found == m_meshOfTemplate.end()) return;
	const std::shared_ptr<CLodSharedStreamingState> mesh = std::move(found->second);
	m_meshOfTemplate.erase(found);
	m_activeMeshletCount -= mesh->meshlets;
	if (const auto depth = m_templatesByDepth.find(mesh->maxTraversalDepth); --depth->second == 0u) m_templatesByDepth.erase(depth);
	PublishMaxTraversalDepth();
	for (const auto& part : mesh->portalParts) {
		--part->portalUses;
		PublishUses(part, true, part->keepsBase);
	}
	--mesh->templates;
	PublishUses(mesh, true, true);
}

bool CLodGeometryStore::IsTemplateReady(uint32_t meshTemplateIndex) {
	const auto found = m_meshOfTemplate.find(meshTemplateIndex);
	if (found == m_meshOfTemplate.end()) return true;
	const auto baseIn = [](const CLodSharedStreamingState& mesh) { return StreamedPages(mesh) == nullptr || mesh.IsBaseIn(); };
	bool ready = baseIn(*found->second);
	for (const auto& part : found->second->withoutStandIn) {
		if (part->failed || (part->state != nullptr && baseIn(*part->state))) continue;
		ready = false;
		if (part->state == nullptr) continue; // asked for when it was named
		CLodStreamingDomainEvent event;
		event.kind = CLodStreamingDomainEventKind::PartWanted;
		event.streamed.part = part->state->clodMeshMetadataIndex;
		PublishCLodStreamingDomainEvent(std::move(event));
	}
	return ready;
}

void CLodGeometryStore::SetCLodPartBaseIn(uint32_t part, uint32_t activation, bool in) {
	if (const auto state = FindPart(part)) state->baseInOf.store(in ? activation : 0u, std::memory_order_release);
}

void CLodGeometryStore::PublishMaxTraversalDepth() {
	m_clodActiveMaxTraversalDepth.store(m_templatesByDepth.empty() ? 0u : m_templatesByDepth.rbegin()->first, std::memory_order_release);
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

	{
		ZoneScopedN("MeshManager::AddStaticMeshTemplatesBulk::BuildRegistrations");
		for (size_t rowIndex = 0; rowIndex < templateRows.size(); ++rowIndex) {
			const size_t descIndex = rowDescs[rowIndex];
			// A block for each, so that it can be given back alone.
			const auto view = AddTemplateRow(templateRows[rowIndex]);
			if (view == nullptr) {
				registrations[descIndex].pendingResources = true;
				continue;
			}
			const auto meshTemplateIndex = static_cast<uint32_t>(view->GetOffset() / sizeof(CLodMeshTemplate));
			registrations[descIndex].meshTemplateIndex = meshTemplateIndex;
			registrations[descIndex].clodMeshMetadataIndex = templateRows[rowIndex].clodMeshMetadataIndex;
			registrations[descIndex].valid = true;

			AddTemplate(meshTemplateIndex, sharedStates[rowIndex]);
		}
	}

	return registrations;
}

void CLodGeometryStore::ReleaseStaticTemplates(std::span<const uint32_t> meshTemplateIndices) {
	std::lock_guard lock(m_authoringMutex);
	for (const uint32_t index : meshTemplateIndices) {
		if (!m_meshOfTemplate.contains(index)) continue;
		RemoveTemplate(index);
		m_meshTemplates->DeallocateRange(size_t{ index } * sizeof(CLodMeshTemplate), sizeof(CLodMeshTemplate));
	}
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

std::optional<uint32_t> CLodGeometryStore::PartOf(const CLodMeshAsset* asset) const {
	const auto mesh = FindSharedState(asset);
	return mesh != nullptr ? std::optional(mesh->clodMeshMetadataIndex) : std::nullopt;
}

bool CLodGeometryStore::TrackInstance(uint32_t meshTemplateIndex, const CLodMeshAsset* asset) {
	const auto mesh = FindSharedState(asset);
	if (mesh == nullptr) return false;
	AddTemplate(meshTemplateIndex, mesh);
	return true;
}

// The mesh stays registered: the streaming system takes its pages back later, and finds them by its number.
void CLodGeometryStore::UntrackInstance(uint32_t meshTemplateIndex) {
	RemoveTemplate(meshTemplateIndex);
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
	const auto mesh = RegisterMeshAs(registration, named != m_portalParts.end() ? named->second.get() : nullptr);
	if (mesh == nullptr) return false;
	mesh->hasHostMesh = true;
	m_registeredMeshes[registration.asset->Id()] = mesh;
	return true;
}

std::shared_ptr<CLodGeometryStore::CLodSharedStreamingState> CLodGeometryStore::RegisterMeshAs(const CLodMeshRegistration& registration, PortalPart* named) {
	CLodMeshAsset& asset = *registration.asset;
	const auto& assemblyInstances = asset.AssemblyInstances();
	const bool opensParts = !registration.portalParts.empty() || std::ranges::any_of(assemblyInstances, [](const ClusterLODAssemblyInstance& instance) {
		return (instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
	});
	if (opensParts || (named != nullptr && named->mesh != nullptr)) named = nullptr; // no part of others, or its number is taken
	const bool hasPages = HasPages(asset);
	const auto sharedState = std::make_shared<CLodSharedStreamingState>();

	// Create shared streaming state (once per mesh, before hierarchy CPU data is released)
	{
		ZoneScopedN("CLodGeometryStore::RegisterMesh::BuildSharedStreamingState");
		const uint32_t groupCount = static_cast<uint32_t>(asset.GroupChunkHints().size());
		sharedState->opensParts = opensParts;
		sharedState->maxTraversalDepth = asset.MaxTraversalDepth();
		sharedState->vertexByteSize = registration.vertexByteSize;
		sharedState->vertexFlags = registration.vertexFlags;
		sharedState->skinned = registration.skinned;
		sharedState->hasVoxels = asset.VoxelPageCount() != 0u;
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
			for (const ClusterLODGroup& group : sharedState->groups) sharedState->meshlets += group.meshletCount;
		}

		if (!LinkPortalParts(registration, sharedState)) {
			UnlinkPortalParts(sharedState);
			return nullptr;
		}

		CLodMeshMetadata clodMeshMetadata{};
		clodMeshMetadata.vertexFlags = registration.vertexFlags;
		clodMeshMetadata.vertexByteSize = registration.vertexByteSize;
		clodMeshMetadata.numVertices = registration.numVertices;
		clodMeshMetadata.meshFlags = opensParts ? CLOD_MESH_FLAG_PART_PORTAL_ROOT : 0u;
		if (registration.skinned && !asset.NodeSkinningInfos().empty()) clodMeshMetadata.meshFlags |= CLOD_MESH_FLAG_NODE_SKINNING;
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
		clodMeshMetadata.lodLevelCount = static_cast<uint32_t>(asset.LodLevelRoots().size());
		clodMeshMetadata.maxDepth = asset.MaxDepth();
		const uint64_t meshIdentity = registration.meshIdentity;
		clodMeshMetadata.meshIdentityLo = static_cast<uint32_t>(meshIdentity);
		clodMeshMetadata.meshIdentityHi = static_cast<uint32_t>(meshIdentity >> 32u);
		clodMeshMetadata.materialSlotCount = asset.MaterialSlotCount();
		const std::optional<uint32_t> number = named != nullptr ? std::optional(named->standInPart) : TakePartNumber();
		if (!number) {
			spdlog::error("CLodGeometryStore::RegisterMesh: no part number is left for mesh globalID={}", registration.meshIdentity);
			UnlinkPortalParts(sharedState);
			return nullptr;
		}
		// Nothing can fail from here on.
		clodMeshMetadata.rootPageSlot = hasPages ? RootPageSlot(*number) : 0u;
		sharedState->metadata = clodMeshMetadata;
		sharedState->clodMeshMetadataIndex = *number;
		WritePartRow(*number, clodMeshMetadata);
		for (CLodStreamedPart::EarlyPage& early : sharedState->earlyPages) early.page = CLodPackEntryName(early.page, sharedState->clodMeshMetadataIndex);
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
		if (named != nullptr) {
			named->mesh = sharedState;
			++sharedState->namedParts;
		}

		{
			ZoneScopedN("CLodGeometryStore::RegisterMesh::PublishSharedStreamingState");
			m_parts[sharedState->clodMeshMetadataIndex] = sharedState;
			if (sharedState->groupCount != 0u) m_partStates[sharedState->clodMeshMetadataIndex].store(sharedState, std::memory_order_release);
			PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind::SharedMeshAdded, sharedState);
		}
	}

	if (const std::string entry = CLodEntryKey(asset.CacheSource()); !entry.empty() && !opensParts) {
		m_statesByEntry.try_emplace(entry, sharedState);
	}
	{
		ZoneScopedN("MeshManager::AddMesh::ReleaseCpuData");
		asset.ReleaseChunkUploadData();
		asset.ReleaseHierarchyCpuData();
		asset.ReleaseGroupChunkMetadataCpuData();
	}

	return sharedState;
}

void CLodGeometryStore::InvalidateCLodDiskStreamingPipeline() {
	std::lock_guard publicationLock(m_authoringMutex);
	m_clodDiskStreaming->Invalidate();
}


void CLodGeometryStore::ProcessCLodDiskStreamingIO() {
	m_clodDiskStreaming->ProcessIO();
}


void CLodGeometryStore::PublishCLodStreamingDomainEvent(org::clod::CLodStreamingDomainEvent event) {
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

std::shared_ptr<const CLodPartPages> CLodGeometryStore::StreamedPages(const CLodSharedStreamingState& state) {
	return state.groupCount == 0u || state.cacheSource.containerFileName.empty() ? nullptr : state.partPages;
}

CLodStreamedPart CLodGeometryStore::StreamedPart(const CLodSharedStreamingState& state) const {
	CLodStreamedPart part;
	part.part = state.clodMeshMetadataIndex;
	part.pages = StreamedPages(state);
	part.keepBase = state.keepsBase;
	part.activation = state.activation;
	if (part.keepBase && part.pages != nullptr) part.earlyPages = state.earlyPages;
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
	event.maxTraversalDepth = sharedState->maxTraversalDepth;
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

std::shared_ptr<CLodGeometryStore::CLodSharedStreamingState> CLodGeometryStore::FindPart(uint32_t part) const {
	return part < kMaxCLodParts ? m_partStates[part].load(std::memory_order_acquire) : nullptr;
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
	if (part < kMaxCLodParts) UploadInPlace(m_clodRootPages, &address, sizeof(address), size_t{ part } * sizeof(address));
}

void CLodGeometryStore::SetCLodPageAddresses(uint32_t part, uint32_t entry, std::span<const uint32_t> addresses) {
	const auto state = FindPart(part);
	if (state != nullptr && state->partPages != nullptr) m_pageOwners->Set(state, part, entry, addresses);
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
	outSnapshot.streamedParts.clear();

	// From the shared states, as the domain events: a portal part is active without a tracked instance of its own.
	for (const auto& [_, state] : m_parts) {
		if (!state->IsActive() || state->groupCount == 0u) {
			continue;
		}

		outSnapshot.streamedParts.push_back(StreamedPart(*state));
	}
	outSnapshot.parts.clear();
	for (const auto& [_, part] : m_portalParts) {
		if (part->standInPart == UINT32_MAX) continue;
		auto& listed = outSnapshot.parts.emplace_back();
		listed.standInPart = part->standInPart;
		listed.loaded = part->state != nullptr;
		listed.failed = part->failed;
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
