#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rhi.h>

#include "Resources/ResourceIdentifier.h"
#include <ORGClusterLOD/Runtime/CLodGeometryTypes.h>
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>
#include <ORGClusterLOD/CLodMeshAsset.h>
#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include <ORGClusterLOD/Runtime/CLodSceneLayouts.h>
#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/Runtime/CLodDiskStreaming.h>

namespace org { class Buffer; class DynamicBuffer; class ResourceGroup; class BufferView; class Resource; }

// CLod's geometry store: the GPU tables of every registered CLod mesh asset and of the mesh templates that draw them, and the
// streaming state over them (group residency, the page pool and disk streaming). It knows CLod mesh assets
// (CLodMeshAsset.h) and template rows (CLodMeshTemplate), never a host's mesh or material objects: a host registers an asset
// with the facts of its own it needs (the host mesh record row, the mesh identity, the vertex layout), and creates template
// rows whose host fields it fills itself.
//
// Registration is serialized by AuthoringMutex(). A host that writes rows of its own in the same transaction (BasicRenderer:
// its mesh records) holds it across both, so that a publication cut taken under it sees both or neither.
namespace org::clod {

	// What registering an asset takes besides the asset.
	struct CLodMeshRegistration {
		std::shared_ptr<CLodMeshAsset> asset;
		uint64_t meshIdentity = 0;         // the host's stable mesh identity (CLodMeshMetadata::meshIdentity*)
		bool skinned = false;              // whether the node skinning sidecar is uploaded and required
		// The host's vertex layout, as the asset's pages hold it (CLodMeshMetadata::vertexFlags and siblings).
		uint32_t vertexFlags = 0;
		uint32_t vertexByteSize = 0;       // also the streaming payload's vertex size
		uint32_t numVertices = 0;
		// The assets of the parts the asset's part portals open, in portal order. Each is registered before the asset.
		std::vector<const CLodMeshAsset*> portalParts;
	};

	enum class CLodMeshCheck {
		Ok,
		Empty,            // nothing to upload: neither host geometry nor a disk-backed hierarchy
		Invalid,          // the node skinning header is malformed
		AlreadyUploaded,  // uploaded before (the upload releases the CPU hierarchy, so it can't be uploaded twice)
	};

	// Bytes the registration of a set of assets adds to each table (bulk registration reserves them first).
	struct CLodMeshTableBytes {
		size_t meshes = 0;
		size_t groups = 0;
		size_t segments = 0;
		size_t nodes = 0;
		size_t nodeSkinningInfos = 0;
		size_t nodeBoneIndices = 0;
		size_t assemblyTransforms = 0;
		size_t assemblyMaterialBases = 0;
		size_t linkTargets = 0;
		size_t assemblyInstances = 0;
		size_t assemblyBoneRemaps = 0;
		size_t assemblyBoneRemapIndices = 0;
		size_t levelInfos = 0;
		size_t meshMetadata = 0;
		size_t pageMap = 0;

		void Add(const CLodMeshAsset& asset, bool skinned);
		size_t Total() const;
	};

	// A static template: a mesh template row shared by every instance that draws the asset with one material binding.
	// CLod::Frame: CLod's per-frame constants (CLodFrameConstants), one constant buffer for the process. The geometry store
	// lists it among its resources, so it reaches every graph the host's providers do (the renderer's own passes that run CLod
	// fetch code read it too); the streaming begin pass writes it each frame. Made on first use; it lives while anything holds
	// it.
	std::shared_ptr<org::Buffer> AcquireCLodFrameConstantsBuffer();

	struct CLodStaticTemplateDesc {
		const CLodMeshAsset* asset = nullptr;
		CLodMeshTemplate row{};  // host fields filled; the store sets clodMeshMetadataIndex
	};

	struct CLodTemplateRegistration {
		uint32_t meshTemplateIndex = 0;
		uint32_t clodMeshMetadataIndex = 0; // what the store put into the row
		bool valid = false;             // neither valid nor pending: the asset is not registered, and has no template
		bool pendingResources = false;  // the tables are growing: retry later
	};

	// A drawn asset's CLod facts for a template that draws it (dynamic instances).
	struct CLodMeshActivation {
		uint32_t clodMeshMetadataIndex = 0;
		bool registered = false;
		bool wasInactive = false;
	};

	// One table the host publishes: its name, buffer, catalog variant and row stride.
	struct CLodStoreTable {
		org::ResourceIdentifier identifier;
		std::shared_ptr<org::DynamicBuffer> buffer;
		uint64_t catalogVariant = 0;
		uint32_t elementStride = 0;
	};

	class CLodGeometryStore final : private org::clod::ICLodDiskStreamingStorage {
	public:
		CLodGeometryStore();
		~CLodGeometryStore();
		CLodGeometryStore(const CLodGeometryStore&) = delete;
		CLodGeometryStore& operator=(const CLodGeometryStore&) = delete;

		std::recursive_mutex& AuthoringMutex() const { return m_authoringMutex; }

		// Mesh assets. The caller holds AuthoringMutex().
		CLodMeshCheck CheckMesh(const CLodMeshAsset& asset, bool skinned, bool hasHostGeometry, uint64_t meshIdentity) const;
		// False when the store refuses the asset (a portal part that isn't registered, exhausted index space). It then keeps
		// nothing of it, and the asset keeps its CPU hierarchy.
		bool RegisterMesh(const CLodMeshRegistration& registration);
		bool IsMeshRegistered(const CLodMeshAsset* asset) const;
		// The sum of the asset's meshlets, 0 when it is not registered.
		uint32_t RegisteredMeshletCount(const CLodMeshAsset* asset) const;

		// Bulk registration's capacity: false (and growth requested) when the tables can't take bytes yet.
		bool CanAllocate(const CLodMeshTableBytes& bytes) const;
		void RequestReserve(const CLodMeshTableBytes& bytes);
		void ReserveCpuShadows(const CLodMeshTableBytes& bytes);
		void RequestTemplateReserve(size_t templateRows);
		// Resolves the cache containers of assets about to be registered, off the registration path. Any thread.
		void PrepareContainers(std::span<const std::shared_ptr<CLodMeshAsset>> assets);

		// Static templates (live as long as the store). The caller holds AuthoringMutex().
		std::vector<CLodTemplateRegistration> CreateStaticTemplates(std::span<const CLodStaticTemplateDesc> descs);
		// Writes a template's whole row again (CLodMeshTemplate, clodMeshMetadataIndex included). Any thread.
		void WriteTemplateRow(uint32_t meshTemplateIndex, const CLodMeshTemplate& row);

		// Dynamic instance templates. The caller holds AuthoringMutex().
		std::unique_ptr<org::BufferView> AddTemplateRow(const CLodMeshTemplate& row);
		void UpdateTemplateRow(std::unique_ptr<org::BufferView>& view, CLodMeshTemplate& row);
		void ReleaseTemplateRow(const org::BufferView* view);
		// Counts one more template drawing asset (its streaming becomes active with the first).
		CLodMeshActivation ActivateMesh(const CLodMeshAsset* asset);
		// Streams the asset's groups for the template at meshTemplateIndex until UntrackInstance. False when the asset has
		// no groups to stream (nothing to untrack).
		bool TrackInstance(uint32_t meshTemplateIndex, const CLodMeshAsset* asset, bool wasInactive);
		void UntrackInstance(uint32_t meshTemplateIndex);
		void AddActiveMeshlets(int64_t meshlets) { m_activeMeshletCount += static_cast<uint64_t>(meshlets); }
		uint64_t GetActiveMeshletCount() const { return m_activeMeshletCount; }

		// Tables, for the host's graph and publication. PublishedTables() is in publication order (catalog variants 2-17).
		const std::unordered_map<org::ResourceIdentifier, std::shared_ptr<org::Resource>, org::ResourceIdentifier::Hasher>& Resources() const { return m_resources; }
		std::vector<CLodStoreTable> PublishedTables() const;

		// Streaming events go out through observer (the host's residency publication), in the order they happen.
		void SetDomainEventObserver(std::function<void(const org::clod::CLodStreamingDomainEvent&)> observer);
		void SetDirectStorageEnabled(bool enabled);
		uint64_t DiskStreamingGeneration() const;
		std::shared_ptr<PagePool> GetCLodPagePoolShared() const { return m_clodPagePool; }

		uint32_t GetCLodMaxTraversalDepth() const { return m_clodActiveMaxTraversalDepth.load(std::memory_order_acquire); }
		void GetCLodActiveUniqueAssetGroupRanges(std::vector<org::clod::CLodActiveGroupRange>& outRanges, uint32_t& outMaxGroupIndex) const;
		void GetCLodCoarsestUniqueAssetGroupRanges(std::vector<org::clod::CLodActiveGroupRange>& outRanges) const;
		void GetCLodStreamingDomainSnapshot(org::clod::CLodStreamingDomainSnapshot& outSnapshot) const;
		void DrainCLodStreamingDomainEvents(std::vector<org::clod::CLodStreamingDomainEvent>& outEvents, uint64_t& outGeneration);
		void GetCLodParentGroups(uint32_t groupGlobalIndex, std::vector<uint32_t>& outParentGroups) const;
		void GetCLodChildGroups(uint32_t parentGroupGlobalIndex, std::vector<uint32_t>& outChildGroups) const;
		void SetCLodActiveBranches(uint32_t branches) noexcept { m_clodActiveBranches.store(branches, std::memory_order_release); }
		uint32_t GetCLodActiveBranches() const noexcept { return m_clodActiveBranches.load(std::memory_order_acquire); }
		org::clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const;
		bool GetCLodRayTracingGroup(uint32_t groupGlobalIndex, org::clod::CLodRayTracingGroupLookup& out) const;
		void ProcessCLodDiskStreamingIO();
		void DrainCompletedCLodDiskStreamingGroups(std::vector<org::clod::CLodDiskStreamingCompletion>& outCompletions);
		bool FreeCLodGroupEviction(uint32_t groupGlobalIndex);
		bool EvictCLodGroupResidency(uint32_t groupGlobalIndex, bool clearPageMapEntries);
		void MarkCLodGroupUnloadable(uint32_t groupGlobalIndex);
		bool CommitCLodGroupResidency(
			uint32_t groupGlobalIndex,
			const ClusterLODGroupChunk& chunk,
			std::span<const uint32_t> meshPageIndices,
			std::span<const GroupPageMapEntry> pageMapEntries,
			std::span<const PagePool::PageAllocation> pageAllocations,
			uint64_t streamedBytes = 0u);
		uint32_t QueueCLodGroupDiskIOBatch(const std::vector<org::clod::CLodGroupDiskIOBatchRequest>& requests, std::vector<bool>* outQueuedByRequest = nullptr);
		bool QueueCLodGroupDiskIO(uint32_t groupGlobalIndex, const std::vector<bool>& segmentNeedsFetch = {}, const std::vector<uint32_t>& preAllocatedPages = {}, uint32_t priority = 0u, const CLodCache::GroupPayloadLayoutMetadata* prefetchedLayout = nullptr);
		bool TryGetCLodGroupPayloadLayout(uint32_t groupGlobalIndex, CLodCache::GroupPayloadLayoutMetadata& outLayout, std::string* outMessage = nullptr);
		bool IsCLodStreamingDirectStorageEnabled() const { return m_clodDiskStreaming->IsDirectStorageEnabled(); }
		bool HasPendingCLodDirectStorageLaunches() const;
		bool HasPendingCLodDirectStorageUploads() const;
		std::pair<std::size_t, std::size_t> GetPendingCLodDirectStorageCounts() const;
		bool LaunchPendingCLodDirectStorageUploads(rhi::Timeline waitTimeline, uint64_t waitValue);
		bool IsCLodGroupDiskIOQueued(uint32_t groupGlobalIndex) const;
		void InvalidateCLodDiskStreamingPipeline();
		org::clod::CLodGroupStreamingInfo GetCLodGroupStreamingInfo(uint32_t groupGlobalIndex) const;

		PagePool* GetCLodPagePool() const override { return m_clodPagePool.get(); }
		std::shared_ptr<org::ResourceGroup> GetCLodSlabResourceGroup() const {
			return m_clodPagePool ? m_clodPagePool->GetSlabResourceGroup() : nullptr;
		}
		void SetCLodStreamingUploadFunction(PagePool::UploadFn fn);
		void SetCLodStreamingWakeFunction(std::function<void()> fn);

	private:
		// The disk source (org::clod::CLodMeshDiskSource) is the part CLod disk streaming reads.
		struct CLodSharedStreamingState : org::clod::CLodMeshDiskSource {
			struct ResidentGroupAllocations {
				// Per-child page allocations (one page per child)
				std::vector<PagePool::PageAllocation> pageAllocations;

				void Reset() {
					pageAllocations.clear();
				}
			};

			uint32_t maxTraversalDepth = 0;
			uint32_t vertexByteSize = 0;
			std::vector<ClusterLODRuntimeSummary::GroupChunkHint> groupChunkHints;
			std::unique_ptr<org::BufferView> ownedMeshMetadataView;
			uint32_t clodMeshMetadataIndex = 0;
			uint32_t groupsBase = 0;
			uint32_t groupCount = 0;
			std::unique_ptr<org::BufferView> ownedAssemblyMaterialBasesView;
			std::unique_ptr<org::BufferView> ownedLinkTargetsView;
			std::vector<ClusterLODGroupChunk> baselineGroupChunks;
			std::vector<uint8_t> groupResidentFlags;
			std::vector<ResidentGroupAllocations> residentGroupAllocations;
			uint32_t activeInstanceCount = 0;
			// Whether the base is pinned: something draws the mesh itself, or did since its range became active. A mesh that only
			// portals enter is loaded for the groups they open from.
			bool basePinned = false;
			// The other meshes its portals open. They are only reached through what draws this one, which keeps them active, so that they
			// can stream. It does not pin them.
			std::vector<std::shared_ptr<CLodSharedStreamingState>> portalParts;

			// Copies of hierarchy data needed at streaming-apply time.
			// (The asset releases its CPU copies after setup via ReleaseHierarchyCpuData.)
			std::vector<ClusterLODGroup> groups;
			std::vector<ClusterLODGroupSegment> segments;
			std::vector<uint32_t> groupPageReferences;
			std::vector<uint32_t> groupPageReferenceOffsets;

			// Parent-child mapping and original error values, copied from
			// the runtime summary at registration so that the streaming
			// domain snapshot always has reliable data regardless of asset
			// lifetime or summary state.
			// ClusterLODRuntimeSummary's parents, and the groups each group is a parent of.
			ClusterLODGroupRelation parents;
			ClusterLODGroupRelation children;
			// A forked DAG's, while the voxel branch is active. Empty otherwise.
			ClusterLODGroupRelation voxelParents;
			ClusterLODGroupRelation voxelChildren;
			std::vector<float> groupErrorByLocal;
			std::vector<ClusterLODRuntimeSummary::GroupRange> baseRanges;

			// Per link group (a local index), the groups that must be in for its portals to open (CLod::LinkTargets).
			struct LinkTarget {
				uint32_t group = 0;    // global
				uint32_t branches = 0; // the CLOD_BRANCH_* of the views that need it
			};
			std::unordered_map<uint32_t, std::vector<LinkTarget>> linkTargetsByLocal;

			// GroupPageMap buffer view for this mesh's page map entries.
			std::unique_ptr<org::BufferView> ownedPageMapView;
			uint32_t pageMapGlobalBase = 0; // global offset into GroupPageMap buffer
			uint32_t totalPageMapEntries = 0;
			std::vector<GroupPageMapEntry> pageMapEntriesCPU; // CPU mirror for UpdateView
		};

		// One registered asset: its hierarchy table views, and its streaming state once it has one.
		struct RegisteredMesh {
			std::unique_ptr<org::BufferView> groupsView;
			std::unique_ptr<org::BufferView> segmentsView;
			std::unique_ptr<org::BufferView> nodesView;
			std::unique_ptr<org::BufferView> nodeSkinningInfosView;
			std::unique_ptr<org::BufferView> nodeBoneIndicesView;
			std::unique_ptr<org::BufferView> assemblyTransformsView;
			std::unique_ptr<org::BufferView> assemblyInstancesView;
			std::unique_ptr<org::BufferView> assemblyBoneRemapsView;
			std::unique_ptr<org::BufferView> assemblyBoneRemapIndicesView;
			bool hasPortalParts = false;
			std::shared_ptr<CLodSharedStreamingState> streaming;
		};

		struct CLodSharedStreamingRange {
			uint32_t begin = 0;
			uint32_t end = 0;
			std::shared_ptr<CLodSharedStreamingState> state;
		};

		// Global group index -> shared streaming state, readable from any thread without a lock. Writers hold
		// m_authoringMutex. The index space is cut into chunks of 4096 groups; each chunk holds the ranges
		// that overlap it, sorted by begin, as an immutable vector swapped in atomically. A write therefore costs the
		// chunks its range touches, never the scene, and a read is one atomic load and a binary search.
		class CLodGroupRangeIndex {
		public:
			CLodGroupRangeIndex() = default;
			CLodGroupRangeIndex(const CLodGroupRangeIndex&) = delete;
			CLodGroupRangeIndex& operator=(const CLodGroupRangeIndex&) = delete;
			~CLodGroupRangeIndex();
			void Insert(const CLodSharedStreamingRange& range);
			// Removes the range [begin, end) if it still belongs to state.
			void Remove(uint32_t begin, uint32_t end, const CLodSharedStreamingState* state);
			std::shared_ptr<CLodSharedStreamingState> Find(uint32_t groupGlobalIndex, uint32_t& outGroupLocalIndex) const;

		private:
			using Chunk = std::vector<CLodSharedStreamingRange>;
			using ChunkSlot = std::atomic<std::shared_ptr<const Chunk>>;
			static constexpr uint32_t kChunkShift = 12u;
			static constexpr uint32_t kBlockShift = 10u;
			static constexpr uint32_t kBlockCount = 256u; // 2^30 groups.
			struct Block {
				std::array<ChunkSlot, 1u << kBlockShift> chunks;
			};
			ChunkSlot* WritableSlot(uint32_t chunk);
			const ChunkSlot* ReadableSlot(uint32_t chunk) const;
			template <typename Edit> void EditChunks(uint32_t begin, uint32_t end, Edit&& edit);
			std::array<std::atomic<Block*>, kBlockCount> m_blocks{};
		};

		struct CLodStreamingInstanceState {
			uint32_t meshTemplateIndex = 0;
			uint32_t groupsBase = 0;
			uint32_t groupCount = 0;
			std::shared_ptr<CLodSharedStreamingState> sharedMeshState;
		};

		struct PreparedCLodContainer {
			std::weak_ptr<CLodMeshAsset> asset;
			std::wstring resolvedPath;
			std::shared_ptr<const CLodCache::MappedContainerLease> lease;
			uint32_t pageCount = 0;
		};

		const RegisteredMesh* FindRegisteredMesh(const CLodMeshAsset* asset) const;
		std::shared_ptr<CLodSharedStreamingState> FindSharedState(const CLodMeshAsset* asset) const;
		void RaiseActiveMaxTraversalDepth(uint32_t meshTraversalDepth);
		// One more, or one fewer, template that draws the mesh.
		void ActivatePortalParts(const CLodSharedStreamingState& mesh);
		void DeactivatePortalParts(const CLodSharedStreamingState& mesh);
		// Fills state.linkTargetsByLocal. False when a portal names a part that isn't registered.
		bool ResolveLinkTargets(const CLodMeshRegistration& registration, CLodSharedStreamingState& state) const;

		std::unordered_map<org::ResourceIdentifier, std::shared_ptr<org::Resource>, org::ResourceIdentifier::Hasher> m_resources;

		std::shared_ptr<org::DynamicBuffer> m_meshTemplates;
		std::shared_ptr<org::Buffer> m_frameConstants;  // CLod::Frame (AcquireCLodFrameConstantsBuffer)
		std::shared_ptr<org::DynamicBuffer> m_clodMeshMetadata;
		std::shared_ptr<org::DynamicBuffer> m_clodHierarchyLevelInfos;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODGroups;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODSegments;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODNodes;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODNodeSkinningInfos;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODNodeBoneIndices;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODAssemblyTransforms;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODAssemblyInstances;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODAssemblyBoneRemaps;
		std::shared_ptr<org::DynamicBuffer> m_clusterLODAssemblyBoneRemapIndices;
		std::shared_ptr<org::DynamicBuffer> m_clodGroupPageMap;
		std::shared_ptr<org::DynamicBuffer> m_clodAssemblyMaterialBases; // uint per assembly transform
		std::shared_ptr<org::DynamicBuffer> m_clodLinkTargets; // uint per target of a link group (PackCLodLinkTarget)
		uint64_t m_activeMeshletCount = 0;

		std::mutex m_preparedCLodContainersMutex;
		std::unordered_map<const CLodMeshAsset*, PreparedCLodContainer> m_preparedCLodContainers;

		std::unordered_map<uint32_t, CLodStreamingInstanceState> m_clodStreamingStateByTemplate;
		// By CLodMeshAsset::Id: an entry stays when its asset is freed, and a new asset may get the freed one's address.
		std::unordered_map<uint64_t, RegisteredMesh> m_registeredMeshes;
		// Serializes the mutable authoring registry. Render consumers never acquire
		// this lock; they consume immutable geometry-buffer versions from a frame snapshot.
		mutable std::recursive_mutex m_authoringMutex;
		CLodGroupRangeIndex m_clodGroupRangeIndex;
		mutable std::mutex m_clodStreamingDomainEventsMutex;
		std::vector<org::clod::CLodStreamingDomainEvent> m_clodStreamingDomainEvents;
		std::atomic<uint64_t> m_clodStreamingDomainEventGeneration{0};
		std::atomic<uint32_t> m_clodActiveBranches{ 3u };
		std::function<void(const org::clod::CLodStreamingDomainEvent&)> m_domainEventObserver;
		std::unique_ptr<org::clod::CLodDiskStreamingPipeline> m_clodDiskStreaming;

		// Incremental debug-stats counters — updated in place by residency mutations.
		std::atomic<uint32_t> m_debugResidentGroups{0};
		std::atomic<uint32_t> m_debugResidentAllocations{0};
		std::atomic<uint64_t> m_debugResidentAllocationBytes{0};
		std::atomic<uint64_t> m_debugTotalStreamedBytes{0};
		std::atomic<uint32_t> m_clodActiveMaxTraversalDepth{0};

		PagePool::UploadFn m_clodStreamingUploadFn;

		// Guards CLodSharedStreamingState interiors (groupResidentFlags,
		// baselineGroupChunks, residentGroupAllocations) and m_clodPagePool.
		mutable std::mutex m_clodResidencyMutex;

		// org::clod::ICLodDiskStreamingStorage (GetCLodPagePool is the public one above).
		bool ResolveCLodDiskReadGroup(uint32_t groupGlobalIndex, org::clod::CLodDiskReadGroup& out) override;
		std::unique_lock<std::mutex> LockCLodResidency() override { return std::unique_lock<std::mutex>(m_clodResidencyMutex); }
		bool GetCLodCompletionTarget(uint32_t groupGlobalIndex, org::clod::CLodDiskCompletionTarget& out) override;

		void UploadCLodGroupPageMapRange(
			CLodSharedStreamingState& state,
			uint32_t pageMapOffset,
			std::span<const GroupPageMapEntry> pageMapEntries);
		bool IsCLodGroupResident(const CLodSharedStreamingState& state, uint32_t groupLocalIndex) const;
		bool IsCLodMeshPageReferencedByResidentGroup(const CLodSharedStreamingState& state, uint32_t meshPageIndex) const;
		void DeallocateCLodGroupChunkAllocations(CLodSharedStreamingState& state, uint32_t groupLocalIndex);
		void ReleaseAllCLodGroupChunkAllocations(CLodSharedStreamingState& state);
		static void ZeroCLodGroupChunkCounts(ClusterLODGroupChunk& chunk);
		bool ApplyCLodGroupEviction(CLodSharedStreamingState& state, uint32_t groupLocalIndex, bool clearPageMapEntries);

		void PublishCLodStreamingDomainEvent(org::clod::CLodStreamingDomainEvent event);
		void PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind kind, const std::shared_ptr<CLodSharedStreamingState>& sharedState);
		void RecomputeCLodActiveMaxTraversalDepth();
		std::shared_ptr<CLodSharedStreamingState> FindCLodSharedStreamingStateByGlobalGroup(uint32_t groupGlobalIndex, uint32_t& outGroupLocalIndex) const {
			return m_clodGroupRangeIndex.Find(groupGlobalIndex, outGroupLocalIndex);
		}
		void GetCLodRelatedGroups(
			uint32_t groupGlobalIndex,
			ClusterLODGroupRelation CLodSharedStreamingState::* relation,
			ClusterLODGroupRelation CLodSharedStreamingState::* voxelRelation,
			std::vector<uint32_t>& outGroups) const;
		std::vector<uint32_t> GetCLodGroupMeshPageIndices(const CLodSharedStreamingState& state, uint32_t groupLocalIndex) const;
		std::vector<uint32_t> GetCLodGroupPageMapOffsets(const CLodSharedStreamingState& state, uint32_t groupLocalIndex) const;

		// Page pool for CLod streaming
		std::shared_ptr<PagePool> m_clodPagePool;
	};

} // namespace org::clod
