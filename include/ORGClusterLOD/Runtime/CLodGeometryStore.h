#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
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
#include <ORGClusterLOD/Runtime/CLodRuntime.h>

namespace org { class Buffer; class DynamicBuffer; class ResourceGroup; class BufferView; class Resource; }

// CLod's geometry store: the GPU tables of every registered CLod mesh asset and of the mesh templates that draw them, and the
// streaming state over them (group residency, the page pool and disk streaming). It knows CLod mesh assets
// (CLodMeshAsset.h) and template rows (CLodMeshTemplate), never a host's mesh or material objects: a host registers an asset
// with the facts of its own it needs (the host mesh record row, the mesh identity, the vertex layout), and creates template
// rows whose host fields it fills itself.
//
// Registration is serialized by AuthoringMutex(). A host that writes rows of its own in the same transaction (BasicRenderer:
// its mesh records) holds it across both, so that a publication cut taken under it sees both or neither.
//
// Parts by name (CLodGeometryStoreParts.cpp). A root names the parts that its portals open by their cache entries. One that is not
// registered yet gets a group of its own that is never resident, and the root's link groups need that group: the coarser geometry in the
// root stands in, and the request for the group is the request for the part. The part is then read and registered in the background, and
// the portals of every root that waits for it are filled in. A frame's tables are one publication cut, so it sees either state whole.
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
		// The assets of the parts the asset's part portals open, in portal order, from a host that registered them before the asset. Empty:
		// the store finds them by their names in the cache (CLodMeshAsset::ExternalParts), and loads each one when a view needs it.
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
		size_t assemblyPlacements = 0;
		size_t linkTargets = 0;
		size_t assemblyInstances = 0;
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

	// A part that a root named and that has its groups now.
	struct CLodAttachedPart {
		ClusterLODExternalPart name;
		bool hasVoxels = false;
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
		// Called after portals of waiting roots were filled in, with the parts that have their groups since the last call, on a background
		// thread and without AuthoringMutex(): the host has to publish the tables. Set before anything is registered.
		void SetPartsObserver(std::function<void(std::span<const CLodAttachedPart>)> observer);
		// Whether a part that a root names holds voxels; none while it is not loaded. The caller holds AuthoringMutex().
		std::optional<bool> PartHasVoxels(const ClusterLODExternalPart& name) const;
		// The background work on parts ends with the store, or here when the host's task runner goes first.
		void StopPartLoads();
		// ICLodGeometryStorage's (Runtime/CLodGeometryStorage.h). Any thread.
		void RequestCLodPart(uint32_t standInGroup, uint32_t priority);
		void ServiceCLodParts();
		CLodPartLoadStats GetCLodPartLoadStats() const;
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
		// The run of `partGroup` in the page at pageAddress; clusters: the page's CLodPageRun::clusters. False when the part's group
		// has no such run there now. Takes no lock that publication holds.
		bool GetCLodRayTracingRun(uint32_t part, uint32_t partGroup, uint32_t pageAddress, uint32_t clusters, org::clod::CLodRayTracingRun& out) const;
		// The global index of a part's first group. False when there is no such part now.
		bool GetCLodPartGroupsBase(uint32_t part, uint32_t& outGroupsBase) const;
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
		struct CLodSharedStreamingState;

		struct LinkTarget {
			uint32_t group = 0;    // global
			uint32_t branches = 0; // the CLOD_BRANCH_* of the views that need it
		};
		// The groups that a portal can enter, by branch, those with the largest errors first, so that what a portal needs is a prefix.
		struct LinkEntries {
			struct Entry {
				uint32_t group = 0;  // local
				float error = 0.0f;  // of what replaces the group; the largest float when nothing does
			};
			std::vector<Entry> triangle; // or both branches, without forks
			std::vector<Entry> voxel;
			bool forked = false;
		};
		// A part that portals of other meshes open.
		struct PortalPart {
			ClusterLODExternalPart name;
			uint32_t standInGroup = UINT32_MAX;              // global; it stays a group that is never resident once the part is loaded
			std::unique_ptr<org::BufferView> standInGroupView;
			std::shared_ptr<CLodSharedStreamingState> state; // once registered
			std::optional<LinkEntries> entries;              // of state, once a root needed them
			// The groups that a portal needs, by how many of the entries its error reaches and the branches. Thousands of roots
			// open the same parts, and nothing else about the root or the portal matters. Not kept while a part has shut portals of its own:
			// what is behind those changes as their parts arrive.
			std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> needed;
			std::vector<std::weak_ptr<CLodSharedStreamingState>> waitingRoots;
			uint32_t rootsToAttach = 0;                      // of m_rootsToAttach: those that name it
			bool failed = false;
			bool loadedByStore = false;
			bool adopted = false;                            // by a host's mesh of the same entry
			// Under m_partLoadsMutex.
			enum class Stage : uint8_t { Named, Requested, Reading, Done };
			Stage stage = Stage::Named;
			uint32_t priority = 0; // the highest that asked for it
		};
		// The parts that were registered since the root's portals were last written. They are attached together: a link group is resolved
		// with every part that is registered, so the portals to all of those must open in the same cut. It is also less work in a burst.
		struct RootParts {
			std::weak_ptr<CLodSharedStreamingState> root;
			std::vector<std::shared_ptr<PortalPart>> parts;
		};
		// What it takes to resolve a root's link groups again when one of its parts is loaded.
		struct PortalLinks {
			struct Portal {
				uint32_t row = 0;                    // global
				uint32_t part = 0;
				ClusterLODAssemblyInstance instance; // as in the table, but for its target node, which is the part's
			};
			std::vector<Portal> portals;
			std::vector<std::shared_ptr<PortalPart>> parts; // by place in the root's list; null for one that no portal opens
			// By where a portal leads: a part of the root by its node, another mesh by its place in parts (PortalTargetKey). Each group's
			// have the smallest error at which one of its portals enters.
			std::unordered_map<uint64_t, LinkEntries> inside;
			std::unordered_map<uint32_t, std::unordered_map<uint64_t, float>> entered;
			std::unordered_map<uint32_t, CLodGpuGroup> rows;  // of the link groups, as in the table, which takes whole rows and is not read back
			std::vector<std::vector<uint32_t>> groupsByPart; // the link groups that need a part, also through a portal in the root
			uint32_t missing = 0;
			std::shared_ptr<RootParts> toAttach; // while it is in m_rootsToAttach
		};
		struct ReadPart;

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
			uint32_t nodesBase = 0;
			CLodMeshMetadata metadata{}; // as in the table
			uint32_t vertexFlags = 0;
			bool skinned = false;
			bool hasVoxels = false;
			std::vector<std::unique_ptr<org::BufferView>> ownedLinkTargetsViews;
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
			// How many templates keep portalParts active: what a part that is loaded later starts with.
			uint32_t portalActivations = 0;
			std::unique_ptr<PortalLinks> portalLinks; // while a part is missing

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
			std::unique_ptr<org::BufferView> assemblyPlacementsView;
			std::unique_ptr<org::BufferView> assemblyInstancesView;
			std::unique_ptr<org::BufferView> assemblyBoneRemapIndicesView;
			bool hasPortalParts = false;
			bool adopted = false; // its streaming state is listed under the asset that CLod loaded
			std::shared_ptr<CLodSharedStreamingState> streaming;
		};

		struct CLodSharedStreamingRange {
			uint32_t begin = 0;
			uint32_t end = 0;
			std::shared_ptr<CLodSharedStreamingState> state;
		};

		// Global group index -> shared streaming state, readable from any thread without a lock. Writers hold
		// m_authoringMutex. The index space is cut into chunks of 2^chunkShift groups; each chunk holds the ranges
		// that overlap it, sorted by begin, as an immutable vector swapped in atomically. A write therefore costs the
		// chunks its range touches, never the scene, and a read is one atomic load and a binary search. A write copies its chunks:
		// they must be small enough to hold few ranges.
		class CLodGroupRangeIndex {
		public:
			explicit CLodGroupRangeIndex(uint32_t chunkShift) : m_chunkShift(chunkShift) {}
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
			static constexpr uint32_t kBlockShift = 10u;
			static constexpr uint32_t kBlockCount = 1024u; // With kBlockShift, 2^20 chunks.
			struct Block {
				std::array<ChunkSlot, 1u << kBlockShift> chunks;
			};
			ChunkSlot* WritableSlot(uint32_t chunk);
			const ChunkSlot* ReadableSlot(uint32_t chunk) const;
			template <typename Edit> void EditChunks(uint32_t begin, uint32_t end, Edit&& edit);
			const uint32_t m_chunkShift;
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
		void ActivatePortalParts(CLodSharedStreamingState& mesh);
		void DeactivatePortalParts(CLodSharedStreamingState& mesh);

		// Parts by name (CLodGeometryStoreParts.cpp). All of these with AuthoringMutex() held, unless they say otherwise.
		// The parts and portals of a root, with stand-in groups for the parts that are missing. False when a part the host gave is not registered.
		bool MakePortalLinks(const CLodMeshRegistration& registration, CLodSharedStreamingState& state);
		std::shared_ptr<PortalPart> FindOrNamePart(const ClusterLODExternalPart& name);
		static LinkEntries MakeLinkEntries(const CLodSharedStreamingState& entered, std::span<const uint32_t> groups);
		// Fills state.linkTargetsByLocal for the given link groups, from state.portalLinks.
		void ResolveLinkTargets(CLodSharedStreamingState& state, std::span<const uint32_t> groups);
		// What the portals into meshes embedded in this one need to open: one level finer than the base, which stands for all of them.
		static void AppendEarlyRanges(std::vector<CLodActiveGroupRange>& out, const CLodSharedStreamingState& state);
		// The words of the given link groups in m_clodLinkTargets, and where each group's start. False when the table has no room.
		bool WriteLinkTargets(CLodSharedStreamingState& state, std::span<const uint32_t> groups, std::vector<std::pair<uint32_t, uint32_t>>& outFirstWords);
		// Fills in the portals of one waiting root. False when a table has to grow first.
		bool AttachParts(std::span<const std::shared_ptr<PortalPart>> parts, CLodSharedStreamingState& root);
		// The registration of a part that the store loaded, for a host's mesh of the same entry. False when there is none, or it differs.
		bool AdoptLoadedPart(const CLodMeshRegistration& registration);
		// False when a table has to grow first.
		bool RegisterReadPart(ReadPart& read, std::vector<CLodAttachedPart>& outAttached);
		void FailPart(PortalPart& part, std::string_view reason);
		void FinishPart(PortalPart& part, CLodStreamingDomainEvent event);
		void FinishLoadedPart(PortalPart& part);
		// Background tasks, without AuthoringMutex().
		void StartPartRead(const std::shared_ptr<ICLodTaskScope>& scope, std::shared_ptr<PortalPart> part);
		void RegisterReadParts(const CLodTaskContext& context);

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
		std::shared_ptr<org::DynamicBuffer> m_clusterLODAssemblyBoneRemapIndices;
		std::shared_ptr<org::DynamicBuffer> m_clodGroupPageMap;
		std::shared_ptr<org::DynamicBuffer> m_clodAssemblyPlacements; // CLodAssemblyPlacement per assembly transform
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
		CLodGroupRangeIndex m_clodGroupRangeIndex{ 12u };
		CLodGroupRangeIndex m_clodPartIndex{ 3u }; // The same by part number (CLodPartPageHeader::owner), one each.
		mutable std::mutex m_clodStreamingDomainEventsMutex;
		std::vector<org::clod::CLodStreamingDomainEvent> m_clodStreamingDomainEvents;
		std::atomic<uint64_t> m_clodStreamingDomainEventGeneration{0};
		std::atomic<uint32_t> m_clodActiveBranches{ 3u };
		std::function<void(const org::clod::CLodStreamingDomainEvent&)> m_domainEventObserver;
		std::unique_ptr<org::clod::CLodDiskStreamingPipeline> m_clodDiskStreaming;

		// Parts by name. m_authoringMutex:
		std::unordered_map<std::string, std::shared_ptr<PortalPart>> m_portalParts;          // by name and content
		std::unordered_map<std::string, std::shared_ptr<CLodSharedStreamingState>> m_statesByEntry; // of the meshes whose entry and content are known
		std::deque<std::shared_ptr<RootParts>> m_rootsToAttach;
		uint32_t m_loadedParts = 0;
		uint32_t m_failedParts = 0;
		uint64_t m_loadedPartTableBytes = 0;
		// m_partLoadsMutex, which is taken last:
		mutable std::mutex m_partLoadsMutex;
		std::unordered_map<uint32_t, std::shared_ptr<PortalPart>> m_partsByStandIn;
		std::priority_queue<std::pair<uint32_t, uint32_t>> m_partRequests; // priority, stand-in group; one that rose is there again
		std::vector<std::shared_ptr<ReadPart>> m_readParts;
		uint32_t m_partReadsInFlight = 0;
		uint32_t m_partsWaiting = 0;
		bool m_partsRegistering = false;
		bool m_partsUnattached = false; // m_rootsToAttach is not empty
		bool m_partLoadsStopped = false;
		std::shared_ptr<ICLodTaskScope> m_partScope;
		std::function<void(std::span<const CLodAttachedPart>)> m_partsObserver;
		std::function<void()> m_partWake;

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
