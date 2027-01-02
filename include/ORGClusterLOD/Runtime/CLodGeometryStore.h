#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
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
#include <ORGClusterLOD/Runtime/CLodDiagnostics.h>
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
// registered yet gets its number and its root page slot at once, with nothing in it: the coarser geometry in the root stands in, and a request
// for the part's root page is the request for the part. The part is then read and registered in the background under that number, so nothing
// that names it is written again.
//
// Letting go. A mesh ends when the host forgets it (ForgetMesh) and no root's portals open it; a part that is only named ends with the last
// root that names it. Its records go at once, and its number once the streaming system says that nothing can name it any more
// (CLodStreamingDomainEventKind::PartForgotten, SetCLodPartGone): numbers are used again, the longest free first.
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
		AlreadyUploaded,  // uploaded before, which released the CPU hierarchy: CLodMeshAsset::EnsureApplied brings it back, if the asset still has the data
	};

	// Bytes the registration of a set of assets adds to each table (bulk registration reserves them first).
	struct CLodMeshTableBytes {
		size_t meshes = 0;
		size_t meshMetadata = 0;
		size_t rootPages = 0;
		size_t cutGroups = 0;

		void AddMesh(size_t groups);
		size_t Total() const { return meshMetadata + rootPages + cutGroups; }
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
		// The host lets go of the mesh with this CLodMeshAsset::Id, and may register its asset again as a new one. False, and nothing happens,
		// while a template draws it, or when it is not registered. No frame that draws it may be left.
		bool ForgetMesh(uint64_t asset);
		// What there is, for diagnostics and tests.
		struct Counts {
			uint32_t registered = 0;   // meshes
			uint32_t named = 0;        // parts by name, loaded or not
			uint32_t numbersInUse = 0; // not free yet: of what is registered or named, or went a moment ago
			uint32_t numbers = 0;      // there ever were
		};
		Counts GetCounts() const;
		// The asset's CLodMeshMetadata row, for a template row that draws it; none when it is not registered.
		std::optional<uint32_t> PartOf(const CLodMeshAsset* asset) const;

		// Bulk registration's capacity: false (and growth requested) when the tables can't take bytes yet.
		bool CanAllocate(const CLodMeshTableBytes& bytes) const;
		void RequestReserve(const CLodMeshTableBytes& bytes);
		void ReserveCpuShadows(const CLodMeshTableBytes& bytes);
		void RequestTemplateReserve(size_t templateRows);
		// Resolves the cache containers of assets about to be registered, off the registration path. Any thread.
		void PrepareContainers(std::span<const std::shared_ptr<CLodMeshAsset>> assets);

		// Static templates, which live until they are released. The caller holds AuthoringMutex().
		std::vector<CLodTemplateRegistration> CreateStaticTemplates(std::span<const CLodStaticTemplateDesc> descs);
		// Their rows are used again at once: no frame that draws with them may be left. A mesh that nothing else draws may lose its base then.
		void ReleaseStaticTemplates(std::span<const uint32_t> meshTemplateIndices);
		// Whether a frame that draws the template finds geometry everywhere: its mesh's base is in, and so is each part that nothing stands in for.
		// Otherwise it is on its way, for as long as this is asked. A template need not wait for it. The caller holds AuthoringMutex().
		bool IsTemplateReady(uint32_t meshTemplateIndex);
		// Writes a template's whole row again (CLodMeshTemplate, clodMeshMetadataIndex included). Any thread.
		void WriteTemplateRow(uint32_t meshTemplateIndex, const CLodMeshTemplate& row);

		// Dynamic instance templates. The caller holds AuthoringMutex().
		std::unique_ptr<org::BufferView> AddTemplateRow(const CLodMeshTemplate& row);
		void UpdateTemplateRow(std::unique_ptr<org::BufferView>& view, CLodMeshTemplate& row);
		void ReleaseTemplateRow(const org::BufferView* view);
		// The template at meshTemplateIndex draws the asset until UntrackInstance. False when it is not registered: there is nothing to untrack.
		bool TrackInstance(uint32_t meshTemplateIndex, const CLodMeshAsset* asset);
		void UntrackInstance(uint32_t meshTemplateIndex);
		// Of all templates.
		uint64_t GetActiveMeshletCount() const { return m_activeMeshletCount; }

		// Tables, for the host's graph and publication. PublishedTables() is in publication order.
		const std::unordered_map<org::ResourceIdentifier, std::shared_ptr<org::Resource>, org::ResourceIdentifier::Hasher>& Resources() const { return m_resources; }
		std::vector<CLodStoreTable> PublishedTables() const;

		// Streaming events go out through observer (the host's residency publication), in the order they happen.
		void SetDomainEventObserver(std::function<void(const org::clod::CLodStreamingDomainEvent&)> observer);
		// Called with the parts that were registered since the last call, on a background
		// thread and without AuthoringMutex(): the host has to publish the tables. Set before anything is registered.
		void SetPartsObserver(std::function<void(std::span<const CLodAttachedPart>)> observer);
		// Whether a part that a root names holds voxels; none while it is not loaded. The caller holds AuthoringMutex().
		std::optional<bool> PartHasVoxels(const ClusterLODExternalPart& name) const;
		// The background work on parts ends with the store, or here when the host's task runner goes first.
		void StopPartLoads();
		// ICLodGeometryStorage's (Runtime/CLodGeometryStorage.h). Any thread.
		void RequestCLodPart(uint32_t standInPart, uint32_t priority);
		void ServiceCLodParts();
		void SetCLodPartGone(uint32_t part);
		void SetCLodPartBaseIn(uint32_t part, uint32_t activation, bool in);
		CLodPartLoadStats GetCLodPartLoadStats() const;
		void SetDirectStorageEnabled(bool enabled);
		uint64_t DiskStreamingGeneration() const;
		std::shared_ptr<PagePool> GetCLodPagePoolShared() const { return m_clodPagePool; }

		uint32_t GetCLodMaxTraversalDepth() const { return m_clodActiveMaxTraversalDepth.load(std::memory_order_acquire); }
		void GetCLodStreamingDomainSnapshot(org::clod::CLodStreamingDomainSnapshot& outSnapshot) const;
		void DrainCLodStreamingDomainEvents(std::vector<org::clod::CLodStreamingDomainEvent>& outEvents, uint64_t& outGeneration);
		void SetCLodActiveBranches(uint32_t branches) noexcept { m_clodActiveBranches.store(branches, std::memory_order_release); }
		uint32_t GetCLodActiveBranches() const noexcept { return m_clodActiveBranches.load(std::memory_order_acquire); }
		org::clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const;
		// The run of `partGroup` in the part's page `entry`; clusters: the page's CLodPageRun::clusters. False when the part's group
		// has no such run there. Takes no lock that publication holds.
		bool GetCLodRayTracingRun(uint32_t part, uint32_t partGroup, uint32_t entry, uint32_t clusters, org::clod::CLodRayTracingRun& out) const;
		// For diagnostics: whose cluster is in a page.
		std::shared_ptr<const CLodClusterPlaces> ClusterPlaces() const;
		void ProcessCLodDiskStreamingIO();
		// ICLodGeometryStorage's (Runtime/CLodGeometryStorage.h).
		void DrainCompletedCLodPageReads(std::vector<org::clod::CLodPageReadCompletion>& outCompletions);
		void QueueCLodPageReads(std::vector<org::clod::CLodPageReadRequest> requests, std::vector<bool>& accepted);
		void SetCLodRootPageAddress(uint32_t part, uint32_t address);
		void SetCLodPageAddresses(uint32_t part, uint32_t entry, std::span<const uint32_t> addresses);
		bool IsCLodStreamingDirectStorageEnabled() const { return m_clodDiskStreaming->IsDirectStorageEnabled(); }
		bool HasPendingCLodDirectStorageLaunches() const;
		bool HasPendingCLodDirectStorageUploads() const;
		std::pair<std::size_t, std::size_t> GetPendingCLodDirectStorageCounts() const;
		bool LaunchPendingCLodDirectStorageUploads(rhi::Timeline waitTimeline, uint64_t waitValue);
		void InvalidateCLodDiskStreamingPipeline();

		PagePool* GetCLodPagePool() const override { return m_clodPagePool.get(); }
		std::shared_ptr<org::ResourceGroup> GetCLodSlabResourceGroup() const {
			return m_clodPagePool ? m_clodPagePool->GetSlabResourceGroup() : nullptr;
		}
		void SetCLodStreamingUploadFunction(PagePool::UploadFn fn);
		void SetCLodStreamingWakeFunction(std::function<void()> fn);

	private:
		struct CLodSharedStreamingState;

		// A part that portals of other meshes open.
		struct PortalPart {
			std::string key; // in m_portalParts
			ClusterLODExternalPart name;
			// Its number, unless a mesh was there when it was named. The mesh that is registered for it takes it over, so that whoever named it
			// before it was loaded (a root page's references) finds it.
			uint32_t standInPart = UINT32_MAX;
			std::shared_ptr<CLodSharedStreamingState> mesh;  // the registered one, which has the number
			std::shared_ptr<CLodSharedStreamingState> state; // the same, once the roots have it
			uint32_t roots = 0;                              // that name it: it goes with the last one
			std::vector<std::weak_ptr<CLodSharedStreamingState>> waitingRoots;
			bool failed = false;
			bool loaded = false;    // counted in m_loadedParts
			size_t tableBytes = 0;  // and in m_loadedPartTableBytes
			// Under m_partLoadsMutex.
			enum class Stage : uint8_t { Named, Requested, Reading, Done };
			Stage stage = Stage::Named;
			uint32_t priority = 0; // the highest that asked for it
		};
		struct ReadPart;

		// The disk source (org::clod::CLodMeshDiskSource) is the part CLod disk streaming reads.
		struct CLodSharedStreamingState : org::clod::CLodMeshDiskSource {
			uint32_t maxTraversalDepth = 0;
			uint32_t vertexByteSize = 0;
			uint32_t clodMeshMetadataIndex = 0; // the part's number
			uint32_t groupCount = 0;
			CLodMeshMetadata metadata{}; // as in the table
			uint32_t vertexFlags = 0;
			bool skinned = false;
			bool hasVoxels = false;
			uint32_t meshlets = 0; // of all its groups
			// Who uses it. Its pages can be asked for while anything does.
			uint32_t templates = 0;  // that draw the mesh itself
			uint32_t portalUses = 0; // templates of the roots whose portals open it
			bool IsActive() const { return templates + portalUses != 0u; }
			// Not for a mesh that is only reached through portals: it is loaded for the groups they open from. But what a template brought in stays
			// until nothing uses the mesh: a view may see it through a portal that has no stand-in.
			bool keepsBase = false;
			// Who names it. It is registered as long as someone does.
			bool hasHostMesh = false;
			uint32_t namedParts = 0;  // PortalPart::mesh
			uint32_t openingRoots = 0; // whose portalParts have it
			bool opensParts = false;
			std::vector<std::shared_ptr<PortalPart>> namedByPortals; // each part once
			std::vector<std::shared_ptr<PortalPart>> withoutStandIn; // those that the view sees a hole for until they are in
			uint32_t activation = 0;         // CLodStreamedPart
			std::atomic<uint32_t> baseInOf{ 0u }; // the activation whose base is in, or 0. From the streaming system's thread
			bool IsBaseIn() const { return activation != 0u && baseInOf.load(std::memory_order_acquire) == activation; }
			// The other meshes its portals open. They are only reached through what draws this one, which keeps them active, so that they
			// can stream. Each once.
			std::vector<std::shared_ptr<CLodSharedStreamingState>> portalParts;

			// Copies of hierarchy data needed at streaming-apply time.
			// (The asset releases its CPU copies after setup via ReleaseHierarchyCpuData.)
			std::vector<ClusterLODGroup> groups;
			std::vector<ClusterLODGroupSegment> segments;

			// CLodStreamedPart::earlyPages
			std::vector<CLodStreamedPart::EarlyPage> earlyPages;

			std::shared_ptr<const std::vector<CLodPartReference>> references; // CLodStreamedPart
		};

		struct PreparedCLodContainer {
			std::weak_ptr<CLodMeshAsset> asset;
			std::wstring resolvedPath;
			std::shared_ptr<const CLodCache::MappedContainerLease> lease;
			uint32_t pageCount = 0;
		};

		std::shared_ptr<CLodSharedStreamingState> FindSharedState(const CLodMeshAsset* asset) const;
		// A row in both tables, which are taken together so that a part has the same in both; the root page's word is 0. None when a table has
		// to grow first, or is full.
		std::optional<uint32_t> TakePartNumber();
		void ReleasePartNumber(uint32_t part, std::shared_ptr<const CLodPartPages> pages);
		void WritePartRow(uint32_t part, const CLodMeshMetadata& row);
		// Stores the part's CLod::CutGroups and says where in the row. They go with the part's number.
		void WriteCutGroups(uint32_t part, const CLodPartView& tables, bool opensParts, CLodMeshMetadata& row);
		void CollectGoneParts() const;
		static uint32_t RootPageSlot(uint32_t part) { return part + 1u; } // CLodMeshMetadata::rootPageSlot
		// Its end, if nobody names it any more.
		void UnregisterUnused(const std::shared_ptr<CLodSharedStreamingState>& mesh);
		// One more, or one fewer, template that draws the mesh: at meshTemplateIndex.
		void AddTemplate(uint32_t meshTemplateIndex, const std::shared_ptr<CLodSharedStreamingState>& mesh);
		void RemoveTemplate(uint32_t meshTemplateIndex);
		// Tells the streaming system what the mesh's uses are now, if that is something else for it.
		void PublishUses(const std::shared_ptr<CLodSharedStreamingState>& mesh, bool wasActive, bool keptBase);
		void PublishMaxTraversalDepth();

		// Parts by name (CLodGeometryStoreParts.cpp). All of these with AuthoringMutex() held, unless they say otherwise.
		// Finds or names the parts that the root's portals open, and what the portals into its embedded meshes need. False when a part the
		// host gave is not registered. UnlinkPortalParts undoes it, also then: parts that nothing else names go.
		bool LinkPortalParts(const CLodMeshRegistration& registration, const std::shared_ptr<CLodSharedStreamingState>& root);
		void UnlinkPortalParts(const std::shared_ptr<CLodSharedStreamingState>& root);
		std::shared_ptr<PortalPart> FindOrNamePart(const ClusterLODExternalPart& name);
		void DropNamedPart(const std::shared_ptr<PortalPart>& part);
		// Gives a part to the roots that waited for it, which keep it active.
		void PartRegistered(PortalPart& part);
		CLodStreamedPart StreamedPart(const CLodSharedStreamingState& state) const;
		static std::shared_ptr<const CLodPartPages> StreamedPages(const CLodSharedStreamingState& state); // null when nothing of it streams
		// A registration without a host's mesh, for one of the same entry. False when there is none, or it differs.
		bool AdoptLoadedPart(const CLodMeshRegistration& registration);
		// named: the part by name that the mesh is, whose number it takes unless another mesh has it already. Null when it is refused.
		std::shared_ptr<CLodSharedStreamingState> RegisterMeshAs(const CLodMeshRegistration& registration, PortalPart* named);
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
		std::shared_ptr<org::DynamicBuffer> m_clodRootPages;
		std::shared_ptr<org::DynamicBuffer> m_clodCutGroups;
		mutable std::unordered_map<uint32_t, std::pair<size_t, size_t>> m_cutGroupRanges; // by part: offset and bytes
		uint64_t m_activeMeshletCount = 0;

		std::mutex m_preparedCLodContainersMutex;
		std::unordered_map<const CLodMeshAsset*, PreparedCLodContainer> m_preparedCLodContainers;

		std::unordered_map<uint32_t, std::shared_ptr<CLodSharedStreamingState>> m_meshOfTemplate; // by template row
		std::map<uint32_t, uint32_t> m_templatesByDepth; // how many templates draw meshes of each traversal depth
		// The host's meshes, by CLodMeshAsset::Id: an entry stays when its asset is freed, and a new asset may get the freed one's address.
		std::unordered_map<uint64_t, std::shared_ptr<CLodSharedStreamingState>> m_registeredMeshes;
		std::unordered_map<uint32_t, std::shared_ptr<CLodSharedStreamingState>> m_parts; // all that are registered, by number
		uint32_t m_partNumbers = 0;                          // that there ever were
		mutable std::deque<uint32_t> m_freePartNumbers;
		mutable std::mutex m_gonePartsMutex;                 // taken last
		mutable std::vector<uint32_t> m_goneParts;           // by the streaming system, not in m_freePartNumbers yet
		// Serializes the mutable authoring registry. Render consumers never acquire
		// this lock; they consume immutable geometry-buffer versions from a frame snapshot.
		mutable std::recursive_mutex m_authoringMutex;
		// By part number. Set under m_authoringMutex, and cleared when the streaming system is done with the part, which is after its
		// registration ended: reads that are under way still find it. Read from any thread without a lock.
		std::vector<std::atomic<std::shared_ptr<CLodSharedStreamingState>>> m_partStates{ kMaxCLodParts };
		class PageOwners;
		std::shared_ptr<PageOwners> m_pageOwners;
		mutable std::mutex m_clodStreamingDomainEventsMutex;
		std::vector<org::clod::CLodStreamingDomainEvent> m_clodStreamingDomainEvents;
		std::atomic<uint64_t> m_clodStreamingDomainEventGeneration{0};
		std::atomic<uint32_t> m_clodActiveBranches{ 3u };
		std::function<void(const org::clod::CLodStreamingDomainEvent&)> m_domainEventObserver;
		std::unique_ptr<org::clod::CLodDiskStreamingPipeline> m_clodDiskStreaming;

		// Parts by name. m_authoringMutex:
		std::unordered_map<std::string, std::shared_ptr<PortalPart>> m_portalParts;          // by name and content
		std::unordered_map<std::string, std::shared_ptr<CLodSharedStreamingState>> m_statesByEntry; // of the meshes whose entry and content are known
		uint32_t m_loadedParts = 0;
		uint32_t m_failedParts = 0;
		uint64_t m_loadedPartTableBytes = 0;
		// m_partLoadsMutex, which is taken last:
		mutable std::mutex m_partLoadsMutex;
		std::unordered_map<uint32_t, std::shared_ptr<PortalPart>> m_partsByStandIn; // by standInPart
		std::priority_queue<std::pair<uint32_t, uint32_t>> m_partRequests; // priority, stand-in part; one that rose is there again
		std::vector<std::shared_ptr<ReadPart>> m_readParts;
		uint32_t m_partReadsInFlight = 0;
		uint32_t m_partsWaiting = 0;
		bool m_partsRegistering = false;
		bool m_partLoadsStopped = false;
		std::shared_ptr<ICLodTaskScope> m_partScope;
		std::function<void(std::span<const CLodAttachedPart>)> m_partsObserver;
		std::function<void()> m_partWake;

		std::atomic<uint32_t> m_clodActiveMaxTraversalDepth{0};

		PagePool::UploadFn m_clodStreamingUploadFn;

		// org::clod::ICLodDiskStreamingStorage (GetCLodPagePool is the public one above).
		std::shared_ptr<CLodMeshDiskSource> FindCLodDiskSource(uint32_t part) override;
		std::shared_ptr<CLodSharedStreamingState> FindPart(uint32_t part) const;
		// With the streaming upload, in its order; every copy of the table keeps it.
		void UploadInPlace(const std::shared_ptr<org::DynamicBuffer>& table, const void* data, size_t bytes, size_t offset);

		void PublishCLodStreamingDomainEvent(org::clod::CLodStreamingDomainEvent event);
		void PublishCLodStreamingDomainEventForSharedState(org::clod::CLodStreamingDomainEventKind kind, const std::shared_ptr<CLodSharedStreamingState>& sharedState);

		// Page pool for CLod streaming
		std::shared_ptr<PagePool> m_clodPagePool;
	};

} // namespace org::clod
