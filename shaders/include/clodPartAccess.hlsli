#ifndef CLOD_PART_ACCESS_HLSLI
#define CLOD_PART_ACCESS_HLSLI

// The one way shaders read a part (docs/glossary.md): its record, nodes, portals, transforms, bone lists, groups, runs, and where
// its pages are. No other shader names the tables below (CLodPartAccessAudit), so that these reads can move from the tables into
// the part's pages without touching their callers (BasicRenderer docs/clod-unified-parts-plan.md, stages 5 to 7).
//
// Call the function that says how the caller reached the data, even where two do the same today. In the page format they differ:
//   CLodLoadNodeGroup      a node's own group: in the node and its page
//   CLodLoadRefinedGroup   the group a cluster refines into: in the links of the cluster's page
//   CLodLoadClusterGroup   the group a visible cluster is in: in the header of the cluster's page
//   CLodLoadGroup          a group by its index alone: for what keeps state by group index (streaming, the CLAS cache)
//
// Reads that a caller must bound against a table's size have a CLodTry form, false outside it.

#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"

// ---- Part records

CLodMeshMetadata CLodLoadMeshMetadata(uint partIndex)
{
    StructuredBuffer<CLodMeshMetadata> metadata = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::MeshMetadata)];
    return metadata[partIndex];
}

// The node traversal starts from when it is forced to one level (level < metadata.lodLevelCount).
uint CLodLoadLevelTopNode(CLodMeshMetadata metadata, uint level)
{
    StructuredBuffer<CLodHierarchyLevelInfo> levelInfos = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::LevelInfos)];
    return levelInfos[metadata.lodLevelInfoBase + level].topNode;
}

// ---- Nodes. A node's name is what traversal records carry (metadata.topNode, a portal's targetNode, CLodNodeChild).

ClusterLODNode CLodLoadNode(uint node)
{
    StructuredBuffer<ClusterLODNode> nodes = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::Nodes)];
    return nodes[node];
}

// The name of an internal node's child, below its child count.
uint CLodNodeChild(ClusterLODNode node, uint child)
{
    return node.range.indexOrOffset + child;
}

// A node's place in its part's bone lists; false when it has none.
bool CLodTryLoadNodeSkinningInfo(CLodMeshMetadata metadata, uint partNode, out ClusterLODNodeSkinningInfo info)
{
    info = (ClusterLODNodeSkinningInfo)0;
    if (partNode >= metadata.nodeSkinningInfoCount || metadata.nodeSkinningInfoCount == 0u)
    {
        return false;
    }
    StructuredBuffer<ClusterLODNodeSkinningInfo> infos = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::NodeSkinningInfos)];
    uint count = 0u;
    uint stride = 0u;
    infos.GetDimensions(count, stride);
    if (metadata.nodeSkinningInfoBase > count || partNode >= count - metadata.nodeSkinningInfoBase)
    {
        return false;
    }
    info = infos[metadata.nodeSkinningInfoBase + partNode];
    return true;
}

// Where a node's bone list starts, for CLodLoadNodeBone; false when the list is not all there.
bool CLodTryFindNodeBones(CLodMeshMetadata metadata, ClusterLODNodeSkinningInfo info, uint boneCount, out uint firstBone)
{
    StructuredBuffer<uint> bones = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::NodeBoneIndices)];
    uint count = 0u;
    uint stride = 0u;
    bones.GetDimensions(count, stride);
    firstBone = metadata.nodeBoneIndexBase + info.boneListOffset;
    return firstBone >= metadata.nodeBoneIndexBase && firstBone <= count && boneCount <= count - firstBone;
}

uint CLodLoadNodeBone(uint bone)
{
    StructuredBuffer<uint> bones = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::NodeBoneIndices)];
    return bones[bone];
}

// ---- Portals and part instances

// The portal a portal node opens; false when it is not one of the part's.
bool CLodTryLoadPortal(CLodMeshMetadata metadata, ClusterLODNode node, out ClusterLODAssemblyInstance portal)
{
    portal = (ClusterLODAssemblyInstance)0;
    if (node.range.indexOrOffset - metadata.assemblyInstanceBase >= metadata.assemblyInstanceCount)
    {
        return false;
    }
    StructuredBuffer<ClusterLODAssemblyInstance> portals = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::AssemblyInstances)];
    portal = portals[node.range.indexOrOffset];
    return true;
}

// An instance has two kinds of name. The table's index, and what the walk over pages makes (CLodInstanceName): bit 31, then the
// record's 64-byte block in its page above the page's address. The sentinel has bit 31 too, so callers test for it first.
static const uint CLOD_INSTANCE_NAME_IN_PAGE = 0x80000000u;

uint CLodInstanceName(uint pageAddress, uint instancesOffset, uint instance)
{
    return CLOD_INSTANCE_NAME_IN_PAGE | ((((instancesOffset * CLOD_PAGE_SECTION_UNIT) >> 6u) + instance) << CLOD_PAGE_ADDRESS_BITS) |
        (pageAddress & CLOD_PAGE_ADDRESS_MASK);
}

uint CLodInstanceByteOffset(uint instanceName)
{
    return CLodPageByteOffset(instanceName) + (((instanceName >> CLOD_PAGE_ADDRESS_BITS) & 0x3FFu) << 6u);
}

ClusterLODAssemblyTransform CLodLoadAssemblyTransform(uint assemblyTransformIndex)
{
    if ((assemblyTransformIndex & CLOD_INSTANCE_NAME_IN_PAGE) != 0u)
    {
        ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(assemblyTransformIndex))];
        const uint address = CLodInstanceByteOffset(assemblyTransformIndex);
        ClusterLODAssemblyTransform transform;
        transform.row0 = asfloat(slab.Load4(address + CLOD_PART_INSTANCE_RECORD_ROW0_BYTE_OFFSET));
        transform.row1 = asfloat(slab.Load4(address + CLOD_PART_INSTANCE_RECORD_ROW1_BYTE_OFFSET));
        transform.row2 = asfloat(slab.Load4(address + CLOD_PART_INSTANCE_RECORD_ROW2_BYTE_OFFSET));
        return transform;
    }
    StructuredBuffer<ClusterLODAssemblyTransform> transforms = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::AssemblyTransforms)];
    return transforms[assemblyTransformIndex];
}

// What a transform's placement gives its part; zeros for no transform.
CLodAssemblyPlacement CLodLoadAssemblyPlacement(uint assemblyTransformIndex)
{
    if (assemblyTransformIndex == CLOD_ASSEMBLY_TRANSFORM_SENTINEL)
    {
        return (CLodAssemblyPlacement)0;
    }
    if ((assemblyTransformIndex & CLOD_INSTANCE_NAME_IN_PAGE) != 0u)
    {
        ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(assemblyTransformIndex))];
        const uint3 words = slab.Load3(CLodInstanceByteOffset(assemblyTransformIndex) + CLOD_PART_INSTANCE_RECORD_MATERIAL_BASE_BYTE_OFFSET);
        CLodAssemblyPlacement placement = (CLodAssemblyPlacement)0;
        placement.materialBase = words.x;
        placement.boneRemapCount = words.z & 0xFFFFu;
        if (placement.boneRemapCount != 0u)
        {
            const uint page = CLodPageByteOffset(assemblyTransformIndex);
            const uint section = slab.Load(page + CLOD_PART_PAGE_HEADER_OFFSET + CLOD_PART_PAGE_HEADER_BONE_REMAPS_OFFSET_BYTE_OFFSET) & 0xFFFFu;
            // For CLodLoadAssemblyBoneRemapIndex: the pool's buffer, and the first index's place there in words.
            placement.boneRemapBase = CLOD_INSTANCE_NAME_IN_PAGE | (CLodPageBufferIndex(assemblyTransformIndex) << 29u) |
                (((page + section * CLOD_PAGE_SECTION_UNIT) >> 2u) + words.y);
        }
        return placement;
    }
    StructuredBuffer<CLodAssemblyPlacement> placements = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::AssemblyPlacements)];
    return placements[assemblyTransformIndex];
}

// The draw's joint for a part's joint, by index from the placement's boneRemapBase.
uint CLodLoadAssemblyBoneRemapIndex(uint remapIndex)
{
    if ((remapIndex & CLOD_INSTANCE_NAME_IN_PAGE) != 0u)
    {
        ConstantBuffer<ClodFrameConstants> frame = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::Frame)];
        ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(frame.pagePoolDescriptorBase + ((remapIndex >> 29u) & 3u))];
        return slab.Load((remapIndex & 0x1FFFFFFFu) << 2u);
    }
    StructuredBuffer<uint> remapIndices = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::AssemblyBoneRemapIndices)];
    return remapIndices[remapIndex];
}

uint CLodAssemblyBoneRemapIndexCount()
{
    StructuredBuffer<uint> remapIndices = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::AssemblyBoneRemapIndices)];
    uint count = 0u;
    uint stride = 0u;
    remapIndices.GetDimensions(count, stride);
    return count;
}

// ---- Groups

CLodGpuGroup CLodLoadGroup(uint groupIndex)
{
    StructuredBuffer<CLodGpuGroup> groups = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::Groups)];
    return groups[groupIndex];
}

// The group of a leaf's clusters, or the group a portal node is a member of.
CLodGpuGroup CLodLoadNodeGroup(ClusterLODNode node)
{
    return CLodLoadGroup(node.range.ownerGroupId);
}

// The index of a cluster's refined group (its descriptor's, below groupsBase's part).
uint CLodRefinedGroupIndex(uint groupsBase, uint refinedGroup)
{
    return groupsBase + refinedGroup;
}

CLodGpuGroup CLodLoadRefinedGroup(uint groupsBase, uint refinedGroup)
{
    return CLodLoadGroup(CLodRefinedGroupIndex(groupsBase, refinedGroup));
}

// clusterGroupIndex: CLodVisibleClusterGroupID, or a cluster run record's group.
CLodGpuGroup CLodLoadClusterGroup(uint clusterGroupIndex)
{
    return CLodLoadGroup(clusterGroupIndex);
}

// The record of the part a visible cluster is in, which a portal may have reached: not always its draw's.
CLodMeshMetadata CLodLoadClusterPart(uint clusterGroupIndex)
{
    return CLodLoadMeshMetadata(CLodLoadClusterGroup(clusterGroupIndex).partIndex);
}

// The groups streaming tracks: any other index is a stale or invalid one.
uint CLodStreamedGroupCount()
{
    StructuredBuffer<CLodStreamingRuntimeState> runtimeState = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingRuntimeState)];
    return runtimeState[0].activeGroupScanCount;
}

// Raised by streaming when the use report has to start over (CLodUseReport.h).
uint CLodUseReportRestart()
{
    StructuredBuffer<CLodStreamingRuntimeState> runtimeState = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingRuntimeState)];
    return runtimeState[0].useRestart;
}

// Whether a group's pages are in, and its coarser group is resident (CLodStreamingSystem). Not for link groups, which have no
// pages: what they stand for is in when all their targets are (CLodLoadLinkTarget).
bool CLodGroupIsResident(uint groupIndex)
{
    if (groupIndex >= CLodStreamedGroupCount())
    {
        return false;
    }
    ByteAddressBuffer nonResidentBits = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingNonResidentBits)];
    return (nonResidentBits.Load((groupIndex >> 5u) * 4u) & (1u << (groupIndex & 31u))) == 0u;
}

// The groups that must be in for a link group's portals to open (CLOD_GROUP_FLAG_HAS_PORTALS), by number up to the one
// CLodLinkTargetIsLast says is the last. A view needs those of its branch (CLodLinkTargetBranches).
uint CLodLoadLinkTarget(CLodGpuGroup link, uint target)
{
    StructuredBuffer<uint> targets = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::LinkTargets)];
    return targets[link.firstSegment + target];
}

uint CLodLinkTargetGroup(uint linkTarget)
{
    return linkTarget & 0xffffffu; // CLodLinkTargetGroupMask
}

uint CLodLinkTargetBranches(uint linkTarget)
{
    return (linkTarget >> 24u) & 3u; // CLodLinkTargetBranchShift: bit 0 triangle, bit 1 voxel
}

bool CLodLinkTargetIsLast(uint linkTarget)
{
    return (linkTarget >> 31u) != 0u;
}

// ---- Runs (segments): a group's clusters within one page

ClusterLODGroupSegment CLodLoadSegment(uint segmentIndex)
{
    StructuredBuffer<ClusterLODGroupSegment> segments = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::Segments)];
    return segments[segmentIndex];
}

// A triangle leaf's segments after its first (CLOD_LEAF_MORE_SEGMENTS_SHIFT): they follow it, in the table and in the page.
uint CLodLeafMoreSegments(ClusterLODNode node)
{
    return node.range.countMinusOne >> 24u;
}

// What a leaf's first segment refines into, or -1.
int CLodLeafRefinedGroup(ClusterLODNode node)
{
    return int(node.range.countMinusOne & 0xffffffu) - 1; // CLOD_LEAF_REFINED_GROUP_MASK
}

// The run a triangle leaf draws: its segments as one, with the first one's refined group.
ClusterLODGroupSegment CLodLoadNodeSegment(ClusterLODNode node)
{
    ClusterLODGroupSegment run = CLodLoadSegment(node.range.indexOrOffset);
    const uint more = CLodLeafMoreSegments(node);
    if (more != 0u)
    {
        const ClusterLODGroupSegment last = CLodLoadSegment(node.range.indexOrOffset + more);
        // Segments that don't belong together would wrap to billions of clusters, and culling loops over them. An index has 16 bits.
        const uint end = last.firstMeshletInPage + last.meshletCount;
        run.meshletCount = end > run.firstMeshletInPage ? min(end - run.firstMeshletInPage, 0xFFFFu) : 0u;
    }
    return run;
}

// A group's run, by its number below group.segmentCount.
ClusterLODGroupSegment CLodLoadGroupSegment(CLodGpuGroup group, uint segment)
{
    return CLodLoadSegment(group.firstSegment + segment);
}

// ---- Pages

// The entry of a group's first page in its part: 0 too for a group without pages.
uint CLodGroupEntry(CLodGpuGroup group)
{
    return group.entryAndDepth & 0xFFFFu;
}

// The name streaming knows a page by: its part, and its entry there (CLodPackEntryName).
uint CLodPageName(uint partIndex, uint entry)
{
    return entry | (partIndex << 15u);
}

uint CLodPageNamePart(uint name)
{
    return name >> 15u;
}

uint CLodPageNameEntry(uint name)
{
    return name & 0x7FFFu;
}

// Where a part's page is, by its entry: from the part's root page, whose directory says where the others are. CLOD_PAGE_NONE when it is not in.
uint CLodFindPage(uint partIndex, uint entry)
{
    StructuredBuffer<CLodMeshMetadata> parts = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::MeshMetadata)];
    uint count = 0u;
    uint stride = 0u;
    parts.GetDimensions(count, stride);
    if (partIndex >= count)
    {
        return CLOD_PAGE_NONE;
    }
    StructuredBuffer<uint> rootPages = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::RootPages)];
    uint rows = 0u;
    rootPages.GetDimensions(rows, stride);
    const uint slot = parts[partIndex].rootPageSlot;
    if (slot == 0u || slot > rows)
    {
        return CLOD_PAGE_NONE;
    }
    const uint root = rootPages[slot - 1u] & CLOD_PAGE_ADDRESS_MASK;
    if (root == CLOD_PAGE_NONE)
    {
        return CLOD_PAGE_NONE;
    }
    const CLodPagePlace place = CLodPagePlaceOf(root);
    const CLodPartPageHeader header = CLodLoadPartPageHeader(place.slabDescriptorIndex, place.slabByteOffset);
    // Another page: the row is of a table from before the root page went, or of the part that had it before.
    if (header.owner != partIndex || header.entry != 0u || entry >= header.directoryEntries)
    {
        return CLOD_PAGE_NONE;
    }
    if (entry == 0u)
    {
        return root;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(place.slabDescriptorIndex)];
    const uint word = slab.Load(place.slabByteOffset + header.directoryOffset * CLOD_PAGE_SECTION_UNIT + entry * 4u);
    return word == CLOD_DIRECTORY_UNLOADABLE ? CLOD_PAGE_NONE : word & CLOD_PAGE_ADDRESS_MASK;
}

// Where a page is. Runs and groups name page map entries globally (pageIndex, pageMapBase).
GroupPageMapEntry CLodLoadPageMapEntry(uint pageMapIndex)
{
    StructuredBuffer<GroupPageMapEntry> pageMap = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::GroupPageMap)];
    return pageMap[pageMapIndex];
}

// Whether streaming gave up loading a group that is not resident and has pages: nothing more of it will arrive.
bool CLodGroupIsUnloadable(CLodGpuGroup group)
{
    if (group.pageCount == 0u) return false;
    const GroupPageMapEntry entry = CLodLoadPageMapEntry(group.pageMapBase);
    return entry.pageAddress == CLOD_PAGE_NONE && entry.state == CLOD_PAGE_MAP_UNLOADABLE;
}

// The page of a voxel group's run; false when the run or its page is not a voxel one.
bool CLodTryLoadVoxelPageForSegment(
    CLodGpuGroup group,
    ClusterLODGroupSegment segment,
    out uint pageAddress,
    out CLodVoxelPageHeader pageHeader)
{
    pageAddress = CLOD_PAGE_NONE;
    pageHeader = (CLodVoxelPageHeader)0;
    if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u ||
        group.pageCount == 0u ||
        segment.meshletCount == 0u ||
        segment.pageIndex < group.pageMapBase ||
        segment.pageIndex >= group.pageMapBase + group.pageCount)
    {
        return false;
    }

    pageAddress = CLodLoadPageMapEntry(segment.pageIndex).pageAddress;
    if (pageAddress == CLOD_PAGE_NONE)
    {
        return false;
    }
    pageHeader = CLodLoadVoxelPageHeader(CLodPageDescriptorIndex(pageAddress), CLodPageByteOffset(pageAddress));
    if (pageHeader.formatAndKind != CLOD_VOXEL_PAGE_MAGIC)
    {
        return false;
    }

    return segment.firstMeshletInPage + segment.meshletCount <= pageHeader.clusterCount;
}

#endif // CLOD_PART_ACCESS_HLSLI
