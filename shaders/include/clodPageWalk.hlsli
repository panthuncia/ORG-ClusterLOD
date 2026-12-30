#ifndef CLOD_PAGE_WALK_HLSLI
#define CLOD_PAGE_WALK_HLSLI

// The walk's decisions over pages (CLOD_PAGE_WALK): which leaves, portals and clusters a view draws, from the nodes, links and portals
// of the pages alone, and what to ask streaming for.
//
// One rule everywhere: clusters hide, and what they refine into draws, when their link is wanted and all its targets are in. Both sides
// read the same link, so nothing is drawn twice or missing while pages stream. A link's bounds and errors are bit for bit those of the
// leaves behind it.
//
// Rays draw only what a CLAS can be built of. For them clusters hide only behind a link all of whose targets are such.

#include "CLodShaders/include/clodTraversal.hlsli"
#include "CLodShaders/include/clodPartPages.hlsli"

// What a record of the walk carries above a node's name or a page's address. A view for raster and rays has them apart where one of the
// two has no use for what is below: the other goes on alone.
static const uint CLOD_WALK_BOUNDS_TESTED = 1u << 29u; // the node's parent tested its bounds
static const uint CLOD_WALK_RASTER_DONE = 1u << 30u;   // rays only
static const uint CLOD_WALK_RAYS_DONE = 1u << 31u;     // raster only
static const uint CLOD_WALK_NODE_MASK = CLOD_WALK_BOUNDS_TESTED - 1u;

#if CLOD_VIEW_BRANCH_VOXEL
static const uint CLOD_WALK_BRANCH = 2u; // of CLodPageNodeBranches
static const uint CLOD_WALK_TOP_FLAG = CLOD_PAGE_NODE_FLAG_TOP_VOXEL;
#else
static const uint CLOD_WALK_BRANCH = 1u;
static const uint CLOD_WALK_TOP_FLAG = CLOD_PAGE_NODE_FLAG_TOP_TRIANGLE;
#endif

// Whose detail is asked about, and from where.
struct CLodWalkView
{
    row_major matrix model;
    float scale; // the model's largest
    ClodCullingCamera lodCam;
    uint drawRecordIndex;
    uint viewId;
};

// A page of the walk and what its links are read with.
struct CLodWalkPage
{
    uint address;
    uint owner;       // its part's number
    uint linksOffset;
    uint directory;   // its part's (CLodDirectoryName)
};

CLodWalkPage CLodWalkPageOf(uint address, CLodPartPageHeader header, uint directory)
{
    CLodWalkPage page;
    page.address = address & CLOD_PAGE_ADDRESS_MASK;
    page.owner = header.owner;
    page.linksOffset = header.linksOffset;
    page.directory = directory;
    return page;
}

// Whether the record is walked for rays.
bool CLodWalkForRays()
{
#if CLOD_RT_VIEW
    return true;
#elif CLOD_UNIFIED_RT
    return g_clodUnifiedRt;
#else
    return false;
#endif
}

float CLodWalkErrorOverDistance(float3 worldCenter, float worldRadius, float quadric, float measured, float appearance, CLodWalkView view)
{
    return ProjectedGeometricError(worldCenter, worldRadius, CLodSelectionError(quadric, measured, appearance, view.lodCam), view.scale,
        view.lodCam.viewZ, view.lodCam.zNear, view.lodCam.isOrtho != 0u);
}

// The page counts as used in this frame (clodUsedPages.hlsl).
void CLodMarkPageUsed(uint address)
{
#if !CLOD_RT_VIEW || CLOD_RT_VIEW_STREAMS
    if (!g_clodMayStream)
    {
        return;
    }
    RWStructuredBuffer<uint> used = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingTouchedGroupsBits)];
    const uint word = CLOD_USED_PAGE_BITS_FIRST_WORD + ((address & CLOD_PAGE_ADDRESS_MASK) >> 5u);
    const uint bit = 1u << (address & 31u);
    if ((used[word] & bit) == 0u)
    {
        InterlockedOr(used[word], bit);
    }
#endif
}

// Asks for a page of a part. Entry 0 asks for the part itself, which may not be there at all.
void CLodAskForEntry(uint part, uint entry, CLodWalkView view, float priority)
{
    WGTelemetryAdd(WG_COUNTER_STREAM_REQUEST_ATTEMPTS, 1u);
    if (CLodMayRequestGroups())
    {
        CLodRequestPageLoad(CLodPageName(part, entry), view.drawRecordIndex, view.viewId, priority);
    }
}

// A part whose draw is wanted and that is not there at all.
void CLodAskForPart(uint part, CLodMeshMetadata metadata, uint drawRecordIndex, uint viewId)
{
    WGTelemetryAdd(WG_COUNTER_STREAM_REQUEST_ATTEMPTS, 1u);
    if (CLodMayRequestGroups())
    {
        CLodRequestPageLoad(CLodPageName(part, 0u), drawRecordIndex, viewId, 1.0e20f);
    }
    if (!CLodPartIsUnloadable(metadata.rootPageSlot))
    {
        CLodNoteVirtualShadowWorkDropped(1u);
    }
}

// What is missing where something can't be drawn, for the shadow pages that are drawn without it.
struct CLodWalkMissing
{
    uint page;       // CLodPageName
    bool unloadable; // it will never come
};

// Whether an entry of a part is in, asking for it if it isn't.
bool CLodEntryUsable(uint directory, uint part, uint entry, CLodWalkView view, float priority, bool noteUse, inout CLodWalkMissing missing)
{
    const uint word = CLodDirectoryWord(directory, entry);
    if ((word & CLOD_PAGE_ADDRESS_MASK) != CLOD_PAGE_NONE)
    {
        WGTelemetryAdd(WG_COUNTER_STREAM_RESIDENT_HITS, 1u);
        if (noteUse)
        {
            CLodMarkPageUsed(word);
        }
        return true;
    }
    missing.page = CLodPageName(part, entry);
    missing.unloadable = word == CLOD_DIRECTORY_UNLOADABLE;
    CLodAskForEntry(part, entry, view, priority);
    return false;
}

// A link's name taken apart, for the view's branch: record from 0, and targets.
struct CLodWalkLink
{
    uint record;
    uint targets;
    bool allTriangles;
};

CLodWalkLink CLodWalkLinkOf(uint name)
{
    const CLodLinkName parts = { name };
    CLodWalkLink link;
    link.targets = CLodLinkNameMoreTargets(parts) + 1u;
    link.record = CLodLinkNameIndex(parts) - 1u;
#if CLOD_VIEW_BRANCH_VOXEL
    if (CLodLinkNameHasVoxelLink(parts) != 0u)
    {
        link.record += 1u + (link.targets + 6u) / 8u; // behind the other branch's further targets, eight a record
    }
#endif
    link.allTriangles = CLodLinkNameAllTriangles(parts) != 0u;
    return link;
}

// Whether every page that a link needs is in, asking for those that aren't.
bool CLodLinkUsable(CLodWalkPage page, CLodWalkLink link, CLodWalkView view, float priority, bool noteUse, inout CLodWalkMissing missing)
{
    bool usable = true;
    [loop]
    for (uint target = 0u; target < CLOD_LINK_MAX_TARGETS; ++target)
    {
        if (target >= link.targets)
        {
            break;
        }
        const uint word = CLodLoadLinkTargetWord(page.address, page.linksOffset, link.record, target);
        const uint reference = CLodLinkWordPart(word);
        uint part = page.owner;
        uint directory = page.directory;
        if (reference != 0u)
        {
            const CLodPartReference row = CLodLoadPartReference(page.directory, reference);
            part = row.part;
            directory = CLodEnterPart(row.part, row.rootSlot);
            if (directory == CLOD_DIRECTORY_NONE)
            {
                // Its base comes first, whichever page is wanted.
                missing.page = CLodPageName(part, 0u);
                missing.unloadable = CLodPartIsUnloadable(row.rootSlot);
                CLodAskForEntry(part, 0u, view, priority);
                if (CLodLinkWordEntry(word) != 0u)
                {
                    CLodAskForEntry(part, CLodLinkWordEntry(word), view, priority);
                }
                usable = false;
                continue;
            }
        }
        if (!CLodEntryUsable(directory, part, CLodLinkWordEntry(word), view, priority, noteUse, missing))
        {
            usable = false;
        }
    }
    return usable;
}

// Whether what clusters refine into takes their place. redrawCenter and redrawRadius: what the shadow pages drawn without it cover; a
// negative radius for the link's own bounds.
bool CLodWalkLinkHides(CLodWalkPage page, uint name, CLodWalkView view, float3 redrawCenter, float redrawRadius)
{
    if (name == 0u)
    {
        return false;
    }
    const CLodWalkLink link = CLodWalkLinkOf(name);
    if (CLodWalkForRays() && !link.allTriangles)
    {
        return false;
    }
    const CLodLink record = CLodLoadLink(page.address, page.linksOffset, link.record);
    const float3 center = mul(float4(record.sphere.xyz, 1.0f), view.model).xyz;
    const float radius = record.sphere.w * view.scale;
    const float errorOverDistance =
        CLodWalkErrorOverDistance(center, radius, record.quadricError, record.measuredError, record.appearanceError, view);
    if (errorOverDistance <= view.lodCam.errorOverDistanceThreshold)
    {
        return false;
    }
    CLodWalkMissing missing = (CLodWalkMissing)0;
    if (CLodLinkUsable(page, link, view, errorOverDistance, false, missing))
    {
        return true;
    }
    const bool ownBounds = redrawRadius < 0.0f;
    CLodRecordShadowRedrawForPage(missing.page, center, radius, errorOverDistance, ownBounds ? center : redrawCenter,
        ownBounds ? radius : redrawRadius, view.lodCam, view.drawRecordIndex, view.viewId);
    return false;
}

// A leaf's or portal's group has nothing coarser that is drawn where it is missing.
bool CLodWalkNothingStandsIn(CLodPageNode node)
{
    return (CLodPageNodeFlags(node) & (CLOD_WALK_TOP_FLAG | CLOD_PAGE_NODE_FLAG_NO_STAND_IN)) != 0u;
}

// Shadow pages drawn without something that nothing stands in for: drawn again when it comes, or left open in this frame. What can
// never load is not waited for: its pages would stay dirty and be drawn every frame.
void CLodWalkNoteMissing(CLodPageNode node, bool leaf, CLodWalkMissing missing, float3 center, float radius, float errorOverDistance, CLodWalkView view)
{
    if (!CLodWalkNothingStandsIn(node) || missing.unloadable)
    {
        return;
    }
    const bool top = (CLodPageNodeFlags(node) & CLOD_WALK_TOP_FLAG) != 0u;
    if ((leaf && top) || !CLodRecordShadowRedrawForPage(missing.page, center, radius, errorOverDistance, center, radius, view.lodCam,
        view.drawRecordIndex, view.viewId))
    {
        CLodNoteVirtualShadowWorkDropped(1u);
    }
}

// The bounds and errors that a leaf or portal gives way by in the view's branch.
void CLodWalkUseViewBoundary(inout CLodPageNode node, uint nodeName, CLodPartPageHeader header)
{
#if CLOD_VIEW_BRANCH_VOXEL
    const uint boundary = CLodPageNodeVoxelBoundary(node);
    if (boundary != 0u)
    {
        ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(nodeName))];
        const CLodVoxelBoundary record = CLodVoxelBoundary_Load(slab, CLodPageByteOffset(nodeName) +
            header.voxelBoundariesOffset * CLOD_PAGE_SECTION_UNIT + (boundary - 1u) * CLOD_VOXEL_BOUNDARY_STRIDE);
        node.lodSphere = record.sphere;
        node.quadricError = record.quadricError;
        node.measuredError = record.measuredError;
        node.appearanceError = record.appearanceError;
    }
#endif
}

// Where a portal leads.
struct CLodWalkPortal
{
    bool open;
    uint nodeName;
    uint instanceName; // the transform of all that is below
};

// alwaysWanted: for portals whose bounds say nothing about where their part is (animated parts), and for a forced level.
CLodWalkPortal CLodWalkOpenPortal(CLodPageNode node, uint nodeName, CLodPartPageHeader header, CLodWalkPage page, bool alwaysWanted, CLodWalkView view)
{
    CLodWalkPortal portal = (CLodWalkPortal)0;
    if ((CLodPageNodeBranches(node) & CLOD_WALK_BRANCH) == 0u)
    {
        return portal;
    }
    CLodWalkUseViewBoundary(node, nodeName, header);
    const bool rays = CLodWalkForRays();
    // Voxels have no triangles to build a CLAS from, so where they would stand in, rays take the parts at any distance.
    const bool voxelsStandIn = rays && (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_VOXEL_STAND_IN) != 0u;
    const float3 center = mul(float4(node.lodSphere.xyz, 1.0f), view.model).xyz;
    const float radius = node.lodSphere.w * view.scale;
    const float errorOverDistance =
        CLodWalkErrorOverDistance(center, radius, node.quadricError, node.measuredError, node.appearanceError, view);
    if (!alwaysWanted && !voxelsStandIn && errorOverDistance <= view.lodCam.errorOverDistanceThreshold)
    {
        return portal;
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(nodeName))];
    const uint pageBytes = CLodPageByteOffset(nodeName);
    const CLodPortalRecord record =
        CLodPortalRecord_Load(slab, pageBytes + header.portalsOffset * CLOD_PAGE_SECTION_UNIT + node.target * CLOD_PORTAL_STRIDE);
    const CLodWalkLink link = CLodWalkLinkOf(record.link);
    CLodWalkMissing missing = (CLodWalkMissing)0;
    const bool targetsIn = CLodLinkUsable(page, link, view, errorOverDistance, true, missing);

    // The clusters that stand for it have to be in too: without them something coarser is drawn, which hides for their group alone.
#if CLOD_VIEW_BRANCH_VOXEL
    const uint source = record.voxelSourceEntry;
#else
    const uint source = record.sourceEntry;
#endif
    bool sourceIn = true;
    if (source != CLOD_PORTAL_SLOT_NONE && !voxelsStandIn)
    {
        CLodWalkMissing missingSource = (CLodWalkMissing)0;
        sourceIn = CLodEntryUsable(page.directory, page.owner, source, view, errorOverDistance, false, missingSource) &&
            (!rays || (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_TRACED) != 0u);
    }
    if (sourceIn && !targetsIn)
    {
        CLodWalkNoteMissing(node, false, missing, center, radius, errorOverDistance, view);
    }
    if (!sourceIn || !targetsIn || (rays && !voxelsStandIn && !link.allTriangles))
    {
        return portal;
    }

    CLodMarkPageUsed(nodeName);
    const uint instanceWord = slab.Load(pageBytes + header.instancesOffset * CLOD_PAGE_SECTION_UNIT + record.instance * CLOD_PART_INSTANCE_STRIDE +
        CLOD_PART_INSTANCE_RECORD_PART_NAME_BYTE_OFFSET);
    const uint directory = CLodEnterReference(page.directory, instanceWord & 0x1FFFFu);
    const uint target = CLodPageInPart(directory, CLodPortalNodeEntry(record));
    if (target == CLOD_PAGE_NONE)
    {
        // The link's targets wait for the hierarchy above them, so what is behind them is in.
        CLodNoteVirtualShadowWorkDropped(1u);
        return portal;
    }
    portal.open = true;
    portal.nodeName = CLodNodeName(target, CLodPortalNodeBlock(record));
    portal.instanceName = CLodInstanceName(nodeName, header.instancesOffset, record.instance);
    return portal;
}

// A leaf that the view draws.
struct CLodWalkLeaf
{
    bool draws;
    bool isVoxel;
    uint page; // of its first cluster
};

CLodWalkLeaf CLodWalkPrepareLeaf(
    CLodPageNode node,
    uint nodeName,
    CLodPartPageHeader header,
    CLodWalkPage page,
    bool touchesDirtyPages,
    bool forcedLevel,
    CLodWalkView view)
{
    CLodWalkLeaf leaf = (CLodWalkLeaf)0;
    leaf.isVoxel = CLodPageNodeKind(node) == CLOD_PAGE_NODE_VOXELS;
    if ((CLodPageNodeBranches(node) & CLOD_WALK_BRANCH) == 0u)
    {
        return leaf;
    }
    if (leaf.isVoxel)
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_LEAF_RECORDS, 1);
    }
    CLodWalkUseViewBoundary(node, nodeName, header);
    const float3 center = mul(float4(node.lodSphere.xyz, 1.0f), view.model).xyz;
    const float radius = node.lodSphere.w * view.scale;
    const float errorOverDistance =
        CLodWalkErrorOverDistance(center, radius, node.quadricError, node.measuredError, node.appearanceError, view);
    const bool wanted = forcedLevel ? CLodPageNodeLevel(node) == CLOD_WG_FORCED_LEVEL : errorOverDistance > view.lodCam.errorOverDistanceThreshold;
    if (!wanted)
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
        if (leaf.isVoxel)
        {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_REJECTED_BY_ERROR_RECORDS, 1);
        }
        return leaf;
    }
    if (!touchesDirtyPages)
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1);
        return leaf;
    }

    const CLodRunAddress run = { node.target };
    CLodWalkMissing missing = (CLodWalkMissing)0;
    bool canDraw = CLodEntryUsable(page.directory, page.owner, CLodRunAddressEntry(run), view, errorOverDistance, true, missing);
    // The clusters it replaces hide once all of its set are in.
    const uint member = CLodPageNodeMemberLink(node);
    if (member != 0u)
    {
        canDraw = CLodLinkUsable(page, CLodWalkLinkOf(member), view, errorOverDistance, true, missing) && canDraw;
    }
    if (!canDraw)
    {
        WGTelemetryAdd(leaf.isVoxel ? WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_MISSES : WG_COUNTER_SEGMENT_EVALUATE_NON_RESIDENT_REFINED_CHILD_THREADS, 1);
        CLodWalkNoteMissing(node, true, missing, center, radius, errorOverDistance, view);
        return leaf;
    }
    if (CLodWalkForRays() && (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_TRACED) == 0u)
    {
        return leaf;
    }
    // A link of all the leaf's clusters. Where there is none, each cluster is asked by itself.
    if (!forcedLevel && CLodWalkLinkHides(page, CLodPageNodeRefinedLink(node), view, 0.0f.xxx, -1.0f))
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CONDITION2, 1);
        return leaf;
    }
    leaf.page = CLodPageInPart(page.directory, CLodRunAddressEntry(run));
    leaf.draws = leaf.page != CLOD_PAGE_NONE;
    return leaf;
}

#endif // CLOD_PAGE_WALK_HLSLI
