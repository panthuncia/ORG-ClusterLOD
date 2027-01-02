#ifndef CLOD_PAGE_WALK_HLSLI
#define CLOD_PAGE_WALK_HLSLI

// The walk's decisions: which leaves, portals and clusters a view draws, from the nodes, links and portals
// of the pages alone, and what to ask streaming for.
//
// One rule everywhere: clusters hide, and what they refine into draws, when their link is wanted and all its targets are in. Both sides
// read the same link, so nothing is drawn twice or missing while pages stream. A link's bounds and errors are bit for bit those of the
// leaves behind it.
//
// Rays draw only what a CLAS can be built of. For them clusters hide only behind a link all of whose targets are such.
//
// A walk for raster and rays asks every question for both (CLodWalkFor): raster in its branch, rays in the triangles', each by its own
// metric. Where a link, bounds or a page are the same for both they are read once. Only raster asks for pages then (CLodWalkAsks); what is
// in is kept for either (CLodWalkKeeps).

#include "CLodShaders/include/clodTraversal.hlsli"
#include "CLodShaders/include/clodPartPages.hlsli"

// What a record of the walk carries above a node's name or a page's address. In a view for raster and rays, either can have no use for
// what is below: the other goes on alone. Raster is done with what is off screen, and with what is occluded: phase 2 has that then.
static const uint CLOD_WALK_BOUNDS_TESTED = 1u << 29u; // the node's parent tested its bounds
static const uint CLOD_WALK_RASTER_DONE = 1u << 30u;
static const uint CLOD_WALK_RAYS_DONE = 1u << 31u;
static const uint CLOD_WALK_NODE_MASK = CLOD_WALK_BOUNDS_TESTED - 1u;

static const uint CLOD_WALK_RAY_BRANCH = 1u; // of CLodPageNodeBranches
#if CLOD_VIEW_BRANCH_VOXEL
static const uint CLOD_WALK_RASTER_BRANCH = 2u;
static const uint CLOD_WALK_TOP_FLAG = CLOD_PAGE_NODE_FLAG_TOP_VOXEL;
#else
static const uint CLOD_WALK_RASTER_BRANCH = 1u;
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

// The marks of a record that goes on for these.
uint CLodWalkMarks(CLodWalkFor goesOn)
{
#if CLOD_UNIFIED_RT
    return (goesOn.raster ? 0u : CLOD_WALK_RASTER_DONE) | (goesOn.rays ? 0u : CLOD_WALK_RAYS_DONE);
#else
    return 0u;
#endif
}

void CLodTakeWalkMarks(uint word)
{
#if CLOD_UNIFIED_RT
    g_clodRasterDone = (word & CLOD_WALK_RASTER_DONE) != 0u;
    g_clodRaysDone = (word & CLOD_WALK_RAYS_DONE) != 0u;
#endif
}

// What is asked, of that which the node's group, or a group below it, is in the branch for.
CLodWalkFor CLodWalkInBranches(CLodPageNode node, CLodWalkFor asked)
{
    const uint branches = CLodPageNodeBranches(node);
    return CLodWalkForOf(asked.raster && (branches & CLOD_WALK_RASTER_BRANCH) != 0u, asked.rays && (branches & CLOD_WALK_RAY_BRANCH) != 0u);
}

// The group's error over distance in the view: by raster's metric, and by the rays'. 0 where not asked.
struct CLodWalkErrors
{
    float raster;
    float rays;
};

CLodWalkErrors CLodWalkErrorsOverDistance(
    float3 worldCenter, float worldRadius, float quadric, float measured, float appearance, CLodWalkView view, CLodWalkFor asked)
{
    const float error = CLodSelectionError(quadric, measured, appearance, view.lodCam);
    CLodWalkErrors result = (CLodWalkErrors)0;
#if !CLOD_RT_VIEW
    if (asked.raster)
    {
        result.raster = ProjectedGeometricError(
            worldCenter, worldRadius, error, view.scale, view.lodCam.viewZ, view.lodCam.zNear, view.lodCam.isOrtho != 0u);
    }
#endif
#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
    if (asked.rays)
    {
        result.rays = CLodRayGeometricError(
            worldCenter, worldRadius, error, view.scale, view.lodCam.viewZ, view.lodCam.zNear, view.lodCam.isOrtho != 0u);
    }
#endif
    return result;
}

// Whose threshold the errors are above, of those asked.
CLodWalkFor CLodWalkAbove(CLodWalkErrors errors, CLodWalkView view, CLodWalkFor asked)
{
    const float threshold = view.lodCam.errorOverDistanceThreshold;
    return CLodWalkForOf(asked.raster && errors.raster > threshold, asked.rays && errors.rays > threshold);
}

// The error that requests carry: that of who asks (CLodWalkAsks).
float CLodWalkPriority(CLodWalkErrors errors)
{
#if CLOD_RT_VIEW
    return errors.rays;
#else
    return errors.raster;
#endif
}

// The page counts as used in this frame (clodUsedPages.hlsl).
void CLodMarkPageUsed(uint address)
{
#if !CLOD_RT_VIEW || CLOD_RT_VIEW_STREAMS
    RWStructuredBuffer<uint> used = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingUsedPageBits)];
    const uint word = (address & CLOD_PAGE_ADDRESS_MASK) >> 5u;
    const uint bit = 1u << (address & 31u);
    if ((used[word] & bit) == 0u)
    {
        uint before = 0u;
        InterlockedOr(used[word], bit, before);
        CLodCountListed(CLOD_LISTED_KEPT_PAGES, (before & bit) == 0u ? 1u : 0u);
    }
#endif
}

// Asks for a page of a part. Entry 0 asks for the part itself, which may not be there at all.
void CLodAskForEntry(uint part, uint entry, CLodWalkView view, float priority)
{
    WGTelemetryAdd(WG_COUNTER_STREAM_REQUEST_ATTEMPTS, 1u);
    CLodRequestPageLoad(CLodPageName(part, entry), view.drawRecordIndex, view.viewId, priority);
}

// A part whose draw is wanted and that is not there at all.
void CLodAskForPart(uint part, CLodMeshMetadata metadata, uint drawRecordIndex, uint viewId)
{
    WGTelemetryAdd(WG_COUNTER_STREAM_REQUEST_ATTEMPTS, 1u);
    CLodRequestPageLoad(CLodPageName(part, 0u), drawRecordIndex, viewId, 1.0e20f);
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

// Whether an entry of a part is in. asks: request it if it isn't. keeps: it counts as used if it is.
bool CLodEntryUsable(
    uint directory, uint part, uint entry, CLodWalkView view, float priority, bool asks, bool keeps, inout CLodWalkMissing missing)
{
    const uint word = CLodDirectoryWord(directory, entry);
    if ((word & CLOD_PAGE_ADDRESS_MASK) != CLOD_PAGE_NONE)
    {
        WGTelemetryAdd(WG_COUNTER_STREAM_RESIDENT_HITS, 1u);
        if (keeps)
        {
            CLodMarkPageUsed(word);
        }
        return true;
    }
    missing.page = CLodPageName(part, entry);
    missing.unloadable = word == CLOD_DIRECTORY_UNLOADABLE;
    if (asks)
    {
        CLodAskForEntry(part, entry, view, priority);
    }
    return false;
}

// Whether raster has a link of its own under this name, which rays do not follow.
bool CLodWalkLinksDiffer(uint name)
{
#if CLOD_VIEW_BRANCH_VOXEL
    const CLodLinkName parts = { name };
    return CLodLinkNameHasVoxelLink(parts) != 0u;
#else
    return false;
#endif
}

// A link's name taken apart, for raster's branch or the rays': record from 0, and targets.
struct CLodWalkLink
{
    uint record;
    uint targets;
    bool allTriangles;
};

CLodWalkLink CLodWalkLinkOf(uint name, bool forRaster)
{
    const CLodLinkName parts = { name };
    CLodWalkLink link;
    link.targets = CLodLinkNameMoreTargets(parts) + 1u;
    link.record = CLodLinkNameIndex(parts) - 1u;
#if CLOD_VIEW_BRANCH_VOXEL
    if (forRaster && CLodLinkNameHasVoxelLink(parts) != 0u)
    {
        link.record += 1u + (link.targets + 6u) / 8u; // behind the other branch's further targets, eight a record
    }
#endif
    link.allTriangles = CLodLinkNameAllTriangles(parts) != 0u;
    return link;
}

// Whether every page that a link needs is in. asks, keeps: as in CLodEntryUsable.
bool CLodLinkUsable(
    CLodWalkPage page, CLodWalkLink link, CLodWalkView view, float priority, bool asks, bool keeps, inout CLodWalkMissing missing)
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
                if (asks)
                {
                    CLodAskForEntry(part, 0u, view, priority);
                }
                if (asks && CLodLinkWordEntry(word) != 0u)
                {
                    CLodAskForEntry(part, CLodLinkWordEntry(word), view, priority);
                }
                usable = false;
                continue;
            }
        }
        if (!CLodEntryUsable(directory, part, CLodLinkWordEntry(word), view, priority, asks, keeps, missing))
        {
            usable = false;
        }
    }
    return usable;
}

// The rounds of a question that raster and rays can have different links or bounds for: both at once where those are the same, else
// raster and then rays. Threads with one of the two alone take it in the first round, together with the others.
#if CLOD_UNIFIED_RT
static const uint CLOD_WALK_ROUNDS = 2u;
#define CLOD_WALK_LOOP [loop]
#else
static const uint CLOD_WALK_ROUNDS = 1u;
#define CLOD_WALK_LOOP [unroll]
#endif
CLodWalkFor CLodWalkRound(uint round, bool apart, CLodWalkFor asked)
{
    if (round == 0u)
    {
        return CLodWalkForOf(asked.raster, asked.rays && !(apart && asked.raster));
    }
    return CLodWalkForOf(false, asked.rays && apart && asked.raster);
}

// CLodLinkUsable for each of those asked. The targets are kept.
CLodWalkFor CLodWalkLinkUsable(
    CLodWalkPage page, uint name, CLodWalkView view, float priority, CLodWalkFor asked, inout CLodWalkMissing missing)
{
    CLodWalkFor usable = CLodWalkForOf(false, false);
    const bool apart = CLodWalkLinksDiffer(name);
    CLOD_WALK_LOOP
    for (uint round = 0u; round < CLOD_WALK_ROUNDS; ++round)
    {
        const CLodWalkFor now = CLodWalkRound(round, apart, asked);
        if (!CLodWalkForAny(now))
        {
            break;
        }
        const bool allIn =
            CLodLinkUsable(page, CLodWalkLinkOf(name, now.raster), view, priority, CLodWalkAsks(now), CLodWalkKeeps(now), missing);
        usable.raster = usable.raster || (now.raster && allIn);
        usable.rays = usable.rays || (now.rays && allIn);
    }
    return usable;
}

// For whom of those asked what clusters refine into takes their place. redrawCenter and redrawRadius: what the shadow pages drawn
// without it cover; a negative radius for the link's own bounds.
CLodWalkFor CLodWalkLinkHides(CLodWalkPage page, uint name, CLodWalkView view, float3 redrawCenter, float redrawRadius, CLodWalkFor asked)
{
    CLodWalkFor hides = CLodWalkForOf(false, false);
    if (name == 0u)
    {
        return hides;
    }
    const bool apart = CLodWalkLinksDiffer(name);
    CLOD_WALK_LOOP
    for (uint round = 0u; round < CLOD_WALK_ROUNDS; ++round)
    {
        CLodWalkFor now = CLodWalkRound(round, apart, asked);
        if (!CLodWalkForAny(now))
        {
            break;
        }
        const CLodWalkLink link = CLodWalkLinkOf(name, now.raster);
        now.rays = now.rays && link.allTriangles;
        if (!CLodWalkForAny(now))
        {
            continue;
        }
        const CLodLink record = CLodLoadLink(page.address, page.linksOffset, link.record);
        const float3 center = mul(float4(record.sphere.xyz, 1.0f), view.model).xyz;
        const float radius = record.sphere.w * view.scale;
        const CLodWalkErrors errors = CLodWalkErrorsOverDistance(
            center, radius, record.quadricError, record.measuredError, record.appearanceError, view, now);
        now = CLodWalkAbove(errors, view, now);
        if (!CLodWalkForAny(now))
        {
            continue;
        }
        CLodWalkMissing missing = (CLodWalkMissing)0;
        const float priority = CLodWalkPriority(errors);
        // What hides something is in use, also where culling draws nothing of it: if it went, this would ask for it again.
        if (CLodLinkUsable(page, link, view, priority, CLodWalkAsks(now), CLodWalkKeeps(now), missing))
        {
            hides.raster = hides.raster || now.raster;
            hides.rays = hides.rays || now.rays;
            continue;
        }
        const bool ownBounds = redrawRadius < 0.0f;
        CLodRecordShadowRedrawForPage(missing.page, center, radius, priority, ownBounds ? center : redrawCenter,
            ownBounds ? radius : redrawRadius, view.lodCam, view.drawRecordIndex, view.viewId);
    }
    return hides;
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

// Whether raster has bounds and errors of its own that a leaf or portal gives way by.
bool CLodWalkBoundariesDiffer(CLodPageNode node)
{
#if CLOD_VIEW_BRANCH_VOXEL
    return CLodPageNodeVoxelBoundary(node) != 0u;
#else
    return false;
#endif
}

// The bounds and errors that a leaf or portal gives way by in raster's branch.
void CLodWalkUseRasterBoundary(inout CLodPageNode node, uint nodeName, CLodPartPageHeader header)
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

// A leaf's or portal's errors for each of those asked, by its own bounds or raster's.
CLodWalkErrors CLodWalkNodeErrors(
    CLodPageNode node, uint nodeName, CLodPartPageHeader header, CLodWalkView view, CLodWalkFor asked, out float3 center, out float radius)
{
    CLodWalkErrors errors = (CLodWalkErrors)0;
    center = 0.0f.xxx;
    radius = 0.0f;
    const bool apart = CLodWalkBoundariesDiffer(node);
    // Rays last with bounds of their own: center and radius are only used for raster's shadow pages, whose views have no rays.
    CLOD_WALK_LOOP
    for (uint round = 0u; round < CLOD_WALK_ROUNDS; ++round)
    {
        const CLodWalkFor now = CLodWalkRound(round, apart, asked);
        if (!CLodWalkForAny(now))
        {
            break;
        }
        CLodPageNode bounds = node;
        if (now.raster)
        {
            CLodWalkUseRasterBoundary(bounds, nodeName, header);
        }
        center = mul(float4(bounds.lodSphere.xyz, 1.0f), view.model).xyz;
        radius = bounds.lodSphere.w * view.scale;
        const CLodWalkErrors found = CLodWalkErrorsOverDistance(
            center, radius, bounds.quadricError, bounds.measuredError, bounds.appearanceError, view, now);
        errors.raster = now.raster ? found.raster : errors.raster;
        errors.rays = now.rays ? found.rays : errors.rays;
    }
    return errors;
}

// Where a portal leads, and for whom it is open.
struct CLodWalkPortal
{
    bool open; // for either
    CLodWalkFor openFor;
    uint nodeName;
    uint instanceName; // the transform of all that is below
    uint reference; // of the part behind it, 0 for the portal's own
};

// The entry of the clusters that stand for the portal's part in raster's branch.
uint CLodWalkRasterSource(CLodPortalRecord record)
{
#if CLOD_VIEW_BRANCH_VOXEL
    return record.voxelSourceEntry;
#else
    return record.sourceEntry;
#endif
}

// For whom of those asked a portal is to open, if what it needs is in. above: for whom its errors say so. record is loaded where any is.
// posed: the portal's bounds say nothing about where its part is, so nothing keeps it closed where no merged cluster stands for the part.
// Where one does, the errors decide for both: it is drawn exactly where they close the portal.
// Voxels have no triangles to build a CLAS from, so where they would stand in, rays take the parts at any distance.
CLodWalkFor CLodWalkPortalWanted(CLodPageNode node, uint nodeName, CLodPartPageHeader header, bool posed, bool forcedLevel, CLodWalkFor above,
    CLodWalkFor asked, out CLodPortalRecord record)
{
    record = (CLodPortalRecord)0;
    const bool voxelsStandIn = (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_VOXEL_STAND_IN) != 0u;
    if (!CLodWalkForAny(above) && !posed && !forcedLevel && !(asked.rays && voxelsStandIn))
    {
        return above;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(nodeName))];
    record = CLodPortalRecord_Load(
        slab, CLodPageByteOffset(nodeName) + header.portalsOffset * CLOD_PAGE_SECTION_UNIT + node.target * CLOD_PORTAL_STRIDE);
    return CLodWalkForOf(
        asked.raster && (forcedLevel || (posed && CLodWalkRasterSource(record) == CLOD_PORTAL_SLOT_NONE) || above.raster),
        asked.rays && (forcedLevel || (posed && record.sourceEntry == CLOD_PORTAL_SLOT_NONE) || voxelsStandIn || above.rays));
}

// For whom of those a walk goes on for a leaf or portal at hand is worth listing: what the first tests of CLodWalkPrepareLeaf and
// CLodWalkOpenPortal say.
CLodWalkFor CLodWalkWorthListing(CLodPageNode node, uint nodeName, CLodPartPageHeader header, bool posed, bool forcedLevel, CLodWalkView view,
    CLodWalkFor goesOn)
{
    const CLodWalkFor asked = CLodWalkInBranches(node, goesOn);
    if (!CLodWalkForAny(asked))
    {
        return asked;
    }
    const bool isPortal = CLodPageNodeKind(node) == CLOD_PAGE_NODE_PORTAL;
    if (forcedLevel)
    {
        const bool wantedLevel = isPortal || CLodPageNodeLevel(node) == CLOD_WG_FORCED_LEVEL;
        return CLodWalkForOf(asked.raster && wantedLevel, asked.rays && wantedLevel);
    }
    float3 center;
    float radius;
    CLodWalkFor wanted = CLodWalkAbove(CLodWalkNodeErrors(node, nodeName, header, view, asked, center, radius), view, asked);
    if (isPortal)
    {
        CLodPortalRecord record;
        wanted = CLodWalkPortalWanted(node, nodeName, header, posed, false, wanted, asked, record);
    }
    return wanted;
}

CLodWalkPortal CLodWalkOpenPortal(CLodPageNode node, uint nodeName, CLodPartPageHeader header, CLodWalkPage page, bool posed, bool forcedLevel,
    CLodWalkView view)
{
    CLodWalkPortal portal = (CLodWalkPortal)0;
    const CLodWalkFor asked = CLodWalkInBranches(node, CLodWalkPurposes());
    if (!CLodWalkForAny(asked))
    {
        return portal;
    }
    const bool voxelsStandIn = (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_VOXEL_STAND_IN) != 0u;
    float3 center;
    float radius;
    const CLodWalkErrors errors = CLodWalkNodeErrors(node, nodeName, header, view, asked, center, radius);
    CLodPortalRecord record;
    const CLodWalkFor wanted = CLodWalkPortalWanted(node, nodeName, header, posed, forcedLevel, CLodWalkAbove(errors, view, asked), asked, record);
    if (!CLodWalkForAny(wanted))
    {
        return portal;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(nodeName))];
    const uint pageBytes = CLodPageByteOffset(nodeName);
    const float priority = CLodWalkPriority(errors);
    const uint rasterSource = CLodWalkRasterSource(record);
    const bool apart = CLodWalkLinksDiffer(record.link) || rasterSource != record.sourceEntry;
    CLOD_WALK_LOOP
    for (uint round = 0u; round < CLOD_WALK_ROUNDS; ++round)
    {
        const CLodWalkFor now = CLodWalkRound(round, apart, wanted);
        if (!CLodWalkForAny(now))
        {
            break;
        }
        const CLodWalkLink link = CLodWalkLinkOf(record.link, now.raster);
        CLodWalkMissing missing = (CLodWalkMissing)0;
        const bool targetsIn = CLodLinkUsable(page, link, view, priority, CLodWalkAsks(now), CLodWalkKeeps(now), missing);

        // The clusters that stand for it have to be in too: without them something coarser is drawn, which hides for their group alone.
        // Rays that go through at any distance have none.
        const uint source = now.raster ? rasterSource : record.sourceEntry;
        bool sourceIn = true;
        bool raysSourceIn = true;
        if (source != CLOD_PORTAL_SLOT_NONE && (now.raster || !voxelsStandIn))
        {
            CLodWalkMissing missingSource = (CLodWalkMissing)0;
            const CLodWalkFor needs = CLodWalkForOf(now.raster, now.rays && !voxelsStandIn);
            sourceIn = CLodEntryUsable(page.directory, page.owner, source, view, priority, CLodWalkAsks(needs), CLodWalkKeeps(needs), missingSource);
            raysSourceIn = sourceIn && (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_TRACED) != 0u;
        }
        if (now.raster && sourceIn && !targetsIn)
        {
            CLodWalkNoteMissing(node, false, missing, center, radius, priority, view);
        }
        portal.openFor.raster = portal.openFor.raster || (now.raster && targetsIn && sourceIn);
        portal.openFor.rays =
            portal.openFor.rays || (now.rays && targetsIn && (voxelsStandIn || (raysSourceIn && link.allTriangles)));
    }
    if (!CLodWalkForAny(portal.openFor))
    {
        return portal;
    }

    if (CLodWalkKeeps(portal.openFor))
    {
        CLodMarkPageUsed(nodeName);
    }
    const uint instanceWord = slab.Load(pageBytes + header.instancesOffset * CLOD_PAGE_SECTION_UNIT + record.instance * CLOD_PART_INSTANCE_STRIDE +
        CLOD_PART_INSTANCE_RECORD_PART_NAME_BYTE_OFFSET);
    portal.reference = instanceWord & 0x1FFFFu;
    const uint directory = CLodEnterReference(page.directory, portal.reference);
    const uint target = CLodPageInPart(directory, CLodPortalNodeEntry(record));
    if (target == CLOD_PAGE_NONE)
    {
        // The link's targets wait for the hierarchy above them, so what is behind them is in.
        CLodNoteVirtualShadowWorkDropped(1u);
        portal.openFor = CLodWalkForOf(false, false);
        return portal;
    }
    portal.open = true;
    portal.nodeName = CLodNodeName(target, CLodPortalNodeBlock(record));
    portal.instanceName = CLodInstanceName(nodeName, header.instancesOffset, record.instance);
    return portal;
}

// A leaf that the view draws, and for whom.
struct CLodWalkLeaf
{
    bool draws; // for either
    CLodWalkFor drawsFor;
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
    const CLodWalkFor asked = CLodWalkInBranches(node, CLodWalkPurposes());
    if (!CLodWalkForAny(asked))
    {
        return leaf;
    }
    if (leaf.isVoxel)
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_LEAF_RECORDS, 1);
    }
    float3 center;
    float radius;
    const CLodWalkErrors errors = CLodWalkNodeErrors(node, nodeName, header, view, asked, center, radius);
    CLodWalkFor draws = CLodWalkAbove(errors, view, asked);
    if (forcedLevel)
    {
        const bool chosen = CLodPageNodeLevel(node) == CLOD_WG_FORCED_LEVEL;
        draws = CLodWalkForOf(asked.raster && chosen, asked.rays && chosen);
    }
    if (!CLodWalkForAny(draws))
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

    const float priority = CLodWalkPriority(errors);
    const CLodRunAddress run = { node.target };
    CLodWalkMissing missing = (CLodWalkMissing)0;
    const bool runIn =
        CLodEntryUsable(page.directory, page.owner, CLodRunAddressEntry(run), view, priority, CLodWalkAsks(draws), CLodWalkKeeps(draws), missing);
    // The clusters it replaces hide once all of its set are in.
    const uint member = CLodPageNodeMemberLink(node);
    if (member != 0u)
    {
        draws = CLodWalkLinkUsable(page, member, view, priority, draws, missing);
    }
    if (!runIn || !CLodWalkForAny(draws))
    {
        WGTelemetryAdd(leaf.isVoxel ? WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_MISSES : WG_COUNTER_SEGMENT_EVALUATE_NON_RESIDENT_REFINED_CHILD_THREADS, 1);
        CLodWalkNoteMissing(node, true, missing, center, radius, priority, view);
        return leaf;
    }
    draws.rays = draws.rays && (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_TRACED) != 0u;
    // A link of all the leaf's clusters. Where there is none, each cluster is asked by itself.
    if (!forcedLevel && CLodWalkForAny(draws))
    {
        const CLodWalkFor hides = CLodWalkLinkHides(page, CLodPageNodeRefinedLink(node), view, 0.0f.xxx, -1.0f, draws);
        draws = CLodWalkForOf(draws.raster && !hides.raster, draws.rays && !hides.rays);
        if (!CLodWalkForAny(draws))
        {
            WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CONDITION2, 1);
            return leaf;
        }
    }
    leaf.page = CLodPageInPart(page.directory, CLodRunAddressEntry(run));
    leaf.draws = leaf.page != CLOD_PAGE_NONE && CLodWalkForAny(draws);
    leaf.drawsFor = draws;
    return leaf;
}

#endif // CLOD_PAGE_WALK_HLSLI
