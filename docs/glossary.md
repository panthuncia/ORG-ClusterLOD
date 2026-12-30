# Glossary

What CLod's words mean. New code, comments and documents use these; the last column says what older code still calls the same thing.
Names go as the code they belong to is replaced (BasicRenderer `docs/clod-unified-parts-plan.md`).

| Term | Meaning | In the code today |
|---|---|---|
| **Part** | A self-contained piece of geometry. One registered `CLodMeshAsset` | mesh, asset; "external part" for one a merged part opens |
| **Entry level** | The level of a part that the merged geometry above a portal was built from. The builder chooses it per placement | `ClusterLODMergeEntryError`, `ClusterLODMergeCut` |
| **Root** | A part the host loads and draws itself. A *role*, not a kind of part: the same part can be a root and also be reached through portals | `ClodMeshTemplate`'s mesh |
| **Part instance** | Another part (or a subtree of this one), a transform and a material base | `ClusterLODAssemblyTransform`, `assemblyTransformMaterialBases` |
| **Portal** | A member of a group that opens a part instance at a target node | `CLOD_NODE_PORTAL` nodes, `ClusterLODAssemblyInstance` |
| **Link group** | A group of portals and nothing else. Clusters that refine into it stand for what the portals enter | `CLOD_GROUP_FLAG_HAS_PORTALS` |
| **Stand-in group** | A group without clusters that is never resident. Link groups name it while a part is not loaded, so their portals stay shut, and a view's request for it is a request for the part | `CLodGeometryStore::RequestCLodPart`, `CLOD_PORTAL_PART_NOT_LOADED` |
| **Link target** | A group of another part that must be in for a link group's portals to open | `CLodLoadLinkTarget`, `CLodGeometryStore::ResolveLinkTargets` |
| **Parents** | Every group whose clusters refine into a group. Simplifying regroups clusters, so there can be several, and a group is used only while all of them are in: where one is missing, something coarser is drawn that does not hide for the group | `ClusterLODRuntimeSummary::parents`, `CLodStreamingSystem::ParentGroups` |
| **Source** | The group whose clusters refine into a link group: its parent | `parentGroupId` |
| **Member**, **member set** | A child of a merged node; the children that switch together because they share a surface or voxels, or are small nodes, usually one | `ClusterLODMergeHierarchy.cpp` |
| **Placement** | One part as reached through one portal under one draw | (draw, assembly transform) |
| **Merged part** | A part whose geometry was simplified from other parts. Matters to the builder only | merged mesh |
| **Base** | What must be in memory before a part can draw at all | `baseRanges`, pinned groups |
| **Top node** | Where traversal of a part starts | `topNode`; `RootNodeIndex()` and `lodLevelRoots` on the CPU |
| **Group** | The unit of level-of-detail choice: what appears and disappears together | `ClusterLODGroup` in caches, `CLodGpuGroup` on the GPU |
| **Wanted** | A group whose error on screen is above the view's threshold | `CLodPortalWanted`, `CLodPrepareRenderableLeaf` |
| **Resident** | A group whose pages are in, and those of its coarser groups | `CLodGroupIsResident` |
| **Usable** | What can take the place of the clusters that refine into it: a resident group, or a link group whose targets are all resident | `CLodRefinedGroupUsable` |
| **Run** | One group's clusters within one page | `ClusterLODGroupSegment` |
| **Cluster** | The unit of culling and raster | meshlet |
| **Entry** | What says whether a page or group is in memory, and where | `GroupPageMapEntry`, the non-resident bits |
| **Page entry** | A page's place in its part's directory; entry 0 is the root page. A page's name is its entry and its part | `CLodPackEntryName`, `CLodPageName` |
| **Root page**, **directory** | The page that says where a part's other pages are, one word each, and which other parts it names. `CLod::RootPages` has its address, in the row `rootPageSlot` of the part's record | `CLodEnterPart`, `CLodPageInPart` |
| **Link** | The bounds, error and target pages of what clusters refine into, in the page of the clusters | `CLodLink`, `CLodWalkLinkHides` |
| **Page walk**, **table walk** | The GPU's walk down the hierarchy, reading nodes, links and runs from the pages, or from the tables. Both exist until stage 7b | `CLOD_PAGE_WALK`, `ORGCLOD_WALK` |
| **Part record** | A part's row on the GPU | `CLodMeshMetadata`, named by `partIndex` |
| **Template**, **draw** | Host rows: a root with its materials; one placed object | `meshTemplateIndex`, `drawRecordIndex` |

Rules:

- "Root" is never a node, a group or a level. "Root constants" is the only other use.
- "Mesh" is the host's source mesh. "Instance" is for ray tracing instances, part instances and skinning.

## Reading a part

All reads of a part's tables go through one place per language, so that a part's data can move into its pages without touching
the readers:

- Shaders: `shaders/include/clodPartAccess.hlsli`. `CLodPartAccessAudit` fails on a shader that names a table itself; a host runs the
  same script (`cmake/CLodPartAccessAudit.cmake`) on its own shaders.
- Shaders that walk over pages: `shaders/include/clodPartPages.hlsli` finds pages, nodes and other parts, and `clodPageWalk.hlsli` decides what
  is drawn, opened and asked for.
- C++: `CLodPartView` (`ORGClusterLOD/CLodPartView.h`), from a `CLodMeshAsset` (`Part()`) or a `ClusterLODPrebuiltData`. Its tables give
  elements by value. The builder, the cache's reader and writer, and the geometry store that uploads the tables work on the tables
  themselves.
