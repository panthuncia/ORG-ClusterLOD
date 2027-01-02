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
| **Stand-in** | The number and root slot that a part by name gets when a root first names it, and keeps once it is loaded. Until then it has no pages: portals to it stay shut, and a request for its root page is a request for the part | `standInPart`, `CLodGeometryStore::RequestCLodPart` |
| **Link target** | A page that must be in for what a link leads to: of the part itself, or of another part that its root page names | `CLodLoadLinkTargetWord` |
| **Parents** | Every group whose clusters refine into a group. Simplifying regroups clusters, so there can be several, and a page waits for the pages of all of them: where one is missing, something coarser is drawn that does not hide for the group | `ClusterLODRuntimeSummary::parents`, `CLodPartPages` |
| **Source** | The group whose clusters refine into a link group: its parent | `parentGroupId` |
| **Member**, **member set** | A child of a merged node; the children that switch together because they share a surface or voxels, or are small nodes, usually one | `ClusterLODMergeHierarchy.cpp` |
| **Placement** | One part as reached through one portal under one draw | (draw, assembly transform) |
| **Merged part** | A part whose geometry was simplified from other parts. Matters to the builder only | merged mesh |
| **Base** | The pages that must be in memory before a part can draw at all | `CLodStreamedPart::keepBase`, pinned pages |
| **Top node** | Where traversal of a part starts | `topNode`; `RootNodeIndex()` on the CPU |
| **Group** | The unit of level-of-detail choice: what appears and disappears together. On the GPU it is a group record in a page | `ClusterLODGroup` in caches |
| **Wanted** | A group whose error on screen is above the view's threshold | `clodPageWalk.hlsli` |
| **Resident** | A page that its part's directory gives a place. The pages it waits for are then in too | `CLodPageStreamer::IsPublished` |
| **Usable** | What can take the place of the clusters that refine into it: its link is wanted, and all the link's targets are in | `CLodWalkLinkHides` |
| **Run** | One group's clusters within one page | `ClusterLODGroupSegment` |
| **Cluster** | The unit of culling and raster | meshlet |
| **Page entry** | A page's place in its part's directory; entry 0 is the root page. A page's name is its entry and its part | `CLodPackEntryName`, `CLodPageName` |
| **Root page**, **directory** | The page that says where a part's other pages are, one word each, and which other parts it names. `CLod::RootPages` has its address, in the row `rootPageSlot` of the part's record | `CLodEnterPart`, `CLodPageInPart` |
| **Link** | The bounds, error and target pages of what clusters refine into, in the page of the clusters | `CLodLink`, `CLodWalkLinkHides` |
| **Page walk** | The GPU's walk down the hierarchy, which reads nodes, links and runs from the pages | `clodPageWalk.hlsli` |
| **Part record** | A part's row on the GPU | `CLodMeshMetadata`, named by `partIndex` |
| **Cut groups** | A part's triangle groups sorted by error, by which culling knows that two instances have the same cut for rays. A host has to bind the table | `CLod::CutGroups`, `CLodCutGroups.h` |
| **Template**, **draw** | Host rows: a root with its materials; one placed object | `meshTemplateIndex`, `drawRecordIndex` |

Rules:

- "Root" is never a node, a group or a level. "Root constants" is the only other use.
- "Mesh" is the host's source mesh. "Instance" is for ray tracing instances, part instances and skinning.

## Reading a part

A part's data is in its pages. All reads go through one place per language:

- Shaders: `shaders/include/clodPartAccess.hlsli` reads what a page address leads to (runs, groups, clusters). `clodPartPages.hlsli` finds pages,
  nodes and other parts, and `clodPageWalk.hlsli` decides what is drawn, opened and asked for. `CLodPartAccessAudit` fails on a shader that
  names the pool or the root pages itself; a host runs the same script (`cmake/CLodPartAccessAudit.cmake`) on its own shaders.
- C++: `CLodPartView` (`ORGClusterLOD/CLodPartView.h`), from a `CLodMeshAsset` (`Part()`) or a `ClusterLODPrebuiltData`. Its tables give
  elements by value. The builder and the cache's reader and writer work on the tables themselves.
