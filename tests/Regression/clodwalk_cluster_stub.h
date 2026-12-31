// The cluster kernel around its decision (clodClusterCull.hlsli), for clodwalk_combined_test.cpp: what comes before it, and after. The
// lists' packing is left out. In the variant's namespace, twice in each: no include guard.
#if CLODWALK_CLUSTER_DECISION_FOLLOWS
bool CLodRunIsReplayed(CLodClusterRunRecord) { return CLodWorkGraphIsPhase2(); }
void ClusterCullBody(CLodClusterRunRecord b, bool, bool, uint, uint, uint, uint& swPendingOut, uint& reyesPendingOut)
{
	swPendingOut = reyesPendingOut = 0u;
	const uint localMeshlet = UnpackClusterFirstIndex(b.clusterIndexAndCount);
	const uint slab = CLodPageDescriptorIndex(b.pageAddress);
	const uint offset = CLodPageByteOffset(b.pageAddress);
	const CLodClusterPagePrefix prefix = CLodLoadClusterPagePrefix(slab, offset);
	if (prefix.formatAndKind != CLOD_TRIANGLE_PAGE_MAGIC || localMeshlet >= prefix.clusterCount) {
		return;
	}
	const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(b.drawRecordIndex);
	const float4x4 model = ClodComposeAssemblyModel(drawRecord.instanceTransformIndex, b.assemblyTransformIndex);
	const CLodMeshMetadata metadata = CLodLoadMeshMetadata(ClodLoadMeshMetadataIndex(drawRecord));
	const bool forceLodDecision = CLodForcedLevelEnabled(metadata);
	const CLodWalkPage walkPage = CLodWalkPageOf(b.pageAddress, CLodLoadPartPageHeader(slab, offset), b.directory);
	CLodWalkView walkView{};
	walkView.model = model;
	walkView.scale = MaxAxisScale_RowVector(model);
	walkView.lodCam = ClodLoadCullingCamera(b.viewId);
	walkView.drawRecordIndex = b.drawRecordIndex;
	walkView.viewId = b.viewId;
	const CLodClusterCullHeader clusterCullHeader = LoadMeshletCullHeader(slab, offset, prefix.descriptorOffset, localMeshlet);
	const float3 meshletCenterWorld = mul(float4(clusterCullHeader.bounds.Xyz(), 1.0f), model).Xyz();
	const float meshletRadiusWorld = clusterCullHeader.bounds.w * walkView.scale;
	const bool clusterDisplaces = ClodTestClusterDisplaces(b.drawRecordIndex, b.pageAddress, localMeshlet);
	[[maybe_unused]] const bool lateCluster = ClodTestClusterIsLate(b.drawRecordIndex, b.pageAddress, localMeshlet);
	[[maybe_unused]] bool unifiedRtEmit = false, lateEmit = false;
#if CLOD_RT_VIEW
	bool survives = !clusterDisplaces;
#else
	bool survives = g_clodRasterDone || CLodRunIsReplayed(b) ||
		!ClodTestAsk(Test::ClusterFrustum, b.drawRecordIndex, b.assemblyTransformIndex, b.pageAddress, localMeshlet);
#endif
#else
#if CLOD_RT_VIEW
	if (survives) {
		g_lists->rays.push_back({ b.drawRecordIndex, b.assemblyTransformIndex, b.viewId, b.pageAddress, localMeshlet });
	}
#else
	if (survives && ClodTestAsk(CLodRunIsReplayed(b) ? Test::ClusterNewDepth : Test::ClusterDepth, b.drawRecordIndex, b.assemblyTransformIndex,
						b.pageAddress, localMeshlet)) {
		survives = false;
		if (!CLodRunIsReplayed(b)) {
			ReplayTryAppendMeshlet(b.drawRecordIndex, b.viewId, b.directory, localMeshlet, b.pageAddress, b.assemblyTransformIndex);
		}
	}
	if (survives) {
		g_lists->raster.push_back({ b.drawRecordIndex, b.assemblyTransformIndex, b.viewId, b.pageAddress, localMeshlet });
	}
	if (lateEmit) {
		g_lists->late.push_back({ b.drawRecordIndex, b.assemblyTransformIndex, b.viewId, b.pageAddress, localMeshlet });
	}
	if (unifiedRtEmit) {
		g_lists->rays.push_back({ b.drawRecordIndex, b.assemblyTransformIndex, b.viewId, b.pageAddress, localMeshlet });
	}
#endif
}
#endif
