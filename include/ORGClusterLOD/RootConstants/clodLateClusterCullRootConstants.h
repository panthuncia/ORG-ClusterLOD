#ifndef CLOD_LATE_CLUSTER_CULL_ROOT_CONSTANTS_H
#define CLOD_LATE_CLUSTER_CULL_ROOT_CONSTANTS_H

#ifdef __cplusplus
#include "clodRootConstantSlots.h"
#endif

// The late list (the culling walk's, both phases) and its counter, which counts the clusters that did not fit too.
#define CLOD_LATE_CULL_LIST_DESCRIPTOR_INDEX UintRootConstant2
#define CLOD_LATE_CULL_LIST_SIDE_BAND_DESCRIPTOR_INDEX UintRootConstant3
#define CLOD_LATE_CULL_LIST_COUNTER_DESCRIPTOR_INDEX UintRootConstant4
#define CLOD_LATE_CULL_LIST_CAPACITY UintRootConstant5
// The variant's visible clusters: those of its route that the finished depth does not hide.
#define CLOD_LATE_CULL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX UintRootConstant6
#define CLOD_LATE_CULL_VISIBLE_SIDE_BAND_DESCRIPTOR_INDEX UintRootConstant7
#define CLOD_LATE_CULL_VISIBLE_COUNTER_DESCRIPTOR_INDEX UintRootConstant8
#define CLOD_LATE_CULL_VISIBLE_CAPACITY UintRootConstant9
#define CLOD_LATE_CULL_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX UintRootConstant10
#define CLOD_LATE_CULL_ROUTE UintRootConstant11 // CLOD_ROUTE_LATE_*: the list's clusters that this variant draws
#define CLOD_LATE_CULL_TEST_OCCLUSION UintRootConstant12
#define CLOD_LATE_CULL_DISPATCH_ARGS_DESCRIPTOR_INDEX UintRootConstant13

#endif // CLOD_LATE_CLUSTER_CULL_ROOT_CONSTANTS_H
