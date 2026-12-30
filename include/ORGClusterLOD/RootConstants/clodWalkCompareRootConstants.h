#ifndef __CLOD_WALK_COMPARE_ROOT_CONSTANTS_H__
#define __CLOD_WALK_COMPARE_ROOT_CONSTANTS_H__

#ifdef __cplusplus
#include "clodRootConstantSlots.h"
#endif

#define CLOD_WALK_COMPARE_CLUSTERS_DESCRIPTOR_INDEX UintRootConstant0
#define CLOD_WALK_COMPARE_SIDE_BAND_DESCRIPTOR_INDEX UintRootConstant1
#define CLOD_WALK_COMPARE_COUNTER_DESCRIPTOR_INDEX UintRootConstant2
#define CLOD_WALK_COMPARE_BASE_COUNTER_DESCRIPTOR_INDEX UintRootConstant3 // phase 1's count, 0 for none
#define CLOD_WALK_COMPARE_CAPACITY UintRootConstant4
#define CLOD_WALK_COMPARE_KIND UintRootConstant5
#define CLOD_WALK_COMPARE_SIDE UintRootConstant6 // 0: the walk run first, 1: the one whose lists are drawn
#define CLOD_WALK_COMPARE_TABLE_DESCRIPTOR_INDEX UintRootConstant7
#define CLOD_WALK_COMPARE_SAMPLES_DESCRIPTOR_INDEX UintRootConstant8
#define CLOD_WALK_COMPARE_RESULT_DESCRIPTOR_INDEX UintRootConstant9

#define CLOD_WALK_COMPARE_KIND_HARDWARE 0u // from the bottom; voxels among them count as their own kind
#define CLOD_WALK_COMPARE_KIND_SOFTWARE 1u // from the top
#define CLOD_WALK_COMPARE_KIND_VOXEL 2u
#define CLOD_WALK_COMPARE_KIND_RAYS 3u

#define CLOD_WALK_COMPARE_SLOTS (1u << 20)
// The result, never cleared, so any copy of it says what happened so far.
#define CLOD_WALK_COMPARE_RESULT_RUNS 0u
#define CLOD_WALK_COMPARE_RESULT_DIFFERENT_RUNS 1u
#define CLOD_WALK_COMPARE_RESULT_DIFFERENT_SLOTS 2u
#define CLOD_WALK_COMPARE_RESULT_SLOTS_THIS_RUN 3u
#define CLOD_WALK_COMPARE_RESULT_DETAILS 4u
#define CLOD_WALK_COMPARE_RESULT_COUNTS 8u // [kind][side]
#define CLOD_WALK_COMPARE_RESULT_FIRST_DETAIL 16u
#define CLOD_WALK_COMPARE_DETAIL_WORDS 12u // run, sum, a cluster of either side that fell in the slot (4 words each), the odd draw's part and its root page
#define CLOD_WALK_COMPARE_MAX_DETAILS 40u
#define CLOD_WALK_COMPARE_RESULT_WORDS (CLOD_WALK_COMPARE_RESULT_FIRST_DETAIL + CLOD_WALK_COMPARE_DETAIL_WORDS * CLOD_WALK_COMPARE_MAX_DETAILS)

#endif // __CLOD_WALK_COMPARE_ROOT_CONSTANTS_H__
