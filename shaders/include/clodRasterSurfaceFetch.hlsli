#ifndef CLOD_RASTER_SURFACE_FETCH_HLSLI
#define CLOD_RASTER_SURFACE_FETCH_HLSLI

// AVBOIT's surface fetch variant (CLOD_AVBOIT_SURFACE_FETCH: a bucket with CLodRasterBucketTraitSurfaceFetch). Its pixel
// shaders resolve the fragment's triangle as the visibility resolve does (ClodFetchVisKey, then the host's
// ClodHostEvaluateSurface), from the raster pass's own cluster list: the mesh shader hands on the cluster's index in the
// compacted (bucket-sorted) list, and the fetch reads that list and its transform indices through the raster root constants.
// No Reyes patch reaches the variant (AVBOIT rasterizes Reyes patches in a separate batch), so the patch decode's constants
// are unset. Included first, before anything includes clodFetchRootConstants.h, which these definitions replace.

#if defined(CLOD_AVBOIT_SURFACE_FETCH)
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"
#define CLOD_FETCH_ROOT_CONSTANTS_H
#define VISBUF_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX CLOD_RASTER_COMPACTED_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX
#define VISBUF_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX CLOD_RASTER_COMPACTED_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX
#define VISBUF_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX 0xFFFFFFFFu
#define VISBUF_REYES_DICE_QUEUE_DESCRIPTOR_INDEX 0xFFFFFFFFu
#define VISBUF_REYES_PATCH_INDEX_BASE 0xFFFFFFFFu
#define VISBUF_REYES_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX 0xFFFFFFFFu
#define VISBUF_REYES_TESS_TABLE_VERTICES_DESCRIPTOR_INDEX 0xFFFFFFFFu
#define VISBUF_REYES_TESS_TABLE_TRIANGLES_DESCRIPTOR_INDEX 0xFFFFFFFFu
#endif

#endif // CLOD_RASTER_SURFACE_FETCH_HLSLI
