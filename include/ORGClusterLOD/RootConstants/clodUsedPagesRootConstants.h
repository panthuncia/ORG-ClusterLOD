#ifndef __CLOD_USED_PAGES_ROOT_CONSTANTS_H__
#define __CLOD_USED_PAGES_ROOT_CONSTANTS_H__

#ifdef __cplusplus
#include "clodRootConstantSlots.h"
#endif

// The GPU's report of the pages it uses (shaders/clodUsedPages.hlsl, CLodUseReportReader): changes only, by the page's address in the pool.

#define CLOD_USED_PAGES_STATE_DESCRIPTOR_INDEX UintRootConstant0
#define CLOD_USED_PAGES_REPORT_DESCRIPTOR_INDEX UintRootConstant1
#define CLOD_USED_PAGES_GROUPS_DESCRIPTOR_INDEX UintRootConstant2

// The report: this header, then entries.
#define CLOD_USE_REPORT_COUNT 0u    // entries wanted; those past the capacity come in a later report
#define CLOD_USE_REPORT_SEQUENCE 1u // one more with each report, from 1 on after a restart
#define CLOD_USE_REPORT_RESTART 2u  // the restart (CLodStreamingRuntimeState::useRestart) that it counts from
#define CLOD_USE_REPORT_HEADER_WORDS 4u
#define CLOD_USE_REPORT_CAPACITY 32768u
#define CLOD_USE_REPORT_STARTED 0x80000000u // of an entry: use began; without it, ended

// What stays between frames: a header, then maps with a bit for each address (CLOD_PAGE_ADDRESS_BITS).
#define CLOD_USE_STATE_RESTART 0u
#define CLOD_USE_STATE_SEQUENCE 1u
#define CLOD_USE_STATE_EPOCH_FRAME 2u
#define CLOD_USE_STATE_FLAGS 3u
#define CLOD_USE_STATE_HEADER_WORDS 4u
#define CLOD_USE_MAP_WORDS 32768u
#define CLOD_USE_MAP_REPORTED 0u // the CPU knows it as used
#define CLOD_USE_MAP_EPOCH 1u    // used in this stretch of frames
#define CLOD_USE_MAP_NOW 2u      // used in this frame
#define CLOD_USE_MAP_COUNT 3u
#define CLOD_USE_STATE_WORDS (CLOD_USE_STATE_HEADER_WORDS + CLOD_USE_MAP_COUNT * CLOD_USE_MAP_WORDS)

#define CLOD_USE_FLAG_RESTART 1u
#define CLOD_USE_FLAG_EPOCH_ENDS 2u
// Use ends when a page was not used in a whole stretch of so many frames.
#define CLOD_USE_EPOCH_FRAMES 8u

#endif // __CLOD_USED_PAGES_ROOT_CONSTANTS_H__
