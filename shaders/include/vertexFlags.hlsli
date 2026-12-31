#ifndef VERTEX_FLAGS_HLSLI
#define VERTEX_FLAGS_HLSLI

#define VERTEX_COLORS 1 << 0
#define VERTEX_NORMAL 1 << 1
#define VERTEX_TEXCOORDS 1 << 2
#define VERTEX_SKINNED 1 << 3
#define VERTEX_TANGENTS 1 << 4
#define VERTEX_TRACED_AT_REST (1 << 5) // kVertexTracedAtRest: skinned, and ray traced at its stored positions
#define VERTEX_POSED_BY_CLIPS (1 << 6) // kVertexPosedByClips: skinned, and only its clusters without bones agree with rays

#endif // VERTEX_FLAGS_HLSLI
