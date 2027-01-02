#ifndef CLOD_VOXEL_RASTER_CUBE_HLSLI
#define CLOD_VOXEL_RASTER_CUBE_HLSLI

#include "CLodShaders/include/clodStructs.hlsli"

// The geometry of a voxel cube on the screen: its rectangle of pixels, and the ray of a pixel through its 4x4x4 cells. The rasterizer
// (voxelSoftwareRaster.hlsl) and the resolve (ClodFetchVoxel) both build it here: a pixel the rasterizer wrote then finds the same cell.
//
// Everything is relative to the view: x to the right, y up, z the depth. A cube is its corner and the three edges of one cell there. So a
// point of a pixel's ray at depth t has the cell coordinates origin + t * direction, and the first occupied cell's t is the depth to write.

// 1 and 2: counts what the raster's work was good for (clodVoxelRasterMetrics.hlsli).
#ifndef CLOD_VOXEL_RASTER_METRICS
#define CLOD_VOXEL_RASTER_METRICS 0
#endif
#if CLOD_VOXEL_RASTER_METRICS
static uint g_voxelRasterCellSteps = 0u; // the cells the last VoxelRasterFirstCell visited
#endif

// Pixel centers to the view plane: a slope (offset over depth) in a perspective view, an offset in an orthographic one.
struct VoxelRasterScreen
{
    float2 origin;     // at pixel coordinates 0
    float2 perPixel;
    float2 invPerPixel;
    float parallel;    // 1 for an orthographic view
    int2 pixelMin;     // the scissor, inclusive
    int2 pixelMax;
};

// A grid of cells: the place of cell (0, 0, 0)'s corner, and in the rows the edges of one cell.
struct VoxelRasterCells
{
    float3 corner;
    float3x3 edges;
};

struct VoxelRasterCube
{
    float3 corner;
    float3 edgeX;
    float3 edgeY;
    float3 edgeZ;
};

// What a pixel's ray needs of a cube: cell = rowsOf(inverse edges) * (view point - corner).
struct VoxelRasterCubeRays
{
    float3 origin;    // the cell coordinates of the view's origin
    float3 perX;
    float3 perY;
    float3 perDepth;
};

// Columns: world directions to the view's x, y and depth. The inverse of viewInverse, not its transpose: a camera's axes are not exactly of
// unit length, and a thousandth of an axis is a pixel at the edge of the screen, where the resolve's ray then misses the cube.
float3x3 VoxelRasterWorldToView(row_major float4x4 viewInverse)
{
    const float3 right = viewInverse[0].xyz;
    const float3 up = viewInverse[1].xyz;
    const float3 forward = -viewInverse[2].xyz;
    const float3 acrossRight = cross(up, forward);
    const float invVolume = rcp(dot(right, acrossRight));
    return transpose(float3x3(acrossRight, cross(forward, right), cross(right, up)) * invVolume);
}

uint3 VoxelRasterBoundsMin(uint activeBounds)
{
    return uint3(activeBounds, activeBounds >> 2u, activeBounds >> 4u) & 3u;
}

// One past the last occupied cell.
uint3 VoxelRasterBoundsEnd(uint activeBounds)
{
    return (uint3(activeBounds >> 6u, activeBounds >> 8u, activeBounds >> 10u) & 3u) + 1u;
}

// A cluster's cells in the space its assembly places it in.
VoxelRasterCells VoxelRasterClusterCells(in const ClusterLODAssemblyTransform assembly, float4 aabbMinAndVoxelWidth)
{
    const float4 origin = float4(aabbMinAndVoxelWidth.xyz, 1.0f);
    VoxelRasterCells cells;
    cells.corner = float3(dot(assembly.row0, origin), dot(assembly.row1, origin), dot(assembly.row2, origin));
    cells.edges = transpose(float3x3(assembly.row0.xyz, assembly.row1.xyz, assembly.row2.xyz)) * aabbMinAndVoxelWidth.w;
    return cells;
}

VoxelRasterCells VoxelRasterTransformCells(in const VoxelRasterCells cells, float3x3 transform, float3 offset)
{
    VoxelRasterCells moved;
    moved.corner = mul(cells.corner, transform) + offset;
    moved.edges = mul(cells.edges, transform);
    return moved;
}

// The cells of the cube at cubeCoord (cubes of four cells).
VoxelRasterCells VoxelRasterCubeCells(in const VoxelRasterCells cells, uint3 cubeCoord)
{
    VoxelRasterCells cube = cells;
    cube.corner += mul(float3(cubeCoord) * 4.0f, cells.edges);
    return cube;
}

VoxelRasterCube VoxelRasterViewCube(in const VoxelRasterCells viewCells)
{
    VoxelRasterCube cube;
    cube.corner = viewCells.corner;
    cube.edgeX = viewCells.edges[0];
    cube.edgeY = viewCells.edges[1];
    cube.edgeZ = viewCells.edges[2];
    return cube;
}

VoxelRasterScreen VoxelRasterBuildScreen(row_major float4x4 projectionInverse, bool parallel, uint2 targetDims, int2 pixelMin, int2 pixelMax)
{
    // Clip z = 1 is the finite plane of a reversed depth. A jitter is in the last row, which moves the view plane as a whole.
    const float4 center = projectionInverse[2] + projectionInverse[3];
    const float scale = rcp(parallel ? center.w : -center.z);
    const float2 ndcPerPixel = float2(2.0f, -2.0f) * rcp(float2(targetDims));
    const float2 axis = float2(projectionInverse._m00, projectionInverse._m11) * scale;
    VoxelRasterScreen screen;
    screen.perPixel = axis * ndcPerPixel;
    screen.origin = center.xy * scale + axis * float2(-1.0f, 1.0f);
    screen.invPerPixel = rcp(screen.perPixel);
    screen.parallel = parallel ? 1.0f : 0.0f;
    screen.pixelMin = max(pixelMin, int2(0, 0));
    screen.pixelMax = min(pixelMax, int2(targetDims) - 1);
    return screen;
}

// The pixels whose centers can be within the cells [cellMin, cellMax) of the cube. False for none. nearDepth is at or before the box.
// A cube whose place is not a number gets the whole view: the rasterizer finds it among the large cubes (VoxelRasterRaysUsable).
bool VoxelRasterCubePixels(
    in const VoxelRasterScreen screen, in const VoxelRasterCube cube, float3 cellMin, float3 cellMax, out int2 pixelMin, out int2 pixelMax, out float nearDepth)
{
    const float3 middle = (cellMin + cellMax) * 0.5f;
    const float3 extent = (cellMax - cellMin) * 0.5f;
    const float3 center = cube.corner + middle.x * cube.edgeX + middle.y * cube.edgeY + middle.z * cube.edgeZ;
    const float3 reach = extent.x * abs(cube.edgeX) + extent.y * abs(cube.edgeY) + extent.z * abs(cube.edgeZ);
    nearDepth = center.z - reach.z;
    const float farDepth = center.z + reach.z;
    float2 low = center.xy - reach.xy;
    float2 high = center.xy + reach.xy;
    if (screen.parallel == 0.0f)
    {
        // Each side's slope is greatest at one of the two depths. In a box that
        // crosses the camera's plane, the near one is endless: its rectangle ends only on the sides that do not reach across the view's axis.
        const float invNear = rcp(max(nearDepth, 1.0e-20f));
        const float invFar = rcp(max(farDepth, 1.0e-20f));
        low *= select(low < 0.0f, invNear, invFar);
        high *= select(high < 0.0f, invFar, invNear);
    }
    const float2 a = (low - screen.origin) * screen.invPerPixel;
    const float2 b = (high - screen.origin) * screen.invPerPixel;
    // Pixel p is sampled at p + 0.5. The margin holds what rounding moves an edge by.
    const float margin = 1.0f / 64.0f;
    pixelMin = int2(max(ceil(min(a, b) - (0.5f + margin)), float2(screen.pixelMin)));
    pixelMax = int2(min(floor(max(a, b) - (0.5f - margin)), float2(screen.pixelMax)));
    nearDepth = max(nearDepth, 0.0f);
    return !(farDepth <= 0.0f) && all(pixelMin <= pixelMax);
}

VoxelRasterCubeRays VoxelRasterBuildCubeRays(in const VoxelRasterCube cube)
{
    const float3 acrossX = cross(cube.edgeY, cube.edgeZ);
    const float3 acrossY = cross(cube.edgeZ, cube.edgeX);
    const float3 acrossZ = cross(cube.edgeX, cube.edgeY);
    const float invVolume = rcp(dot(cube.edgeX, acrossX));
    VoxelRasterCubeRays rays;
    rays.origin = float3(dot(cube.corner, acrossX), dot(cube.corner, acrossY), dot(cube.corner, acrossZ)) * -invVolume;
    rays.perX = float3(acrossX.x, acrossY.x, acrossZ.x) * invVolume;
    rays.perY = float3(acrossX.y, acrossY.y, acrossZ.y) * invVolume;
    rays.perDepth = float3(acrossX.z, acrossY.z, acrossZ.z) * invVolume;
    return rays;
}

// False for a cube no ray can be made for: a place that is not a number or is infinite, or no volume. The sum is then infinite, not a
// number, or 0. The bits are tested: a comparison of floats may be compiled as if they were always numbers.
bool VoxelRasterRaysUsable(in const VoxelRasterCubeRays rays)
{
    const float sum = dot(abs(rays.origin) + abs(rays.perX) + abs(rays.perY) + abs(rays.perDepth), 1.0f);
    return asuint(sum) - 1u < 0x7F7FFFFFu;
}

void VoxelRasterPixelRay(in const VoxelRasterScreen screen, in const VoxelRasterCubeRays rays, uint2 pixel, out float3 origin, out float3 direction)
{
    const float2 plane = screen.origin + (float2(pixel) + 0.5f) * screen.perPixel;
    const float3 aside = plane.x * rays.perX + plane.y * rays.perY;
    origin = rays.origin + screen.parallel * aside;
    direction = rays.perDepth + (1.0f - screen.parallel) * aside;
}

// The depth at which the ray enters the first occupied cell; negative for none. It walks the cells of the occupied bounds.
// cellIndex is that cell (x + 4y + 16z). Do not work it out again from the depth: that rounds across the face the ray entered by.
float VoxelRasterFirstCell(float3 origin, float3 direction, uint2 cells, uint activeBounds, out uint cellIndex)
{
    const float3 cellMin = float3(VoxelRasterBoundsMin(activeBounds));
    const float3 cellMax = float3(VoxelRasterBoundsEnd(activeBounds));
    cellIndex = 0u;
#if CLOD_VOXEL_RASTER_METRICS
    g_voxelRasterCellSteps = 0u;
#endif
    const float3 inv = rcp(select(abs(direction) < 1.0e-12f, 1.0e-12f, direction));
    const float3 low = (cellMin - origin) * inv;
    const float3 high = (cellMax - origin) * inv;
    const float3 enter = min(low, high);
    const float3 leave = max(low, high);
    float depth = max(max(enter.x, enter.y), max(enter.z, 0.0f));
    // A millionth short: the steps below add up to the far face only up to rounding, and a step past it would name a cell of another row.
    const float end = min(leave.x, min(leave.y, leave.z)) * (1.0f - 1.0e-6f);
    if (depth >= end)
    {
        return -1.0f;
    }
    const float3 cell = clamp(floor(origin + direction * depth), cellMin, cellMax - 1.0f);
    const bool3 up = inv > 0.0f;
    float3 next = (cell + select(up, 1.0f, 0.0f) - origin) * inv;
    const float3 step = abs(inv);
    const int3 indexStep = select(up, int3(1, 4, 16), int3(-1, -4, -16));
    int index = int(dot(cell, float3(1.0f, 4.0f, 16.0f)));
    // A ray crosses at most ten cells of a cube.
    [loop]
    for (uint i = 0u; i < 10u; ++i)
    {
#if CLOD_VOXEL_RASTER_METRICS
        ++g_voxelRasterCellSteps;
#endif
        if ((((index & 32) != 0 ? cells.y : cells.x) >> (index & 31)) & 1u)
        {
            cellIndex = uint(index) & 63u;
            return depth;
        }
        depth = min(next.x, min(next.y, next.z));
        if (depth >= end)
        {
            break;
        }
        if (depth == next.x)
        {
            next.x += step.x;
            index += indexStep.x;
        }
        else if (depth == next.y)
        {
            next.y += step.y;
            index += indexStep.y;
        }
        else
        {
            next.z += step.z;
            index += indexStep.z;
        }
    }
    return -1.0f;
}

// Where the cells of a small, distant cube are on the screen: a cell's middle is at at.xy / at.z in pixel indices, with
// at = first + x * perX + y * perY + z * perZ, and a pixel its ray can hit is at most reach away from it.
struct VoxelRasterCellPlaces
{
    float3 first;    // cell (0, 0, 0)
    float3 perX;
    float3 perY;
    float3 perZ;
    float2 reach;
};

// A point or an edge of the view in pixel indices times its depth (perspective), or in pixel indices (orthographic: point's third is 1, an edge's 0).
float3 VoxelRasterToPixels(in const VoxelRasterScreen screen, float3 v, float isPoint)
{
    const float weight = screen.parallel != 0.0f ? isPoint : v.z;
    return float3(v.xy * screen.invPerPixel - weight * (screen.origin * screen.invPerPixel + 0.5f), weight);
}

// False when the cube is too near: its cells then differ in size on the screen, and one reach does not hold for all of them.
bool VoxelRasterPlaceCells(in const VoxelRasterScreen screen, in const VoxelRasterCube cube, out VoxelRasterCellPlaces places)
{
    places.perX = VoxelRasterToPixels(screen, cube.edgeX, 0.0f);
    places.perY = VoxelRasterToPixels(screen, cube.edgeY, 0.0f);
    places.perZ = VoxelRasterToPixels(screen, cube.edgeZ, 0.0f);
    const float3 halfCell = (places.perX + places.perY + places.perZ) * 0.5f;
    places.first = VoxelRasterToPixels(screen, cube.corner, 1.0f) + halfCell;
    const float3 middle = places.first + halfCell * 3.0f;
    // Half the cube's extent in depth, as a share of its distance: by about that a cell's size differs from the middle one's.
    const float depthShare = 2.0f * (abs(places.perX.z) + abs(places.perY.z) + abs(places.perZ.z)) / middle.z;
    const float2 slope = middle.xy / middle.z;
    const float2 extent = abs(places.perX.xy - slope * places.perX.z) + abs(places.perY.xy - slope * places.perY.z) + abs(places.perZ.xy - slope * places.perZ.z);
    places.reach = extent * (0.5f / middle.z) * (1.0f + 4.0f * depthShare) + 1.0f / 64.0f;
    return middle.z > 0.0f && depthShare < 1.0f / 32.0f;
}

// The pixels of the cube's rectangle whose rays can hit a cell. None when low is past high.
void VoxelRasterCellPixels(in const VoxelRasterCellPlaces places, float3 cell, int2 rectMin, int2 rectMax, out int2 low, out int2 high)
{
    const float3 at = places.first + cell.x * places.perX + cell.y * places.perY + cell.z * places.perZ;
    const float2 middle = at.xy * rcp(at.z);
    low = max(int2(ceil(middle - places.reach)), rectMin);
    high = min(int2(floor(middle + places.reach)), rectMax);
}

// The depth at which the ray enters one cell; negative when it passes it by.
float VoxelRasterEnterCell(float3 origin, float3 direction, float3 cellMiddle)
{
    const float3 inv = rcp(select(abs(direction) < 1.0e-12f, 1.0e-12f, direction));
    const float3 middle = (cellMiddle - origin) * inv;
    const float3 extent = abs(inv) * 0.5f;
    const float3 enter = middle - extent;
    const float3 leave = middle + extent;
    const float depth = max(enter.x, max(enter.y, enter.z));
    return depth < min(leave.x, min(leave.y, leave.z)) ? depth : -1.0f;
}

// The occupied cell whose center is nearest to a point in cell coordinates; pointInCells moves into it. For a pixel whose ray, rounded
// another way than the rasterizer's, passes the cell by.
uint VoxelRasterNearestCell(uint2 cells, inout float3 pointInCells)
{
    uint nearest = 0u;
    float nearestDistance = 3.402823e+38f;
    [loop]
    for (uint cell = 0u; cell < 64u; ++cell)
    {
        if (((cell < 32u ? cells.x : cells.y) >> (cell & 31u)) & 1u)
        {
            const float3 offset = float3(cell & 3u, (cell >> 2u) & 3u, cell >> 4u) + 0.5f - pointInCells;
            const float distance = dot(offset, offset);
            if (distance < nearestDistance)
            {
                nearestDistance = distance;
                nearest = cell;
            }
        }
    }
    const float3 low = float3(nearest & 3u, (nearest >> 2u) & 3u, nearest >> 4u);
    pointInCells = clamp(pointInCells, low, low + 1.0f);
    return nearest;
}

#endif // CLOD_VOXEL_RASTER_CUBE_HLSLI
