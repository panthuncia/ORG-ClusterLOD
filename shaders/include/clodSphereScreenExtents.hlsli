#ifndef __SPHERE_SCREEN_EXTENTS_HLSLI__
#define __SPHERE_SCREEN_EXTENTS_HLSLI__

//============================================================================
// sphere_screen_extents
//============================================================================
// The exact screen extents [left, bottom, right, top] in normalized device
// coordinates (y up, not clamped to [-1, 1]) of a sphere in view space, whose
// camera looks down -z. The projection must be a symmetric perspective with
// w = -z; only its two scales are read. A sphere that reaches the camera's
// plane has no finite extents: the whole screen is returned for it.
// Based on "2D Polyhedral Bounds of a Clipped Perspective-Projected 3D Sphere":
// http://jcgt.org/published/0002/02/05/paper.pdf
float4 sphere_screen_extents(const float3 center, float radius, const float4x4 proj)
{
    const float depth = -center.z;
    if (depth <= radius)
    {
        return float4(-1.0f, -1.0f, 1.0f, 1.0f);
    }
    const float2 tangentLength = sqrt(center.xy * center.xy + (depth - radius) * (depth + radius));
    const float2 scale = float2(proj[0].x, proj[1].y);
    const float2 leftBottom = (center.xy * tangentLength - depth * radius) * scale / (depth * tangentLength + center.xy * radius);
    const float2 rightTop = (center.xy * tangentLength + depth * radius) * scale / (depth * tangentLength - center.xy * radius);
    return float4(leftBottom, rightTop);
}
//----------------------------------------------------------------------------

float4 sphere_screen_extents_ortho(float3 vsPos, float radius, float4x4 proj)
{
    float3 vsMin = vsPos - radius;
    float3 vsMax = vsPos + radius;

    float4 csMin = mul(float4(vsMin, 1.0f), proj);
    float4 csMax = mul(float4(vsMax, 1.0f), proj);

    float left = min(csMin.x, csMax.x);
    float right = max(csMin.x, csMax.x);
    float bottom = min(csMin.y, csMax.y);
    float top = max(csMin.y, csMax.y);

    return float4(left, bottom, right, top);
}

#endif // __SPHERE_SCREEN_EXTENTS_HLSLI__