#ifndef __SGGX_COMMON_HLSLI__
#define __SGGX_COMMON_HLSLI__

#ifndef SGGX_PI
#define SGGX_PI 3.14159265358979323846f
#endif

void SGGXBuildOrthonormalBasis(float3 direction, out float3 tangent, out float3 bitangent)
{
    direction = normalize(dot(direction, direction) > 1.0e-12f ? direction : float3(0.0f, 0.0f, 1.0f));
    const float3 helper = abs(direction.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f) : float3(0.0f, 1.0f, 0.0f);
    tangent = normalize(cross(helper, direction));
    bitangent = cross(direction, tangent);
}

float3 SGGXMul(float3 sDiag, float3 sOff, float3 v)
{
    return float3(
        sDiag.x * v.x + sOff.x * v.y + sOff.y * v.z,
        sOff.x * v.x + sDiag.y * v.y + sOff.z * v.z,
        sOff.y * v.x + sOff.z * v.y + sDiag.z * v.z);
}

float3 SGGXDecodeOctAxis(float2 encoded)
{
    float3 axis = float3(encoded.xy, 1.0f - abs(encoded.x) - abs(encoded.y));
    if (axis.z < 0.0f)
    {
        const float2 axisSign = float2(axis.x >= 0.0f ? 1.0f : -1.0f, axis.y >= 0.0f ? 1.0f : -1.0f);
        const float2 folded = (1.0f - abs(axis.yx)) * axisSign;
        axis.xy = folded;
    }
    return normalize(dot(axis, axis) > 1.0e-12f ? axis : float3(0.0f, 0.0f, 1.0f));
}

float3 SGGXMulAxial(float4 sggxAxisAndSigmas, float3 v)
{
    const float3 axis = SGGXDecodeOctAxis(sggxAxisAndSigmas.xy);
    const float sigmaPerp = max(sggxAxisAndSigmas.z, 1.0e-4f);
    const float sigmaParallel = max(sggxAxisAndSigmas.w, 1.0e-4f);
    const float sp2 = sigmaPerp * sigmaPerp;
    const float sa2 = sigmaParallel * sigmaParallel;
    return sp2 * v + (sa2 - sp2) * axis * dot(axis, v);
}

float SGGXDet(float3 sDiag, float3 sOff)
{
    const float sxx = sDiag.x;
    const float syy = sDiag.y;
    const float szz = sDiag.z;
    const float sxy = sOff.x;
    const float sxz = sOff.y;
    const float syz = sOff.z;
    return sxx * (syy * szz - syz * syz) - sxy * (sxy * szz - sxz * syz) + sxz * (sxy * syz - sxz * syy);
}

float3 SGGXDominantNormal(float3 sDiag, float3 sOff)
{
    float3 axis = float3(0.0f, 0.0f, 1.0f);
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        axis = normalize(SGGXMul(sDiag, sOff, axis));
    }
    return axis;
}

float3 SGGXDominantAxialNormal(float4 sggxAxisAndSigmas)
{
    return SGGXDecodeOctAxis(sggxAxisAndSigmas.xy);
}

// A microfacet normal visible from wi, from two uniform numbers (Heitz et al. 2015, "The SGGX microflake distribution"). The
// matrix S has sigmaPerp^2 across the axis and sigmaParallel^2 along it, so two of the paper's three vectors are known without
// subtracting products of S: t, perpendicular to the axis and wi, is an eigenvector; k completes the frame around wi. A flat
// cell (one sigma far below the other) keeps its precision this way.
float3 SGGXSampleVNDF(float4 sggxAxisAndSigmas, float3 wi, float u1, float u2)
{
    wi = normalize(dot(wi, wi) > 1.0e-12f ? wi : float3(0.0f, 0.0f, 1.0f));
    const float3 axis = SGGXDecodeOctAxis(sggxAxisAndSigmas.xy);
    const float sigmaPerp = max(sggxAxisAndSigmas.z, 1.0e-4f);
    const float sigmaParallel = max(sggxAxisAndSigmas.w, 1.0e-4f);
    const float sp2 = sigmaPerp * sigmaPerp;
    const float sa2 = sigmaParallel * sigmaParallel;

    const float cosAxis = dot(axis, wi);
    const float3 across = cross(axis, wi);
    const float sin2Axis = dot(across, across);
    float3 t, k;
    if (sin2Axis > 1.0e-10f)
    {
        t = across * rsqrt(sin2Axis);
        k = cross(wi, t);
    }
    else
    {
        // Along the axis every direction across wi is an eigenvector.
        SGGXBuildOrthonormalBasis(wi, t, k);
    }

    const float invSqrtSii = rsqrt(sp2 * sin2Axis + sa2 * cosAxis * cosAxis); // wi' S wi
    const float3 Si = sp2 * wi + ((sa2 - sp2) * cosAxis) * axis;              // S wi

    const float r = sqrt(saturate(u1));
    const float phi = 2.0f * SGGX_PI * u2;
    const float diskU = r * cos(phi);
    const float diskV = r * sin(phi);
    const float diskW = sqrt(max(0.0f, 1.0f - diskU * diskU - diskV * diskV));
    return normalize((diskU * sigmaPerp * sigmaParallel * invSqrtSii) * k + (diskV * sigmaPerp) * t + (diskW * invSqrtSii) * Si);
}

#endif
