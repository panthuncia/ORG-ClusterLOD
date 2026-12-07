#pragma once

#include <cstdint>
#include <initializer_list>
#include <string_view>

namespace org { class RenderPassBuilder; }

// CLod's shader interfaces (org::modules::IShaderInterfaceService): the host code CLod's shaders call (its scene, deformation
// and material data), which the host implements. CLod owns the ids and versions them (a change to the functions or to what a pass expects of them is a new id).
// The host registers each id it implements with the resources its HLSL reads by name, the access each needs, and the include
// path; CLod's passes declare exactly that list (DeclareCLodShaderInterfaces), so CLod never names the host's material data.
//
// Today (contract step 1) the lists are exactly what CLod's passes declared by name before, so no declaration changes. The HLSL
// is unchanged: CLod's shaders include the host/clod_material*.hlsli paths, and some (clodResolveCommon.hlsli, utilities.hlsli,
// terrainCommon.hlsli) still read the host's buffers directly. Stage 5 moves those remaining raw reads behind these interfaces.
//
// A host that implements none of them gets no declarations for them: the passes declare nothing of the host's material data
// (logged once per id). The shaders still read the host's names, so until stage 5 such a host must name those resources
// itself; BasicRenderer always registers all of them (RegisterBrCLodShaderInterfaces).
namespace clod {

	// host/clod_scene.hlsli: the host's draw records, instance transforms and coarse culling bounds, returned as CLod's types
	// (clodSceneTypes.hlsli). Every pass that reads the scene declares it; a host must implement it.
	inline constexpr std::string_view kShaderInterfaceScene = "clod.scene.v1";
	// host/clod_deformation.hlsli: skinning slots and bone matrices. Passes that skin declare it; a host without skinned
	// meshes need not implement it.
	inline constexpr std::string_view kShaderInterfaceDeformation = "clod.deformation.v1";
	// Procedural wind's visible skeleton membership (one uint per instance transform, nonzero for an instance whose wind
	// animation is live), which the wind bounds and skin caches read. Its one resource is the membership buffer; the caches'
	// passes read it, when a cache is on, through a descriptor index they pass in their root constants. Optional.
	inline constexpr std::string_view kShaderInterfaceDeformationWind = "clod.deformation.wind.v1";

	// host/clod_material.hlsli: binning and cluster setup (ClodHostMaterialBin, ClodHostRasterBucket, ClodHostRasterMaterial,
	// the host's material row accessor). Passes that only resolve a slot to the host's material row.
	inline constexpr std::string_view kShaderInterfaceMaterial = "clod.material.v1";
	// host/clod_material_raster.hlsli: raster flags and the rasterizers' alpha tests (hardware and software raster, culling,
	// raster bucketing, Reyes classification). The alpha tests read the material row and its textures' residency and record
	// texture streaming feedback.
	inline constexpr std::string_view kShaderInterfaceMaterialRaster = "clod.material.raster.v1";
	// host/clod_material_ray.hlsli: the ray tracing any-hit alpha test, micromap identity and the alpha-test mip requests the
	// BVH build makes.
	inline constexpr std::string_view kShaderInterfaceMaterialRay = "clod.material.ray.v1";
	// host/clod_material_displacement.hlsli: Reyes geometric displacement of non-terrain patches (the displacement material and
	// the textures it samples).
	inline constexpr std::string_view kShaderInterfaceMaterialDisplacement = "clod.material.displacement.v1";
	// host/clod_material_displacement.hlsli, terrain part: terrain patches displaced from the host's terrain material (with the
	// layers' shading parameters) and its runtime virtual texture. The displacement reads resident height pages (marking them
	// visited, which keeps them resident) and, with telemetry, counts into the RVT's statistics; it never requests pages, which
	// the material evaluation of the same surface does.
	// Separate from clod.material.displacement.v1 because Reyes split displaces without it; a host without terrain does not
	// register it.
	inline constexpr std::string_view kShaderInterfaceMaterialDisplacementTerrain = "clod.material.displacement.terrain.v1";
	// host/clod_material_resolve.hlsli: the host's material evaluated on the geometry CLod fetched for a visibility key
	// (ClodHostEvaluateSurface, CLodShaders/include/clodSurface.hlsli), and on a forward transparent fragment's raster outputs.
	// CLod's deep visibility resolve and AVBOIT rasters declare it.
	inline constexpr std::string_view kShaderInterfaceMaterialResolve = "clod.material.resolve.v2";
	// host/clod_material_shade.hlsli: what a resolved surface (clod.material.resolve.v2's ClodHostSurface) looks like to light
	// passing through it and to the camera: its opacity, its transmission tint and the radiance the host's lighting gives it
	// (ClodHostShadeSurface), with the lighting switches as arguments. CLod's AVBOIT shading raster and deep visibility resolve
	// declare it; the occupancy and capture rasters call only the opacity and tint, which read the surface alone. The host
	// lists what its light loop reads.
	inline constexpr std::string_view kShaderInterfaceMaterialShade = "clod.material.shade.v1";
	// The compact material evaluation rows clodResolveCommon.hlsli reads under VISUTIL_USE_COMPACT_MATERIAL_EVAL. Only the two
	// Reyes patch rasterizers declare them today, and their HLSL does not read them; kept so their declarations stay exact.
	// Stage 5 drops it or gives it a reader.
	inline constexpr std::string_view kShaderInterfaceMaterialResolveCompact = "clod.material.resolve.compact.v1";

	inline constexpr std::string_view kShaderInterfaces[] = {
		kShaderInterfaceScene, kShaderInterfaceDeformation, kShaderInterfaceDeformationWind, kShaderInterfaceMaterial, kShaderInterfaceMaterialRaster, kShaderInterfaceMaterialRay,
		kShaderInterfaceMaterialDisplacement, kShaderInterfaceMaterialDisplacementTerrain, kShaderInterfaceMaterialResolve,
		kShaderInterfaceMaterialShade, kShaderInterfaceMaterialResolveCompact,
	};

	// How a pass uses the interfaces it declares.
	enum class CLodShaderInterfaceUse : uint8_t {
		Full,      // every resource the host lists
		ReadsOnly, // the shader-resource and constant-buffer ones: the pass's use never writes what the interface lists
	};

	// Declares on a pass the resources the host lists for each id (through CLodShaderInterfaceService, CLodHost.h), each
	// resource once. An id the host does not implement declares nothing (logged once); the return is then false.
	bool DeclareCLodShaderInterfaces(org::RenderPassBuilder& builder, std::initializer_list<std::string_view> ids,
		CLodShaderInterfaceUse use = CLodShaderInterfaceUse::Full);

	// The wind membership buffer's name (clod.deformation.wind.v1's resource), empty when the host has none.
	std::string_view CLodWindMembershipResource();

} // namespace clod
