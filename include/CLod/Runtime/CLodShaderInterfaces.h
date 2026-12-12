#pragma once

#include <cstdint>
#include <initializer_list>
#include <string_view>

namespace org { class RenderPassBuilder; }

// CLod's shader interfaces (org::modules::IShaderInterfaceService): the host code CLod's shaders call to evaluate its materials,
// which the host implements. CLod owns the ids, which carry no version: an interface changes in place, with its host
// implementations in the same commit, and a change of meaning changes a signature, so a stale host fails to compile. The host
// registers each material id it implements with the resources its HLSL reads by name, the access each needs, and the include
// path; CLod's passes declare exactly that list (DeclareCLodShaderInterfaces), so CLod never names the host's material data,
// whose resources follow the host's material model.
//
// The host's scene and skinning data are not interface lists: they are imports (CLodIn::Scene, CLodIn::Deformation,
// CLodResourceNames.h) that CLod's passes declare themselves (DeclareCLodSceneImports, DeclareCLodDeformationImports) and the
// host binds to its own buffers. The host still implements their HLSL (CLodHost/clod_scene.hlsli, CLodHost/clod_deformation.hlsli),
// reading those buffers by either name of the binding.
//
// A host that implements none of the material interfaces gets no declarations for them: the passes declare nothing of the
// host's material data (logged once per id). BasicRenderer registers all of them (RegisterBrCLodShaderInterfaces).
namespace clod {

	// The HLSL contracts of the host's scene and skinning (CLodHost/clod_scene.hlsli: draw records, instance transforms and coarse
	// culling bounds, returned as CLod's types from clodSceneTypes.hlsli; CLodHost/clod_deformation.hlsli: skinning slots and bone
	// matrices). Their resources are CLod's imports, so a host registers no interface for them.
	inline constexpr std::string_view kShaderInterfaceScene = "clod.scene";
	inline constexpr std::string_view kShaderInterfaceDeformation = "clod.deformation";

	// CLodHost/clod_material.hlsli: binning and cluster setup (ClodHostMaterialBin, ClodHostRasterBucket, ClodHostRasterMaterial,
	// the host's material row accessor). Passes that only resolve a slot to the host's material row.
	inline constexpr std::string_view kShaderInterfaceMaterial = "clod.material";
	// CLodHost/clod_material_raster.hlsli: raster flags and the rasterizers' alpha tests (hardware and software raster, culling,
	// raster bucketing, Reyes classification). The alpha tests read the material row and its textures' residency and record
	// texture streaming feedback. The host names the UV set each raster material's alpha test samples (ClodHostCoverageUvSet),
	// and CLod decodes that stream. The hardware rasterizer's pixel shaders hand the host's coverage hook (ClodHostRasterCoverage) a
	// raster sample (shaders/include/clodRasterSample.hlsli): that UV set, plus the position, instance and UV sets a bucket's host
	// defines ask for (CLOD_HOST_RASTER_SAMPLE_REQUIREMENTS); the software rasterizer hands its per-sample hook
	// (ClodHostAlphaTestFailed) the same sample, with the triangle's screen gradients.
	inline constexpr std::string_view kShaderInterfaceMaterialRaster = "clod.material.raster";
	// CLodHost/clod_material_ray.hlsli: the ray tracing any-hit alpha test, micromap identity and the alpha-test mip requests the
	// BVH build makes. The alpha test takes the raster sample at the hit (clodRasterSample.hlsli), its gradients the ray cone's,
	// with the fields the host asks for per raster material at run time (ClodHostRaySampleRequirements).
	inline constexpr std::string_view kShaderInterfaceMaterialRay = "clod.material.ray";
	// CLodHost/clod_material_displacement.hlsli: Reyes geometric displacement of non-terrain patches (the displacement material and
	// the textures it samples).
	inline constexpr std::string_view kShaderInterfaceMaterialDisplacement = "clod.material.displacement";
	// CLodHost/clod_material_displacement.hlsli, terrain part: terrain patches displaced from the host's terrain material (with the
	// layers' shading parameters) and its runtime virtual texture. The displacement reads resident height pages (marking them
	// visited, which keeps them resident) and, with telemetry, counts into the RVT's statistics; it never requests pages, which
	// the material evaluation of the same surface does.
	// Separate from clod.material.displacement because Reyes split displaces without it; a host without terrain does not
	// register it.
	inline constexpr std::string_view kShaderInterfaceMaterialDisplacementTerrain = "clod.material.displacement.terrain";
	// CLodHost/clod_material_resolve.hlsli: the host's material evaluated on the geometry CLod fetched for a visibility key
	// (ClodHostEvaluateSurface, CLodShaders/include/clodSurface.hlsli), or only its throughput (ClodHostEvaluateThroughput,
	// AVBOIT's occupancy and capture rasters), and on a forward transparent fragment's raster outputs. CLod's deep visibility
	// resolve and AVBOIT rasters declare it.
	inline constexpr std::string_view kShaderInterfaceMaterialResolve = "clod.material.resolve";
	// CLodHost/clod_material_shade.hlsli: what a resolved surface (clod.material.resolve's ClodHostSurface) looks like to light
	// passing through it and to the camera: its per-channel throughput (ClodHostSurfaceThrough) and the radiance the host's
	// lighting gives it, premultiplied by its coverage (ClodHostShadeSurface), with the lighting switches as arguments. These are
	// oit.fragment's two values. CLod's AVBOIT shading raster and deep visibility resolve declare it, and so do the occupancy and
	// capture rasters, which call none of it (they take clod.material.resolve's ClodHostEvaluateThroughput) but whose
	// evaluation reads what the host lists here for its surfaces. The host lists what its light loop reads.
	inline constexpr std::string_view kShaderInterfaceMaterialShade = "clod.material.shade";

	// The interfaces a host registers.
	inline constexpr std::string_view kShaderInterfaces[] = {
		kShaderInterfaceMaterial, kShaderInterfaceMaterialRaster, kShaderInterfaceMaterialRay, kShaderInterfaceMaterialDisplacement,
		kShaderInterfaceMaterialDisplacementTerrain, kShaderInterfaceMaterialResolve, kShaderInterfaceMaterialShade,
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

	// Declares the host's scene (CLodIn::Scene) on a pass whose shaders read it through CLodHost/clod_scene.hlsli.
	void DeclareCLodSceneImports(org::RenderPassBuilder& builder);
	// Declares the host's skinning data (CLodIn::Deformation, but the optional wind membership) on a pass whose shaders skin
	// through CLodHost/clod_deformation.hlsli. Such a pass also declares the scene, whose draw records skinning reads.
	void DeclareCLodDeformationImports(org::RenderPassBuilder& builder);

} // namespace clod
