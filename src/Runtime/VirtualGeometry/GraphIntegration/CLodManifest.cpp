#include "VirtualGeometry/GraphIntegration/CLodManifest.h"

#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

#include <ORGClusterLOD/Runtime/CLodAnchors.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>

namespace org::clod {

	namespace {
		struct CLodImport {
			std::string_view logical;
			bool required;
		};

		// Naming the constant (CLodResourceNames.h) makes a misspelt row fail to compile; its value is the logical name.
#define CLOD_REQUIRED(name) CLodImport{ name, true }
#define CLOD_OPTIONAL(name) CLodImport{ name, false }

		// Each role lists the CLodIn constants the passes it builds declare. A role whose passes depend on options lists the union
		// over them. Required: what the role's passes use whenever it builds any, which the host must register (its cameras);
		// the scene and skinning data every role's culling and rasters read); everything else is optional. The host's material
		// data is not an import: the passes declare it through the host's material shader interfaces (below).
		//
		// The pass sets, from CLodRasterPipeline::GatherStructuralPasses and the variants' ICLodPipelineVariant hooks:
		// - Core (CLodExtension, two-pass visibility): culling (compute or work graph), Reyes, raster bucket compaction, the
		//   hardware, software and voxel cluster raster, Reyes patch raster (CLodVisibilityVariant), the per-view linear depth
		//   copy, and with unified culling the ray tracing scene build and ray traced visibility (CLodRayTracingVariant hands
		//   them to core's pass list, so they run under core's manifest).
		// - Alpha (CLodAlphaVariant, single-pass deep visibility): culling, Reyes, raster bucket compaction, the hardware cluster
		//   raster in its occupancy, AVBOIT and shading modes, Reyes deep visibility raster, and the deep visibility resolve.
		// - Shadow (CLodShadowVariant, two-pass into the virtual shadow map): culling, Reyes (Reyes raster mode), raster bucket
		//   compaction, the hardware, software and voxel cluster raster, Reyes shadow raster, and the page management passes.
		// - RayTracing (CLodRayTracingVariant with its own view, cull-only): culling and the ray tracing passes. Over core's
		//   culling it builds no passes, so its manifest is never checked.

		constexpr CLodImport kCoreImports[] = {
			CLOD_REQUIRED(org::clod::in::view::Cameras),
			CLOD_REQUIRED(org::clod::in::scene::DrawRecords),
			CLOD_REQUIRED(org::clod::in::scene::InstanceTransforms),
			CLOD_REQUIRED(org::clod::in::scene::SkinnedAssemblyPlacements),
			CLOD_REQUIRED(org::clod::in::deformation::SkinningInstances),
			CLOD_REQUIRED(org::clod::in::deformation::BoneTransforms),
			CLOD_REQUIRED(org::clod::in::deformation::InverseSkinMatrices),
			CLOD_OPTIONAL(org::clod::in::deformation::WindSkeletonMembership), // with a wind cache on (culling, software raster)
			CLOD_OPTIONAL(org::clod::in::view::PrimaryVisibility), // ray traced primary visibility, with unified culling
			CLOD_OPTIONAL(org::clod::in::outputs::ProjectedDepth),
			CLOD_OPTIONAL(org::clod::in::outputs::DeviceDepth),
			CLOD_OPTIONAL(org::clod::in::outputs::DebugVisualization),
		};

		constexpr CLodImport kAlphaImports[] = {
			CLOD_REQUIRED(org::clod::in::view::Cameras),
			CLOD_REQUIRED(org::clod::in::scene::DrawRecords),
			CLOD_REQUIRED(org::clod::in::scene::InstanceTransforms),
			CLOD_REQUIRED(org::clod::in::scene::SkinnedAssemblyPlacements),
			CLOD_REQUIRED(org::clod::in::deformation::SkinningInstances),
			CLOD_REQUIRED(org::clod::in::deformation::BoneTransforms),
			CLOD_REQUIRED(org::clod::in::deformation::InverseSkinMatrices),
			CLOD_OPTIONAL(org::clod::in::deformation::WindSkeletonMembership), // with a wind cache on (culling, software raster)
			CLOD_OPTIONAL(org::clod::in::outputs::HDRColor),
			CLOD_OPTIONAL(org::clod::in::outputs::DebugVisualization),
		};

		constexpr CLodImport kShadowImports[] = {
			CLOD_REQUIRED(org::clod::in::view::Cameras),
			CLOD_REQUIRED(org::clod::in::scene::DrawRecords),
			CLOD_REQUIRED(org::clod::in::scene::InstanceTransforms),
			CLOD_REQUIRED(org::clod::in::scene::SkinnedAssemblyPlacements),
			CLOD_REQUIRED(org::clod::in::deformation::SkinningInstances),
			CLOD_REQUIRED(org::clod::in::deformation::BoneTransforms),
			CLOD_REQUIRED(org::clod::in::deformation::InverseSkinMatrices),
			CLOD_OPTIONAL(org::clod::in::deformation::WindSkeletonMembership), // with a wind cache on (culling, software raster)
			CLOD_OPTIONAL(org::clod::in::outputs::DebugVisualization),
		};

		constexpr CLodImport kRayTracingImports[] = {
			CLOD_REQUIRED(org::clod::in::view::Cameras),
			CLOD_REQUIRED(org::clod::in::scene::DrawRecords),
			CLOD_REQUIRED(org::clod::in::scene::InstanceTransforms),
			CLOD_REQUIRED(org::clod::in::scene::SkinnedAssemblyPlacements),
			CLOD_REQUIRED(org::clod::in::deformation::SkinningInstances),
			CLOD_REQUIRED(org::clod::in::deformation::BoneTransforms),
			CLOD_REQUIRED(org::clod::in::deformation::InverseSkinMatrices),
			CLOD_OPTIONAL(org::clod::in::deformation::WindSkeletonMembership), // with a wind cache on (culling, software raster)
			CLOD_OPTIONAL(org::clod::in::view::PrimaryVisibility), // ray traced primary visibility, when it is on
			CLOD_OPTIONAL(org::clod::in::outputs::DebugVisualization),
		};

#undef CLOD_OPTIONAL
#undef CLOD_REQUIRED

		// The material shader interfaces each role's passes declare (the passes in the comment above). Core runs every Reyes pass
		// (classify, split, raster work build, patch raster, work graph Reyes culling) and, with unified culling, the ray
		// tracing scene build and visibility. Alpha has no ray tracing passes; its Reyes raster is the deep visibility one, its
		// deep visibility resolve reads the resolve interface, and its AVBOIT shading raster and deep visibility resolve shade
		// through clod.material.shade. Shadow's Reyes raster is the shadow one. The ray tracing view's culling does not run Reyes.
		constexpr std::string_view kCoreInterfaces[] = {
			kShaderInterfaceMaterial, kShaderInterfaceMaterialRaster, kShaderInterfaceMaterialRay,
			kShaderInterfaceMaterialDisplacement, kShaderInterfaceMaterialResolve,
		};
		constexpr std::string_view kAlphaInterfaces[] = {
			kShaderInterfaceMaterial, kShaderInterfaceMaterialRaster, kShaderInterfaceMaterialDisplacement, kShaderInterfaceMaterialResolve,
			kShaderInterfaceMaterialShade,
		};
		constexpr std::string_view kShadowInterfaces[] = {
			kShaderInterfaceMaterial, kShaderInterfaceMaterialRaster, kShaderInterfaceMaterialDisplacement, kShaderInterfaceMaterialResolve,
		};
		constexpr std::string_view kRayTracingInterfaces[] = {
			kShaderInterfaceMaterial, kShaderInterfaceMaterialRaster, kShaderInterfaceMaterialRay,
		};

		const char* ModuleName(CLodManifestRole role)
		{
			switch (role) {
			case CLodManifestRole::Core: return "CLod";
			case CLodManifestRole::Alpha: return "CLodAlpha";
			case CLodManifestRole::Shadow: return "CLodShadow";
			case CLodManifestRole::RayTracing: return "CLodRayTracing";
			case CLodManifestRole::StreamingTail: return "CLodStreamingTail";
			}
			return "CLod";
		}

		void AddImports(org::ModuleManifest& manifest, std::initializer_list<std::span<const CLodImport>> lists)
		{
			for (const auto list : lists) {
				for (const CLodImport& import : list) {
					manifest.imports.push_back({ .logical = std::string(import.logical), .required = import.required });
				}
			}
		}
	} // namespace

	org::ModuleManifest MakeCLodManifest(CLodManifestRole role)
	{
		org::ModuleManifest manifest;
		manifest.module = ModuleName(role);
		switch (role) {
		case CLodManifestRole::Core:
			AddImports(manifest, { kCoreImports });
			for (const auto anchor : kAnchors) manifest.anchorsExported.emplace_back(anchor);
			for (const auto anchor : kAnchorsUsed) manifest.anchorsUsed.emplace_back(anchor);
			break;
		case CLodManifestRole::Alpha:
			AddImports(manifest, { kAlphaImports });
			manifest.anchorsUsed.emplace_back(kAnchorDepthPyramidPhase2);
			break;
		case CLodManifestRole::Shadow: AddImports(manifest, { kShadowImports }); break;
		case CLodManifestRole::RayTracing:
			AddImports(manifest, { kRayTracingImports });
			manifest.anchorsUsed.emplace_back(kAnchorDepthPyramidPhase2);
			break;
		case CLodManifestRole::StreamingTail: break;
		}
		return manifest;
	}

	std::span<const std::string_view> CLodShaderInterfacesUsed(CLodManifestRole role)
	{
		switch (role) {
		case CLodManifestRole::Core: return kCoreInterfaces;
		case CLodManifestRole::Alpha: return kAlphaInterfaces;
		case CLodManifestRole::Shadow: return kShadowInterfaces;
		case CLodManifestRole::RayTracing: return kRayTracingInterfaces;
		case CLodManifestRole::StreamingTail: break;
		}
		return {};
	}

} // namespace org::clod
