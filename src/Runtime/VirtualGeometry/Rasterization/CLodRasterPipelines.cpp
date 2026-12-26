#include <ORGClusterLOD/Runtime/CLodRasterPipelines.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

#include <ORGClusterLOD/Runtime/CLodFeatures.h>
#include <ORGClusterLOD/Runtime/CLodRasterBucketTraits.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#if CLOD_WITH_TRANSPARENCY
#include <ORGTransparency/OitPhase.h>
#endif

namespace org::clod {

	namespace {

		using org::modules::PipelineShaderDefine;
		using org::modules::PipelineShaderSource;

		bool ReadTruthyEnvironmentFlag(const char* name) {
			char* value = nullptr;
			size_t valueSize = 0;
			if (_dupenv_s(&value, &valueSize, name) != 0 || value == nullptr) return false;
			const bool result = std::strcmp(value, "1") == 0 || _stricmp(value, "true") == 0 || _stricmp(value, "yes") == 0 ||
				_stricmp(value, "on") == 0;
			std::free(value);
			return result;
		}

		const PipelineShaderSource kRasterMesh{ L"CLodShaders/clusterRasterMesh.hlsl", L"ClusterLODBucketMSMain", L"ms_6_6" };

		void Prepend(std::vector<PipelineShaderDefine>& defines, const wchar_t* name) {
			defines.insert(defines.begin(), PipelineShaderDefine{ name, L"1" });
		}

		// AVBOIT's mesh passes: the pixel shaders fetch the fragment's triangle from the pass's cluster list and hand it to the host
		// (clodRasterSurfaceFetch.hlsli). A skinned bucket's fetch skins the triangle as the mesh shader did (PSO_CLOD_SKINNING);
		// without it the fetch reads the bind pose and resolves barycentrics against the wrong positions.
		void PrependAVBOITDefines(std::vector<PipelineShaderDefine>& defines, uint32_t flags) {
			if (CLodHostRasterBucketTraits(flags) & CLodRasterBucketTraitSkinned) Prepend(defines, L"PSO_CLOD_SKINNING");
			Prepend(defines, L"CLOD_AVBOIT_SURFACE_FETCH");
		}

		bool IsAVBOITKind(CLodRasterOutputKind kind) {
			return kind == CLodRasterOutputKind::AVBOITOccupancy || kind == CLodRasterOutputKind::AVBOIT ||
				kind == CLodRasterOutputKind::AVBOITShading;
		}

		// The rasters that shade their fragments through the host: AVBOIT's shading and deep visibility's capture.
		bool IsShadingKind(CLodRasterOutputKind kind) {
			return kind == CLodRasterOutputKind::AVBOITShading || kind == CLodRasterOutputKind::DeepVisibility;
		}

		// A shading variant bucket draws with its geometry flags' pipelines outside AVBOIT and deep visibility
		// (CLodRasterBucketTraitShadingVariant).
		uint32_t PassFlags(uint32_t flags, bool avboit) {
			return !avboit && CLodRasterBucketHasTrait(flags, CLodRasterBucketTraitShadingVariant) ? CLodHostRasterBucketGeometryFlags(flags) : flags;
		}

		org::modules::ModulePipeline RequestOrDeclare(const org::modules::GraphicsPipelineDesc& desc) {
			auto& service = org::clod::CLodPipelineService();
			if (auto pipeline = service.RequestPipeline(desc)) return pipeline;
			return service.DeclarePipeline(desc);
		}

		org::modules::ModulePipeline RequestOrDeclare(const org::modules::ComputePipelineDesc& desc) {
			auto& service = org::clod::CLodPipelineService();
			if (auto pipeline = service.RequestPipeline(desc)) return pipeline;
			return service.DeclarePipeline(desc);
		}

		// Variants by (service, kind, flags, wireframe, single view, host flags). The service's address does not tell two hosts, or
		// two devices of one host, apart: ReleaseCLodRasterPipelines empties the map between them.
		using VariantKey = std::tuple<const void*, uint32_t, uint32_t, bool, bool, uint32_t>;
		std::mutex g_variantsMutex;
		std::map<VariantKey, org::modules::ModulePipeline> g_variants;

		template<class Make>
		org::modules::ModulePipeline FindOrRequest(const VariantKey& key, Make&& make) {
			{
				std::lock_guard lock(g_variantsMutex);
				if (const auto found = g_variants.find(key); found != g_variants.end()) return found->second;
			}
			// Outside the lock: a request compiles nothing here, but a declaring fallback may.
			auto pipeline = RequestOrDeclare(make());
			if (!pipeline) return {};
			std::lock_guard lock(g_variantsMutex);
			return g_variants.try_emplace(key, std::move(pipeline)).first->second;
		}

	} // namespace

	void ReleaseCLodRasterPipelines() {
		std::map<VariantKey, org::modules::ModulePipeline> released;
		std::lock_guard lock(g_variantsMutex);
		released.swap(g_variants);
	}

	std::vector<PipelineShaderDefine> CLodRasterShaderDefines(uint32_t rasterFlags) {
		std::vector<PipelineShaderDefine> defines;
		// Diagnostic for page addressing bugs: identifies the exact page, segment and group whose addressing diverged. It costs
		// about 20% of hardware raster, so it is opt-in.
		static const bool sourceGroupValidation = ReadTruthyEnvironmentFlag("ORGCLOD_SOURCE_GROUP_VALIDATION");
		if (sourceGroupValidation) {
			defines.push_back({ L"CLOD_ENABLE_SOURCE_GROUP_VALIDATION", L"1" });
#if defined(CLOD_MESH_IDENTITY_VALIDATION) && CLOD_MESH_IDENTITY_VALIDATION
			// Validation builds only (CMake CLOD_MESH_IDENTITY_VALIDATION): also check each draw's host mesh identity.
			defines.push_back({ L"CLOD_MESH_IDENTITY_VALIDATION", L"1" });
#endif
		}
		for (auto& define : CLodHostRasterBucketDefines(rasterFlags)) defines.push_back(std::move(define));
		// Each in front of the last, so the order is the reverse of this list's.
		const uint32_t traits = CLodHostRasterBucketTraits(rasterFlags);
		if (traits & CLodRasterBucketTraitAlphaTest) Prepend(defines, L"PSO_ALPHA_TEST");
		if (traits & CLodRasterBucketTraitDoubleSided) Prepend(defines, L"PSO_DOUBLE_SIDED");
		if (traits & CLodRasterBucketTraitDisplaced) Prepend(defines, L"PSO_GEOMETRIC_DISPLACEMENT");
		if (traits & CLodRasterBucketTraitSkinned) Prepend(defines, L"PSO_SKINNED");
		if (traits & CLodRasterBucketTraitDepthOffset) Prepend(defines, L"PSO_DEPTH_OFFSET");
		return defines;
	}

	org::modules::GraphicsPipelineDesc CLodHardwareRasterPipelineDesc(CLodRasterOutputKind outputKind, uint32_t flags,
		bool wireframe, bool singleView, uint32_t hostPipelineFlags) {
		org::modules::GraphicsPipelineDesc desc;
		desc.mesh = kRasterMesh;
		desc.defines = CLodRasterShaderDefines(flags);
		auto& defines = desc.defines;

		rhi::RasterState raster{};
		raster.fill = wireframe ? rhi::FillMode::Wireframe : rhi::FillMode::Solid;
		raster.cull = CLodRasterBucketHasTrait(flags, CLodRasterBucketTraitDoubleSided) ? rhi::CullMode::None : rhi::CullMode::Back;
		raster.frontCCW = true;
		desc.raster = raster;

		switch (outputKind) {
		case CLodRasterOutputKind::VisibilityBuffer:
			if (singleView) defines.push_back({ L"CLOD_RASTER_SINGLE_VIEW", L"1" });
			desc.pixel = PipelineShaderSource{ L"CLodShaders/visibilityOutput.hlsl", L"VisibilityBufferPSMain", L"ps_6_6" };
			desc.name = "CLod.Raster";
			break;
		case CLodRasterOutputKind::VirtualShadow:
			defines.push_back({ L"CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW", L"1" });
			defines.push_back({ L"CLOD_VSM_TWO_LAYER_RASTER_VERSION", L"2" });
			desc.pixel = PipelineShaderSource{ L"CLodShaders/VirtualShadowOutput.hlsl", L"VirtualShadowBufferPSMain", L"ps_6_6" };
			desc.name = "CLod.VirtualShadowRaster";
			break;
		case CLodRasterOutputKind::DeepVisibility:
			// Shaded at capture (DeepVisibilityOutput.hlsl): the fragment's surface fetched as AVBOIT's passes fetch it.
			for (auto& define : org::clod::CLodHostShadingDefines(hostPipelineFlags)) defines.push_back(std::move(define));
			PrependAVBOITDefines(defines, flags);
			desc.pixel = PipelineShaderSource{ L"CLodShaders/DeepVisibilityOutput.hlsl", L"DeepVisibilityBufferPSMain", L"ps_6_6" };
			desc.name = "CLod.DeepVisibilityRaster";
			break;
		case CLodRasterOutputKind::AVBOITOccupancy:
		case CLodRasterOutputKind::AVBOIT:
			PrependAVBOITDefines(defines, flags);
			if (outputKind == CLodRasterOutputKind::AVBOITOccupancy) defines.push_back({ L"CLOD_AVBOIT_VBOIT_OCCUPANCY_ONLY", L"1" });
			defines.push_back({ L"CLOD_AVBOIT_LOW_RES_RASTER", L"1" });
			desc.pixel = PipelineShaderSource{ L"CLodShaders/AVBOITCapture.hlsl", L"AVBOITCapturePSMain", L"ps_6_6" };
			desc.name = outputKind == CLodRasterOutputKind::AVBOITOccupancy ? "CLod.AVBOITOccupancy" : "CLod.AVBOITRaster";
			break;
		case CLodRasterOutputKind::AVBOITShading: {
			for (auto& define : org::clod::CLodHostShadingDefines(hostPipelineFlags)) defines.push_back(std::move(define));
			PrependAVBOITDefines(defines, flags);
			desc.pixel = PipelineShaderSource{ L"CLodShaders/AVBOITShade.hlsl", L"AVBOITShadePSMain", L"ps_6_6" };
			desc.name = "CLod.AVBOITShade";
			// Additive into the accumulation, normalization and extinction targets, tested against the transparency module's early
			// depth (the opaque surface is tested in the pixel shader).
			rhi::BlendState blend{};
			blend.alphaToCoverage = false;
			blend.independentBlend = false;
			for (auto& attachment : blend.attachments) {
				attachment.enable = true;
				attachment.srcColor = rhi::BlendFactor::One;
				attachment.dstColor = rhi::BlendFactor::One;
				attachment.colorOp = rhi::BlendOp::Add;
				attachment.srcAlpha = rhi::BlendFactor::One;
				attachment.dstAlpha = rhi::BlendFactor::One;
				attachment.alphaOp = rhi::BlendOp::Add;
				attachment.writeMask = rhi::ColorWriteEnable::All;
			}
			desc.blend = blend;
			rhi::DepthStencilState depth{};
			depth.depthEnable = true;
			depth.depthWrite = false;
#if CLOD_WITH_TRANSPARENCY
			depth.depthFunc = org::oit::kEarlyDepthCompare;
#endif
			desc.depth = depth;
			rhi::RenderTargets targets{};
			targets.count = 3;
			for (uint32_t i = 0; i < 3; ++i) targets.formats[i] = rhi::Format::R16G16B16A16_Float;
			desc.renderTargets = targets;
			desc.depthFormat = rhi::Format::D32_Float;
			desc.sample = rhi::SampleDesc{ 1, 0 };
			break;
		}
		}
		return desc;
	}

	org::modules::ComputePipelineDesc CLodSoftwareRasterPipelineDesc(uint32_t flags, CLodRasterOutputKind outputKind) {
		auto defines = CLodRasterShaderDefines(flags);
		// The raster-bucket arguments pass is given the same count (RasterBucketCompactAndArgsPass).
		const uint32_t clustersPerGroup = CLodSoftwareRasterClustersPerGroup(outputKind);
		static_assert(CLodSoftwareRasterClustersPerGroup(CLodRasterOutputKind::VirtualShadow) == 4u &&
			CLodSoftwareRasterClustersPerGroup(CLodRasterOutputKind::VisibilityBuffer) == 8u, "update the define strings below");
		defines.push_back({ L"SW_RASTER_CLUSTERS_PER_GROUP", clustersPerGroup == 4u ? L"4" : L"8" });
		if (outputKind == CLodRasterOutputKind::VirtualShadow) {
			defines.push_back({ L"CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW", L"1" });
			defines.push_back({ L"CLOD_VSM_TWO_LAYER_RASTER_VERSION", L"2" });
		}
		org::modules::ComputePipelineDesc desc;
		desc.shader = PipelineShaderSource{ L"CLodShaders/softwareRaster.hlsl", L"SWRasterIndirectCSMain", L"cs_6_6" };
		desc.name = "CLod_SoftwareRasterIndirectPSO";
		desc.defines = std::move(defines);
		return desc;
	}

	org::modules::ComputePipelineDesc CLodDeepVisibilityResolvePipelineDesc(uint32_t hostPipelineFlags) {
		return org::modules::ComputePipeline(L"CLodShaders/DeepVisibilityResolve.hlsl", L"CLodDeepVisibilityResolveCS",
			"CLod.DeepVisibilityResolve.PSO", org::clod::CLodHostShadingDefines(hostPipelineFlags));
	}

	org::modules::ComputePipelineDesc CLodReyesPatchRasterPipelineDesc() {
		// The telemetry blocks sit behind defines that default to 0, so they cost nothing in a normal run.
		return org::modules::ComputePipeline(L"CLodShaders/reyesPatchRaster.hlsl", L"ReyesPatchRasterCS", "CLod.ReyesPatchRaster.PSO",
			org::clod::CLodHostPipelineDebugDefines("CLod.ReyesPatchRaster.PSO"));
	}

	org::modules::ComputePipelineDesc CLodReyesPatchVirtualShadowRasterPipelineDesc() {
		auto defines = org::clod::CLodHostPipelineDebugDefines("CLod.ReyesPatchVirtualShadowRaster.PSO");
		defines.push_back({ L"CLOD_VSM_TWO_LAYER_REYES_VERSION", L"2" });
		return org::modules::ComputePipeline(L"CLodShaders/reyesPatchVirtualShadowRaster.hlsl", L"ReyesPatchVirtualShadowRasterCS",
			"CLod.ReyesPatchVirtualShadowRaster.PSO", std::move(defines));
	}

	org::modules::ModulePipeline CLodRequestHardwareRasterPipeline(CLodRasterOutputKind outputKind, uint32_t flags,
		bool wireframe, bool singleView, uint32_t hostPipelineFlags) {
		// Normalized as the description reads them, so equal descriptions share an entry.
		if (outputKind != CLodRasterOutputKind::VisibilityBuffer) singleView = false;
		if (!IsShadingKind(outputKind)) hostPipelineFlags = 0;
		flags = PassFlags(flags, IsAVBOITKind(outputKind) || outputKind == CLodRasterOutputKind::DeepVisibility);
		const VariantKey key{ &org::clod::CLodPipelineService(), static_cast<uint32_t>(outputKind), static_cast<uint32_t>(flags), wireframe,
			singleView, hostPipelineFlags };
		return FindOrRequest(key, [&] {
			return CLodHardwareRasterPipelineDesc(outputKind, flags, wireframe, singleView, hostPipelineFlags);
		});
	}

	org::modules::ModulePipeline CLodRequestSoftwareRasterPipeline(uint32_t flags, CLodRasterOutputKind outputKind) {
		// Software raster has two variants per bucket: the virtual shadow map's and everything else's.
		if (outputKind != CLodRasterOutputKind::VirtualShadow) outputKind = CLodRasterOutputKind::VisibilityBuffer;
		flags = PassFlags(flags, false);
		const VariantKey key{ &org::clod::CLodPipelineService(), 0x100u | static_cast<uint32_t>(outputKind), static_cast<uint32_t>(flags), false,
			false, 0u };
		return FindOrRequest(key, [&] { return CLodSoftwareRasterPipelineDesc(flags, outputKind); });
	}

} // namespace org::clod
