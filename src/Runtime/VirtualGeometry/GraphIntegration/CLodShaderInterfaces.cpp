#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>

#include <mutex>
#include <set>
#include <string>

#include <spdlog/spdlog.h>

#include <ORGModuleServices/Modules/ShaderInterfaceDeclare.h>
#include <ORGModuleServices/Modules/ShaderInterfaceService.h>

#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include "Render/PassBuilders.h"

namespace org::clod {

	namespace {
		void WarnMissingOnce(std::string_view id)
		{
			static std::mutex mutex;
			static std::set<std::string, std::less<>> warned;
			std::scoped_lock lock(mutex);
			if (warned.find(id) != warned.end()) return;
			warned.emplace(id);
			spdlog::info("CLod: the host implements no shader interface {}: the passes that use it declare nothing for it", id);
		}
	} // namespace

	bool DeclareCLodShaderInterfaces(org::RenderPassBuilder& builder, std::initializer_list<std::string_view> ids,
		CLodShaderInterfaceUse use)
	{
		const org::modules::IShaderInterfaceService& service = org::clod::CLodShaderInterfaceService();
		org::modules::ShaderInterfaceDeclarer declarer(builder);
		org::modules::ShaderInterfaceDeclareOptions options;
		options.includeUnorderedAccess = use == CLodShaderInterfaceUse::Full;
		bool complete = true;
		for (const std::string_view id : ids) {
			if (!declarer.Declare(service.FindInterface(id), options)) {
				WarnMissingOnce(id);
				complete = false;
			}
		}
		return complete;
	}

	void DeclareCLodSceneImports(org::RenderPassBuilder& builder)
	{
		builder.ShaderResource(org::clod::in::scene::DrawRecords, org::clod::in::scene::InstanceTransforms, org::clod::in::scene::SkinnedAssemblyPlacements);
	}

	void DeclareCLodDeformationImports(org::RenderPassBuilder& builder)
	{
		builder.ShaderResource(org::clod::in::deformation::SkinningInstances, org::clod::in::deformation::BoneTransforms,
			org::clod::in::deformation::InverseSkinMatrices);
	}

} // namespace org::clod
