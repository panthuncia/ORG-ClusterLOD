#include "Core/ErrorChannels.h"

#include <algorithm>

namespace org::clod::eval {

GroupErrorChannels ReadGroupErrorChannels(const CLodPartView& part)
{
	GroupErrorChannels channels;
	channels.measured.resize(part.Groups().size());
	channels.appearance.assign(part.Groups().size(), 0.0f);
	for (size_t index = 0; index < part.Groups().size(); ++index) {
		channels.measured[index] = part.Groups()[index].bounds.error;
	}
	// As MeshManager::AddMesh: boundaries that voxels, forks, merges or assemblies set have no channels.
	bool present = part.Portals().empty() && part.ExternalParts().empty() &&
		std::any_of(part.Nodes().begin(), part.Nodes().end(), [](const ClusterLODNode& node) {
			return (node.traversalMetric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u;
		});
	for (const ClusterLODGroup& group : part.Groups()) {
		if ((group.flags & (CLOD_GROUP_FLAG_IS_VOXEL | CLOD_GROUP_FLAG_IS_ASSEMBLY_PROXY | CLOD_GROUP_FLAG_IS_ASSEMBLY_VOXEL |
				CLOD_GROUP_FLAG_MERGE_CHILD | CLOD_GROUP_BRANCH_FLAGS)) != 0u) {
			present = false;
		}
	}
	if (!present) {
		return channels;
	}
	channels.present = true;
	for (const ClusterLODNode& node : part.Nodes()) {
		if (node.range.kind == CLOD_NODE_SEGMENT_LEAF && node.range.ownerGroupId < part.Groups().size() &&
			(node.traversalMetric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u) {
			channels.measured[node.range.ownerGroupId] = node.traversalMetric.maxMeasuredGeometricError;
			channels.appearance[node.range.ownerGroupId] = node.traversalMetric.maxAppearanceError;
		}
	}
	return channels;
}

float SelectionError(float quadricError, float measuredError, float appearanceError, const CutRule& rule)
{
	float error = quadricError;
	if (rule.geometric == CutGeometricChannel::Measured) {
		error = measuredError;
	}
	else if (rule.geometric == CutGeometricChannel::Max) {
		error = std::max(quadricError, measuredError);
	}
	if (rule.appearanceWeight > 0.0f) {
		error = std::max(error, rule.appearanceWeight * appearanceError);
	}
	return error;
}

bool ParseCutGeometricChannel(const std::string& text, CutGeometricChannel& out)
{
	if (text == "quadric") {
		out = CutGeometricChannel::Quadric;
	}
	else if (text == "measured") {
		out = CutGeometricChannel::Measured;
	}
	else if (text == "max") {
		out = CutGeometricChannel::Max;
	}
	else {
		return false;
	}
	return true;
}

const char* CutGeometricChannelName(CutGeometricChannel channel)
{
	switch (channel) {
	case CutGeometricChannel::Measured: return "measured";
	case CutGeometricChannel::Max: return "max";
	default: return "quadric";
	}
}

}
