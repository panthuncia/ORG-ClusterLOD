#pragma once

#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

#include <ORGClusterLOD/CLodPageDecoder.h>

namespace clod_test {

// What a page has behind the sections that the file adds (hierarchy, runs, links), as if it had none of them: a saved page is the
// builder's but for those.
inline std::vector<std::byte> ClustersOnly(std::span<const std::byte> page)
{
	using namespace org::clod;
	CLodCache::PartSections part;
	if (!CLodCache::PartSections::Parse(page, part)) return {};
	const uint32_t start = static_cast<uint32_t>(part.Plan().endBytes);
	std::vector<std::byte> out(page.begin(), page.begin() + sizeof(CLodPageHeader));
	out.insert(out.end(), page.begin() + start, page.end());
	const auto word = [&](size_t at) { uint32_t value = 0; std::memcpy(&value, out.data() + at, 4u); return value; };
	const auto set = [&](size_t at, uint32_t value) { std::memcpy(out.data() + at, &value, 4u); };
	const auto shift = [&](size_t at) { if (word(at) != 0u) set(at, word(at) - start + static_cast<uint32_t>(sizeof(CLodPageHeader))); };
	const bool voxel = CLodCache::GetPageKind(page) == CLodCache::PageKind::Voxel;
	if (voxel) {
		for (const size_t at : { offsetof(CLodVoxelPageHeader, descriptorOffset), offsetof(CLodVoxelPageHeader, boneIndexStreamOffset), offsetof(CLodVoxelPageHeader, cubeRecordsOffset),
				 offsetof(CLodVoxelPageHeader, attributeSamplesOffset) }) shift(at);
	}
	else {
		for (size_t at = 0; at < sizeof(CLodPageHeader); at += 4u) {
			if (at != offsetof(CLodPageHeader, formatAndKind) && at != offsetof(CLodPageHeader, meshletCount) && at != offsetof(CLodPageHeader, positionFormat) &&
				at != offsetof(CLodPageHeader, attributeMask) && at != offsetof(CLodPageHeader, attributeSetCount)) shift(at);
		}
	}
	const uint32_t clusters = word(4u), descriptors = word(offsetof(CLodPageHeader, descriptorOffset));
	for (uint32_t c = 0; c < clusters; ++c) {
		const size_t at = descriptors + size_t{ c } * (voxel ? sizeof(CLodVoxelClusterRecord) : sizeof(CLodMeshletDescriptor));
		set(at + offsetof(CLodClusterCullHeader, kindFlagsAndBoneCount), word(at + offsetof(CLodClusterCullHeader, kindFlagsAndBoneCount)) & 0xFFFFu);
		if (voxel) std::memset(out.data() + at + offsetof(CLodVoxelClusterRecord, run), 0, sizeof(uint16_t));
		else set(at + offsetof(CLodMeshletDescriptor, run), 0u);
	}
	if (voxel) return out;
	const uint32_t sets = word(offsetof(CLodPageHeader, attributeSetCount));
	for (uint32_t s = 0; s < sets; ++s) shift(word(offsetof(CLodPageHeader, attributeBitstreamDirectoryOffset)) + size_t{ s } * 4u);
	for (uint32_t c = 0; sets != 0u && c < clusters; ++c) {
		const size_t at = word(offsetof(CLodPageHeader, attributeDescriptorOffset)) + size_t{ c } * sets * sizeof(CLodMeshletAttributeDescriptor);
		shift(at + offsetof(CLodMeshletAttributeDescriptor, uvRemapOffset));
		shift(at + offsetof(CLodMeshletAttributeDescriptor, normalSpreadOffset));
	}
	return out;
}

}
