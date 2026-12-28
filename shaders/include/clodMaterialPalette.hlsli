#ifndef CLOD_MATERIAL_PALETTE_HLSLI
#define CLOD_MATERIAL_PALETTE_HLSLI

// Hierarchy-root material palettes (docs/merge_hierarchies.md).
//
// Every cluster names a part-local material slot in its page descriptor (word 15). A cluster reached through a portal
// adds that placement's material base (CLod::AssemblyPlacements, one per assembly transform), and
// the drawing root's palette (ClodMeshTemplate::materialSlotBase/Count) maps the sum to a material. Culling
// writes the sum into the visible cluster's side band (.y), so later passes never touch the page for it.
//
// A template with no palette (count 0 or 1) is an ordinary mesh: its material is the PerMeshBuffer's, and every
// cluster's palette index is 0.

// A palette row is a host material record CLod does not read: CLod resolves a cluster's row as an opaque material slot
// (clod/clodMaterialSlot.hlsli), and the host's CLodHost/clod_material.hlsli interprets it.

#include "CLodShaders/include/clodMaterialSlot.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/generated/clodPageLayout.hlsli"

// The visible cluster carries no palette index (a ray hit): read the slot from the page.
static const uint CLOD_PALETTE_INDEX_FROM_PAGE = 0xFFFFFFFFu;

bool CLodTemplateHasPalette(ClodMeshTemplate meshTemplate)
{
    return meshTemplate.materialSlotCount > 1u;
}

uint CLodLoadMeshletMaterialSlot(uint slabDescriptorIndex, uint pageByteOffset, uint descriptorOffset, uint meshletIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return slab.Load(pageByteOffset + descriptorOffset + meshletIndex * CLOD_MESHLET_DESCRIPTOR_STRIDE + CLOD_MESHLET_DESCRIPTOR_MATERIAL_SLOT_BYTE_OFFSET);
}

uint CLodAssemblyMaterialBase(uint assemblyTransformIndex)
{
    return CLodLoadAssemblyPlacement(assemblyTransformIndex).materialBase;
}

// A cluster's palette index from its descriptor's materialSlot, for passes without culling's side band. A part with one slot
// stores 0 there.
uint CLodPaletteIndexFromDescriptor(ClodMeshTemplate meshTemplate, uint assemblyTransformIndex, uint descriptorMaterialSlot)
{
    return CLodTemplateHasPalette(meshTemplate) ? CLodAssemblyMaterialBase(assemblyTransformIndex) + descriptorMaterialSlot : 0u;
}

// The material slot a cluster of meshTemplate draws with: its palette row for paletteIndex, or the template's one slot
// (meshTemplate.materialSlotBase, the drawing root's) without a palette.
uint CLodResolveMaterialSlot(ClodMeshTemplate meshTemplate, uint paletteIndex)
{
    if (CLodTemplateHasPalette(meshTemplate))
    {
        return meshTemplate.materialSlotBase + min(paletteIndex, meshTemplate.materialSlotCount - 1u);
    }
    return meshTemplate.materialSlotBase;
}

#endif // CLOD_MATERIAL_PALETTE_HLSLI
