#ifndef CLOD_DRAW_MESH_HLSLI
#define CLOD_DRAW_MESH_HLSLI

// A draw's mesh as CLod reads it: its geometry (vertex layout flags, vertex size and count) from the mesh's CLod metadata,
// and the material of its own mesh record through the host material interface. CLod reads no host mesh record itself.

#include "CLodShaders/include/clodScene.hlsli"
#include "CLodHost/clod_material.hlsli"
#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodMaterialSlot.hlsli"

CLodMeshMetadata CLodLoadMeshMetadata(uint metadataIndex)
{
    StructuredBuffer<CLodMeshMetadata> metadata = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::MeshMetadata)];
    return metadata[metadataIndex];
}

// The metadata of the mesh a draw record draws (its CLod::Offsets row).
CLodMeshMetadata CLodLoadDrawMeshMetadata(ClodDrawRecord record)
{
    return CLodLoadMeshMetadata(ClodLoadMeshMetadataIndex(record));
}

CLodMeshMetadata CLodLoadDrawMeshMetadataForDraw(uint drawRecordIndex)
{
    return CLodLoadDrawMeshMetadata(ClodHostLoadDrawRecord(drawRecordIndex));
}

// The raster material a draw's displacement bound comes from: an ordinary template's own, and for a hierarchy root the record the
// host keeps behind its palette, which holds the largest displacement of the palette's rows in the root's space. For bounds and to
// tell whether any of the draw's clusters may displace; which ones do is their own material's to say (CLodClusterRasterMaterial).
uint CLodTemplateDisplacementMaterial(ClodMeshTemplate meshTemplate)
{
    return ClodHostRasterMaterial(
        meshTemplate.materialSlotBase + (CLodTemplateHasPalette(meshTemplate) ? meshTemplate.materialSlotCount : 0u));
}

// The raster material one of the draw's clusters is drawn with, by its palette index (the side band's .y; unused without a palette).
uint CLodClusterRasterMaterial(ClodMeshTemplate meshTemplate, uint paletteIndex)
{
    return ClodHostRasterMaterial(CLodResolveMaterialSlot(meshTemplate, paletteIndex));
}

#endif // CLOD_DRAW_MESH_HLSLI
