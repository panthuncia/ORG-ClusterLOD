#ifndef CLOD_DRAW_MESH_HLSLI
#define CLOD_DRAW_MESH_HLSLI

// A draw's mesh as CLod reads it: its geometry (vertex layout flags, vertex size and count) from the mesh's CLod metadata,
// and the material of its own mesh record through the host material interface. CLod reads no host mesh record itself.

#include "CLodShaders/include/clodScene.hlsli"
#include "CLodHost/clod_material.hlsli"
#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/clodMaterialSlot.hlsli"

// The metadata of the mesh a draw record draws (its CLod::Offsets row).
CLodMeshMetadata CLodLoadDrawMeshMetadata(ClodDrawRecord record)
{
    return CLodLoadMeshMetadata(ClodLoadMeshMetadataIndex(record));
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

// The union of the routes of a draw's materials (CLOD_ROUTE_*): the template's own record, or the one behind its palette.
uint CLodTemplateRoutes(ClodMeshTemplate meshTemplate)
{
    return ClodHostMaterialRoutes(
        meshTemplate.materialSlotBase + (CLodTemplateHasPalette(meshTemplate) ? meshTemplate.materialSlotCount : 0u));
}

// The routes of one of the draw's clusters. templateRoutes is CLodTemplateRoutes: the cluster's own record is read only when the
// draw's materials may differ.
uint CLodClusterRoutes(ClodMeshTemplate meshTemplate, uint templateRoutes, uint paletteIndex)
{
    if (templateRoutes == 0u || !CLodTemplateHasPalette(meshTemplate))
    {
        return templateRoutes;
    }
    return ClodHostMaterialRoutes(CLodResolveMaterialSlot(meshTemplate, paletteIndex));
}

#endif // CLOD_DRAW_MESH_HLSLI
