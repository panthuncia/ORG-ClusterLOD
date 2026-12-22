#ifndef CLOD_ROOT_CONSTANT_SLOTS_H
#define CLOD_ROOT_CONSTANT_SLOTS_H

// The pass constant slots CLod's root constant headers name (UintRootConstant0..47). HLSL takes them from orgModuleAbi.hlsli;
// C++ from the module ABI's enum, brought into scope here so these headers stand alone.
#ifdef __cplusplus
#include <ORGModuleServices/Modules/ModuleRootAbi.h>

namespace org::clod {

using enum org::modules::abi::MiscUintRootConstant;

} // namespace org::clod
#endif

#endif // CLOD_ROOT_CONSTANT_SLOTS_H
