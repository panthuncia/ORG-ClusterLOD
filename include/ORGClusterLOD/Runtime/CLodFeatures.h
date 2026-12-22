#pragma once

// The optional parts CLod's runtime was built with, as 0 or 1: the virtual shadow map writer (CLOD_WITH_VIRTUAL_SHADOWS, the
// shadow variant) and the transparent output (CLOD_WITH_TRANSPARENCY, the alpha variant). CLodRuntime defines both for
// whatever links it, from the CMake options of the same names; included without them, both are on.
#ifndef CLOD_WITH_VIRTUAL_SHADOWS
#define CLOD_WITH_VIRTUAL_SHADOWS 1
#endif
#ifndef CLOD_WITH_TRANSPARENCY
#define CLOD_WITH_TRANSPARENCY 1
#endif
