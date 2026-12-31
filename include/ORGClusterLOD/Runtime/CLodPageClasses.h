#pragma once

#include <array>
#include <cstdint>

namespace org::clod {

// What a page takes of the page pool: the smallest of these that holds it. A stored page has its own size, so these change without a new cache.
// Page addresses step by 4 KiB, so each is a multiple of that. Everything that keeps something per class has an array of this length.
inline constexpr std::array<uint32_t, 12> kPageClassBytes{
	4 * 1024, 8 * 1024, 12 * 1024, 16 * 1024, 24 * 1024, 32 * 1024, 48 * 1024, 64 * 1024, 96 * 1024, 128 * 1024, 192 * 1024, 256 * 1024
};
inline constexpr uint32_t kPageClassCount = static_cast<uint32_t>(kPageClassBytes.size());

} // namespace org::clod
