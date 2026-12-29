#pragma once
// Memory for a PagePool in a test: every slab gets it after the worker's next round, and a slab without it can be told apart.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodPagePool.h>

#include "Resources/Buffers/Buffer.h"
#include "Resources/Buffers/SlabBuffer.h"

namespace fakeslabs {

class Memory final : public org::SlabMemory {
public:
	Memory(const org::SlabBufferDesc& desc, bool withBuffer) : here(desc.limitBytes / desc.slabBytes), slabBytes(desc.slabBytes) {
		if (withBuffer) m_buffer = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, desc.limitBytes, false);
	}
	Given Give(org::SlabRun run) override {
		if (refuse.load()) return { false, 0.0 };
		for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) here[slab] = true;
		return { true, 0.0 };
	}
	void Take(org::SlabRun run) override {
		for (uint32_t slab = run.first; slab < run.first + run.count; ++slab) here[slab] = false;
	}
	void AfterEveryQueue(std::function<void()> then) override { then(); }
	const std::shared_ptr<org::Buffer>& Resource() const override { return m_buffer; }
	bool OnDemand() const override { return true; }
	bool Has(uint64_t offset) const { return here[offset / slabBytes]; }

	std::vector<std::atomic<bool>> here;
	std::atomic<bool> refuse{ false };
	const uint32_t slabBytes;

private:
	std::shared_ptr<org::Buffer> m_buffer;
};

// The memories of a pool's buffers, in their order.
using Memories = std::shared_ptr<std::vector<std::shared_ptr<Memory>>>;

inline Memories Install(org::clod::PagePool::Config& config, bool withBuffers = true) {
	auto made = std::make_shared<std::vector<std::shared_ptr<Memory>>>();
	config.makeMemory = [made, withBuffers](const org::SlabBufferDesc& desc) -> std::shared_ptr<org::SlabMemory> {
		made->push_back(std::make_shared<Memory>(desc, withBuffers));
		return made->back();
	};
	return made;
}

// Until everything asked for is there or gone, so that a run does not depend on the worker's pace.
inline void Settle(const org::clod::PagePool& pool) {
	while (pool.IsMemoryMoving()) std::this_thread::yield();
}

// A slab of the class, before anything needs it.
inline void GiveSlab(org::clod::PagePool& pool, org::clod::PagePool::Role role, uint32_t classIndex) {
	pool.Want(role, classIndex, 1u);
	pool.Update({});
	Settle(pool);
	pool.Update({});
}

} // namespace fakeslabs
