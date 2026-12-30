#include <ORGClusterLOD/Runtime/CLodPagePool.h>

#include <algorithm>
#include <cassert>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <spdlog/spdlog.h>

#include <ORGClusterLOD/Generated/CLodPageLayout.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/Runtime/IDescriptorService.h"
#include "Resources/Buffers/Buffer.h"

namespace org::clod {

using SlabPool = org::services::memory::SlabPool;

namespace {
	// A class in use keeps this much room, and what it took in the last two stretches of kStretchSeconds: about what it takes until a slab
	// has its memory, which is a few frames while a scene loads.
	constexpr uint64_t kBaseRoomBytes = 1ull << 20u;
	constexpr double kStretchSeconds = 0.064;
	constexpr std::array<uint64_t, 2> kMostAheadBytes{ 64ull << 20u, 32ull << 20u };

	rhi::SrvDesc RawView(uint64_t byteSize)
	{
		return rhi::SrvDesc{
			.dimension = rhi::SrvDim::Buffer,
			.formatOverride = rhi::Format::R32_Typeless,
			.buffer = {
				.kind = rhi::BufferViewKind::Raw,
				.firstElement = 0,
				.numElements = static_cast<uint32_t>(byteSize / 4u),
				.structureByteStride = 0,
			},
		};
	}
}

PagePool::PagePool(const Config& config)
	: m_config(config)
{
	m_config.smallSlabSize = std::min(m_config.smallSlabSize, m_config.slabSize);
	if (m_config.slabSize % m_config.smallSlabSize != 0u || m_config.smallSlabSize < 2u * std::min(m_config.largestSmallPage, m_config.pageSizes.back()))
		throw std::invalid_argument("PagePool: a large slab is whole small ones, and a small one has at least two pages");
	uint32_t smaller = 0u;
	for (const uint32_t pageSize : m_config.pageSizes) {
		if (pageSize <= smaller || pageSize % (1u << kPageAddressStepShift) != 0u || m_config.slabSize < 2u * pageSize || m_config.pinnedSlabSize < 2u * pageSize)
			throw std::invalid_argument("PagePool: page sizes are ascending multiples of 4 KiB, and a slab has at least two pages");
		smaller = pageSize;
	}
	for (const Role role : { Role::Streaming, Role::Pinned }) {
		const uint32_t classes = m_config.classes[RoleIndex(role)];
		if ((classes >> (kPageSizeClassCount - 1u)) != 1u) throw std::invalid_argument("PagePool: every role has the class of the largest pages");
		auto& classOfSteps = m_classOfSteps[RoleIndex(role)];
		for (uint32_t c = 0u; c < kPageSizeClassCount; ++c)
			if ((classes >> c & 1u) != 0u) classOfSteps.resize(m_config.pageSizes[c] >> kPageAddressStepShift, static_cast<uint8_t>(c));
	}
	if (m_config.bufferBytes > kMaxBufferBytes) throw std::invalid_argument("PagePool buffers are limited to 1 GiB: page addresses have 18 bits of 4 KiB steps");
	m_slabResourceGroup = std::make_shared<org::ResourceGroup>(m_config.debugName + "::Slabs");
	MakePool(Role::Streaming, m_config.streamingBytes);
	MakePool(Role::Pinned, m_config.pinnedBytes);
	if (m_pools.size() > kMaxBuffers) throw std::invalid_argument("PagePool: the limits need more than four buffers");

	if (!CLodHostServicesInstalled()) return;
	const auto& descriptors = InstalledCLodHostServices().descriptors;
	if (!descriptors) return;
	m_descriptorSlots = descriptors->AllocateDescriptorSlotRange(rhi::DescriptorHeapType::CbvSrvUav, true, kMaxBuffers);
	if (m_descriptorSlots.size() != kMaxBuffers) throw std::runtime_error("PagePool: the descriptor service gave no range for the pool's views");
	for (uint32_t index = 0u; index < GetBufferCount(); ++index) {
		const auto buffer = GetBuffer(index);
		if (!buffer) continue;
		if (!rhi::IsOk(CLodDevice().CreateShaderResourceView(m_descriptorSlots[index], buffer->GetAPIResource().GetHandle(), RawView(buffer->GetSize())))) {
			throw std::runtime_error("PagePool: could not make the view of a pool buffer");
		}
	}
}

PagePool::~PagePool() {
	// The views go when the frames that can still read them are done, and the buffers with them.
	if (m_descriptorSlots.empty() || !CLodHostServicesInstalled()) return;
	const auto& descriptors = InstalledCLodHostServices().descriptors;
	if (!descriptors) return;
	for (uint32_t index = 0u; index < m_descriptorSlots.size(); ++index) {
		descriptors->RetireDescriptorSlotWithOwner(m_descriptorSlots[index], std::shared_ptr<const void>(GetBuffer(index)));
	}
}

void PagePool::MakePool(Role role, uint64_t bytes) {
	const uint32_t slabBytes = UnitBytes(role);
	const uint64_t mostSlabs = m_config.bufferBytes / slabBytes;
	for (uint64_t slabs = bytes / slabBytes; slabs != 0u;) {
		const uint64_t count = std::min(slabs, mostSlabs);
		slabs -= count;
		SlabPool::Desc desc{};
		desc.buffer = { .name = m_config.debugName + "::Buffer" + std::to_string(m_pools.size()), .limitBytes = count * slabBytes, .slabBytes = slabBytes,
			.use = org::SlabUse::Buffer, .unorderedAccess = false };
		for (uint32_t c = 0u; c < kPageSizeClassCount; ++c) {
			const uint32_t units = SlabBytes(role, c) / slabBytes;
			desc.groups.push_back({ .slabsPerRun = units, .capacity = SlabCapacity(role, c),
				.place = { .every = units, .atTheEnd = units == 1u && role == Role::Streaming } });
		}
		desc.settleTicks = m_config.settleTicks;
		desc.quietTicks = m_config.quietTicks;
		// Only slabs without a page go: idle pages stay until their class needs room.
		desc.drainBelow = 0.0f;
		Pool pool{ .role = role, .firstSlab = static_cast<uint32_t>(m_slabs.size()) };
		pool.slabs = m_config.makeMemory ? std::make_unique<SlabPool>(desc, m_config.makeMemory(desc.buffer)) : std::make_unique<SlabPool>(desc);
		for (uint32_t index = 0u; index < count; ++index) {
			m_slabs.push_back({ .pool = static_cast<uint32_t>(m_pools.size()), .inPool = index, .byteOffset = uint64_t{ index } * slabBytes, .role = role });
		}
		if (const auto& buffer = pool.slabs->Buffer().Resource()) {
			org::memory::SetResourceUsageHint(*buffer, "Cluster LOD page pool");
			// Shaders use the views in m_descriptorSlots. The graph asks every resource a pass reads for a view of its own.
			org::BufferBase::DescriptorRequirements requirements{};
			requirements.createSRV = true;
			requirements.srvDesc = RawView(buffer->GetSize());
			buffer->SetDescriptorRequirements(requirements);
			m_slabResourceGroup->AddResource(buffer);
		}
		m_pools.push_back(std::move(pool));
	}
}

// Slabs
void PagePool::Refill(Slab& slab) {
	slab.free.clear();
	for (uint32_t page = slab.firstPageID + slab.pageCount; page-- != slab.firstPageID;) slab.free.push_back(page);
	// The first page of the first buffer has address 0, which is no page.
	if (slab.pool == 0u && slab.inPool == 0u && slab.pageCount != 0u) slab.free.pop_back();
}

void PagePool::OpenSlab(uint32_t slabIndex, uint32_t classIndex) {
	Slab& slab = m_slabs[slabIndex];
	const uint32_t pageCount = SlabBytes(slab.role, classIndex) / m_config.pageSizes[classIndex];
	const auto [first, capacity] = AcquirePageIds(pageCount);
	{
		std::unique_lock lock(m_slabMutex);
		slab.classIndex = classIndex;
		slab.firstPageID = first;
		slab.pageCount = pageCount;
		slab.pageIdCapacity = capacity;
		std::fill_n(m_pageSlabIndex.begin() + first, capacity, slabIndex);
	}
	slab.used = slab.cold = 0u;
	slab.lastUpload = 0u;
	Refill(slab);
	m_changes.newPages += static_cast<uint32_t>(slab.free.size());
	spdlog::debug("PagePool: {} {} KiB slab {} opened, {} pages", slab.role == Role::Pinned ? "pinned" : "streaming", m_config.pageSizes[classIndex] / 1024u, slabIndex, pageCount);
}

void PagePool::CloseSlab(uint32_t slabIndex) {
	Slab& slab = m_slabs[slabIndex];
	if (slab.used != 0u) throw std::logic_error("PagePool: a slab goes that has pages in use");
	const uint32_t first = (slab.pool << kPageAddressOffsetBits) | static_cast<uint32_t>(slab.byteOffset >> kPageAddressStepShift);
	const uint32_t bytes = SlabBytes(slab.role, slab.classIndex);
	m_changes.gone.push_back({ first, first + (bytes >> kPageAddressStepShift) - 1u });
	m_freePageIdRanges.push_back({ slab.firstPageID, slab.pageIdCapacity });
	if (slabIndex == m_leavingSlab) {
		m_leaving = {};
		m_leavingSlab = UINT32_MAX;
	}
	std::unique_lock lock(m_slabMutex);
	slab.pageCount = slab.pageIdCapacity = 0u;
	slab.free.clear();
}

uint64_t PagePool::RoomFor(Role role, uint32_t classIndex, const Tick& tick) const {
	const Demand& demand = m_demand[RoleIndex(role)][classIndex];
	if (role == Role::Streaming && m_moveTarget != UINT32_MAX) {
		// The next slab without memory is the one that was given up for this class. One, whatever the class wants: until it has asked for that, no
		// class gets another.
		return classIndex == m_moveTarget ? SlabCapacity(role, classIndex) : 0u;
	}
	if (role == Role::Streaming && !tick.ahead[classIndex]) return demand.wanted;
	const uint64_t lately = std::min(demand.taken + demand.takenBefore, kMostAheadBytes[RoleIndex(role)]);
	return demand.wanted + lately + (lately != 0u || m_classUsed[RoleIndex(role)][classIndex] ? kBaseRoomBytes : 0u);
}

const PagePool::Changes& PagePool::Update(const Tick& tick) {
	++m_tick;
	m_changes.newPages = 0u;
	m_changes.gone.clear();
	if (tick.seconds - m_stretchStart >= kStretchSeconds) {
		// After a pause both are old.
		const bool pause = tick.seconds - m_stretchStart >= 2.0 * kStretchSeconds;
		for (auto& classes : m_demand)
			for (Demand& demand : classes) demand.takenBefore = pause ? 0u : std::exchange(demand.taken, 0u), demand.taken = 0u;
		m_stretchStart = tick.seconds;
	}

	std::array<std::array<uint64_t, kPageSizeClassCount>, 2> room{};
	for (const Role role : { Role::Streaming, Role::Pinned })
		for (uint32_t c = 0u; c < kPageSizeClassCount; ++c) room[RoleIndex(role)][c] = RoomFor(role, c, tick);
	m_canGrow.fill(false);
	for (Pool& pool : m_pools) {
		const uint32_t slabCount = pool.slabs->SlabCount();
		for (uint32_t index = 0u; index < slabCount; ++index) {
			const Slab& slab = m_slabs[pool.firstSlab + index];
			if (slab.state == SlabPool::State::None) continue;
			// Bytes on their way into it need the memory, too, when nobody wants the page any more.
			uint32_t pages = slab.used != 0u || slab.lastUpload > tick.arrivedUploads ? std::max(slab.used, 1u) : 0u;
			// Nor is the page at address 0 room for anybody.
			if (pages != 0u && slab.pool == 0u && slab.inPool == 0u) ++pages;
			pool.slabs->SetLive(index, uint64_t{ pages } * m_config.pageSizes[slab.classIndex]);
		}
		auto& need = room[RoleIndex(pool.role)];
		pool.slabs->Update(need, m_tick, m_tick, false);
		for (uint32_t index = 0u; index < slabCount; ++index) {
			Slab& slab = m_slabs[pool.firstSlab + index];
			const auto state = pool.slabs->StateOf(index);
			if (state == slab.state) continue;
			if (slab.state == SlabPool::State::None) OpenSlab(pool.firstSlab + index, pool.slabs->GroupOf(index));
			auto& open = m_open[RoleIndex(slab.role)][slab.classIndex];
			if (state == SlabPool::State::Open) {
				if (!slab.free.empty()) open.insert(pool.firstSlab + index);
			} else open.erase(pool.firstSlab + index);
			if (state == SlabPool::State::None) CloseSlab(pool.firstSlab + index);
			slab.state = state;
		}
		// What this buffer has or gets, the next one need not have.
		for (uint32_t c = 0u; c < kPageSizeClassCount; ++c) {
			const auto& figures = pool.slabs->Figures(c);
			const uint64_t has = figures.capacity - std::min(figures.capacity, figures.live) + pool.slabs->Coming(c);
			need[c] -= std::min(need[c], has);
		}
		if (pool.role == Role::Streaming) {
			// It depends on the length of the run alone, and the classes are in the order of that.
			for (uint32_t c = 0u; c < kPageSizeClassCount; ++c) {
				const bool same = c != 0u && SlabBytes(pool.role, c) == SlabBytes(pool.role, c - 1u);
				m_canGrow[c] = same ? m_canGrow[c - 1u] : m_canGrow[c] || pool.slabs->CanGet(c);
			}
		}
	}
	// The class that waits for a slab has asked for the one that went, or has room without it.
	if (m_moveTarget != UINT32_MAX && m_leavingSlab == UINT32_MAX && room[RoleIndex(Role::Streaming)][m_moveTarget] == 0u) {
		m_moveTarget = UINT32_MAX;
		m_leavingNext.clear();
	}
	while (m_leavingSlab == UINT32_MAX && !m_leavingNext.empty()) {
		const uint32_t next = m_leavingNext.back();
		m_leavingNext.pop_back();
		// It may have gone by itself.
		if (m_slabs[next].state == SlabPool::State::Open) StartLeaving(next, m_moveTarget);
	}
	for (auto& classes : m_demand)
		for (Demand& demand : classes) demand.wanted = 0u;
	UpdateFigures();
	return m_changes;
}

void PagePool::UpdateFigures() {
	std::array<uint64_t, 2> slabs{}, pages{};
	std::array<uint32_t, kPageSizeClassCount> empty{}; // open slabs without a page
	m_classUsed = {};
	m_memoryUse = {};
	for (const Slab& slab : m_slabs) {
		if (slab.state == SlabPool::State::None) continue;
		slabs[RoleIndex(slab.role)] += SlabBytes(slab.role, slab.classIndex);
		pages[RoleIndex(slab.role)] += uint64_t{ slab.used } * m_config.pageSizes[slab.classIndex];
		if (slab.used != 0u) m_classUsed[RoleIndex(slab.role)][slab.classIndex] = true;
		m_memoryUse.cold += uint64_t{ slab.cold } * m_config.pageSizes[slab.classIndex];
		if (slab.role != Role::Streaming || slab.used != 0u) continue;
		if (slab.state == SlabPool::State::Closing) m_memoryUse.leaving += SlabBytes(slab.role, slab.classIndex);
		else ++empty[slab.classIndex];
	}
	// A class keeps room for its next pages, which can be a slab. The other empty ones close once they stayed empty.
	for (uint32_t c = 0u; c < kPageSizeClassCount; ++c) m_memoryUse.leaving += uint64_t{ empty[c] > 1u ? empty[c] - 1u : 0u } * SlabBytes(Role::Streaming, c);
	for (const Pool& pool : m_pools) {
		const auto memory = pool.slabs->Buffer().Figures();
		m_memoryUse.held += memory.mappedBytes + memory.mappingBytes + memory.retiringBytes;
		m_memoryUse.leaving += memory.retiringBytes;
	}
	for (size_t role = 0; role < 2u; ++role) {
		m_slabBytes[role].store(slabs[role], std::memory_order_relaxed);
		m_pageBytes[role].store(pages[role], std::memory_order_relaxed);
	}
}

bool PagePool::IsComing(Role role, uint32_t classIndex) const {
	return std::ranges::any_of(m_pools, [&](const Pool& pool) { return pool.role == role && pool.slabs->Coming(classIndex) != 0u; });
}

bool PagePool::IsMemoryMoving() const {
	return std::ranges::any_of(m_pools, [](const Pool& pool) {
		const auto memory = pool.slabs->Buffer().Figures();
		return memory.mappingBytes + memory.retiringBytes != 0u;
	});
}

bool PagePool::MoveSlabTo(uint32_t classIndex) {
	if (m_moveTarget != UINT32_MAX || m_leavingSlab != UINT32_MAX || m_noDonorTick[classIndex] == m_tick + 1u) return false;
	for (const Pool& pool : m_pools) {
		if (pool.role != Role::Streaming) continue;
		const auto memory = pool.slabs->Buffer().Figures();
		if (pool.slabs->Draining() || memory.mappingBytes + memory.retiringBytes != 0u) return false;
		// Nor one that has its memory and is not open yet: its units look free here.
		for (uint32_t c = 0u; c < kPageSizeClassCount; ++c)
			if (pool.slabs->Coming(c) != 0u) return false;
	}
	std::array<uint32_t, kPageSizeClassCount> slabs{};
	std::array<uint64_t, kPageSizeClassCount> spare{}; // pages that are free or cold
	for (const Slab& slab : m_slabs) {
		if (slab.role != Role::Streaming || slab.state != SlabPool::State::Open) continue;
		++slabs[slab.classIndex];
		spare[slab.classIndex] += slab.pageCount - slab.used + slab.cold;
	}
	// The donor keeps a slab, and what its slab still uses fits in the rest. A class without any gets one all the same: its groups could
	// never load. The same for each class of several small slabs that go together.
	const bool first = slabs[classIndex] == 0u;
	const auto canLose = [&](std::span<const uint32_t> leaving) {
		for (const uint32_t index : leaving) {
			const uint32_t from = m_slabs[index].classIndex;
			uint32_t count = 0u;
			uint64_t pages = 0u;
			for (const uint32_t other : leaving)
				if (m_slabs[other].classIndex == from) ++count, pages += m_slabs[other].pageCount;
			if (from == classIndex || slabs[from] <= count || (!first && spare[from] < pages)) return false;
		}
		return true;
	};
	std::vector<uint32_t> best;
	uint64_t bestHot = UINT64_MAX;
	const auto consider = [&](std::span<const uint32_t> leaving) {
		if (leaving.empty() || !canLose(leaving)) return;
		uint64_t hot = 0u;
		for (const uint32_t index : leaving) hot += uint64_t{ m_slabs[index].used - m_slabs[index].cold } * m_config.pageSizes[m_slabs[index].classIndex];
		if (hot >= bestHot) return;
		bestHot = hot;
		best.assign(leaving.begin(), leaving.end());
	};
	const bool forSmall = SlabBytes(Role::Streaming, classIndex) < m_config.slabSize;
	const uint32_t units = m_config.slabSize / m_config.smallSlabSize; // of a large slab, which starts at a multiple of that
	std::vector<uint32_t> together;
	for (const Pool& pool : m_pools) {
		if (pool.role != Role::Streaming) continue;
		for (uint32_t place = 0u; place < pool.slabs->SlabCount(); place += units) {
			together.clear();
			const uint32_t end = std::min(place + units, pool.slabs->SlabCount());
			for (uint32_t index = pool.firstSlab + place; index < pool.firstSlab + end; ++index)
				if (m_slabs[index].state != SlabPool::State::None) together.push_back(index);
			// One large slab, or small ones.
			if (forSmall) for (const uint32_t& index : together) consider({ &index, 1u });
			else if (end - place == units) consider(together);
		}
	}
	if (best.empty()) {
		m_noDonorTick[classIndex] = m_tick + 1u;
		return false;
	}
	for (const uint32_t index : best) {
		const Slab& slab = m_slabs[index];
		spdlog::info("PagePool: slab {} goes from {} KiB to {} KiB pages ({} of {} taken, {} of those cold)", index, m_config.pageSizes[slab.classIndex] / 1024u,
			m_config.pageSizes[classIndex] / 1024u, slab.used, slab.pageCount, slab.cold);
	}
	StartLeaving(best.front(), classIndex);
	m_leavingNext.assign(best.begin() + 1, best.end());
	return true;
}

void PagePool::StartLeaving(uint32_t slabIndex, uint32_t targetClass) {
	Slab& slab = m_slabs[slabIndex];
	m_pools[slab.pool].slabs->Vacate(slab.inPool, m_tick);
	slab.state = SlabPool::State::Closing;
	m_open[RoleIndex(slab.role)][slab.classIndex].erase(slabIndex);
	m_leaving = { slab.firstPageID, slab.pageCount, ++m_leftSlabs };
	m_leavingSlab = slabIndex;
	m_moveTarget = targetClass;
}

bool PagePool::VacateNext() {
	if (m_moveTarget != UINT32_MAX || m_leavingSlab != UINT32_MAX) return false;
	for (uint32_t step = 0u; step < m_slabs.size(); ++step) {
		const uint32_t index = m_nextVacated++ % static_cast<uint32_t>(m_slabs.size());
		const Slab& slab = m_slabs[index];
		if (slab.role != Role::Streaming || slab.state != SlabPool::State::Open || slab.used == 0u) continue;
		StartLeaving(index, slab.classIndex);
		return true;
	}
	return false;
}

void PagePool::Reset() {
	for (auto& classes : m_open)
		for (auto& open : classes) open.clear();
	for (uint32_t index = 0u; index < m_slabs.size(); ++index) {
		Slab& slab = m_slabs[index];
		if (slab.state == SlabPool::State::None) continue;
		slab.used = slab.cold = 0u;
		slab.lastUpload = 0u;
		Refill(slab);
		if (slab.state == SlabPool::State::Open) m_open[RoleIndex(slab.role)][slab.classIndex].insert(index);
	}
	m_demand = {};
	m_uploadBatch = 0u;
	UpdateFigures();
}

// Pages
uint32_t PagePool::TakePage(Role role, uint32_t classIndex) {
	auto& open = m_open[RoleIndex(role)][classIndex];
	if (open.empty()) return kNoPage;
	Slab& slab = m_slabs[*open.begin()];
	const uint32_t page = slab.free.back();
	slab.free.pop_back();
	++slab.used;
	if (slab.free.empty()) open.erase(open.begin());
	m_demand[RoleIndex(role)][classIndex].taken += m_config.pageSizes[classIndex];
	return page;
}

void PagePool::GivePage(uint32_t page) {
	const uint32_t slabIndex = PageToSlabIndexLocked(page);
	if (slabIndex >= m_slabs.size() || m_slabs[slabIndex].used == 0u) throw std::logic_error("PagePool: a page is given back that nobody has");
	Slab& slab = m_slabs[slabIndex];
	--slab.used;
	slab.free.push_back(page);
	if (slab.state == SlabPool::State::Open) m_open[RoleIndex(slab.role)][slab.classIndex].insert(slabIndex);
}

void PagePool::GiveUnusedPage(uint32_t page) {
	GivePage(page);
	const Slab& slab = m_slabs[PageToSlabIndexLocked(page)];
	uint64_t& taken = m_demand[RoleIndex(slab.role)][slab.classIndex].taken;
	taken -= std::min<uint64_t>(taken, m_config.pageSizes[slab.classIndex]);
}

void PagePool::SetPageCold(uint32_t page, bool cold) {
	const uint32_t slabIndex = PageToSlabIndexLocked(page);
	if (slabIndex >= m_slabs.size()) return;
	m_slabs[slabIndex].cold += cold ? 1u : ~0u;
}

bool PagePool::IsPinned(uint32_t page) const {
	const uint32_t slabIndex = PageToSlabIndexLocked(page);
	return slabIndex < m_slabs.size() && m_slabs[slabIndex].role == Role::Pinned;
}

PagePool::ClassUse PagePool::GetClassUse(Role role, uint32_t classIndex) const {
	ClassUse use{};
	for (const Slab& slab : m_slabs) {
		if (slab.role != role || slab.state == SlabPool::State::None || slab.classIndex != classIndex) continue;
		++use.slabs;
		use.pages += slab.pageCount;
		use.used += slab.used;
		use.cold += slab.cold;
	}
	return use;
}

void PagePool::Report(double seconds) {
	for (size_t index = 0; index < m_pools.size(); ++index) {
		const Pool& pool = m_pools[index];
		uint64_t used = 0u, cold = 0u;
		for (uint32_t slab = 0u; slab < pool.slabs->SlabCount(); ++slab) {
			const Slab& state = m_slabs[pool.firstSlab + slab];
			used += uint64_t{ state.used } * m_config.pageSizes[state.classIndex];
			cold += uint64_t{ state.cold } * m_config.pageSizes[state.classIndex];
		}
		if (pool.slabs->Buffer().Figures().mappedSlabs == 0u) continue;
		if (const auto line = pool.slabs->Report(used, cold, seconds)) {
			spdlog::info("CLod page memory, buffer {} ({}): {}", index, pool.role == Role::Pinned ? "pinned" : "streaming", *line);
		}
	}
}

std::pair<uint32_t, uint32_t> PagePool::AcquirePageIds(uint32_t count) {
	const auto best = std::ranges::min_element(m_freePageIdRanges, {}, [&](const auto& range) { return range.second < count ? UINT32_MAX : range.second; });
	if (best != m_freePageIdRanges.end() && best->second >= count) {
		const auto range = *best;
		m_freePageIdRanges.erase(best);
		return range;
	}
	std::unique_lock lock(m_slabMutex);
	const uint32_t first = m_totalPageCapacity;
	m_totalPageCapacity += count;
	m_pageSlabIndex.resize(m_totalPageCapacity, UINT32_MAX);
	return { first, count };
}

// Upload
void PagePool::UploadPage(uint32_t globalPageID, std::span<const std::byte> page, uint32_t part) {
	static_assert(kPageOwnerByteOffset == sizeof(CLodPageHeader) + offsetof(CLodPartPageHeader, owner));
	if (page.size() < kPageOwnerByteOffset + sizeof(part)) throw std::invalid_argument("PagePool: a page without room for its header");
	UploadToPage(globalPageID, 0u, page.data(), page.size(), &part);
}

void PagePool::UploadPageOwner(uint32_t globalPageID, uint32_t part) {
	UploadToPage(globalPageID, kPageOwnerByteOffset, &part, sizeof(part), nullptr);
}

void PagePool::UploadToPage(uint32_t globalPageID, uint32_t intraPageByteOffset,
							const void* data, size_t dataSize, const uint32_t* part) {
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID); // the worker's own thread: no lock
	if (slabIndex >= m_slabs.size()) {
		throw std::out_of_range("PagePool upload targets an unknown page");
	}
	Slab& slab = m_slabs[slabIndex];
	assert(intraPageByteOffset + dataSize <= m_config.pageSizes[slab.classIndex]);
	const uint64_t slabOffset = PageByteOffsetLocked(slab, globalPageID) + intraPageByteOffset;
	slab.lastUpload = m_uploadBatch;
	auto target = org::runtime::UploadTarget::FromShared(GetBuffer(slab.pool));
	if (m_uploadFn) {
		m_uploadFn(data, dataSize, target, slabOffset, part);
	} else {
		throw std::runtime_error("PagePool upload owner is not configured");
	}
}

// Accessors
std::shared_ptr<org::Buffer> PagePool::GetBuffer(uint32_t bufferIndex) const {
	return bufferIndex < m_pools.size() ? m_pools[bufferIndex].slabs->Buffer().Resource() : nullptr;
}

uint32_t PagePool::GetPageAddress(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	if (slabIndex >= m_slabs.size()) return 0u;
	const Slab& slab = m_slabs[slabIndex];
	return (slab.pool << kPageAddressOffsetBits) | static_cast<uint32_t>(PageByteOffsetLocked(slab, globalPageID) >> kPageAddressStepShift);
}

std::shared_ptr<org::Buffer> PagePool::GetPageBuffer(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	return slabIndex < m_slabs.size() ? GetBuffer(m_slabs[slabIndex].pool) : nullptr;
}

uint64_t PagePool::GetPageByteOffset(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	return slabIndex < m_slabs.size() ? PageByteOffsetLocked(m_slabs[slabIndex], globalPageID) : 0u;
}

uint64_t PagePool::PageByteOffsetLocked(const Slab& slab, uint32_t globalPageID) const {
	return slab.byteOffset + static_cast<uint64_t>(globalPageID - slab.firstPageID) * m_config.pageSizes[slab.classIndex];
}

uint32_t PagePool::PageToSlabIndexLocked(uint32_t globalPageID) const {
	// A dense lookup: this runs for every page the streaming pass touches, and pinned slabs alone number in the hundreds.
	if (globalPageID >= m_pageSlabIndex.size()) return UINT32_MAX;
	const uint32_t slabIndex = m_pageSlabIndex[globalPageID];
	if (slabIndex >= m_slabs.size()) return UINT32_MAX;
	const Slab& slab = m_slabs[slabIndex];
	// A slab may use fewer page IDs than it has, and one without memory has none.
	return globalPageID - slab.firstPageID < slab.pageCount ? slabIndex : UINT32_MAX;
}

uint32_t PagePool::GetTotalPageCount() const {
	std::shared_lock lock(m_slabMutex);
	return m_totalPageCapacity;
}

uint32_t PagePool::SelectPageSizeClassIndex(Role role, uint64_t payloadBytes) const {
	const auto& classOfSteps = m_classOfSteps[RoleIndex(role)];
	const uint64_t steps = payloadBytes != 0u ? (payloadBytes - 1u) >> kPageAddressStepShift : 0u;
	return classOfSteps[std::min<uint64_t>(steps, classOfSteps.size() - 1u)];
}

uint32_t PagePool::GetPageSize(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	return slabIndex < m_slabs.size() ? m_config.pageSizes[m_slabs[slabIndex].classIndex] : 0u;
}

uint32_t PagePool::GetPageSizeClassIndex(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	return slabIndex < m_slabs.size() ? m_slabs[slabIndex].classIndex : 0u;
}

} // namespace org::clod
