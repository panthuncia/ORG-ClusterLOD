#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>

#include <rhi.h>

// What CLod's CPU work runs on and the device it creates objects on, both from its host's installed services
// (CLodHost.h: CLodHostServices::taskRunner and device). CLod names its tasks by lane (how urgent) and kind (which budget they
// draw on); a host maps both onto its scheduler.
namespace org::clod {

	enum class CLodTaskLane : uint8_t { FrameCritical, Streaming, Background };
	enum class CLodTaskKind : uint8_t { General, GeometryStreaming, GpuBufferBuild };

	// Handed to a task while it runs.
	class CLodTaskContext {
	public:
		virtual ~CLodTaskContext() = default;
		// Whether the task's scope was cancelled: the task should return early.
		virtual bool StopRequested() const noexcept = 0;
	};

	// Tasks submitted in a scope stop being started once it is cancelled; CancelAndWait also waits for the running ones.
	class ICLodTaskScope {
	public:
		virtual ~ICLodTaskScope() = default;
		virtual void Cancel() noexcept = 0;
		virtual void Wait() = 0;
		virtual void CancelAndWait() = 0;
	};

	using CLodTask = std::function<void(const CLodTaskContext&)>;

	class ICLodTaskRunner {
	public:
		virtual ~ICLodTaskRunner() = default;
		// Null when the host's scheduler is not running (yet).
		virtual std::shared_ptr<ICLodTaskScope> CreateScope(std::string_view name) = 0;
		// A null scope runs the task in the process's scope. False when the task was refused (it will not run).
		virtual bool Submit(const std::shared_ptr<ICLodTaskScope>& scope, CLodTaskLane lane, CLodTaskKind kind, std::string_view name,
			CLodTask task) = 0;
		// A blocking operation (file IO) on the host's blocking threads, then a continuation on lane.
		virtual bool SubmitBlockingIo(const std::shared_ptr<ICLodTaskScope>& scope, CLodTaskKind kind, std::string_view name,
			CLodTask blockingOperation, CLodTaskLane continuationLane, CLodTask continuation) = 0;
		// func(i) for every i below itemCount, returning when all ran.
		virtual void ParallelFor(std::string_view name, size_t itemCount, const std::function<void(size_t)>& func) = 0;
		// How many threads run blocking operations (for statistics).
		virtual uint32_t BlockingThreadCount() const noexcept = 0;
	};

	// The installed services' runner (CLodHostServices::taskRunner). Any thread; throws std::logic_error when none are installed.
	ICLodTaskRunner& CLodTaskRunner();

	// The device CLod creates its objects on (timelines, the disk streaming pipeline): CLodHostServices::device's. Throws
	// std::logic_error when none are installed.
	rhi::Device CLodDevice();

} // namespace org::clod
