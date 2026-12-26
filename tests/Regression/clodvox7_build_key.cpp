// Review 2026-12-26, round 7, clodvox-F2: CLodEval keeps a variant's build as long as nothing it depends on has changed (Suite.h, BuildVariant). A
// .gltf's geometry is in the .bin it names, so a new .bin has to be built again. This program is also the cache tool that BuildVariant starts: called
// with --manifest=<path> it writes an empty manifest there. Returns 0 pass, 1 bug, 2 broken control.
#include <Windows.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

#include "Suite.h"

using namespace org::clod::eval;
namespace fs = std::filesystem;

namespace {
void Write(const fs::path& path, std::string_view text)
{
	std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
}

const char* Name(BuildOutcome outcome)
{
	return outcome == BuildOutcome::Built ? "built" : outcome == BuildOutcome::UpToDate ? "up to date" : "failed";
}
}

int main(int argc, char** argv)
{
	constexpr std::string_view kManifest = "--manifest=";
	for (int index = 1; index < argc; ++index) {
		if (std::string_view(argv[index]).starts_with(kManifest)) {
			Write(fs::path(std::string(argv[index]).substr(kManifest.size())), "{}\n");
			return 0;
		}
	}

	wchar_t self[4096]{};
	const DWORD length = GetModuleFileNameW(nullptr, self, static_cast<DWORD>(std::size(self)));
	if (length == 0u || length >= std::size(self)) {
		std::printf("CONTROL FAILED: no path of this program\n");
		return 2;
	}
	const fs::path root = fs::temp_directory_path() / ("clodvox_build_key_" + std::to_string(GetCurrentProcessId()));
	std::error_code ignored;
	fs::remove_all(root, ignored);
	fs::create_directories(root);
	const fs::path gltf = root / "asset.gltf", bin = root / "asset.bin";
	Write(gltf, R"({"asset":{"version":"2.0"},"buffers":[{"uri":"asset.bin","byteLength":4}]})");
	Write(bin, "aaaa");

	Suite suite;
	suite.name = "build_key";
	suite.workspace = root / "workspace";
	suite.assets.push_back({ "asset", gltf });
	SuiteVariant variant;
	variant.name = "base";
	BuildOptions options;
	options.cacheTool = fs::path(self);

	std::string error;
	const BuildOutcome first = BuildVariant(suite, variant, options, error);
	const BuildOutcome same = BuildVariant(suite, variant, options, error);
	// Another length, so the change shows whatever the file time's resolution is.
	Write(gltf, R"({"asset":{"version":"2.0"},"buffers":[{"uri":"asset.bin","byteLength":4}]}   )");
	const BuildOutcome newGltf = BuildVariant(suite, variant, options, error);
	Write(bin, "bbbbbbbb");
	const BuildOutcome newBin = BuildVariant(suite, variant, options, error);
	fs::remove_all(root, ignored);

	if (first != BuildOutcome::Built || same != BuildOutcome::UpToDate || newGltf != BuildOutcome::Built) {
		std::printf("CONTROL FAILED: expected built, up to date, built (a new .gltf), got %s, %s, %s (%s)\n", Name(first), Name(same), Name(newGltf), error.c_str());
		return 2;
	}
	std::printf("CONTROL ok\n");
	if (newBin != BuildOutcome::Built) {
		std::printf("BUG clodvox-F2: expected a changed asset.bin to be built again, got %s\n", Name(newBin));
		return 1;
	}
	return 0;
}
