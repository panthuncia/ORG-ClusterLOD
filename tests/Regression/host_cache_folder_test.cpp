// CLod's cache under a folder whose name the ANSI code page cannot hold (a Cyrillic or Japanese folder on a Western Windows) must
// work as under any other: a lookup of a file that is not packed answers false, so the loose file is read or built.
// Expected value: CachePack.h, "False when there is no pack, it does not hold this file ...".
// The cache root is chosen once per process, so the control (an ASCII folder) runs in a process of its own. Nothing is written.
// CPU only. Returns 0 pass, 1 bug, 2 broken control or setup, 77 skipped.
#include <Windows.h>
#include <process.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>

#include <ORGClusterLOD/CachePack.h>
#include <ORGClusterLOD/CachePaths.h>

namespace {

// A folder name the code page cannot hold; empty when it holds them all (UTF-8).
std::wstring UnrepresentableName() {
	if (GetACP() == CP_UTF8) return {};
	for (const std::wstring_view name : { L"\u0418\u0433\u0440\u044B", L"\u30B2\u30FC\u30E0", L"\u0627\u0644\u0639\u0627\u0628" }) {
		char narrow[64]{};
		BOOL lost = FALSE;
		const int length = WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, name.data(), static_cast<int>(name.size()), narrow,
			static_cast<int>(std::size(narrow)), nullptr, &lost);
		if (length == 0 || lost) return std::wstring(name);
	}
	return {};
}

// 0 when a lookup answers "not packed" twice, 1 when it throws, 2 when the setup is wrong.
int LookUp(const std::wstring& folder) {
	const auto root = std::filesystem::temp_directory_path() / (L"host_cache_" + std::to_wstring(GetCurrentProcessId())) / folder;
	if (!org::clod::SetCacheRootPath(root)) return 2;
	const std::filesystem::path file = org::clod::BuildCacheFilePath(L"mesh.clod", L"clod\\meshes");
	for (int i = 0; i < 2; ++i) {
		try {
			org::clod::CachePack::Entry entry;
			if (org::clod::CachePack::Find(file, entry)) return 2;
		} catch (const std::exception& error) {
			std::printf("  lookup %d threw: %s\n", i + 1, error.what());
			return 1;
		}
	}
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	_putenv_s("ORGCLOD_CACHE_PACK", ""); // the pack is on by default
	if (argc > 1 && std::string_view(argv[1]) == "ascii") return LookUp(L"cache");

	wchar_t self[MAX_PATH * 4]{};
	const DWORD length = GetModuleFileNameW(nullptr, self, static_cast<DWORD>(std::size(self)));
	if (length == 0 || length >= std::size(self) || _wspawnl(_P_WAIT, self, L"host_cache_folder_test", L"ascii", nullptr) != 0) {
		std::printf("CONTROL broken: a lookup under an ASCII cache folder failed\n");
		return 2;
	}
	std::printf("CONTROL ok\n");
	const std::wstring name = UnrepresentableName();
	if (name.empty()) {
		std::printf("SKIP: the ANSI code page holds every name tried\n");
		return 77;
	}
	const int result = LookUp(name);
	if (result == 1) std::printf("BUG cache folder: expected a lookup to answer 'not packed', got an exception\n");
	else if (result == 2) std::printf("CONTROL broken: the cache root could not be set, or a pack was found\n");
	else std::printf("PASS cache folder\n");
	return result;
}
