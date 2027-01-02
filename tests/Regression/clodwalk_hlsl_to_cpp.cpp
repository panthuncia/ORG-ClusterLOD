// Turns the text of the culling walk's shaders into C++, for clodwalk_combined_test.cpp: the shaders themselves run on the CPU, one lane
// a wave, against the scene of clodwalk_scene_stubs.h.
//
//   clodwalk_hlsl_to_cpp <CLod shader folder> <output> <fault>
//
// fault: 0 for the shaders as they are, else the number of a fault to put in (kFaults), which the test has to notice. Every text that is
// looked for has to be there exactly once: a changed shader fails the build here instead of testing nothing.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <regex>
#include <sstream>
#include <string>
#include <string_view>

#include "clodwalk_faults.h"

namespace {

[[noreturn]] void Fail(const std::string& what)
{
	std::fprintf(stderr, "clodwalk_hlsl_to_cpp: %s\n", what.c_str());
	std::exit(1);
}

std::string Read(const std::string& path)
{
	std::ifstream file(path, std::ios::binary);
	if (!file) Fail("no file " + path);
	std::string text{ std::istreambuf_iterator<char>(file), {} };
	std::erase(text, '\r');
	return text;
}

size_t Once(const std::string& text, std::string_view what)
{
	const size_t at = text.find(what);
	if (at == std::string::npos) Fail("not found: " + std::string(what));
	if (text.find(what, at + 1u) != std::string::npos) Fail("found twice: " + std::string(what));
	return at;
}

std::string Translate(const std::string& text)
{
	static const std::regex include(R"(^\s*#\s*include.*$)");
	static const std::regex attribute(R"(\[(loop|unroll|branch|flatten|numthreads)(\([^\]]*\))?\])");
	static const std::regex semantic(R"(\s*:\s*SV_\w+)");
	static const std::regex reference(R"(\b(?:in)?out\s+(?:row_major\s+)?([\w<>]+)\s+(\w+))");
	static const std::regex zero(R"(\(([A-Za-z]\w*)\)\s*0u?(?![\w.]))");
	static const std::regex splat(R"((\d+\.\d+f)\.xxx)");
	static const std::regex swizzle(R"(\.(xyz|xy|yz|zw)(?!\w))");
	std::istringstream lines(text);
	std::string result, line;
	while (std::getline(lines, line)) {
		if (std::regex_match(line, include)) continue;
		const size_t comment = line.find("//");
		if (comment != std::string::npos) line.erase(comment);
		line = std::regex_replace(line, attribute, "");
		line = std::regex_replace(line, semantic, "");
		line = std::regex_replace(line, reference, "$1& $2");
		line = std::regex_replace(line, zero, "$1{}");
		line = std::regex_replace(line, splat, "float3($1, $1, $1)");
		std::string swizzled;
		std::smatch match;
		while (std::regex_search(line, match, swizzle)) {
			std::string name = match[1];
			name[0] = static_cast<char>(name[0] - 'a' + 'A');
			swizzled += match.prefix().str() + "." + name + "()";
			line = match.suffix();
		}
		line = swizzled + line;
		result += line + "\n";
	}
	return result;
}

} // namespace

int main(int argc, char** argv)
{
	if (argc != 4) Fail("usage: <shader folder> <output> <fault>");
	const std::string folder = std::string(argv[1]) + "/";
	const size_t fault = std::strtoul(argv[3], nullptr, 10);
	if (fault > std::size(clodwalk_test::kFaults)) Fail("no such fault");

	std::string faultFile;
	const auto load = [&](const char* name) {
		std::string text = Read(folder + name);
		if (fault != 0u && clodwalk_test::kFaults[fault - 1u].file == std::string_view(name)) {
			const auto& change = clodwalk_test::kFaults[fault - 1u];
			text.replace(Once(text, change.text), std::string_view(change.text).size(), change.fault);
			faultFile = name;
		}
		return text;
	};

	std::string out = "// Made by clodwalk_hlsl_to_cpp.\n";
	for (const char* name : { "include/clodSceneTypes.hlsli", "include/clodPageAddress.hlsli", "include/generated/clodPageLayout.hlsli",
			 "include/clodStructs.hlsli", "include/clodPageAccess.hlsli", "include/clodPartAccess.hlsli", "include/clodPartPages.hlsli",
			 "include/clodCullingConfig.hlsli" }) {
		out += Translate(load(name));
	}
	out += "#include \"clodwalk_scene_stubs.h\"\n";
	// computeCulling.hlsl sets how many clusters may be replayed before it includes the records. The same definition again, further down, is allowed.
	const std::string culling = load("computeCulling.hlsl");
	const size_t capacity = Once(culling, "#define CLOD_CLUSTER_REPLAY_CAPACITY ");
	out += "uint CLodListCapacity(uint list);\n" + culling.substr(capacity, culling.find('\n', capacity) + 1u - capacity);
	for (const char* name : { "include/clodCullingRecords.hlsli", "include/clodTraversal.hlsli", "include/clodPageWalk.hlsli" }) {
		out += Translate(load(name));
	}
	// Of the cluster kernel, what decides for whom a cluster is drawn. The rest of it writes lists for the rasterizers.
	const std::string cluster = load("include/clodClusterCull.hlsli");
	const size_t begin = Once(cluster, "#if CLOD_RT_VIEW\n                CLodWalkFor asked = ");
	const std::string_view last = "                }\n#endif\n";
	const size_t end = cluster.find(last, Once(cluster, "                    lateEmit = survives;\n#endif\n")) + last.size();
	if (end <= begin) Fail("the cluster kernel's text has another order");
	out += "#define CLODWALK_CLUSTER_DECISION_FOLLOWS 1\n#include \"clodwalk_cluster_stub.h\"\n";
	out += Translate(cluster.substr(begin, end - begin));
	out += "#undef CLODWALK_CLUSTER_DECISION_FOLLOWS\n#include \"clodwalk_cluster_stub.h\"\n";
	out += Translate(culling);
	if (fault != 0u && faultFile.empty()) Fail("the fault's file is not one of the shaders");

	std::ofstream file(argv[2], std::ios::binary);
	file << out;
	return file.good() ? 0 : 1;
}
