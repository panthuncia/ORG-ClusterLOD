// CLodEval: measures CLod hierarchies from the command line. See docs/clod-evaluation.md.
//
// Commands that need a build run CLodCacheTool as a child process, so the generator and this tool
// can be rebuilt independently. This binary links neither the renderer nor the generator.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <thread>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <functional>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <ORGClusterLOD/CachePack.h>
#include <ORGClusterLOD/CachePaths.h>
#include <spdlog/spdlog.h>

#include "Analyzers/VoxelFidelity.h"
#include "Analyzers/Analyzers.h"
#include "Capture.h"
#include "Core/Analyzer.h"
#include "Core/HostPaths.h"
#include "Core/PartDigest.h"
#include "Core/MergeHierarchy.h"
#include "Core/PartsCensus.h"
#include "Core/VoxelFill.h"
#include "Core/TreeLevels.h"
#include "Core/VoxelLimits.h"
#include "Core/SharingCensus.h"
#include "Core/RayCuts.h"
#include "Core/ViewCost.h"
#include "Core/Process.h"
#include "Core/Results.h"
#include "Suite.h"

namespace org::clod::eval {

namespace {
namespace fs = std::filesystem;
using namespace org::clod::eval;

constexpr int kExitOk = 0;
constexpr int kExitDiffers = 1;
constexpr int kExitNotComparable = 2;
constexpr int kExitError = 3;

constexpr const char* kUsage = R"(CLodEval: measure CLod hierarchies.

  CLodEval build <suite> [--variant name] [--force] [--reuse-builds] [--meshes i,j,...] [--workspace dir]
      Build each variant's caches with CLodCacheTool. Skipped if nothing changed. --reuse-builds keeps a build whose
      settings match even though CLodCacheTool was rebuilt since. --meshes (glTF mesh indices, the N in /glTF/Mesh/N)
      works on every suite command: each variant becomes "<variant>~m<tag>", built, analyzed and captured from those
      meshes only, beside the full build. analyze --meshes without a subset build measures those meshes of the full one.
  CLodEval analyze <suite> [--variant name] [--filter asset] [--analyzer id ...] [--branch triangle|voxel] [--workspace dir]
      Run analyzers on built caches and write results/<variant>.jsonl and .csv. A forked mesh is measured per
      branch, as <mesh>#triangle and <mesh>#voxel, or only the --branch given under the mesh's own name.
  CLodEval run <suite> [same options as build and analyze]
      build, then analyze, then check the suite's budgets.
  CLodEval inspect <cache.clodmeta|directory> [--group N] [--json]
      Describe caches. Works on any cache, including SARPPreprocessor's.
  CLodEval fork-census <cache tree> --out rows.csv [--threads N]
      Every forked (triangle/voxel) mesh in a tree: what each branch draws at a range of cuts, and totals.
  CLodEval merge-report <root.clodmeta|directory> [--json] [--out report.json]
      Describe merge-hierarchy roots: the merge tree by level, portals and parts, and what each cut draws.
  CLodEval merge-census <cache tree> --out prefix [--threads N] [--reach-cut 440] [--branch triangle|voxel]
      Every merge root in a tree through hierarchy.merge, in parallel: results files, one row per root, totals and worst roots.
  CLodEval voxel-fill <cache.clodmeta|directory> [--filter text] [--threads N]  (and the parts of each)
      How full voxel clusters are, by level: cubes a cluster, clusters a refined run, runs a group, and cubes that share their place.
  CLodEval voxel-limits <mesh.clodmeta> --distances a,b,... [--elevation degrees] [--height 1600] [--directions 64] [--levels]
      The voxels a view draws (field of view 60, --height pixels high) against what its pixels, and pictures from all around, can show; voxel
      widths in pixels and why no coarser level is drawn; cuts at other thresholds; voxels of one place; what a pixel-wide grid would need.
      --splits [--materials a,b,...] [--only-splits]: cubes and full clusters if refined groups, nodes, levels, placements, bones or materials
      (by palette slot, a number for each) no longer kept voxels apart; pixels of the cubes' rectangles; area against the finest triangles.
  CLodEval voxel-outline <mesh.clodmeta>... [--distances a,b,...] [--elevation degrees] [--turns degrees,...]   outlines of caches of one asset, and holes in what is solid
  CLodEval voxel-levels <mesh.clodmeta> <levels> [<levels before thinning>] [--distances a,b,...] [--elevation degrees] [--outline]
      Trial levels of the whole mesh (Core/TreeLevels.h) against what it draws now. --thin: ways to thin the first file's cells, against the
      second's. --mixes: how many materials cubes and clusters hold. --forest x,y,z,pitch [--sample n]: a forest of the mesh on a 2560 x 1600 screen.
  CLodEval view-cost <mesh.clodmeta> --eye x,y,z [--eye ...] | --distances a,b,... [--threshold 1] [--branch triangle|voxel] [--open-edges] [--json]
      What a part and the parts it opens draw from a point at 1080 lines and 60 degrees, all around, nothing culled; and with
      --open-edges, whether the drawn surface is closed (cracks between levels or pieces).
  CLodEval ray-cuts <mesh.clodmeta> --eye x,y,z,yaw,pitch [--eye ...] [--places file] [--size 2560x1600] [--threshold 1]
      What the ray tracing view lists for copies of a mesh (a line "x y z turn" each; without a file one at the origin) at 60 degrees: every
      placement's own cut, and with placements that select the same cut sharing it. Exit 1 when a shared cut is not the placement's own.
  CLodEval parts-census <cache tree> --out rows.csv [--threads N]
      Every mesh in a tree: parts per root and per group, coarsest groups and their clusters, and pages each page depends on.
  CLodEval validate <cache root> [--out rows.csv] [--parts <text>] [--threads N]
      Every rule of the page format on every entry (or those whose name has the text), packed or loose, and what the pages, their
      dependencies and links cost. Exit 1 when an entry breaks a rule or cannot be read.
  CLodEval digest <cache root> --out prefix [--threads N] [--groups <text>]
      What every entry holds, whatever its page layout, read from the cache pack too: prefix.parts.tsv, a line per part, and the
      pages, bytes and page dependencies in prefix.pages.csv. --groups also writes prefix.groups.tsv, a line per group of the
      parts whose name has the text.
  CLodEval sharing-census <cache root> --out prefix [--threads N]
      What parts have in common, packed or loose: prefix.parts.csv, prefix.references.tsv (part, part it opens, portals),
      prefix.clusters.bin, a record per cluster (SharedClusterRow), and prefix.pages.bin, a page's part and size.
  CLodEval view-root <root.clodmeta|directory> [--size 1920x1080] [--script steps.json]
      Open the viewer on a merge-hierarchy root and the parts its portals open, from the cache tree alone.
  CLodEval voxel-fidelity <cache.clodmeta|directory> --out rows.csv
  CLodEval voxel-samples <cache.clodmeta> --cells cells.csv --triangles triangles.csv
      Per voxel group: how much of the source surface its cells cover, and how surface-like that source is.
  CLodEval analyze-cache <cache.clodmeta|directory> --out results.jsonl [--analyzer id ...] [--asset name] [--branch triangle|voxel]
      Run analyzers on caches that did not come from a suite.
  CLodEval compare <a.jsonl> <b.jsonl> [--threshold 0.01] [--budget file.json] [--all] [--json]
      Compare two results files. Exit 0 same, 1 different or over budget, 2 not comparable, 3 error.
  CLodEval capture <suite> [--variant name] [--force] [--workspace dir]
      Render built caches with CLodCapture, as the suite's capture block asks. Skipped if nothing changed.
  CLodEval score <suite> [--variant name] [--workspace dir]
      Score the captures and write results/<variant>.images.jsonl, .csv and per-view contact sheets.
  CLodEval report <suite> [--workspace dir]
      Write report/index.html from the scored variants.
  CLodEval transition <suite> [--variant name] [--force] [--workspace dir]
      Only the triangle-to-voxel views: finds the switch, renders just before and after, writes transition.png.
  CLodEval view <suite> [--variant name] [--asset name] [--parts substring] [--size 1920x1080] [--workspace dir]
      Open the viewer on a built variant: debug views, hierarchy overlays, group selection and before/after compare.
  CLodEval full <suite> [same options as build]
      build, analyze, capture, score, then report.
  CLodEval worst <results.jsonl | suite --variant name> --metric id [--tag key=value ...] [--top 10] [--baseline results.jsonl|variant]
      Meshes ranked worst first by one metric (or by its change from the baseline), and the --meshes list for them.
  CLodEval list-analyzers
)";

struct Arguments {
	std::vector<std::string> positional;
	std::map<std::string, std::vector<std::string>> options;

	bool Has(const std::string& name) const { return options.contains(name); }
	std::string Value(const std::string& name, const std::string& fallback = {}) const
	{
		const auto found = options.find(name);
		return found != options.end() && !found->second.empty() ? found->second.back() : fallback;
	}
	std::vector<std::string> Values(const std::string& name) const
	{
		const auto found = options.find(name);
		return found != options.end() ? found->second : std::vector<std::string>{};
	}
};

// Flags take no value. Anything else starting with -- takes the next argument, and an unknown name is
// an error: a mistyped --filter that was quietly ignored would report on the wrong thing.
Arguments ParseArguments(int argc, char** argv)
{
	static const std::vector<std::string> kFlags = { "--force", "--json", "--all", "--reuse-builds", "--open-edges", "--levels", "--splits", "--only-splits", "--outline", "--thin", "--mixes" };
	static const std::vector<std::string> kValued = {
		"--variant", "--workspace", "--filter", "--analyzer", "--group", "--cells", "--triangles", "--out", "--asset", "--threshold", "--budget", "--cache-tool", "--size", "--script", "--parts",
		"--threads", "--groups", "--reach-cut", "--branch", "--meshes", "--metric", "--top", "--tag", "--baseline", "--eye", "--distances", "--elevation", "--height", "--directions", "--materials", "--forest", "--sample", "--turns", "--places" };
	Arguments arguments;
	for (int index = 2; index < argc; ++index) {
		const std::string argument = argv[index];
		if (!argument.starts_with("--")) {
			arguments.positional.push_back(argument);
		}
		else if (std::ranges::find(kFlags, argument) != kFlags.end()) {
			arguments.options[argument];
		}
		else if (std::ranges::find(kValued, argument) != kValued.end()) {
			if (index + 1 >= argc) {
				throw std::runtime_error(std::format("{} needs a value", argument));
			}
			arguments.options[argument].push_back(argv[++index]);
		}
		else {
			throw std::runtime_error(std::format("unknown option {}", argument));
		}
	}
	return arguments;
}

std::vector<const SuiteVariant*> SelectVariants(const Suite& suite, const Arguments& arguments)
{
	// A mesh-subset variant answers to its base variant's name as well as its own.
	const auto named = [](const SuiteVariant& variant, const std::string& name) { return variant.name == name || (!variant.baseName.empty() && variant.baseName == name); };
	std::vector<const SuiteVariant*> selected;
	const std::vector<std::string> names = arguments.Values("--variant");
	for (const SuiteVariant& variant : suite.variants) {
		if (names.empty() || std::ranges::any_of(names, [&](const std::string& name) { return named(variant, name); })) {
			selected.push_back(&variant);
		}
	}
	for (const std::string& name : names) {
		if (std::ranges::none_of(suite.variants, [&](const SuiteVariant& variant) { return named(variant, name); })) {
			throw std::runtime_error(std::format("suite has no variant '{}'", name));
		}
	}
	return selected;
}

fs::path FindCacheTool(const Arguments& arguments)
{
	if (arguments.Has("--cache-tool")) {
		return fs::absolute(arguments.Value("--cache-tool"));
	}
	return GetExecutableDirectory() / "CLodCacheTool.exe";
}

int CommandBuild(const Suite& suite, const Arguments& arguments)
{
	BuildOptions options;
	options.cacheTool = FindCacheTool(arguments);
	options.force = arguments.Has("--force");
	options.reuseBuilds = arguments.Has("--reuse-builds");
	for (const SuiteVariant* variant : SelectVariants(suite, arguments)) {
		std::string error;
		switch (BuildVariant(suite, *variant, options, error)) {
		case BuildOutcome::Built:
			std::cout << std::format("{}: built\n", variant->name);
			break;
		case BuildOutcome::UpToDate:
			std::cout << std::format("{}: up to date\n", variant->name);
			break;
		case BuildOutcome::Failed:
			std::cerr << std::format("{}: {}\n", variant->name, error);
			return kExitError;
		}
	}
	return kExitOk;
}

bool WriteResultFiles(const fs::path& path, const ResultSet& results, std::string& error)
{
	fs::path csvPath = path;
	csvPath.replace_extension(".csv");
	return WriteResults(path, results, error) && WriteResultsCsv(csvPath, results, error);
}

int CommandAnalyze(const Suite& suite, const Arguments& arguments)
{
	AnalyzeOptions options;
	options.analyzers = arguments.Has("--analyzer") ? arguments.Values("--analyzer") : suite.analyzers;
	options.assetFilter = arguments.Value("--filter");
	options.branch = arguments.Value("--branch");
	int exitCode = kExitOk;
	for (const SuiteVariant* variant : SelectVariants(suite, arguments)) {
		ResultSet results;
		std::string error;
		if (!AnalyzeVariant(suite, *variant, options, results, error)) {
			std::cerr << std::format("{}: {}\n", variant->name, error);
			return kExitError;
		}
		const fs::path path = GetResultsPath(suite, variant->name);
		if (!WriteResultFiles(path, results, error)) {
			std::cerr << error << '\n';
			return kExitError;
		}
		std::cout << std::format("{}: {} metrics -> {}\n", variant->name, results.records.size(), path.string());

		// Budgets relative to a baseline only apply in compare.
		for (const BudgetFailure& failure : CheckBudgets(results, suite.budgets, nullptr)) {
			std::cout << std::format("  over budget: {}\n", failure.description);
			exitCode = kExitDiffers;
		}
	}
	return exitCode;
}

int CommandCapture(const Suite& suite, const Arguments& arguments, bool transitionOnly = false)
{
	CaptureOptions options;
	options.transitionOnly = transitionOnly;
	options.captureTool = GetExecutableDirectory() / "CLodCapture.exe";
	options.force = arguments.Has("--force");
	for (const SuiteVariant* variant : SelectVariants(suite, arguments)) {
		std::string error;
		if (!CaptureVariant(suite, *variant, options, error)) {
			std::cerr << std::format("{}: {}\n", variant->name, error);
			return kExitError;
		}
		std::cout << std::format("{}: captured\n", variant->name);
	}
	return kExitOk;
}

int CommandView(const Suite& suite, const Arguments& arguments)
{
	const std::vector<const SuiteVariant*> variants = SelectVariants(suite, arguments);
	if (variants.empty() || suite.assets.empty()) {
		std::cerr << "the suite needs a variant and an asset to view\n";
		return kExitError;
	}
	const SuiteAsset* asset = &suite.assets.front();
	if (const std::string name = arguments.Value("--asset"); !name.empty()) {
		const auto found = std::ranges::find(suite.assets, name, &SuiteAsset::name);
		if (found == suite.assets.end()) {
			std::cerr << std::format("the suite has no asset '{}'\n", name);
			return kExitError;
		}
		asset = &*found;
	}
	ViewerOptions options;
	options.captureTool = GetExecutableDirectory() / "CLodCapture.exe";
	options.script = arguments.Value("--script");
	options.partFilter = arguments.Value("--parts");
	if (const std::string size = arguments.Value("--size"); !size.empty()) {
		if (std::sscanf(size.c_str(), "%ux%u", &options.width, &options.height) != 2 || options.width == 0u || options.height == 0u) {
			std::cerr << std::format("--size wants WIDTHxHEIGHT, not '{}'\n", size);
			return kExitError;
		}
	}
	std::string error;
	if (!RunViewer(suite, *variants.front(), *asset, options, error)) {
		std::cerr << std::format("{}: {}\n", variants.front()->name, error);
		return kExitError;
	}
	return kExitOk;
}

int CommandViewRoot(const Arguments& arguments)
{
	if (arguments.positional.empty()) {
		throw std::runtime_error("view-root needs a root's cache file or directory");
	}
	const std::vector<fs::path> paths = FindCacheMetadata(arguments.positional.front());
	if (paths.size() != 1u) {
		std::cerr << std::format("'{}' holds {} caches; name one root\n", arguments.positional.front(), paths.size());
		return kExitError;
	}
	ViewerOptions options;
	options.captureTool = GetExecutableDirectory() / "CLodCapture.exe";
	options.script = arguments.Value("--script");
	if (const std::string size = arguments.Value("--size"); !size.empty()) {
		if (std::sscanf(size.c_str(), "%ux%u", &options.width, &options.height) != 2 || options.width == 0u || options.height == 0u) {
			std::cerr << std::format("--size wants WIDTHxHEIGHT, not '{}'\n", size);
			return kExitError;
		}
	}
	const fs::path workspace = arguments.Value("--workspace", (fs::current_path() / "clod_eval" / "roots").string());
	std::string error;
	if (!RunRootViewer(paths.front(), workspace / paths.front().parent_path().filename(), options, error)) {
		std::cerr << error << '\n';
		return kExitError;
	}
	return kExitOk;
}

int CommandScore(const Suite& suite, const Arguments& arguments, bool transitionOnly = false)
{
	for (const SuiteVariant* variant : SelectVariants(suite, arguments)) {
		ResultSet results;
		std::string error;
		if (!ScoreVariant(suite, *variant, transitionOnly, results, error)) {
			std::cerr << std::format("{}: {}\n", variant->name, error);
			return kExitError;
		}
		fs::path path = GetScoreResultsPath(suite, variant->name);
		if (transitionOnly) {
			path.replace_filename(variant->name + ".transition.jsonl");
		}
		if (!WriteResultFiles(path, results, error)) {
			std::cerr << error << '\n';
			return kExitError;
		}
		std::cout << std::format("{}: {} metrics -> {}\n", variant->name, results.records.size(), path.string());
	}
	return kExitOk;
}

int CommandReport(const Suite& suite)
{
	fs::path path;
	std::string error;
	if (!WriteReport(suite, path, error)) {
		std::cerr << error << '\n';
		return kExitError;
	}
	std::cout << std::format("report -> {}\n", path.string());
	return kExitOk;
}

// Every merge root under a cache tree, through the hierarchy.merge analyzer, in parallel: the results files, a table
// with one row per root, and the totals and worst roots for each issue.
// What each branch of every forked mesh in a tree draws at a range of cuts (object-space error), from the metadata and
// pages alone: triangles in the triangle branch; triangles and voxel cubes in the voxel branch.
int CommandForkCensus(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--out")) {
		throw std::runtime_error("fork-census needs a cache tree (or its clod directory) and --out");
	}
	const auto started = std::chrono::steady_clock::now();
	std::vector<fs::path> paths;
	std::error_code error;
	for (fs::recursive_directory_iterator it(arguments.positional.front(), error), end; !error && it != end; it.increment(error)) {
		if (it->is_regular_file() && it->path().extension() == L".clodmeta") paths.push_back(it->path());
	}
	static constexpr float kCuts[] = { 0.5f, 2.0f, 8.0f, 32.0f, 128.0f, 512.0f };
	constexpr size_t kCutCount = std::size(kCuts);
	struct Row {
		bool opened = false, forked = false, voxels = false;
		std::string name;
		uint32_t groups = 0, triangleOnly = 0, voxelOnly = 0, shadows = 0;
		uint64_t triangles[kCutCount]{}, voxelTriangles[kCutCount]{}, voxelCubes[kCutCount]{};
	};
	std::vector<Row> rows(paths.size());
	const auto drawn = [](const CachedMesh& view, float cut, uint64_t& triangles, uint64_t& cubes) {
		const ClusterLODPrebuiltData& prebuilt = view.Prebuilt();
		const CLodPartView partView = view.Part();
		for (uint32_t index = 0; index < partView.Groups().size(); ++index) {
			const ClusterLODGroup& group = partView.Groups()[index];
			if (!(group.bounds.error > cut)) continue;
			for (uint32_t s = 0; s < group.segmentCount; ++s) {
				const ClusterLODGroupSegment& segment = partView.Segments()[group.firstSegment + s];
				if (segment.refinedGroup >= 0 && partView.Groups()[static_cast<uint32_t>(segment.refinedGroup)].bounds.error > cut) continue;
				if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u) {
					view.VisitSegmentMeshlets(index, segment, [&](const CLodCache::TrianglePage&, const CLodCache::TriangleMeshlet& meshlet) {
						triangles += meshlet.triangleCount;
					});
					continue;
				}
				uint32_t meshPage = 0;
				CLodCache::VoxelPage page;
				if (!CLodCache::ResolveSegmentMeshPage(prebuilt, index, segment, meshPage) || !CLodCache::VoxelPage::Parse(view.Page(meshPage), page)) continue;
				for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount && c < page.ClusterCount(); ++c) {
					cubes += page.Cluster(c).cubeCount;
				}
			}
		}
	};
	std::atomic<size_t> next{ 0u };
	const auto work = [&]() {
		for (size_t index = next.fetch_add(1u); index < paths.size(); index = next.fetch_add(1u)) {
			std::string openError;
			const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(paths[index], openError);
			if (!mesh) continue;
			Row& row = rows[index];
			row.opened = true;
			row.forked = mesh->IsForked();
			row.voxels = std::ranges::any_of(mesh->Part().Groups(), [](const ClusterLODGroup& group) { return (group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u; });
			if (!row.forked) continue;
			row.name = mesh->Prebuilt().cacheSource.sourceIdentifier + " " + mesh->Name();
			for (const ClusterLODGroup& group : mesh->Part().Groups()) {
				++row.groups;
				row.triangleOnly += (group.flags & CLOD_GROUP_FLAG_BRANCH_TRIANGLE) != 0u ? 1u : 0u;
				row.voxelOnly += (group.flags & CLOD_GROUP_FLAG_BRANCH_VOXEL) != 0u ? 1u : 0u;
				row.shadows += (group.flags & CLOD_GROUP_FLAG_BRANCH_SHADOW) != 0u ? 1u : 0u;
			}
			const auto triangleView = mesh->BranchView(CLOD_BRANCH_TRIANGLE, "");
			const auto voxelView = mesh->BranchView(CLOD_BRANCH_VOXEL, "");
			for (size_t c = 0; c < kCutCount; ++c) {
				uint64_t unusedCubes = 0;
				drawn(*triangleView, kCuts[c], row.triangles[c], unusedCubes);
				drawn(*voxelView, kCuts[c], row.voxelTriangles[c], row.voxelCubes[c]);
			}
		}
	};
	const uint32_t threadCount = arguments.Has("--threads") ? static_cast<uint32_t>(std::stoul(arguments.Value("--threads")))
		: std::max(1u, std::thread::hardware_concurrency());
	std::vector<std::thread> workers;
	for (uint32_t t = 1; t < threadCount; ++t) workers.emplace_back(work);
	work();
	for (std::thread& worker : workers) worker.join();

	std::ofstream csv(arguments.Value("--out"));
	csv << "path,mesh,groups,triangle_only,voxel_only,shadows";
	for (const float cut : kCuts) csv << std::format(",tris_{0:g},voxel_tris_{0:g},voxel_cubes_{0:g}", cut);
	csv << '\n';
	uint64_t opened = 0, forked = 0, voxels = 0, sum[3][kCutCount]{};
	for (const Row& row : rows) {
		opened += row.opened ? 1u : 0u;
		voxels += row.voxels ? 1u : 0u;
		if (!row.forked) continue;
		++forked;
		std::string name = row.name;
		std::ranges::replace(name, ',', ';');
		csv << std::format("{},{},{},{},{},{}", paths[&row - rows.data()].generic_string(), name, row.groups, row.triangleOnly, row.voxelOnly, row.shadows);
		for (size_t c = 0; c < kCutCount; ++c) {
			csv << std::format(",{},{},{}", row.triangles[c], row.voxelTriangles[c], row.voxelCubes[c]);
			sum[0][c] += row.triangles[c];
			sum[1][c] += row.voxelTriangles[c];
			sum[2][c] += row.voxelCubes[c];
		}
		csv << '\n';
	}
	std::cout << std::format("{} caches, {} with voxels, {} forked ({:.1f} s) -> {}\n", opened, voxels, forked,
		std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), arguments.Value("--out"));
	std::cout << "      cut   triangle branch   voxel branch: triangles + cubes\n";
	for (size_t c = 0; c < kCutCount; ++c) {
		std::cout << std::format("{:9g} {:17} {:14} + {}\n", kCuts[c], sum[0][c], sum[1][c], sum[2][c]);
	}
	return kExitOk;
}

// Every metadata file of a cache root, from the pack and loose. The process reads the root's pack from here on.
std::vector<fs::path> FindRootMetadata(const fs::path& root)
{
	SetCacheRootPath(root);
	std::vector<fs::path> paths;
	const fs::path clod = GetCacheRootPath() / L"clod";
	CachePack::ForEachEntryUnder(clod, [&](const fs::path& path, const CachePack::Entry&) {
		if (path.extension() == L".clodmeta") paths.push_back(path);
	});
	const std::vector<fs::path> loose = FindCacheMetadata(clod);
	paths.insert(paths.end(), loose.begin(), loose.end());
	std::ranges::sort(paths);
	paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
	return paths;
}

void ForEachParallel(size_t count, const Arguments& arguments, const std::function<void(size_t)>& work)
{
	std::atomic<size_t> next{ 0u };
	const auto run = [&]() {
		for (size_t index = next.fetch_add(1u); index < count; index = next.fetch_add(1u)) work(index);
	};
	const uint32_t threadCount = arguments.Has("--threads") ? static_cast<uint32_t>(std::stoul(arguments.Value("--threads")))
		: std::max(1u, std::thread::hardware_concurrency());
	std::vector<std::thread> workers;
	for (uint32_t t = 1; t < threadCount; ++t) workers.emplace_back(run);
	run();
	for (std::thread& worker : workers) worker.join();
}

int CommandDigest(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--out")) {
		throw std::runtime_error("digest needs a cache root and --out");
	}
	const auto started = std::chrono::steady_clock::now();
	const std::vector<fs::path> paths = FindRootMetadata(arguments.positional.front());
	const std::string groupsOf = arguments.Has("--groups") ? arguments.Value("--groups") : std::string();
	struct Row {
		std::optional<PartDigest> digest;
		std::string error;
		uint64_t pageBytes = 0, poolBytes = 0, clusters = 0, primitives = 0; // poolBytes: in size classes of powers of two
		uint32_t pages = 0, instances = 0, segments = 0;
		PartsCounts counts;
	};
	std::vector<Row> rows(paths.size());
	ForEachParallel(paths.size(), arguments, [&](size_t index) {
		Row& row = rows[index];
		const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(paths[index], row.error);
		if (!mesh) return;
		row.digest = DigestPart(*mesh, row.error);
		if (!row.digest) return;
		for (const GroupDigest& group : row.digest->groups) {
			row.clusters += group.clusterCount;
			row.primitives += group.primitives;
		}
		for (const ClusterLODGroupDiskLocator& locator : mesh->Prebuilt().pageDiskLocators) {
			row.pageBytes += locator.blobSizeBytes;
			row.poolBytes += std::bit_ceil(std::max<uint64_t>(locator.blobSizeBytes, 4096u));
		}
		row.pages = mesh->PageCount();
		row.instances = static_cast<uint32_t>(mesh->Part().Portals().size());
		row.segments = static_cast<uint32_t>(mesh->Part().Segments().size());
		row.counts = CountParts(mesh->Part());
		if (groupsOf.empty() || row.digest->key.find(groupsOf) == std::string::npos) row.digest->groups.shrink_to_fit();
	});
	const std::string prefix = arguments.Value("--out");
	std::vector<std::string> lines, groupLines, referenceLines;
	std::ofstream pageCsv(prefix + ".pages.csv");
	pageCsv << "part,file,pages,page_bytes,nodes,instances,segments,groups,clusters,dependencies_mean,dependencies_max,pool_bytes,pages_by_dependencies\n";
	std::vector<uint32_t> dependencies;
	uint64_t pages = 0, bytes = 0, nodes = 0, instances = 0, segments = 0, clusters = 0;
	size_t failed = 0;
	for (size_t index = 0; index < rows.size(); ++index) {
		const Row& row = rows[index];
		if (!row.digest) {
			if (++failed <= 5u) std::cerr << std::format("{}: {}\n", paths[index].generic_string(), row.error);
			continue;
		}
		const PartDigest& digest = *row.digest;
		lines.push_back(std::format("{}\t{}\t{}\t{}\t{}\t{}\t{:016x}\t{:016x}\t{:016x}\t{:016x}\t{:016x}\t{:016x}\t{:016x}\t{},{},{},{}\t{}", digest.key, digest.groups.size(), row.clusters, row.primitives,
			digest.nodes, digest.portals, digest.part, digest.Groups(), digest.Clusters(), digest.hierarchy, digest.portalHash,
			digest.leaves, digest.fields, digest.bounds.x, digest.bounds.y, digest.bounds.z, digest.bounds.w, digest.depths));
		std::string references;
		for (const std::string& reference : digest.references) references += "\t" + reference;
		if (!references.empty()) referenceLines.push_back(digest.key + references);
		if (!groupsOf.empty() && digest.key.find(groupsOf) != std::string::npos) {
			for (size_t g = 0; g < digest.groups.size(); ++g) {
				const GroupDigest& group = digest.groups[g];
				groupLines.push_back(std::format("{}\t{:06}\t{}\t{}\t{:016x}\t{:016x}", digest.key, g, group.clusterCount, group.primitives, group.record, group.clusters));
			}
		}
		uint64_t total = 0;
		uint32_t most = 0;
		std::map<uint32_t, uint32_t> pagesBy;
		for (const uint32_t count : row.counts.dependenciesPerPage) {
			++pagesBy[count];
			total += count;
			most = std::max(most, count);
		}
		std::string histogram;
		for (const auto& [count, pagesWith] : pagesBy) histogram += std::format("{}{}:{}", histogram.empty() ? "" : " ", count, pagesWith);
		std::string name = digest.key;
		std::ranges::replace(name, ',', ';');
		pageCsv << std::format("{},{},{},{},{},{},{},{},{},{:.3f},{},{},{}\n", name, paths[index].filename().string(), row.pages, row.pageBytes, digest.nodes, row.instances,
			row.segments, digest.groups.size(), row.clusters, static_cast<double>(total) / static_cast<double>(std::max<size_t>(1u, row.counts.dependenciesPerPage.size())), most, row.poolBytes, histogram);
		dependencies.insert(dependencies.end(), row.counts.dependenciesPerPage.begin(), row.counts.dependenciesPerPage.end());
		pages += row.pages;
		bytes += row.pageBytes;
		nodes += digest.nodes;
		instances += row.instances;
		segments += row.segments;
		clusters += row.clusters;
	}
	const auto write = [](const std::string& path, std::vector<std::string>& text, const char* header) {
		std::ranges::sort(text);
		std::ofstream file(path);
		file << header << '\n';
		for (const std::string& line : text) file << line << '\n';
	};
	write(prefix + ".parts.tsv", lines, "part\tgroups\tclusters\tprimitives\tnodes\tportals\tpart_hash\tgroup_hash\tcluster_hash\thierarchy_hash\tportal_hash\tleaves_hash\tfields_hash\tbounds\tdepths");
	write(prefix + ".references.tsv", referenceLines, "part\treferences");
	if (!groupsOf.empty()) write(prefix + ".groups.tsv", groupLines, "part\tgroup\tclusters\tprimitives\trecord_hash\tcluster_hash");
	std::ranges::sort(dependencies);
	const auto at = [&](double share) { return dependencies.empty() ? 0u : dependencies[std::min(dependencies.size() - 1u, static_cast<size_t>(share * static_cast<double>(dependencies.size())))]; };
	uint64_t total = 0;
	for (const uint32_t count : dependencies) total += count;
	std::cout << std::format("digest: {} parts, {} unreadable ({:.1f} s); {} pages, {:.1f} MiB, {} nodes, {} portals, {} segments, {} clusters\n", lines.size(), failed,
		std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), pages, static_cast<double>(bytes) / 1048576.0, nodes, instances, segments, clusters);
	std::cout << std::format("  pages a page depends on: mean {:.2f}, median {}, 90% {}, 99% {}, most {}\n",
		static_cast<double>(total) / static_cast<double>(std::max<size_t>(1u, dependencies.size())), at(0.5), at(0.9), at(0.99), dependencies.empty() ? 0u : dependencies.back());
	return kExitOk;
}

int CommandSharingCensus(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--out")) {
		throw std::runtime_error("sharing-census needs a cache root and --out");
	}
	const auto started = std::chrono::steady_clock::now();
	const std::vector<fs::path> paths = FindRootMetadata(arguments.positional.front());
	const std::string prefix = arguments.Value("--out");
	std::ofstream clusters(prefix + ".clusters.bin", std::ios::binary), pages(prefix + ".pages.bin", std::ios::binary);
	std::mutex clustersMutex;
	uint64_t clusterCount = 0;
	std::vector<std::optional<SharingRow>> rows(paths.size());
	std::vector<std::string> errors(paths.size());
	ForEachParallel(paths.size(), arguments, [&](size_t index) {
		const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(paths[index], errors[index]);
		if (!mesh) return;
		rows[index] = CountSharing(*mesh, static_cast<uint32_t>(index), errors[index]);
		if (!rows[index]) return;
		std::vector<SharedClusterRow> held = std::move(rows[index]->clusters);
		std::lock_guard lock(clustersMutex);
		clusters.write(reinterpret_cast<const char*>(held.data()), static_cast<std::streamsize>(held.size() * sizeof(SharedClusterRow)));
		clusterCount += held.size();
		for (const uint32_t size : rows[index]->pageSizes) {
			const uint32_t record[2] = { static_cast<uint32_t>(index), size };
			pages.write(reinterpret_cast<const char*>(record), sizeof(record));
		}
	});
	std::ofstream parts(prefix + ".parts.csv"), references(prefix + ".references.tsv");
	parts << "row,file,part,content,pages,page_bytes,pool_bytes,base_pool_bytes,groups,portals,portals_alone,file_portals,copies,transforms,file_parts,traversal_depth,skinned\n";
	size_t read = 0, failed = 0;
	for (size_t index = 0; index < rows.size(); ++index) {
		if (!rows[index]) {
			if (++failed <= 5u) std::cerr << std::format("{}: {}\n", paths[index].generic_string(), errors[index]);
			continue;
		}
		++read;
		const SharingRow& row = *rows[index];
		std::string name = row.name;
		std::ranges::replace(name, ',', ';');
		parts << std::format("{},{},{},{:016x},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", index, paths[index].filename().string(), name, row.contentHash, row.pages, row.pageBytes,
			row.poolBytes, row.basePoolBytes, row.groups, row.portals, row.portalsAlone, row.filePortals, row.copies, row.transforms, row.fileParts, row.traversalDepth, row.skinned ? 1 : 0);
		for (size_t r = 0; r < row.references.size(); ++r) {
			std::string opened = row.references[r];
			std::ranges::replace(opened, ',', ';');
			references << index << '\t' << opened << '\t' << row.referencePortals[r] << '\n';
		}
	}
	if (!clusters.good() || !pages.good() || !parts.good() || !references.good()) throw std::runtime_error("cannot write " + prefix);
	std::cout << std::format("sharing census: {} parts, {} unreadable, {} clusters ({:.1f} s)\n", read, failed, clusterCount,
		std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
	return kExitOk;
}

// What a set of parts costs as pages.
struct PageCosts {
	uint64_t parts = 0, pages = 0, hierarchyPages = 0, basePages = 0, multiPageGroups = 0;
	uint64_t bytes = 0, poolBytes = 0, basePoolBytes = 0;
	std::vector<uint32_t> dependencies; // by page, as listed: without the base, and the first page of a group for all of them
	std::map<uint32_t, uint64_t> links; // by targets
	struct Sections
	{
		uint64_t headers = 0, nodes = 0, instances = 0, portals = 0, directory = 0, runs = 0, links = 0, clusters = 0, rounding = 0; // to the pool's page sizes
		uint64_t finerRounding = 0;    // if the pool also had the page sizes in the middle between two of today's
		uint64_t hierarchyRounding = 0; // of rounding, and of the class above, what pages take more because their nodes, portals and instances are in them
	};
	std::array<Sections, 2> sections; // of all pages, and of those of the base

	void Add(const PageCosts& other)
	{
		parts += other.parts, pages += other.pages, hierarchyPages += other.hierarchyPages, basePages += other.basePages, multiPageGroups += other.multiPageGroups;
		bytes += other.bytes, poolBytes += other.poolBytes, basePoolBytes += other.basePoolBytes;
		dependencies.insert(dependencies.end(), other.dependencies.begin(), other.dependencies.end());
		for (const auto& [targets, count] : other.links) links[targets] += count;
		for (size_t s = 0; s < sections.size(); ++s) {
			for (const auto field : { &Sections::headers, &Sections::nodes, &Sections::instances, &Sections::portals, &Sections::directory, &Sections::runs, &Sections::links,
				&Sections::clusters, &Sections::rounding, &Sections::finerRounding, &Sections::hierarchyRounding }) sections[s].*field += other.sections[s].*field;
		}
	}
	// A page's bytes by section.
	void AddSections(std::span<const std::byte> bytes)
	{
		CLodCache::PartSections part;
		if (!CLodCache::PartSections::Parse(bytes, part)) return;
		const CLodPartSectionsPlan& plan = part.Plan();
		struct Section {
			uint32_t start;
			uint64_t Sections::* of;
		};
		std::vector<Section> placed = { { plan.nodes, &Sections::nodes }, { plan.nodeSkinning, &Sections::nodes }, { plan.nodeBones, &Sections::nodes },
			{ plan.voxelBoundaries, &Sections::nodes }, { plan.instances, &Sections::instances }, { plan.portals, &Sections::portals }, { plan.boneRemaps, &Sections::instances },
			{ plan.directory, &Sections::directory }, { plan.runs, &Sections::runs }, { plan.links, &Sections::links } };
		std::erase_if(placed, [](const Section& section) { return section.start == 0u; });
		std::ranges::sort(placed, {}, &Section::start);
		placed.push_back({ static_cast<uint32_t>(plan.endBytes), nullptr });
		const uint64_t pool = std::bit_ceil(std::max<uint64_t>(bytes.size(), 4096u));
		for (size_t s = 0; s < sections.size(); ++s) {
			if (s == 1u && (part.Header().flags & (CLOD_PAGE_FLAG_BASE_TRIANGLE | CLOD_PAGE_FLAG_BASE_VOXEL)) == 0u) continue;
			uint64_t named = 0, hierarchy = 0;
			for (size_t i = 0; i + 1u < placed.size(); ++i) {
				const uint64_t size = placed[i + 1u].start - placed[i].start;
				sections[s].*placed[i].of += size;
				named += size;
				if (placed[i].of != &Sections::runs && placed[i].of != &Sections::links) hierarchy += size;
			}
			sections[s].headers += plan.endBytes - named;
			sections[s].clusters += bytes.size() - plan.endBytes;
			sections[s].rounding += pool - bytes.size();
			sections[s].finerRounding += (bytes.size() <= pool / 4u * 3u && pool > 4096u ? pool / 4u * 3u : pool) - bytes.size();
			const uint64_t without = bytes.size() - hierarchy;
			sections[s].hierarchyRounding += pool - std::bit_ceil(std::max<uint64_t>(without, 4096u));
		}
	}
	std::string Text() const
	{
		std::vector<uint32_t> sorted = dependencies;
		std::ranges::sort(sorted);
		const auto at = [&](double share) { return sorted.empty() ? 0u : sorted[std::min(sorted.size() - 1u, static_cast<size_t>(share * static_cast<double>(sorted.size())))]; };
		const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
		constexpr double kMiB = 1048576.0;
		std::string text = std::format("{} parts, {} pages ({} hierarchy only, {} of the base), {} groups on several pages; {:.1f} MiB, {:.1f} in the pool, {:.1f} of these the base\n"
			"    dependencies listed a page: mean {:.2f}, median {}, 90% {}, 99% {}, most {}\n    links by targets:", parts, pages, hierarchyPages, basePages, multiPageGroups,
			static_cast<double>(bytes) / kMiB, static_cast<double>(poolBytes) / kMiB, static_cast<double>(basePoolBytes) / kMiB, sum / static_cast<double>(std::max<size_t>(1u, sorted.size())),
			at(0.5), at(0.9), at(0.99), sorted.empty() ? 0u : sorted.back());
		for (const auto& [targets, count] : links) text += std::format(" {}: {}", targets, count);
		for (size_t s = 0; s < sections.size(); ++s) {
			const Sections& of = sections[s];
			text += std::format("\n    MiB of {}: headers {:.1f}, nodes {:.1f}, part instances {:.1f}, portals {:.1f}, directory {:.1f}, runs {:.1f}, links {:.1f}, clusters {:.1f}, rounding {:.1f} ({:.1f} with sizes in between; {:.1f} of the pool from the hierarchy)",
				s == 0u ? "all pages" : "the base", of.headers / kMiB, of.nodes / kMiB, of.instances / kMiB, of.portals / kMiB, of.directory / kMiB, of.runs / kMiB, of.links / kMiB,
				of.clusters / kMiB, of.rounding / kMiB, of.finerRounding / kMiB, of.hierarchyRounding / kMiB);
		}
		return text + "\n";
	}
};

// The links that a page's clusters and portals name, by their number of targets.
void CountLinks(std::span<const std::byte> bytes, std::map<uint32_t, uint64_t>& links)
{
	std::set<uint32_t> names;
	CLodCache::PartSections part;
	if (CLodCache::TrianglePage page; CLodCache::GetPageKind(bytes) == CLodCache::PageKind::Triangle && CLodCache::TrianglePage::Parse(bytes, page)) {
		for (uint32_t c = 0; c < page.MeshletCount(); ++c) names.insert(page.Meshlet(c).descriptor.kindFlagsAndBoneCount >> 16u);
	}
	if (CLodCache::VoxelPage page; CLodCache::GetPageKind(bytes) == CLodCache::PageKind::Voxel && CLodCache::VoxelPage::Parse(bytes, page)) {
		for (uint32_t c = 0; c < page.ClusterCount(); ++c) names.insert(page.Cluster(c).kindFlagsAndBoneCount >> 16u);
	}
	if (CLodCache::PartSections::Parse(bytes, part)) {
		for (uint32_t p = 0; p < part.Counts().portals; ++p) names.insert(part.Portal(p).link);
		for (uint32_t n = 0; n < part.Counts().nodes; ++n) names.insert({ CLodPageNodeMemberLink(part.Node(n)), CLodPageNodeRefinedLink(part.Node(n)) });
	}
	names.erase(0u);
	for (const uint32_t name : names) ++links[CLodLinkNameMoreTargets({ name }) + 1u];
}

int CommandValidate(const Arguments& arguments)
{
	if (arguments.positional.empty()) {
		throw std::runtime_error("validate needs a cache root");
	}
	const auto started = std::chrono::steady_clock::now();
	const std::vector<fs::path> paths = FindRootMetadata(arguments.positional.front());
	const std::string only = arguments.Value("--parts");
	struct Row {
		std::string name;
		std::vector<std::string> findings;
		PageCosts costs;
		bool merged = false;
	};
	std::vector<Row> rows(paths.size());
	std::mutex materialsMutex;
	std::map<uint64_t, uint64_t> materials; // bytes, by name
	uint64_t materialReferences = 0;
	const CLodCache::ReferencedPartSource references = CLodCache::CachedParts();
	ForEachParallel(paths.size(), arguments, [&](size_t index) {
		Row& row = rows[index];
		row.name = paths[index].filename().string();
		std::string error;
		const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(paths[index], error);
		if (!mesh) {
			row.findings.push_back(error);
			return;
		}
		const CLodCache::CacheData& data = mesh->Data();
		const ClusterLODPrebuiltData& tables = data.prebuiltData;
		row.name = tables.cacheSource.sourceIdentifier + "|" + tables.cacheSource.primPath + "|" + tables.cacheSource.subsetName;
		if (!only.empty() && row.name.find(only) == std::string::npos) {
			row.name.clear();
			return;
		}
		row.findings = CLodCache::ValidateContainer(data, mesh->ContainerPath(), references, 8u, [&](std::span<const std::byte> page) {
			CountLinks(page, row.costs.links);
			row.costs.AddSections(page);
		});
		if (!row.findings.empty()) return;
		row.merged = !tables.externalParts.empty();
		PageCosts& costs = row.costs;
		costs.parts = 1u;
		for (const CLodCache::PartIndexPage& page : data.partIndex.pages) {
			const uint64_t pool = std::bit_ceil(std::max<uint64_t>(page.bytes, 4096u));
			const bool base = CLodCache::PartPageBaseBranches(page) != 0u;
			++costs.pages;
			costs.hierarchyPages += page.kind == CLOD_HIERARCHY_PAGE_MAGIC ? 1u : 0u;
			costs.basePages += base ? 1u : 0u;
			costs.multiPageGroups += page.setCount > 1u && page.setPlace == 0u ? 1u : 0u;
			costs.bytes += page.bytes;
			costs.poolBytes += pool;
			costs.basePoolBytes += base ? pool : 0u;
			costs.dependencies.push_back(page.dependencyCount);
		}
		for (const ClusterLODExternalPart& part : tables.externalParts) {
			if (part.material == 0u) continue;
			std::unique_lock lock(materialsMutex);
			++materialReferences;
			if (materials.contains(part.material)) continue;
			lock.unlock();
			const size_t bytes = CLodCache::TryLoadMaterial(part.material).size();
			if (bytes == 0u) row.findings.push_back(std::format("the material {:016x} of '{}' is missing or damaged", part.material, part.assetKey));
			lock.lock();
			if (bytes != 0u) materials.emplace(part.material, bytes);
		}
	});
	size_t invalid = 0;
	PageCosts all, merged;
	std::ofstream csv;
	if (arguments.Has("--out")) {
		csv.open(arguments.Value("--out"));
		csv << "part,pages,hierarchy_pages,base_pages,bytes,pool_bytes,dependencies\n";
	}
	for (Row& row : rows) {
		if (row.name.empty()) continue;
		if (!row.findings.empty()) {
			if (++invalid <= 10u) for (const std::string& finding : row.findings) std::cerr << std::format("{}: {}\n", row.name, finding);
			continue;
		}
		all.Add(row.costs);
		if (row.merged) merged.Add(row.costs);
		if (!csv.is_open()) continue;
		std::ranges::replace(row.name, ',', ';');
		csv << std::format("{},{},{},{},{},{},{}\n", row.name, row.costs.pages, row.costs.hierarchyPages, row.costs.basePages, row.costs.bytes, row.costs.poolBytes,
			std::accumulate(row.costs.dependencies.begin(), row.costs.dependencies.end(), uint64_t{ 0 }));
	}
	std::cout << std::format("validate: {} valid, {} not ({:.1f} s)\n  all: {}", all.parts, invalid, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), all.Text());
	if (merged.parts != 0u) std::cout << "  with other parts: " << merged.Text();
	uint64_t distinct = 0;
	for (const auto& [name, bytes] : materials) distinct += bytes;
	if (materialReferences != 0u) std::cout << std::format("  {} slots of other parts name {} materials, {:.1f} MiB\n", materialReferences, materials.size(), static_cast<double>(distinct) / 1048576.0);
	return invalid == 0u ? kExitOk : kExitDiffers;
}

// The counts of PartsCensus.h for every mesh in a tree, from the metadata alone: a row per mesh, and their distributions.
int CommandPartsCensus(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--out")) {
		throw std::runtime_error("parts-census needs a cache tree (or its clod directory) and --out");
	}
	const auto started = std::chrono::steady_clock::now();
	const std::vector<fs::path> paths = FindCacheMetadata(arguments.positional.front());
	struct Row {
		bool opened = false;
		std::string name;
		PartsCounts counts;
		uint32_t traversalDepth = 0; // with its parts'
	};
	std::vector<Row> rows(paths.size());
	std::atomic<size_t> next{ 0u };
	const auto work = [&]() {
		for (size_t index = next.fetch_add(1u); index < paths.size(); index = next.fetch_add(1u)) {
			const CLodCache::OpenedMetadata opened = CLodCache::OpenMetadataFile(paths[index]);
			if (opened.status != CLodCache::OpenMetadataStatus::Ok) continue;
			rows[index] = { true, opened.data.prebuiltData.cacheSource.sourceIdentifier, CountParts(opened.data.prebuiltData),
				opened.data.prebuiltData.maxTraversalDepth };
		}
	};
	const uint32_t threadCount = arguments.Has("--threads") ? static_cast<uint32_t>(std::stoul(arguments.Value("--threads")))
		: std::max(1u, std::thread::hardware_concurrency());
	std::vector<std::thread> workers;
	for (uint32_t t = 1; t < threadCount; ++t) workers.emplace_back(work);
	work();
	for (std::thread& worker : workers) worker.join();

	std::ofstream csv(arguments.Value("--out"));
	csv << "path,source,portals,top_portals,parts,portal_groups,max_parts_per_group,coarsest_groups,coarsest_clusters,coarsest_pages,pages,"
		"shared_pages,mixed_parent_pages,max_page_dependencies,problems,refined_groups,several_parent_groups,traversal_depth\n";
	// Roots have portals; the rest are ordinary meshes and the parts the roots open.
	std::vector<uint32_t> partsPerRoot, partsPerGroup, portalsPerGroup, dependencies, coarsest[2], coarsestClusters[2];
	uint64_t opened = 0, shared = 0, mixed = 0, problems = 0;
	const auto largest = [](const std::vector<uint32_t>& values) { return values.empty() ? 0u : *std::ranges::max_element(values); };
	for (const Row& row : rows) {
		if (!row.opened) continue;
		const PartsCounts& c = row.counts;
		++opened;
		std::string name = row.name;
		std::ranges::replace(name, ',', ';');
		csv << std::format("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", paths[&row - rows.data()].generic_string(), name, c.portals, c.topPortals, c.parts,
			c.partsPerGroup.size(), largest(c.partsPerGroup), c.coarsestGroups, c.coarsestClusters, c.coarsestPages, c.dependenciesPerPage.size(),
			c.sharedPages, c.mixedParentPages, largest(c.dependenciesPerPage), c.problems, c.refinedGroups, c.severalParentGroups, row.traversalDepth);
		if (c.portals != 0u) partsPerRoot.push_back(c.parts);
		partsPerGroup.insert(partsPerGroup.end(), c.partsPerGroup.begin(), c.partsPerGroup.end());
		portalsPerGroup.insert(portalsPerGroup.end(), c.portalsPerGroup.begin(), c.portalsPerGroup.end());
		dependencies.insert(dependencies.end(), c.dependenciesPerPage.begin(), c.dependenciesPerPage.end());
		coarsest[c.portals != 0u ? 1 : 0].push_back(c.coarsestGroups);
		coarsestClusters[c.portals != 0u ? 1 : 0].push_back(c.coarsestClusters);
		shared += c.sharedPages;
		mixed += c.mixedParentPages;
		problems += c.problems;
	}
	std::cout << std::format("parts census: {} of {} caches read, {} with portals ({:.1f} s) -> {}\n", opened, paths.size(), partsPerRoot.size(),
		std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), arguments.Value("--out"));
	std::cout << std::format("  {} pages, {} with several groups, {} of them with different parents; {} runs without a page\n", dependencies.size(), shared, mixed, problems);
	std::cout << "                                       count     total   mean  median    90%    99%    max\n";
	const auto line = [](const char* name, std::vector<uint32_t> values) {
		if (values.empty()) return;
		std::ranges::sort(values);
		uint64_t total = 0;
		for (const uint32_t value : values) total += value;
		const auto at = [&](double share) { return values[std::min(values.size() - 1u, static_cast<size_t>(share * static_cast<double>(values.size())))]; };
		std::cout << std::format("  {:<34} {:>8} {:>9} {:>6.2f} {:>7} {:>6} {:>6} {:>6}\n", name, values.size(), total,
			static_cast<double>(total) / static_cast<double>(values.size()), at(0.5), at(0.9), at(0.99), values.back());
	};
	line("parts per root", partsPerRoot);
	line("parts per group with portals", partsPerGroup);
	line("portals per group with portals", portalsPerGroup);
	line("pages a page depends on", dependencies);
	line("coarsest groups, meshes and parts", coarsest[0]);
	line("  their clusters", coarsestClusters[0]);
	line("coarsest groups, roots", coarsest[1]);
	line("  their clusters", coarsestClusters[1]);
	return kExitOk;
}

int CommandMergeCensus(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--out")) {
		throw std::runtime_error("merge-census needs a cache tree (or its clod directory) and --out");
	}
	const auto started = std::chrono::steady_clock::now();
	// Roots are the merged meshes, which share one directory of the tree (CLodCache::kMergedMeshPrimPath): the tree holds
	// tens of thousands of other caches.
	std::vector<MeshToAnalyze> roots;
	std::error_code error;
	uint32_t staleRoots = 0;
	fs::path directory = arguments.positional.front();
	if (fs::is_directory(directory / "clod" / "merged")) directory /= fs::path("clod") / "merged";
	else if (fs::is_directory(directory / "merged")) directory /= "merged";
	for (fs::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
		if (!it->is_regular_file() || it->path().extension() != L".clodmeta") {
			continue;
		}
		// A root left behind by an older schema (its region now builds under another hash) is skipped, not fatal.
		const CLodCache::OpenedMetadata opened = CLodCache::OpenMetadataFile(it->path());
		if (opened.status != CLodCache::OpenMetadataStatus::Ok || opened.data.prebuiltData.externalParts.empty()) {
			++staleRoots;
			continue;
		}
		roots.push_back({ it->path(), opened.data.prebuiltData.cacheSource.sourceIdentifier });
	}
	if (staleRoots != 0u) {
		std::cerr << std::format("skipped {} roots that this tool cannot read (older schema or damaged)\n", staleRoots);
	}
	std::ranges::sort(roots, {}, &MeshToAnalyze::asset);
	if (roots.empty()) {
		std::cerr << std::format("no merged meshes (clod/merged/*.clodmeta) under '{}'\n", arguments.positional.front());
		return kExitError;
	}
	AnalyzeOptions options;
	options.analyzers = { "hierarchy.merge" };
	options.threads = arguments.Has("--threads") ? static_cast<uint32_t>(std::stoul(arguments.Value("--threads"))) : 0u;
	options.mergeReachCut = arguments.Has("--reach-cut") ? std::stof(arguments.Value("--reach-cut")) : options.mergeReachCut;
	options.branch = arguments.Value("--branch");
	ResultSet results;
	std::string analyzeError;
	if (!AnalyzeMeshes(roots, "census", {}, options, results, analyzeError)) {
		std::cerr << analyzeError << '\n';
		return kExitError;
	}
	const fs::path out = arguments.Value("--out");
	if (!WriteResultFiles(fs::path(out).concat(".jsonl"), results, analyzeError)) {
		std::cerr << analyzeError << '\n';
		return kExitError;
	}
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

	// One row per root: untagged metrics and the issues.
	const std::vector<std::string> columns = { "merge.portals", "merge.parts", "merge.nodes", "merge.levels", "merge.node_triangles", "merge.node_clusters",
		"merge.input_triangles", "merge.root_error", "merge.problems", "merge.issue.unreachable_nodes", "merge.issue.unreachable_triangles",
		"merge.issue.unreachable_levels", "merge.issue.root_draws", "merge.issue.reach_nodes", "merge.issue.reach_portals",
		"merge.issue.reach_coarsest_portals", "merge.issue.reach_triangles", "merge.issue.reach_node_triangles", "merge.issue.reach_part_triangles", "merge.issue.always_open_portals",
		"merge.issue.always_open_coarsest_portals", "merge.issue.root_portals", "merge.issue.dead_portals", "merge.issue.dead_portal_triangles",
		"merge.issue.hardly_drawn_nodes", "merge.issue.hardly_drawn_triangles", "merge.issue.sibling_spread", "merge.issue.sibling_spread_max",
		"merge.issue.portal_depth_mean", "merge.issue.portal_depth_max" };
	std::map<std::string, std::map<std::string, double>> rows;
	for (const MetricRecord& record : results.records) {
		if (record.mesh == kAssetRollupMesh || std::ranges::find(columns, record.id) == columns.end()) {
			continue;
		}
		if (!record.tags.empty() && !record.tags.contains("reach_cut")) {
			continue;
		}
		rows[record.asset][record.id] = record.value;
	}
	{
		std::ofstream table(fs::path(out).concat(".roots.csv"));
		table << "root";
		for (const std::string& column : columns) {
			table << ',' << column.substr(column.find_last_of('.') + 1u);
		}
		table << '\n';
		for (const auto& [root, values] : rows) {
			table << root;
			for (const std::string& column : columns) {
				const auto found = values.find(column);
				table << ',' << (found != values.end() ? std::format("{:g}", found->second) : std::string());
			}
			table << '\n';
		}
	}

	const auto value = [&](const std::map<std::string, double>& row, const std::string& id) {
		const auto found = row.find(id);
		return found != row.end() ? found->second : 0.0;
	};
	const auto total = [&](const std::string& id) {
		double sum = 0.0;
		for (const auto& [root, row] : rows) {
			sum += value(row, id);
		}
		return sum;
	};
	const auto rootsWith = [&](const std::string& id) {
		return std::ranges::count_if(rows, [&](const auto& entry) { return value(entry.second, id) > 0.0; });
	};
	const auto percent = [](double part, double whole) { return whole > 0.0 ? 100.0 * part / whole : 0.0; };
	const double portals = total("merge.portals"), nodes = total("merge.nodes"), nodeTriangles = total("merge.node_triangles");
	std::cout << std::format("merge census: {} roots in {:.1f} s ({} threads, {} part references), reach cut {:g}\n", rows.size(), seconds,
		options.threads == 0u ? std::thread::hardware_concurrency() : options.threads, total("merge.parts"), options.mergeReachCut);
	std::cout << std::format("  {:.0f} portals, {:.0f} nodes, {:.0f} node triangles for {:.0f} input triangles; {} roots with problems\n", portals, nodes,
		nodeTriangles, total("merge.input_triangles"), rootsWith("merge.problems"));
	std::cout << std::format("  at the reach cut (each region from its farthest distance): {:.0f} instances ({:.1f}% of portals), {:.0f} of them coarsest; "
		"{:.0f} node draws; {:.0f} triangles, {:.0f} from nodes and {:.0f} from parts\n", total("merge.issue.reach_portals"),
		percent(total("merge.issue.reach_portals"), portals), total("merge.issue.reach_coarsest_portals"), total("merge.issue.reach_nodes"),
		total("merge.issue.reach_triangles"), total("merge.issue.reach_node_triangles"), total("merge.issue.reach_part_triangles"));
	const auto noNodes = std::ranges::count_if(rows, [&](const auto& entry) { return value(entry.second, "merge.issue.reach_nodes") == 0.0; });
	std::cout << std::format("  {} roots draw no node geometry even from their farthest distance; {} roots ever draw as their root alone\n", noNodes,
		rootsWith("merge.issue.root_draws"));
	std::cout << "\n  issue                                   total   share          roots\n";
	const auto line = [&](const char* name, const std::string& id, double whole, const char* of) {
		std::cout << std::format("  {:<36} {:>10.0f} {:>6.1f}% {:<6} {:>6}\n", name, total(id), percent(total(id), whole), of, rootsWith(id));
	};
	line("unreachable nodes", "merge.issue.unreachable_nodes", nodes, "nodes");
	line("unreachable node triangles", "merge.issue.unreachable_triangles", nodeTriangles, "tris");
	line("always-open portals", "merge.issue.always_open_portals", portals, "ports");
	line("  of them coarsest at reach", "merge.issue.always_open_coarsest_portals", portals, "ports");
	line("portals at the top (always open)", "merge.issue.root_portals", portals, "ports");
	line("dead portals (never open)", "merge.issue.dead_portals", portals, "ports");
	line("  their parts' triangles, copied", "merge.issue.dead_portal_triangles", total("merge.input_triangles"), "input");
	line("hardly drawn nodes", "merge.issue.hardly_drawn_nodes", nodes, "nodes");
	line("hardly drawn node triangles", "merge.issue.hardly_drawn_triangles", nodeTriangles, "tris");
	{
		std::vector<double> spreads, depths, levels;
		for (const auto& [root, row] : rows) {
			spreads.push_back(value(row, "merge.issue.sibling_spread"));
			depths.push_back(value(row, "merge.issue.portal_depth_mean"));
			levels.push_back(value(row, "merge.levels"));
		}
		const auto median = [](std::vector<double> v) { std::ranges::sort(v); return v.empty() ? 0.0 : v[v.size() / 2u]; };
		const auto maximum = [](const std::vector<double>& v) { return v.empty() ? 0.0 : *std::ranges::max_element(v); };
		std::cout << std::format("  sibling spread (finest sibling opened early by): median root {:.2f}x, worst root {:.2f}x\n", median(spreads), maximum(spreads));
		std::cout << std::format("  levels: median {:.0f}, max {:.0f}; mean portal depth: median {:.2f}, max {:.2f}\n", median(levels), maximum(levels),
			median(depths), maximum(depths));
	}
	const auto worst = [&](const char* title, const std::string& id) {
		std::vector<std::pair<double, std::string>> ranked;
		for (const auto& [root, row] : rows) {
			ranked.push_back({ value(row, id), root });
		}
		std::ranges::sort(ranked, std::greater<>());
		std::cout << std::format("\n  worst by {}:\n", title);
		for (size_t i = 0; i < std::min<size_t>(ranked.size(), 5u) && ranked[i].first > 0.0; ++i) {
			const auto& row = rows[ranked[i].second];
			std::cout << std::format("    {:>10.4g}  {}  ({:.0f} portals, {:.0f} nodes, {:.0f} levels)\n", ranked[i].first, ranked[i].second,
				value(row, "merge.portals"), value(row, "merge.nodes"), value(row, "merge.levels"));
		}
	};
	worst("unreachable node triangles", "merge.issue.unreachable_triangles");
	worst("always-open coarsest portals", "merge.issue.always_open_coarsest_portals");
	worst("dead portals", "merge.issue.dead_portals");
	worst("hardly drawn node triangles", "merge.issue.hardly_drawn_triangles");
	worst("sibling spread", "merge.issue.sibling_spread");
	std::cout << std::format("\n  -> {}.jsonl, .csv and .roots.csv\n", out.string());
	return kExitOk;
}

int CommandMergeReport(const Arguments& arguments)
{
	if (arguments.positional.empty()) {
		throw std::runtime_error("merge-report needs a cache file or directory");
	}
	nlohmann::json all = nlohmann::json::array();
	uint32_t roots = 0;
	for (const fs::path& path : FindCacheMetadata(arguments.positional.front())) {
		std::string error;
		const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(path, error);
		if (!mesh) {
			std::cerr << error << '\n';
			return kExitError;
		}
		// A forked root reports each branch on its own.
		std::vector<std::unique_ptr<CachedMesh>> views;
		if (mesh->IsForked()) {
			views.push_back(mesh->BranchView(CLOD_BRANCH_TRIANGLE, "#triangle"));
			views.push_back(mesh->BranchView(CLOD_BRANCH_VOXEL, "#voxel"));
		}
		std::vector<const CachedMesh*> reported;
		if (views.empty()) reported.push_back(mesh.get());
		for (const auto& view : views) reported.push_back(view.get());
		bool isRoot = false;
		for (const CachedMesh* view : reported) {
			const std::unique_ptr<MergeHierarchy> hierarchy = ReadMergeHierarchy(*view, true);
			if (!hierarchy) {
				continue;
			}
			isRoot = true;
			if (arguments.Has("--json") || arguments.Has("--out")) {
				all.push_back(MergeReportJson(*hierarchy, *view));
			}
			if (!arguments.Has("--json")) {
				std::cout << FormatMergeReport(*hierarchy, *view) << '\n';
			}
		}
		roots += isRoot ? 1u : 0u;
	}
	if (roots == 0u) {
		std::cerr << std::format("no merge-hierarchy roots at '{}'\n", arguments.positional.front());
		return kExitError;
	}
	if (arguments.Has("--out")) {
		std::ofstream(arguments.Value("--out")) << all.dump(1, '\t') << '\n';
	}
	if (arguments.Has("--json")) {
		std::cout << all.dump(2) << '\n';
	}
	return kExitOk;
}

int CommandVoxelFill(const Arguments& arguments)
{
	if (arguments.positional.empty()) {
		throw std::runtime_error("voxel-fill needs a cache file or directory");
	}
	const uint32_t threadCount = arguments.Has("--threads") ? static_cast<uint32_t>(std::stoul(arguments.Value("--threads"))) : std::max(1u, std::thread::hardware_concurrency());
	bool ok = true;
	std::vector<fs::path> paths;
	for (const fs::path& path : FindCacheMetadata(arguments.positional.front())) {
		if (!arguments.Has("--filter") || path.generic_string().find(arguments.Value("--filter")) != std::string::npos) paths.push_back(path);
	}
	for (size_t next = 0; next < paths.size(); ++next) {
		std::string error;
		const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(paths[next], error);
		if (!mesh) {
			std::cerr << error << '\n';
			ok = false;
			continue;
		}
		const fs::path tree = mesh->MetadataPath().parent_path().parent_path().parent_path();
		for (const ClusterLODExternalPart& part : mesh->Part().ExternalParts()) {
			const fs::path of = tree / CLodCache::RelativeMetadataPath({ part.sourceIdentifier, part.primPath, part.subsetName }, part.buildConfigHash);
			if (std::ranges::none_of(paths, [&](const fs::path& known) { return known.lexically_normal() == of.lexically_normal(); })) paths.push_back(of);
		}
		const std::vector<VoxelLevelFill> levels = MeasureVoxelFill(*mesh, threadCount);
		if (!levels.empty()) std::cout << FormatVoxelFill(*mesh, levels);
	}
	return ok ? kExitOk : kExitError;
}

// Areas in pixels of the triangles, and of others against them, whole and in five bands from the bottom up.
std::string FormatOutlines(const Silhouette& triangles, uint32_t samplesPerPixelSide, std::span<const std::pair<std::string, Silhouette>> others)
{
	const int64_t side = 2 * triangles.half;
	int64_t low = side, high = -1;
	for (int64_t row = 0; row < side; ++row) {
		if (std::any_of(triangles.covered.begin() + row * side, triangles.covered.begin() + (row + 1) * side, [](uint8_t c) { return c != 0u; })) low = std::min(low, row), high = row;
	}
	const double pixel = 1.0 / static_cast<double>(samplesPerPixelSide * samplesPerPixelSide);
	std::string text;
	std::array<double, 6> of{};
	const auto measure = [&](const Silhouette& s) {
		std::array<double, 6> area{}; // the bands, then all
		for (int64_t row = 0; row < side; ++row) {
			const auto count = static_cast<double>(std::count(s.covered.begin() + row * side, s.covered.begin() + (row + 1) * side, uint8_t{ 1 })) * pixel;
			area[static_cast<size_t>(std::clamp<int64_t>((row - low) * 5 / std::max<int64_t>(high - low + 1, 1), 0, 4))] += count, area[5] += count;
		}
		return area;
	};
	of = measure(triangles);
	uint64_t touched = 0;
	for (int64_t y = 0; y + samplesPerPixelSide <= side; y += samplesPerPixelSide) {
		for (int64_t x = 0; x + samplesPerPixelSide <= side; x += samplesPerPixelSide) {
			bool any = false;
			for (int64_t s = 0; s < int64_t{ samplesPerPixelSide } * samplesPerPixelSide && !any; ++s) any = triangles.covered[static_cast<size_t>((y + s / samplesPerPixelSide) * side + x + s % samplesPerPixelSide)] != 0u;
			touched += any ? 1u : 0u;
		}
	}
	text += std::format("outline, area in pixels: triangles {:.1f} ({:.2f} of the {} pixels they touch), bands {:.1f} {:.1f} {:.1f} {:.1f} {:.1f}\n", of[5], of[5] / static_cast<double>(std::max<uint64_t>(touched, 1u)), touched, of[0], of[1], of[2], of[3], of[4]);
	for (const auto& [name, s] : others) {
		const std::array<double, 6> area = measure(s);
		uint64_t missed = 0;
		for (size_t i = 0; i < s.covered.size(); ++i) missed += triangles.covered[i] != 0u && s.covered[i] == 0u ? 1u : 0u;
		text += std::format("  {:34} {:9.1f} x{:.3f} ; bands", name, area[5], area[5] / of[5]);
		for (size_t band = 0; band < 5u; ++band) text += std::format(" {:.3f}", area[band] / std::max(of[band], 1e-9));
		text += std::format(" ; of the triangles' area it leaves out {:.1f}%", 100.0 * static_cast<double>(missed) * pixel / of[5]);
		// Pixels that the triangles cover at least half of and these not at all: holes in what is solid, such as a trunk.
		std::array<uint64_t, 6> solid{}, open{};
		for (int64_t y = 0; y + samplesPerPixelSide <= side; y += samplesPerPixelSide) {
			for (int64_t x = 0; x + samplesPerPixelSide <= side; x += samplesPerPixelSide) {
				int64_t a = 0, b = 0;
				for (int64_t row = y; row < y + samplesPerPixelSide; ++row) {
					for (int64_t column = x; column < x + samplesPerPixelSide; ++column) a += triangles.covered[static_cast<size_t>(row * side + column)], b += s.covered[static_cast<size_t>(row * side + column)];
				}
				if (2 * a < int64_t{ samplesPerPixelSide } * samplesPerPixelSide) continue;
				const auto band = static_cast<size_t>(std::clamp<int64_t>((y - low) * 5 / std::max<int64_t>(high - low + 1, 1), 0, 4));
				++solid[band], ++solid[5];
				if (b == 0) ++open[band], ++open[5];
			}
		}
		text += std::format(" ; holes {} of {} solid pixels, bands", open[5], solid[5]);
		for (size_t band = 0; band < 5u; ++band) text += std::format(" {}/{}", open[band], solid[band]);
		// How far the covered share of a square of pixels is off, over the squares that either covers any of.
		for (const int64_t wide : { int64_t{ 1 }, int64_t{ 4 } }) {
			const int64_t step = wide * samplesPerPixelSide;
			double sum = 0.0;
			uint64_t squares = 0;
			for (int64_t y = 0; y + step <= side; y += step) {
				for (int64_t x = 0; x + step <= side; x += step) {
					int64_t a = 0, b = 0;
					for (int64_t row = y; row < y + step; ++row) {
						for (int64_t column = x; column < x + step; ++column) a += triangles.covered[static_cast<size_t>(row * side + column)], b += s.covered[static_cast<size_t>(row * side + column)];
					}
					if (a == 0 && b == 0) continue;
					const double off = static_cast<double>(b - a) / static_cast<double>(step * step);
					sum += off * off, ++squares;
				}
			}
			text += std::format(" ; rms of {} px {:.3f}", wide, std::sqrt(sum / static_cast<double>(std::max<uint64_t>(squares, 1u))));
		}
		text += '\n';
	}
	return text;
}

std::string FormatCubePixels(const std::string& name, const DrawnVoxels& voxels, const VoxelView& view)
{
	std::vector<uint8_t> seen;
	const VoxelCoverage picture = DrawVoxels(voxels, view, seen);
	const CubePixels cubes = CountCubePixels(voxels, view);
	return std::format("  {:34} voxels {:7} cubes {:7} clusters {:5} ; rectangles {:8} cube hits {:8} voxel hits {:8} ; picture {:6} ; a picture pixel: rectangles {:.1f} cube hits {:.1f} voxel hits {:.1f}\n", name, voxels.centers.size(),
		voxels.cubes.size(), voxels.clusters.size(), cubes.rectangle, cubes.covered, picture.samples, picture.pixels, static_cast<double>(cubes.rectangle) / static_cast<double>(picture.pixels),
		static_cast<double>(cubes.covered) / static_cast<double>(picture.pixels), static_cast<double>(picture.samples) / static_cast<double>(picture.pixels));
}

std::vector<uint32_t> NumbersIn(const std::string& list)
{
	std::vector<uint32_t> out;
	std::istringstream in(list);
	for (std::string item; std::getline(in, item, ',');) out.push_back(static_cast<uint32_t>(std::stoul(item)));
	return out;
}

int CommandVoxelLevels(const Arguments& arguments)
{
	std::string error;
	const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(arguments.positional.at(0), error);
	if (!mesh) { std::cerr << error << '\n'; return kExitError; }
	const VoxelCuts cuts(*mesh);
	const std::map<float, TreeLevel> levels = ReadTreeLevels(arguments.positional.at(1));
	const float elevation = DirectX::XMConvertToRadians(std::stof(arguments.Value("--elevation", "0"))), pixelWorld = 2.0f * std::tan(DirectX::XMConvertToRadians(30.0f)) / 1600.0f;
	const DirectX::XMFLOAT4 sphere = cuts.Sphere();
	constexpr uint32_t kSamples = 8u;
	const auto viewAt = [&](float away, float pixel) {
		const DirectX::XMFLOAT3 eye(sphere.x + away * std::cos(elevation), sphere.y + away * std::sin(elevation), sphere.z);
		return VoxelView{ .eye = eye, .forward = { sphere.x - eye.x, sphere.y - eye.y, sphere.z - eye.z }, .pixel = pixel };
	};
	const auto halfAt = [&](float away) { return static_cast<int64_t>(std::ceil(sphere.w * 1.2f / (away * pixelWorld))) * kSamples; };
	const auto over = [](size_t a, uint64_t b) { return static_cast<double>(a) / static_cast<double>(std::max<uint64_t>(b, 1u)); };
	const auto splitsOf = [&](const std::string& name, const TreeLevel& level, const std::vector<LevelCell>& cells, const std::vector<LevelCell>& together) {
		const DrawnVoxels both = CubesOf(cells, level, true, true), material = CubesOf(cells, level, false, true), bone = CubesOf(together, level, true, false), none = CubesOf(together, level, false, false);
		std::string text = std::format("  {:22}", name);
		for (const DrawnVoxels* v : { &both, &material, &bone, &none }) text += std::format(" | {:6} {:6} {:4} {:5.2f}", v->centers.size(), v->cubes.size(), FullClusters(*v), over(v->centers.size(), v->cubes.size()));
		return text;
	};
	std::cout << "voxels cubes clusters v/cube, split by | material and bone | material | bone, one voxelization | nothing, one voxelization | today: voxels cubes clusters v/cube\n";
	for (const auto& [width, level] : levels) {
		const float away = width / pixelWorld;
		const DrawnVoxels cut = cuts.Draw(viewAt(away, pixelWorld).eye, pixelWorld, 1.0f, VoxelCuts::Rule::Error);
		std::cout << splitsOf(std::format("{:.2f} at {:.0f} m", width, away), level, level.byMaterial, level.together) << std::format(" | {:7} {:6} {:4} {:5.2f}\n", cut.centers.size(), cut.cubes.size(), cut.clusters.size(), over(cut.centers.size(), cut.cubes.size()));
	}
	if (arguments.Has("--mixes")) {
		// Materials in a cube of cells, with every cell once for each material it holds, in full clusters along the Morton curve, and in the tree.
		for (const auto& [width, level] : levels) {
			std::map<uint64_t, std::set<uint32_t>> cubes;
			std::set<uint32_t> tree;
			std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::set<uint32_t>> places;
			for (const LevelCell& c : level.byMaterial) {
				uint64_t key = 0;
				for (uint32_t bit = 0; bit < 12u; ++bit) key |= uint64_t{ c.x >> 2 >> bit & 1u } << (3u * bit + 2u) | uint64_t{ c.y >> 2 >> bit & 1u } << (3u * bit + 1u) | uint64_t{ c.z >> 2 >> bit & 1u } << (3u * bit);
				cubes[key].insert(c.slot), tree.insert(c.slot), places[{ c.x, c.y, c.z }].insert(c.slot);
			}
			std::array<uint64_t, 9> ofCube{}, ofCluster{}, limited{};
			std::set<uint32_t> cluster;
			uint64_t n = 0;
			for (const auto& [key, slots] : cubes) {
				++ofCube[std::min<size_t>(slots.size(), 8u)];
				for (const size_t most : { 1u, 2u, 4u, 8u }) limited[most] += (slots.size() + most - 1u) / most;
				cluster.insert(slots.begin(), slots.end());
				if (++n % CLOD_VOXEL_MAX_CUBES_PER_CLUSTER == 0u || n == cubes.size()) ++ofCluster[std::min<size_t>(cluster.size(), 8u)], cluster.clear();
			}
			const auto shared = std::ranges::count_if(places, [](const auto& place) { return place.second.size() > 1u; });
			std::cout << std::format("mixes at {:.2f}: tree {} ; cubes {} with 1/2/3/4 materials {} {} {} {} ; clusters with 1/2/3/4 {} {} {} {} ; cubes if a set holds 1/2/4/8 {} {} {} {} ; cells {} of them with several {}\n", width, tree.size(), cubes.size(),
				ofCube[1], ofCube[2], ofCube[3], ofCube[4], ofCluster[1], ofCluster[2], ofCluster[3], ofCluster[4], limited[1], limited[2], limited[4], limited[8], places.size(), shared);
		}
		return kExitOk;
	}
	if (arguments.Has("--forest")) {
		// The trees of Scripting/Scenarios/VoxelForest.cs, 72 x 72 at 9 m, moved and turned by another random sequence; every n-th in view.
		const std::map<float, TreeLevel> all = arguments.positional.size() > 2u ? ReadTreeLevels(arguments.positional.at(2)) : std::map<float, TreeLevel>{};
		struct Set { std::string name; std::map<float, DrawnVoxels> levels; };
		std::vector<Set> sets{ { "levels, both splits", {} }, { "levels, material", {} }, { "levels, nothing", {} }, { "levels, q3", {} } };
		for (const auto& [width, level] : levels) {
			sets[0].levels[width] = CubesOf(level.byMaterial, level, true, true), sets[1].levels[width] = CubesOf(level.byMaterial, level, false, true), sets[2].levels[width] = CubesOf(level.together, level, false, false);
			if (all.contains(width)) sets[3].levels[width] = CubesOf(ThinnedByCubes(all.at(width).together, 3u, 1.0), level, false, false);
		}
		std::vector<float> camera; // x, y, z, pitch
		std::istringstream in(arguments.Value("--forest"));
		for (std::string item; std::getline(in, item, ',');) camera.push_back(std::stof(item));
		const uint32_t nth = static_cast<uint32_t>(std::stoul(arguments.Value("--sample", "10")));
		const float pitch = DirectX::XMConvertToRadians(camera.at(3)), slope = std::tan(DirectX::XMConvertToRadians(30.0f));
		std::mt19937 random(1);
		std::uniform_real_distribution<float> unit(0.0f, 1.0f);
		using Sums = std::array<double, 5>; // clusters, cubes, voxels, rectangles, covered
		std::array<std::map<std::string, Sums>, 2> sums; // nearer than 100 m, and past it
		std::map<std::string, Sums> centred;
		std::array<uint32_t, 2> trees{};
		uint32_t inView = 0;
		for (uint32_t i = 0; i < 72u * 72u; ++i) {
			const float x = (static_cast<float>(i % 72u) - 35.5f + (unit(random) - 0.5f) * 0.5f) * 9.0f, z = -(static_cast<float>(i / 72u) + (unit(random) - 0.5f) * 0.5f) * 9.0f, turn = unit(random) * 6.2831853f;
			const DirectX::XMFLOAT3 to(x - camera[0], sphere.y - camera[1], z - camera[2]);
			const float depth = -to.z * std::cos(pitch) + to.y * std::sin(pitch), up = to.y * std::cos(pitch) + to.z * std::sin(pitch), away = std::sqrt(to.x * to.x + to.y * to.y + to.z * to.z);
			constexpr float kReach = 13.0f;
			if (depth < -kReach || std::abs(up) > depth * slope + kReach * std::sqrt(1.0f + slope * slope) || std::abs(to.x) > depth * slope * 1.6f + kReach * std::sqrt(1.0f + slope * slope * 2.56f)) continue;
			const uint32_t band = away >= 100.0f ? 1u : 0u;
			++trees[band];
			if (inView++ % nth != 0u) continue;
			// The camera in the tree's space.
			const auto turned = [&](const DirectX::XMFLOAT3& v) { return DirectX::XMFLOAT3(v.x * std::cos(turn) - v.z * std::sin(turn), v.y, v.x * std::sin(turn) + v.z * std::cos(turn)); };
			const VoxelView view{ .eye = turned({ camera[0] - x, camera[1], camera[2] - z }), .forward = turned({ 0.0f, std::sin(pitch), -std::cos(pitch) }), .pixel = pixelWorld, .halfWidth = 1280, .halfHeight = 800 };
			const VoxelView towards{ .eye = view.eye, .forward = { sphere.x - view.eye.x, sphere.y - view.eye.y, sphere.z - view.eye.z }, .pixel = pixelWorld };
			const auto add = [&](const std::string& name, const DrawnVoxels& voxels, bool full) {
				const CubePixels n = CountCubePixels(voxels, view), c = CountCubePixels(voxels, towards, false);
				Sums& to = sums[band][name];
				to[0] += static_cast<double>(full ? n.cubes : n.clusters * 128u) * nth / 128.0, to[1] += static_cast<double>(n.cubes) * nth, to[2] += static_cast<double>(n.voxels) * nth, to[3] += static_cast<double>(n.rectangle) * nth, to[4] += static_cast<double>(n.covered) * nth;
				centred[name][3] += static_cast<double>(c.rectangle) * nth;
			};
			const DrawnVoxels cut = cuts.Draw(view.eye, pixelWorld, 1.0f, VoxelCuts::Rule::Error);
			add("today", cut, false);
			if (band == 0u) {
				for (const Set& set : sets) add(set.name, cut, false); // what the levels do not replace
				continue;
			}
			for (const Set& set : sets) {
				if (set.levels.empty()) continue;
				auto level = set.levels.upper_bound(pixelWorld * std::max(away - kReach, 1.0f));
				add(set.name, (level == set.levels.begin() ? level : std::prev(level))->second, true);
			}
		}
		std::cout << std::format("forest from {}: trees in view {} nearer than 100 m, {} past it, each {}th measured\n", arguments.Value("--forest"), trees[0], trees[1], nth);
		for (uint32_t band = 0; band < 2u; ++band) {
			for (const auto& [name, s] : sums[band]) std::cout << std::format("  {} 100 m, {:20} clusters K {:7.1f} cubes M {:6.2f} voxels M {:6.1f} rectangles M {:6.1f} cube hits M {:6.1f}\n", band == 0u ? "nearer than" : "past", name, s[0] / 1e3, s[1] / 1e6, s[2] / 1e6, s[3] / 1e6, s[4] / 1e6);
		}
		for (const auto& [name, s] : centred) std::cout << std::format("  every tree in the middle of an endless screen, {:20} rectangles M {:6.1f}\n", name, s[3] / 1e6);
		return kExitOk;
	}
	if (arguments.Has("--thin")) {
		// Against the levels as the builder thins them (the third file): as thick as those, and as the triangles.
		const std::map<float, TreeLevel> usual = ReadTreeLevels(arguments.positional.at(2));
		for (const auto& [width, level] : levels) {
			const float away = width / pixelWorld;
			const VoxelView fine = viewAt(away, pixelWorld / static_cast<float>(kSamples));
			const int64_t half = halfAt(away);
			const auto areaOf = [](const Silhouette& s) { return static_cast<double>(std::ranges::count(s.covered, uint8_t{ 1 })); };
			const Silhouette triangles = SilhouetteOf(cuts, fine, half);
			const auto outline = [&](const std::vector<LevelCell>& cells) { return SilhouetteOf(CubesOf(cells, level, false, false), fine, half); };
			std::cout << std::format("== thinning at {:.2f}, seen at {:.0f} m\n", width, away);
			std::vector<std::pair<std::string, Silhouette>> outlines;
			outlines.emplace_back("the builder's thinning", outline(usual.at(width).byMaterial));
			outlines.emplace_back("none", outline(level.byMaterial));
			std::cout << splitsOf("the builder's thinning", level, usual.at(width).byMaterial, usual.at(width).together) << '\n' << splitsOf("none", level, level.byMaterial, level.together) << '\n';
			const DrawnVoxels cut = cuts.Draw(fine.eye, pixelWorld, 1.0f, VoxelCuts::Rule::Error);
			std::cout << FormatCubePixels("   today", cut, viewAt(away, pixelWorld)) << FormatCubePixels("   builder's, both", CubesOf(usual.at(width).byMaterial, level, true, true), viewAt(away, pixelWorld))
				<< FormatCubePixels("   builder's, nothing", CubesOf(usual.at(width).together, level, false, false), viewAt(away, pixelWorld));
			const double same = areaOf(outlines[0].second);
			outlines.emplace_back("today", SilhouetteOf(cut, fine, half));
			for (const auto& [how, name] : { std::pair(Thinning::WholeCubes, "sparse cubes"), std::pair(Thinning::WholeCubesEvenly, "sparse cubes, evenly"), std::pair(Thinning::LowCells, "low cells") }) {
				for (const bool exact : { false, true }) {
					const double goal = exact ? areaOf(triangles) : same;
					double low = 0.0, high = 1.0;
					for (uint32_t step = 0; step < 14u; ++step) {
						const double share = 0.5 * (low + high);
						(areaOf(outline(Thinned(level, how, share))) > goal ? high : low) = share;
					}
					const std::vector<LevelCell> cells = Thinned(level, how, high);
					const std::string title = std::string(name) + (exact ? " =tri" : " =bld");
					outlines.emplace_back(title, outline(cells));
					std::cout << splitsOf(title, level, cells, cells) << '\n' << FormatCubePixels("   " + title, CubesOf(cells, level, false, false), viewAt(away, pixelWorld));
				}
			}
			for (const uint32_t q : { 1u, 3u, 4u, 8u }) {
				for (const bool exact : { false, true }) {
					double low = 0.0, high = exact ? 2.0 : 1.0;
					for (uint32_t step = 0; exact && step < 14u; ++step) {
						const double scale = 0.5 * (low + high);
						(areaOf(outline(ThinnedByCubes(level.together, q, scale))) > areaOf(triangles) ? high : low) = scale;
					}
					const std::vector<LevelCell> cells = ThinnedByCubes(level.together, q, high);
					const std::string title = std::format("q={} {}", q, exact ? "=tri" : "all due");
					outlines.emplace_back(title, outline(cells));
					std::cout << splitsOf(title, level, cells, cells) << '\n' << FormatCubePixels("   " + title, CubesOf(cells, level, false, false), viewAt(away, pixelWorld));
				}
			}
			std::cout << FormatOutlines(triangles, kSamples, outlines) << std::flush;
		}
		return kExitOk;
	}
	const std::map<float, TreeLevel> whole = arguments.positional.size() > 2u ? ReadTreeLevels(arguments.positional.at(2)) : std::map<float, TreeLevel>{}; // not thinned
	std::istringstream list(arguments.Value("--distances", "100,200,400"));
	for (std::string item; std::getline(list, item, ',');) {
		const float away = std::stof(item);
		const VoxelView view = viewAt(away, pixelWorld);
		const DrawnVoxels cut = cuts.Draw(view.eye, pixelWorld, 1.0f, VoxelCuts::Rule::Error);
		std::cout << std::format("== {} m, a pixel is {:.3f}\n", item, away * pixelWorld) << FormatCubePixels("today", cut, view);
		std::vector<std::pair<std::string, Silhouette>> outlines;
		const VoxelView fine = viewAt(away, pixelWorld / static_cast<float>(kSamples));
		if (arguments.Has("--outline")) outlines.emplace_back("today", SilhouetteOf(cut, fine, halfAt(away)));
		for (const auto& [width, level] : levels) {
			const float wide = width / (away * pixelWorld);
			if (wide > 2.1f || wide < 0.45f) continue;
			for (const auto& [name, bone, material] : { std::tuple("both", true, true), std::tuple("material", false, true), std::tuple("nothing", false, false), std::tuple("q3", false, false), std::tuple("q4", false, false), std::tuple("q8", false, false) }) {
				const uint32_t q = name[0] == 'q' ? static_cast<uint32_t>(name[1] - '0') : 0u;
				if (q != 0u && !whole.contains(width)) continue;
				DrawnVoxels voxels = q != 0u ? CubesOf(ThinnedByCubes(whole.at(width).together, q, 1.0), level, false, false) : CubesOf(material ? level.byMaterial : level.together, level, bone, material);
				const uint64_t clusters = FullClusters(voxels);
				std::string line = FormatCubePixels(std::format("width {:.2f} = {:.3f} pixels, {}", width, wide, name), voxels, view);
				line.pop_back();
				std::cout << line << std::format(" ; full {}\n", clusters);
				if (bone == material && arguments.Has("--outline")) outlines.emplace_back(std::format("width {:.2f} = {:.2f} pixels, {}", width, wide, name), SilhouetteOf(voxels, fine, halfAt(away)));
			}
		}
		if (arguments.Has("--outline")) std::cout << FormatOutlines(SilhouetteOf(cuts, fine, halfAt(away)), kSamples, outlines);
		std::cout << std::flush;
	}
	return kExitOk;
}

// The outlines of several caches of one asset against the finest triangles of the first, seen from several sides.
int CommandVoxelOutline(const Arguments& arguments)
{
	if (arguments.positional.empty()) throw std::runtime_error("voxel-outline needs cache files");
	std::vector<std::unique_ptr<CachedMesh>> meshes;
	std::vector<std::unique_ptr<VoxelCuts>> cuts;
	for (const std::string& file : arguments.positional) {
		std::string error;
		meshes.push_back(CachedMesh::Open(file, error));
		if (!meshes.back()) { std::cerr << error << '\n'; return kExitError; }
		cuts.push_back(std::make_unique<VoxelCuts>(*meshes.back()));
		for (const std::string& problem : cuts.back()->Problems()) std::cerr << problem << '\n';
	}
	constexpr uint32_t kSamples = 8u;
	const float elevation = DirectX::XMConvertToRadians(std::stof(arguments.Value("--elevation", "0"))), pixelWorld = 2.0f * std::tan(DirectX::XMConvertToRadians(30.0f)) / 1600.0f;
	const DirectX::XMFLOAT4 sphere = cuts.front()->Sphere();
	std::istringstream distances(arguments.Value("--distances", "140,200,280,400,600"));
	for (std::string item; std::getline(distances, item, ',');) {
		const float away = std::stof(item);
		std::istringstream turns(arguments.Value("--turns", "25,145"));
		for (std::string turn; std::getline(turns, turn, ',');) {
			const float around = DirectX::XMConvertToRadians(std::stof(turn));
			const DirectX::XMFLOAT3 eye(sphere.x + away * std::cos(elevation) * std::cos(around), sphere.y + away * std::sin(elevation), sphere.z + away * std::cos(elevation) * std::sin(around));
			const VoxelView view{ .eye = eye, .forward = { sphere.x - eye.x, sphere.y - eye.y, sphere.z - eye.z }, .pixel = pixelWorld };
			VoxelView fine = view;
			fine.pixel = pixelWorld / static_cast<float>(kSamples);
			const int64_t half = static_cast<int64_t>(std::ceil(sphere.w * 1.2f / (away * pixelWorld))) * kSamples;
			std::cout << std::format("== {} m, turned {}\n", item, turn);
			std::vector<std::pair<std::string, Silhouette>> outlines;
			for (size_t c = 0; c < cuts.size(); ++c) {
				const DrawnVoxels cut = cuts[c]->Draw(eye, pixelWorld, 1.0f, VoxelCuts::Rule::Error);
				std::string line = FormatCubePixels(std::format("cache {}", c), cut, view);
				line.pop_back();
				std::cout << line << std::format(" ; triangles beside them {}\n", cut.triangles);
				outlines.emplace_back(std::format("cache {}", c), SilhouetteOf(cut, fine, half));
			}
			std::cout << FormatOutlines(SilhouetteOf(*cuts.front(), fine, half), kSamples, outlines) << std::flush;
		}
	}
	return kExitOk;
}

int CommandVoxelLimits(const Arguments& arguments)
{
	if (arguments.positional.empty() || (!arguments.Has("--distances") && !arguments.Has("--levels"))) throw std::runtime_error("voxel-limits needs a cache file and --distances a,b,... or --levels");
	std::string error;
	const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(arguments.positional.front(), error);
	if (!mesh) {
		std::cerr << error << '\n';
		return kExitError;
	}
	const VoxelCuts cuts(*mesh);
	for (const std::string& problem : cuts.Problems()) std::cerr << problem << '\n';
	if (arguments.Has("--levels")) std::cout << cuts.FormatLevels();
	const float height = arguments.Has("--height") ? std::stof(arguments.Value("--height")) : 1600.0f;
	const float elevation = DirectX::XMConvertToRadians(arguments.Has("--elevation") ? std::stof(arguments.Value("--elevation")) : 0.0f);
	const uint32_t directions = arguments.Has("--directions") ? static_cast<uint32_t>(std::stoul(arguments.Value("--directions"))) : 64u;
	const float pixelWorld = 2.0f * std::tan(DirectX::XMConvertToRadians(30.0f)) / height;
	const DirectX::XMFLOAT4 sphere = cuts.Sphere();
	std::cout << std::format("sphere {:.2f},{:.2f},{:.2f} radius {:.2f}\n", sphere.x, sphere.y, sphere.z, sphere.w);
	std::istringstream list(arguments.Has("--distances") ? arguments.Value("--distances") : std::string());
	for (std::string item; std::getline(list, item, ',');) {
		const float away = std::stof(item);
		const DirectX::XMFLOAT3 eye(sphere.x + away * std::cos(elevation), sphere.y + away * std::sin(elevation), sphere.z);
		const DirectX::XMFLOAT3 forward(sphere.x - eye.x, sphere.y - eye.y, sphere.z - eye.z);
		const auto cubesOf = [](const DrawnVoxels& drawn) { uint64_t n = 0; for (const DrawnVoxelCluster& c : drawn.clusters) n += c.cubes; return n; };
		const DrawnVoxels drawn = cuts.Draw(eye, pixelWorld, 1.0f, VoxelCuts::Rule::Error);
		const double count = static_cast<double>(std::max<size_t>(drawn.centers.size(), 1u));
		std::vector<uint8_t> seen;
		const VoxelCoverage picture = DrawVoxels(drawn, { .eye = eye, .forward = forward, .pixel = pixelWorld }, seen);
		std::cout << std::format("\n== {} m, {:.0f} degrees up: voxels {} cubes {} clusters {} portals {} triangles {}\n", item, DirectX::XMConvertToDegrees(elevation), drawn.centers.size(), cubesOf(drawn),
			drawn.clusters.size(), drawn.openedPortals, drawn.triangles);
		const double pixels = static_cast<double>(std::max<uint64_t>(picture.pixels, 1u));
		std::cout << std::format("covered pixels {} ; voxels a pixel {:.2f} ; samples a pixel {:.2f} ; nearest somewhere {} ({:.1f}%)\n", picture.pixels, count / pixels, static_cast<double>(picture.samples) / pixels,
			picture.visible, 100.0 * static_cast<double>(picture.visible) / count);
		const float pixel = pixelWorld * away;
		if (arguments.Has("--splits")) {
			const std::vector<uint32_t> materials = arguments.Has("--materials") ? NumbersIn(arguments.Value("--materials")) : std::vector<uint32_t>{};
			std::cout << FormatCubePixels("cube pixels", drawn, { .eye = eye, .forward = forward, .pixel = pixelWorld });
			constexpr std::array<std::pair<uint32_t, const char*>, 6> kNames{ { { kSplitRefined, "refined" }, { kSplitNode, "node" }, { kSplitLevel, "level" }, { kSplitPlacement, "placement" }, { kSplitBone, "bone" }, { kSplitMaterial, "material" } } };
			const auto nameOf = [&](uint32_t splits) { std::string name; for (const auto& [bit, text] : kNames) { if (splits & bit) name += std::string(name.empty() ? "" : "+") + text; } return name.empty() ? std::string("none") : name; };
			std::vector<uint32_t> chosen{ kSplitAll };
			for (const auto& [bit, text] : kNames) chosen.push_back(kSplitAll & ~bit);
			chosen.push_back(kSplitAll & ~(kSplitRefined | kSplitNode));
			for (uint32_t gone = 0, i = 0; i < kNames.size(); ++i) chosen.push_back(kSplitAll & ~(gone |= kNames[i].first));
			for (const auto& [bit, text] : kNames) chosen.push_back(bit);
			chosen.push_back(kSplitMaterial | kSplitBone), chosen.push_back(kSplitMaterial | kSplitPlacement);
			for (const float width : { 0.0f, pixel }) {
				std::cout << std::format("splits, {}: voxels cubes clusters v/cube\n", width == 0.0f ? "today's widths to a quarter octave, on grids along the axes" : "cells of a pixel");
				std::set<uint32_t> done;
				const SplitCounts slots = CountSplit(drawn, width, kSplitAll, {});
				std::cout << std::format("  {:46} {:7} {:7} {:6} {:5.2f}\n", "all, and every material slot apart", slots.voxels, slots.cubes, slots.clusters, static_cast<double>(slots.voxels) / static_cast<double>(std::max<uint64_t>(slots.cubes, 1u)));
				for (const uint32_t splits : chosen) {
					if (!done.insert(splits).second) continue;
					const SplitCounts n = CountSplit(drawn, width, splits, materials);
					std::cout << std::format("  {:46} {:7} {:7} {:6} {:5.2f}\n", nameOf(splits), n.voxels, n.cubes, n.clusters, static_cast<double>(n.voxels) / static_cast<double>(std::max<uint64_t>(n.cubes, 1u)));
				}
			}
			constexpr uint32_t kSamples = 8u;
			const auto half = static_cast<int64_t>(std::ceil(sphere.w * 1.2f / pixel)) * kSamples;
			const VoxelView view{ .eye = eye, .forward = forward, .pixel = pixelWorld / static_cast<float>(kSamples) };
			std::vector<std::pair<std::string, Silhouette>> outlines;
			outlines.emplace_back("today", SilhouetteOf(drawn, view, half));
			for (const float wide : { 0.5f, 1.0f }) outlines.emplace_back(std::format("cells of {} pixels", wide), SilhouetteOf(CellsOf(drawn, wide * pixel), view, half));
			std::cout << FormatOutlines(SilhouetteOf(cuts, view, half), kSamples, outlines) << std::flush;
			if (arguments.Has("--only-splits")) continue;
		}
		for (const float fine : { 1.0f, 0.5f, 0.25f }) {
			const std::vector<uint8_t> around = SeenFromAround(drawn, pixel * fine, directions);
			const auto any = static_cast<uint64_t>(std::ranges::count(around, uint8_t{ 1 }));
			std::cout << std::format("seen from any of {} directions, sampled each {} pixel: {} ({:.1f}%), never {}\n", directions, fine, any, 100.0 * static_cast<double>(any) / count, drawn.centers.size() - any);
		}

		// Widths, and what keeps the next level from being drawn.
		constexpr std::array<float, 9> kEdges{ 0.125f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 4.0f, 1.0e9f };
		std::array<uint64_t, 9> widths{};
		enum Why { kNoParent, kTooWide, kErrorOverWidth, kNearSide, kWhyCount };
		std::array<std::array<uint64_t, kWhyCount>, 2> why{}; // in merged nodes and in parts
		uint64_t whole = 0; // of parts' coarsest levels
		std::map<uint32_t, std::array<uint64_t, 4>> bySource, bySlot, byDepth; // voxels, cubes, clusters, nearest somewhere
		std::vector<uint8_t> counted(drawn.clusters.size());
		for (size_t v = 0; v < drawn.centers.size(); ++v) {
			const DrawnVoxelCluster& c = drawn.clusters[drawn.clusterOf[v]];
			const DirectX::XMFLOAT3 at = drawn.centers[v];
			const float size = pixelWorld * std::sqrt((at.x - eye.x) * (at.x - eye.x) + (at.y - eye.y) * (at.y - eye.y) + (at.z - eye.z) * (at.z - eye.z));
			for (size_t e = 0; e < kEdges.size(); ++e) {
				if (c.width <= kEdges[e] * size) { ++widths[e]; break; }
			}
			++why[c.part != 0u ? 1u : 0u][c.parentWidth <= 0.0f ? kNoParent : c.parentWidth > size ? kTooWide : c.error > size ? kErrorOverWidth : kNearSide];
			whole += c.part != 0u && c.top ? 1u : 0u;
			const bool first = !counted[drawn.clusterOf[v]];
			counted[drawn.clusterOf[v]] = 1u;
			for (auto* row : { &bySource[c.part], &bySlot[c.part * 100u + c.slot], &byDepth[(c.part != 0u ? 100u : 0u) + c.depth] }) {
				++(*row)[0], (*row)[1] += first ? c.cubes : 0u, (*row)[2] += first ? 1u : 0u, (*row)[3] += seen[v];
			}
		}
		std::cout << "voxel width in pixels, % of voxels:";
		for (size_t e = 0; e < kEdges.size(); ++e) std::cout << (e + 1u < kEdges.size() ? std::format(" <={} {:.1f}", kEdges[e], 100.0 * static_cast<double>(widths[e]) / count) : std::format(" over {:.1f}", 100.0 * static_cast<double>(widths[e]) / count));
		std::cout << '\n';
		for (uint32_t part = 0; part < 2u; ++part) {
			const auto share = [&](Why reason) { return 100.0 * static_cast<double>(why[part][reason]) / count; };
			std::cout << std::format("why no coarser, {}, % of voxels: the next voxels are over a pixel {:.1f} ; error over a pixel though they are not {:.1f} ; the group's near side is {:.1f} ; nothing coarser of voxels {:.1f}\n",
				part == 0u ? "merged nodes" : "parts", share(kTooWide), share(kErrorOverWidth), share(kNearSide), share(kNoParent));
		}
		std::cout << std::format("in the coarsest level of an open part {:.1f}%\n", 100.0 * static_cast<double>(whole) / count);
		for (const VoxelCuts::Rule rule : { VoxelCuts::Rule::Error, VoxelCuts::Rule::Width }) {
			for (const float threshold : { 1.0f, 1.5f, 2.0f, 3.0f }) {
				const DrawnVoxels other = cuts.Draw(eye, pixelWorld, threshold, rule);
				double sum = 0.0;
				for (const uint32_t c : other.clusterOf) sum += other.clusters[c].width;
				std::cout << std::format("cut by {} at {} pixels: voxels {} cubes {} clusters {} portals {} mean width {:.2f} pixels\n", rule == VoxelCuts::Rule::Error ? "error" : "voxel width", threshold,
					other.centers.size(), cubesOf(other), other.clusters.size(), other.openedPortals, sum / static_cast<double>(std::max<size_t>(other.centers.size(), 1u)) / pixel);
			}
		}
		const auto rows = [&](const char* title, const auto& table, const auto& name) {
			std::vector<std::pair<uint32_t, std::array<uint64_t, 4>>> sorted(table.begin(), table.end());
			std::ranges::stable_sort(sorted, std::greater{}, [](const auto& row) { return row.second[0]; });
			std::cout << title << '\n';
			for (size_t i = 0; i < std::min<size_t>(sorted.size(), 8u); ++i) {
				const auto& [key, row] = sorted[i];
				std::cout << std::format("  {:52} voxels {:7} ({:4.1f}%) cubes {:7} clusters {:6} nearest {:6}\n", name(key), row[0], 100.0 * static_cast<double>(row[0]) / count, row[1], row[2], row[3]);
			}
		};
		rows("by source:", bySource, [&](uint32_t key) { return cuts.PartName(key); });
		rows("by material slot:", bySlot, [&](uint32_t key) { return std::format("{} slot {}", key / 100u == 0u ? std::string("merged nodes") : std::format("part {}", key / 100u), key % 100u); });
		rows("by level:", byDepth, [&](uint32_t key) { return std::format("{} level {}", key >= 100u ? "parts" : "merged nodes", key % 100u); });

		for (const float wide : { 0.5f, 1.0f, 1.5f, 2.0f }) {
			const float width = pixel * wide;
			std::vector<uint32_t> voxelsOf, clustersOf;
			const DrawnVoxels cells = CellsOf(drawn, width, &voxelsOf, &clustersOf);
			const std::vector<uint8_t> around = SeenFromAround(cells, 0.5f * width, directions);
			const auto any = static_cast<uint64_t>(std::ranges::count(around, uint8_t{ 1 }));
			std::vector<uint8_t> none;
			const VoxelCoverage grid = DrawVoxels(cells, { .eye = eye, .forward = forward, .pixel = pixelWorld }, none);
			const uint64_t blocks = BlocksOf(cells, width, 4u, around), clusters = (blocks + CLOD_VOXEL_MAX_CUBES_PER_CLUSTER - 1u) / CLOD_VOXEL_MAX_CUBES_PER_CLUSTER;
			uint64_t taken = 0, shared = 0;
			for (const uint32_t n : clustersOf) taken += n != 0u ? 1u : 0u, shared += n > 1u ? 1u : 0u;
			std::cout << std::format("grid of {} pixels: cells {} ; seen from around {} ; cubes of all {} of seen {} ; full clusters {} ; its picture {} pixels, {} cells nearest\n", wide, cells.centers.size(), any,
				BlocksOf(cells, width, 4u, {}), blocks, clusters, grid.pixels, grid.visible);
			std::cout << std::format("  cells with a voxel's centre {} ; voxels in each {:.2f} ; with voxels of several clusters {} ({:.1f}%)\n", taken, count / static_cast<double>(std::max<uint64_t>(taken, 1u)), shared,
				100.0 * static_cast<double>(shared) / static_cast<double>(std::max<uint64_t>(taken, 1u)));
		}
		std::cout << std::flush;
	}
	return kExitOk;
}

int CommandViewCost(const Arguments& arguments)
{
	if (arguments.positional.empty() || arguments.Has("--eye") == arguments.Has("--distances")) {
		throw std::runtime_error("view-cost needs a cache file and --eye x,y,z or --distances a,b,...");
	}
	std::string error;
	const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(arguments.positional.front(), error);
	if (!mesh) {
		std::cerr << error << '\n';
		return kExitError;
	}
	const ViewCostMeasurer measurer(*mesh);
	for (const std::string& problem : measurer.Problems()) std::cerr << problem << '\n';
	const float threshold = arguments.Has("--threshold") ? std::stof(arguments.Value("--threshold")) : 1.0f;
	const float pixelWorld = 2.0f * std::tan(DirectX::XMConvertToRadians(30.0f)) / 1080.0f;
	// Without a branch, the groups of both: a view draws one of them.
	uint32_t chosen = CLOD_BRANCH_ALL;
	if (arguments.Has("--branch")) {
		const std::string branch = arguments.Value("--branch");
		if (branch != "triangle" && branch != "voxel") throw std::runtime_error("--branch needs triangle or voxel");
		chosen = branch == "voxel" ? CLOD_BRANCH_VOXEL : CLOD_BRANCH_TRIANGLE;
	}
	nlohmann::json all = nlohmann::json::array();
	std::vector<std::string> eyes = arguments.Values("--eye");
	if (arguments.Has("--distances")) {
		// Beside the part's middle, along x, at its height.
		const DirectX::XMFLOAT4 sphere = mesh->Part().Nodes()[mesh->Part().TopNode()].traversalMetric.cullingSphere;
		std::istringstream list(arguments.Value("--distances"));
		for (std::string item; std::getline(list, item, ',');) eyes.push_back(std::format("{},{},{}", sphere.x + std::stof(item), sphere.y, sphere.z));
		std::cout << std::format("sphere {:.1f},{:.1f},{:.1f} radius {:.1f}\n", sphere.x, sphere.y, sphere.z, sphere.w);
	}
	for (const std::string& text : eyes) {
		DirectX::XMFLOAT3 eye{};
		if (std::sscanf(text.c_str(), "%f,%f,%f", &eye.x, &eye.y, &eye.z) != 3) throw std::runtime_error("--eye needs x,y,z");
		const ViewCost cost = measurer.Measure(eye, pixelWorld, threshold, arguments.Has("--open-edges"), chosen);
		if (arguments.Has("--json")) {
			all.push_back({ { "eye", text }, { "triangles", cost.triangles }, { "clusters", cost.clusters }, { "mergedTriangles", cost.mergedTriangles },
				{ "openedPortals", cost.openedPortals }, { "groups", cost.groups }, { "pages", cost.pages }, { "pageBytes", cost.pageBytes },
				{ "cubes", cost.cubes }, { "voxels", cost.voxels }, { "innerNodes", cost.innerNodes }, { "emptyNodes", cost.emptyNodes }, { "nodeLevels", cost.nodeLevels },
				{ "replacedNodes", cost.replacedNodes }, { "mergedInnerNodes", cost.mergedInnerNodes }, { "mergedClusters", cost.mergedClusters },
				{ "leaves", cost.leaves }, { "hiddenLeaves", cost.hiddenLeaves }, { "looked", cost.looked },
				{ "openEdges", cost.openEdges }, { "openEdgeLength", cost.openEdgeLength } });
			continue;
		}
		std::cout << std::format("{}: triangles {} (merged {}) clusters {} (merged {}) portals {} groups {} pages {} ({:.1f} MiB) cubes {} voxels {} inner {} (levels {}, merged {}, empty {}, replaced {}) looked {} leaves {} (hidden {})", text, cost.triangles, cost.mergedTriangles,
			cost.clusters, cost.mergedClusters, cost.openedPortals, cost.groups, cost.pages, static_cast<double>(cost.pageBytes) / 1048576.0, cost.cubes, cost.voxels,
			cost.innerNodes, cost.nodeLevels, cost.mergedInnerNodes, cost.emptyNodes, cost.replacedNodes, cost.looked, cost.leaves, cost.hiddenLeaves);
		if (arguments.Has("--open-edges")) {
			std::cout << std::format(" open edges {} ({:.0f} long)", cost.openEdges, cost.openEdgeLength);
			for (const DirectX::XMFLOAT3& p : cost.openEdgeSamples) std::cout << std::format(" at {:.0f},{:.0f},{:.0f}", p.x, p.y, p.z);
		}
		std::cout << '\n';
	}
	if (arguments.Has("--json")) std::cout << all.dump(2) << '\n';
	return kExitOk;
}

int CommandRayCuts(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--eye")) throw std::runtime_error("ray-cuts needs a cache file and --eye x,y,z,yaw,pitch");
	std::string error;
	const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(arguments.positional.front(), error);
	if (!mesh) {
		std::cerr << error << '\n';
		return kExitError;
	}
	std::vector<RayCutsPlace> places;
	if (arguments.Has("--places")) {
		std::ifstream file(arguments.Value("--places"));
		for (RayCutsPlace place; file >> place.x >> place.y >> place.z >> place.turn;) places.push_back(place);
		if (places.empty()) throw std::runtime_error("--places has no line \"x y z turn\"");
	}
	else places.emplace_back();
	const RayCutsMeasurer measurer(*mesh);
	for (const std::string& problem : measurer.Problems()) std::cerr << problem << '\n';
	RayCutsCamera camera;
	if (arguments.Has("--threshold")) camera.threshold = std::stof(arguments.Value("--threshold"));
	if (arguments.Has("--size") && std::sscanf(arguments.Value("--size").c_str(), "%fx%f", &camera.width, &camera.height) != 2) throw std::runtime_error("--size needs WxH");
	bool right = measurer.Problems().empty();
	for (const std::string& text : arguments.Values("--eye")) {
		if (std::sscanf(text.c_str(), "%f,%f,%f,%f,%f", &camera.eye.x, &camera.eye.y, &camera.eye.z, &camera.yaw, &camera.pitch) != 5) throw std::runtime_error("--eye needs x,y,z,yaw,pitch");
		const RayCuts cuts = measurer.Measure(places, camera);
		std::cout << std::format("{}: copies {} rows {} list {} > {} (copies' own {}, straddling {}) cuts {} with {} clusters; walked for others {} takers {} straddling an error {} the view's edge {} stand-in portals {} differing {} unreached {}; asked: list {} walked {} groups {} most {} spans {} {} {} {} {} differing {}\n",
			text, places.size(), cuts.rows, cuts.walkedClusters, cuts.sharedClusters, cuts.ownClusters, cuts.straddlingClusters, cuts.distinctCuts, cuts.distinctClusters,
			cuts.providers, cuts.takers, cuts.straddlingError, cuts.straddlingView, cuts.standInPortals, cuts.differing, cuts.unreached, cuts.askedClusters, cuts.askedWalked, cuts.askedGroups, cuts.askedMost, cuts.spans[0], cuts.spans[1], cuts.spans[2], cuts.spans[3], cuts.spans[4], cuts.askedDiffering);
		std::cout << std::format("  rows the store writes: {} ({} bytes), parts with wrong ones {}; cuts that share a key and differ {}\n", cuts.storedRows, cuts.storedRows * 20u, cuts.storedWrong, cuts.askedDiffering);
		right = right && cuts.differing == 0u && cuts.askedDiffering == 0u && cuts.storedWrong == 0u;
	}
	return right ? kExitOk : 1;
}

int CommandInspect(const Arguments& arguments)
{
	if (arguments.positional.empty()) {
		throw std::runtime_error("inspect needs a cache file or directory");
	}
	const std::vector<fs::path> paths = FindCacheMetadata(arguments.positional.front());
	if (paths.empty()) {
		std::cerr << std::format("no caches at '{}'\n", arguments.positional.front());
		return kExitError;
	}
	const int group = arguments.Has("--group") ? std::stoi(arguments.Value("--group")) : -1;
	nlohmann::json all = nlohmann::json::array();
	for (const fs::path& path : paths) {
		std::string error;
		nlohmann::json description = DescribeCache(path, group, error);
		if (!error.empty()) {
			std::cerr << error << '\n';
			return kExitError;
		}
		if (arguments.Has("--json")) {
			all.push_back(std::move(description));
		}
		else {
			std::cout << FormatCacheDescription(description);
			if (std::string openError; const auto mesh = CachedMesh::Open(path, openError)) {
				if (IsMergeRoot(mesh->Prebuilt())) {
					std::cout << "  a merge-hierarchy root: a group holds the clusters of a merged node's children and their portals. merge-report describes the merge tree.\n";
				}
			}
		}
	}
	if (arguments.Has("--json")) {
		std::cout << all.dump(2) << '\n';
	}
	return kExitOk;
}

// Every voxel group of every mesh as one row, for looking at what predicts what.
int CommandVoxelFidelity(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--out")) {
		throw std::runtime_error("voxel-fidelity needs a cache file or directory and --out");
	}
	if (arguments.Has("--group")) {
		// One group's cells, per segment, of meshes whose identifier contains --filter: width, refined group, x, y, z.
		const uint32_t group = static_cast<uint32_t>(std::stoi(arguments.Value("--group")));
		const std::string filter = arguments.Value("--filter");
		std::ofstream cellsOutput(arguments.Value("--out"));
		for (const fs::path& path : FindCacheMetadata(arguments.positional.front())) {
			std::string error;
			const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(path, error);
			if (!mesh || mesh->Prebuilt().cacheSource.sourceIdentifier.find(filter) == std::string::npos || group >= mesh->Part().Groups().size()) {
				continue;
			}
			for (const VoxelSegmentCells& segment : ReadVoxelSegmentCells(*mesh, group)) {
				for (const auto& cell : segment.cellMins) {
					cellsOutput << std::format("{},{},{},{},{}\n", segment.width, segment.refinedGroup, cell[0], cell[1], cell[2]);
				}
			}
		}
		return kExitOk;
	}
	std::ofstream output(arguments.Value("--out"));
	output << "mesh,identifier,group,depth,level,width,enter,leave,cells,touched,triangles,coverage_ratio,holes,excess,worst_holes,kept,area_per_cell,cell_coherence,neighbour_coherence,neighbour_fill,deficit2,deficit4,deficit8,solid_deficit4,solid_share4,block_source,block_voxel,block_deficit,wall_deficit,wall_share,wall_missed\n";
	for (const fs::path& path : FindCacheMetadata(arguments.positional.front())) {
		std::string error;
		const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(path, error);
		if (!mesh) {
			std::cerr << error << '\n';
			return kExitError;
		}
		for (const VoxelGroupFidelity& row : MeasureVoxelFidelity(*mesh)) {
			output << std::format("\"{}\",\"{}\",{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n", mesh->Name(), mesh->Prebuilt().cacheSource.sourceIdentifier.substr(0, 0),
				row.group, row.depth, row.voxelLevel, row.width, row.enterError, row.leaveError, row.cells, row.touchedCells, row.sourceTriangles, row.coverageRatio, row.holes, row.excess, row.worstHoles,
				row.keptFraction, row.areaPerCell, row.cellCoherence, row.neighbourhoodCoherence, row.neighbourhoodFill, row.deficit2, row.deficit4, row.deficit8, row.solidDeficit4, row.solidShare4, row.blockSource, row.blockVoxel, row.blockDeficit, row.wallDeficit, row.wallShare, row.wallMissed);
		}
	}
	return kExitOk;
}

// What each voxel cell of a mesh draws (its place, UV and opacity) and the source triangles with their UVs, for holding them against
// the material's textures (scripts/voxel_texture_check.py), which this tool does not know.
int CommandVoxelSamples(const Arguments& arguments)
{
	if (arguments.positional.size() != 1u || !arguments.Has("--cells") || !arguments.Has("--triangles")) {
		throw std::runtime_error("voxel-samples needs a cache file, --cells and --triangles");
	}
	std::string error;
	const std::unique_ptr<CachedMesh> mesh = CachedMesh::Open(arguments.positional.front(), error);
	if (!mesh) {
		std::cerr << error << '\n';
		return kExitError;
	}
	std::ofstream cells(arguments.Value("--cells")), triangles(arguments.Value("--triangles"));
	cells << "group,depth,leave_error,width,x,y,z,u,v,opacity,uv_density_u,uv_density_v\n";
	triangles << "x0,y0,z0,u0,v0,x1,y1,z1,u1,v1,x2,y2,z2,u2,v2\n";
	const CLodPartView part = mesh->Part();
	for (uint32_t groupIndex = 0; groupIndex < part.Groups().size(); ++groupIndex) {
		const ClusterLODGroup& group = part.Groups()[groupIndex];
		for (uint32_t segmentIndex = group.firstSegment; segmentIndex < group.firstSegment + group.segmentCount; ++segmentIndex) {
			const ClusterLODGroupSegment& segment = part.Segments()[segmentIndex];
			uint32_t meshPage = 0;
			if (segment.meshletCount == 0u || !CLodCache::ResolveSegmentMeshPage(mesh->Prebuilt(), groupIndex, segment, meshPage)) {
				continue;
			}
			if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u) {
				CLodCache::TrianglePage page;
				if (segment.refinedGroup >= 0 || !CLodCache::TrianglePage::Parse(mesh->Page(meshPage), page)) {
					continue;
				}
				for (uint32_t meshletIndex = segment.firstMeshletInPage; meshletIndex < segment.firstMeshletInPage + segment.meshletCount && meshletIndex < page.MeshletCount(); ++meshletIndex) {
					const CLodCache::TriangleMeshlet meshlet = page.Meshlet(meshletIndex);
					for (uint32_t triangle = 0; triangle < meshlet.triangleCount; ++triangle) {
						const std::array<uint8_t, 3> corners = page.Triangle(meshlet, triangle);
						for (uint32_t corner = 0; corner < 3u; ++corner) {
							const DirectX::XMFLOAT3 position = page.Position(meshlet, corners[corner]);
							const DirectX::XMFLOAT2 uv = page.Attribute(meshletIndex, meshlet, 0u, corners[corner]);
							triangles << std::format("{},{},{},{},{}{}", position.x, position.y, position.z, uv.x, uv.y, corner == 2u ? '\n' : ',');
						}
					}
				}
				continue;
			}
			CLodCache::VoxelPage page;
			if (!CLodCache::VoxelPage::Parse(mesh->Page(meshPage), page)) {
				continue;
			}
			for (uint32_t clusterIndex = segment.firstMeshletInPage; clusterIndex < segment.firstMeshletInPage + segment.meshletCount && clusterIndex < page.ClusterCount(); ++clusterIndex) {
				const CLodVoxelClusterRecord cluster = page.Cluster(clusterIndex);
				const DirectX::XMFLOAT4 grid = cluster.aabbMinAndVoxelWidth;
				for (uint32_t cubeIndex = cluster.firstCube; cubeIndex < cluster.firstCube + cluster.cubeCount && cubeIndex < page.CubeCount(); ++cubeIndex) {
					const CLodVoxelCubeRecord cube = page.Cube(cubeIndex);
					uint32_t attribute = cube.firstAttribute;
					for (uint32_t cell = 0; cell < 64u; ++cell) {
						if (((cube.occupancyMask >> cell) & 1u) == 0u) {
							continue;
						}
						const CLodVoxelAttributeSample sample = page.Attribute(attribute++);
						const auto place = [&](uint32_t shift, uint32_t axis) {
							return static_cast<float>(((cube.cubeCoord >> shift) & 0x3FFu) * 4u + ((cell >> (2u * axis)) & 3u)) * grid.w;
						};
						cells << std::format("{},{},{},{},{},{},{},{},{},{},{},{}\n", groupIndex, group.depth, group.bounds.error, grid.w,
							grid.x + place(0u, 0u), grid.y + place(10u, 1u), grid.z + place(20u, 2u), sample.uv.x, sample.uv.y, sample.opacity,
							cluster.uvDensity.x, cluster.uvDensity.y);
					}
				}
			}
		}
	}
	return kExitOk;
}

int CommandAnalyzeCache(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--out")) {
		throw std::runtime_error("analyze-cache needs a cache file or directory and --out");
	}
	const std::string asset = arguments.Value("--asset", fs::path(arguments.positional.front()).stem().string());
	std::vector<MeshToAnalyze> meshes;
	for (const fs::path& path : FindCacheMetadata(arguments.positional.front())) {
		meshes.push_back({ path, asset });
	}
	AnalyzeOptions options;
	options.analyzers = arguments.Values("--analyzer");
	options.threads = arguments.Has("--threads") ? static_cast<uint32_t>(std::stoul(arguments.Value("--threads"))) : 0u;
	options.branch = arguments.Value("--branch");
	ResultSet results;
	std::string error;
	if (!AnalyzeMeshes(meshes, asset, {}, options, results, error) || !WriteResultFiles(arguments.Value("--out"), results, error)) {
		std::cerr << error << '\n';
		return kExitError;
	}
	std::cout << std::format("{} metrics from {} caches -> {}\n", results.records.size(), meshes.size(), arguments.Value("--out"));
	return kExitOk;
}

int CommandCompare(const Arguments& arguments)
{
	if (arguments.positional.size() != 2u) {
		throw std::runtime_error("compare needs two results files");
	}
	ResultSet a;
	ResultSet b;
	std::string error;
	if (!ReadResults(arguments.positional[0], a, error) || !ReadResults(arguments.positional[1], b, error)) {
		std::cerr << error << '\n';
		return kExitError;
	}
	std::vector<Budget> budgets;
	if (arguments.Has("--budget")) {
		std::ifstream input(arguments.Value("--budget"));
		if (!input) {
			std::cerr << std::format("cannot open budget file '{}'\n", arguments.Value("--budget"));
			return kExitError;
		}
		nlohmann::json json;
		input >> json;
		budgets = ParseBudgets(json);
	}
	const double threshold = arguments.Has("--threshold") ? std::stod(arguments.Value("--threshold")) : 0.0;
	const Comparison comparison = Compare(a, b, threshold, budgets);

	if (arguments.Has("--json")) {
		std::cout << ToJson(comparison).dump(2) << '\n';
		return ComparisonExitCode(comparison);
	}

	for (const std::string& problem : comparison.notComparable) {
		std::cout << std::format("NOT COMPARABLE: {}\n", problem);
	}
	std::cout << std::format("{} vs {}: {} metrics compared, {} differ\n", a.build, b.build, comparison.compared, comparison.differences.size());
	// A metric with an asset rollup is shown once, as the rollup, unless asked for every mesh.
	const auto rollupKey = [](const MetricRecord& record) {
		MetricRecord rolled = record;
		rolled.mesh = std::string(kAssetRollupMesh);
		return rolled.Key();
	};
	std::set<std::string> rollups;
	for (const MetricRecord& record : a.records) {
		if (record.mesh == kAssetRollupMesh) {
			rollups.insert(record.Key());
		}
	}
	for (const MetricDifference& difference : comparison.differences) {
		if (!arguments.Has("--all") && difference.a.mesh != kAssetRollupMesh && rollups.contains(rollupKey(difference.a))) {
			continue;
		}
		const char* verdict = difference.regressed ? "worse " : (difference.improved ? "better" : "      ");
		std::string label = difference.a.id;
		for (const auto& [name, value] : difference.a.tags) {
			label += std::format(" {}={}", name, value);
		}
		std::cout << std::format("  {} {:<60} {:>14.6g} -> {:>14.6g} ({:+8.2f}%) {} {}\n",
			verdict, label, difference.a.value, difference.b.value, difference.relative * 100.0,
			difference.a.asset, difference.a.mesh);
	}
	for (const BudgetFailure& failure : comparison.budgetFailures) {
		std::cout << std::format("  over budget: {}\n", failure.description);
	}
	if (!comparison.onlyInA.empty() || !comparison.onlyInB.empty()) {
		std::cout << std::format("  {} metrics only in {}, {} only in {}\n", comparison.onlyInA.size(), a.build, comparison.onlyInB.size(), b.build);
	}
	return ComparisonExitCode(comparison);
}

// The suite, with every variant replaced by its mesh subset when --meshes is given.
Suite LoadSuiteForCommand(const std::string& command, const Arguments& arguments)
{
	if (arguments.positional.empty()) {
		throw std::runtime_error(std::format("{} needs a suite file", command));
	}
	Suite suite = LoadSuite(arguments.positional.front(), arguments.Value("--workspace"));
	if (arguments.Has("--meshes")) {
		const std::vector<uint32_t> meshes = ParseMeshSubset(arguments.Value("--meshes"));
		for (SuiteVariant& variant : suite.variants) {
			variant = MakeMeshSubsetVariant(variant, meshes);
		}
	}
	return suite;
}

// Meshes ranked worst first by one metric, optionally as a change from a baseline, ending with a --meshes list.
int CommandWorst(const Arguments& arguments)
{
	if (arguments.positional.empty() || !arguments.Has("--metric")) {
		throw std::runtime_error("worst needs a results file or a suite, and --metric");
	}
	const std::string metric = arguments.Value("--metric");
	const size_t top = static_cast<size_t>(std::stoul(arguments.Value("--top", "10")));
	Tags wantedTags;
	for (const std::string& tag : arguments.Values("--tag")) {
		const size_t equals = tag.find('=');
		if (equals == std::string::npos) {
			throw std::runtime_error(std::format("--tag '{}' is not key=value", tag));
		}
		wantedTags[tag.substr(0, equals)] = tag.substr(equals + 1);
	}

	// A results file, or a suite and one --variant (or a variant name for --baseline) whose results to read.
	std::optional<Suite> suite;
	if (fs::path(arguments.positional.front()).extension() != ".jsonl") {
		suite = LoadSuite(arguments.positional.front(), arguments.Value("--workspace"));
	}
	const auto resultsPath = [&](const std::string& nameOrPath) -> fs::path {
		if (fs::path(nameOrPath).extension() == ".jsonl" || !suite) {
			return nameOrPath;
		}
		return GetResultsPath(*suite, nameOrPath);
	};
	fs::path path = arguments.positional.front();
	if (suite) {
		if (arguments.Values("--variant").size() != 1u) {
			throw std::runtime_error("worst on a suite needs exactly one --variant");
		}
		path = resultsPath(arguments.Value("--variant"));
	}

	const auto selectedRecords = [&](const ResultSet& results) {
		std::vector<const MetricRecord*> selected;
		for (const MetricRecord& record : results.records) {
			if (record.id != metric || record.mesh == kAssetRollupMesh) {
				continue;
			}
			if (std::ranges::any_of(wantedTags, [&](const auto& tag) { const auto found = record.tags.find(tag.first); return found == record.tags.end() || found->second != tag.second; })) {
				continue;
			}
			selected.push_back(&record);
		}
		return selected;
	};

	ResultSet results;
	std::string error;
	if (!ReadResults(path, results, error)) {
		throw std::runtime_error(error);
	}
	const std::vector<const MetricRecord*> records = selectedRecords(results);
	if (records.empty()) {
		throw std::runtime_error(std::format("no per-mesh records of '{}'{} in '{}'", metric, wantedTags.empty() ? "" : " with those tags", path.string()));
	}
	std::map<std::string, double> baseline;
	if (arguments.Has("--baseline")) {
		ResultSet baselineResults;
		if (!ReadResults(resultsPath(arguments.Value("--baseline")), baselineResults, error)) {
			throw std::runtime_error(error);
		}
		for (const MetricRecord* record : selectedRecords(baselineResults)) {
			baseline[record->Key()] = record->value;
		}
	}

	// Worse is larger for lower-is-better and neutral metrics, smaller for higher-is-better ones. Each mesh index keeps
	// its worst record over primitives and tag combinations.
	const double sign = records.front()->better == Better::Higher ? -1.0 : 1.0;
	struct Row {
		int64_t index = -1;
		const MetricRecord* record = nullptr;
		double value = 0.0;
		double badness = 0.0;
	};
	std::map<std::string, Row> worstByMesh;
	for (const MetricRecord* record : records) {
		double value = record->value;
		if (!baseline.empty()) {
			const auto found = baseline.find(record->Key());
			if (found == baseline.end()) {
				continue;
			}
			value -= found->second;
		}
		const int64_t index = MeshIndexOfName(record->mesh);
		const std::string key = index >= 0 ? std::format("{}|{}", record->asset, index) : record->asset + "|" + record->mesh;
		Row& row = worstByMesh[key];
		if (row.record == nullptr || sign * value > row.badness) {
			row = { index, record, value, sign * value };
		}
	}
	std::vector<Row> rows;
	for (const auto& [key, row] : worstByMesh) {
		rows.push_back(row);
	}
	std::ranges::stable_sort(rows, [](const Row& a, const Row& b) { return a.badness > b.badness; });
	rows.resize(std::min(rows.size(), top));

	std::cout << std::format("{} meshes by {}{} ({}; worst first)\n", rows.size(), metric, baseline.empty() ? "" : " change from baseline", ToString(records.front()->better));
	std::string list;
	for (size_t rank = 0; rank < rows.size(); ++rank) {
		const Row& row = rows[rank];
		std::string tags;
		for (const auto& [key, value] : row.record->tags) {
			tags += std::format("{}{}={}", tags.empty() ? "" : " ", key, value);
		}
		std::cout << std::format("{:>3}  {:<32} {:>14.6g}  {}\n", rank + 1, row.record->mesh, row.value, tags);
		if (row.index >= 0) {
			list += (list.empty() ? "" : ",") + std::to_string(row.index);
		}
	}
	if (!list.empty()) {
		std::cout << "--meshes " << list << '\n';
	}
	return kExitOk;
}

int Run(int argc, char** argv)
{
	if (argc < 2) {
		std::cerr << kUsage;
		return kExitError;
	}
	const std::string command = argv[1];
	const Arguments arguments = ParseArguments(argc, argv);

	if (command == "list-analyzers") {
		for (const auto& analyzer : AllAnalyzers()) {
			std::cout << std::format("{:<24} v{}  {}\n", analyzer->Info().id, analyzer->Info().version, analyzer->Info().description);
		}
		return kExitOk;
	}
	if (command == "inspect") {
		return CommandInspect(arguments);
	}
	if (command == "merge-census") {
		return CommandMergeCensus(arguments);
	}
	if (command == "voxel-fill") {
		return CommandVoxelFill(arguments);
	}
	if (command == "voxel-levels") return CommandVoxelLevels(arguments);
	if (command == "voxel-outline") return CommandVoxelOutline(arguments);
	if (command == "voxel-limits") {
		return CommandVoxelLimits(arguments);
	}
	if (command == "view-cost") {
		return CommandViewCost(arguments);
	}
	if (command == "ray-cuts") return CommandRayCuts(arguments);
	if (command == "parts-census") {
		return CommandPartsCensus(arguments);
	}
	if (command == "validate") {
		return CommandValidate(arguments);
	}
	if (command == "sharing-census") {
		return CommandSharingCensus(arguments);
	}
	if (command == "digest") {
		return CommandDigest(arguments);
	}
	if (command == "fork-census") {
		return CommandForkCensus(arguments);
	}
	if (command == "merge-report") {
		return CommandMergeReport(arguments);
	}
	if (command == "view-root") {
		return CommandViewRoot(arguments);
	}
	if (command == "analyze-cache") {
		return CommandAnalyzeCache(arguments);
	}
	if (command == "voxel-fidelity") {
		return CommandVoxelFidelity(arguments);
	}
	if (command == "voxel-samples") {
		return CommandVoxelSamples(arguments);
	}
	if (command == "compare") {
		return CommandCompare(arguments);
	}
	if (command == "worst") {
		return CommandWorst(arguments);
	}
	if (command == "build" || command == "analyze" || command == "run") {
		const Suite suite = LoadSuiteForCommand(command, arguments);
		if (command != "analyze") {
			if (const int exitCode = CommandBuild(suite, arguments); exitCode != kExitOk || command == "build") {
				return exitCode;
			}
		}
		return CommandAnalyze(suite, arguments);
	}
	if (command == "capture" || command == "score" || command == "report" || command == "full" || command == "transition" || command == "view") {
		const Suite suite = LoadSuiteForCommand(command, arguments);
		if (command == "view") {
			return CommandView(suite, arguments);
		}
		if (command == "capture") {
			return CommandCapture(suite, arguments);
		}
		if (command == "transition") {
			if (const int exitCode = CommandCapture(suite, arguments, true); exitCode != kExitOk) {
				return exitCode;
			}
			return CommandScore(suite, arguments, true);
		}
		if (command == "score") {
			return CommandScore(suite, arguments);
		}
		if (command == "report") {
			return CommandReport(suite);
		}
		if (const int exitCode = CommandBuild(suite, arguments); exitCode != kExitOk) {
			return exitCode;
		}
		// A failed budget is reported but does not stop the images being made: they help explain why it failed.
		const int analyzeExit = CommandAnalyze(suite, arguments);
		if (analyzeExit == kExitError) {
			return analyzeExit;
		}
		if (const int exitCode = CommandCapture(suite, arguments); exitCode != kExitOk) {
			return exitCode;
		}
		if (const int exitCode = CommandScore(suite, arguments); exitCode != kExitOk) {
			return exitCode;
		}
		if (const int exitCode = CommandReport(suite); exitCode != kExitOk) {
			return exitCode;
		}
		return analyzeExit;
	}
	if (command == "help" || command == "--help") {
		std::cout << kUsage;
		return kExitOk;
	}
	std::cerr << std::format("unknown command '{}'\n\n{}", command, kUsage);
	return kExitError;
}
}

} // namespace org::clod::eval

int main(int argc, char** argv)
{
	// stdout is this tool's output, and the cache libraries log routine progress at info.
	spdlog::set_level(spdlog::level::warn);
	try {
		org::clod::eval::InstallHostPaths();
		return org::clod::eval::Run(argc, argv);
	}
	catch (const std::exception& error) {
		std::cerr << "error: " << error.what() << '\n';
		return org::clod::eval::kExitError;
	}
}
