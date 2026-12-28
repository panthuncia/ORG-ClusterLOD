// Writes the C++ and HLSL of the CLod page format from format/clod_page.format.jsonc (what the file means is described there).
//
//   CLodFormatGen <module directory>            writes the outputs
//   CLodFormatGen <module directory> --check    changes nothing; fails when an output is not what it would write

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;

[[noreturn]] void Fail(const std::string& message) { throw std::runtime_error(message); }

struct Type { const char* cpp; const char* hlsl; uint32_t bytes; };

const Type& TypeOf(const std::string& name)
{
	static const std::map<std::string, Type> types{
		{ "u16", { "uint16_t", "uint", 2 } },
		{ "u32", { "uint32_t", "uint", 4 } },
		{ "i32", { "int32_t", "int", 4 } },
		{ "f32", { "float", "float", 4 } },
		{ "float2", { "DirectX::XMFLOAT2", "float2", 8 } },
		{ "float4", { "DirectX::XMFLOAT4", "float4", 16 } },
		{ "u64", { "uint64_t", "uint2", 8 } },
	};
	const auto found = types.find(name);
	if (found == types.end()) Fail("unknown type '" + name + "'");
	return found->second;
}

// How many elements a field has: 1, or an array's.
uint32_t ElementsOf(const Json& field) { return field.value("elements", 1u); }
uint32_t BytesOf(const Json& field) { return TypeOf(field.at("type")).bytes * ElementsOf(field); }

std::string Text(const Json& node, const char* key) { return node.contains(key) ? node.at(key).get<std::string>() : std::string{}; }
std::string Comment(const Json& node) { const auto doc = Text(node, "doc"); return doc.empty() ? "" : " // " + doc; }

// CLodMeshletAttributeDescriptor -> CLOD_MESHLET_UV_DESCRIPTOR
std::string UpperSnake(std::string_view name)
{
	std::string out;
	if (name.starts_with("CLod")) {
		out = "CLOD";
		name.remove_prefix(4);
	}
	for (const char c : name) {
		if (std::isupper(static_cast<unsigned char>(c)) && !out.empty()) out += '_';
		out += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
	}
	return out;
}

std::string Capital(std::string name) { name.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(name.front()))); return name; }

const Json& Record(const Json& schema, const std::string& name)
{
	for (const Json& record : schema.at("records")) if (record.at("name") == name) return record;
	Fail("unknown record '" + name + "'");
}

// Checks what the code below takes for granted.
void Validate(const Json& schema)
{
	for (const Json& record : schema.at("records")) {
		const std::string name = record.at("name");
		uint32_t byte = 0;
		for (const Json& field : record.at("fields")) {
			const uint32_t bytes = TypeOf(field.at("type")).bytes;
			if (field.contains("elements") && (ElementsOf(field) < 2u || field.contains("default"))) Fail(name + "." + Text(field, "name") + ": an array has two elements or more, and no default");
			for (uint32_t element = 0; element < ElementsOf(field); ++element, byte += bytes) {
				// A load reads 16-byte rows, and C++ aligns scalars to their size.
				if (byte / 16u != (byte + bytes - 1u) / 16u) Fail(name + "." + Text(field, "name") + " crosses a 16-byte row");
				if (byte % (field.at("type") == "u64" ? 8u : std::min(bytes, 4u)) != 0u) Fail(name + "." + Text(field, "name") + " is not aligned");
			}
			if (!field.contains("bits")) continue;
			if (field.at("type") != "u32" || field.contains("elements")) Fail(name + "." + Text(field, "name") + ": only a u32 has bit parts");
			uint32_t next = 0;
			for (const Json& part : field.at("bits")) {
				const uint32_t shift = part.at("shift"), width = part.at("width");
				if (shift < next || width == 0u || width >= 32u || shift + width > 32u) Fail(name + "." + Text(part, "name") + ": bad bit range");
				next = shift + width;
			}
		}
		if (byte != record.at("size").get<uint32_t>() || byte % 4u != 0u) Fail(std::format("{} has {} bytes, not its stated size", name, byte));
	}
	std::vector<Json> layouts(schema.at("pages").begin(), schema.at("pages").end());
	layouts.push_back(schema.at("partSections"));
	for (const Json& page : layouts) {
		std::map<std::string, bool> counts, sections;
		for (const Json& count : page.at("counts")) counts[count.at("name")] = true;
		for (const Json& section : page.at("sections")) {
			sections[section.at("name")] = true;
			if (section.contains("bitsPer")) continue;
			for (const Json& factor : section.at("count")) if (!counts.contains(factor)) Fail("unknown count '" + factor.get<std::string>() + "'");
		}
		for (const Json& field : Record(schema, page.at("header")).at("fields")) {
			if (field.contains("offsetOf") && !sections.contains(field.at("offsetOf"))) Fail("unknown section '" + Text(field, "offsetOf") + "'");
			if (field.contains("countOf") && field.at("countOf") != "attributeMask" && !counts.contains(field.at("countOf"))) {
				Fail("unknown count '" + Text(field, "countOf") + "'");
			}
		}
	}
}

// The schema without its documentation, so that a comment does not change the hash.
Json WithoutDocs(Json node)
{
	if (node.is_object()) node.erase("doc");
	if (node.is_structured()) for (auto& child : node) child = WithoutDocs(child);
	return node;
}

uint64_t LayoutHash(const Json& schema)
{
	uint64_t hash = 0xCBF29CE484222325ull; // FNV-1a
	for (const char c : WithoutDocs(schema).dump()) hash = (hash ^ static_cast<uint8_t>(c)) * 0x100000001B3ull;
	return hash;
}

std::string ConstantValue(const Json& constant)
{
	if (constant.contains("bit")) return std::format("1u << {}", constant.at("bit").get<uint32_t>());
	const auto value = constant.at("value").get<uint32_t>();
	return constant.value("hex", false) ? std::format("0x{:08X}u", value) : std::format("{}u", value);
}

constexpr const char* kBanner = "// Generated by tools/CLodFormatGen from format/clod_page.format.jsonc. Do not edit.\n";

std::string Macros(const Json& schema, uint64_t hash)
{
	std::string out = kBanner;
	out += "#ifndef ORG_CLOD_PAGE_FORMAT_H\n#define ORG_CLOD_PAGE_FORMAT_H\n\n// Plain macros, so C++ and HLSL read the same text.\n\n";
	for (const Json& macro : schema.at("macros")) {
		out += std::format("#define {} {}{}\n", Text(macro, "name"), macro.at("value").get<uint32_t>(), Comment(macro));
	}
	out += "\n// Of the whole format. Two sides that disagree about it cannot read each other's pages.\n";
	out += std::format("#define CLOD_PAGE_LAYOUT_HASH_LO 0x{:08X}u\n#define CLOD_PAGE_LAYOUT_HASH_HI 0x{:08X}u\n", hash & 0xFFFFFFFFu, hash >> 32u);
	return out + "\n#endif\n";
}

std::string CppDefault(const Json& field)
{
	const std::string type = field.at("type");
	if (!field.contains("default")) return type == "float2" || type == "float4" ? " = {}" : type == "f32" ? " = 0.0f" : " = 0";
	const Json& value = field.at("default");
	if (value.is_string()) return " = " + value.get<std::string>();
	if (value.is_array()) {
		std::string out = " = { ";
		for (std::size_t i = 0; i < value.size(); ++i) out += std::format("{}{}", i ? ", " : "", value[i].dump() + "f");
		return out + " }";
	}
	return type.starts_with("u") ? std::format(" = {}u", value.get<uint32_t>()) : std::format(" = {}", value.dump());
}

// The body of a bit part's reader, the same in both languages.
std::string PartValue(const Json& part, const std::string& word)
{
	const uint32_t shift = part.at("shift"), width = part.at("width");
	std::string out = shift == 0u ? word : std::format("({} >> {}u)", word, shift);
	if (shift + width < 32u) out = std::format("({} & 0x{:X}u)", out, (1u << width) - 1u);
	return out;
}

std::string Strip(std::string text)
{
	return text.starts_with('(') && text.ends_with(')') ? text.substr(1, text.size() - 2) : text;
}

// The struct of a layout's counts, the struct of its sections' places, the planner between them, and the maker of its header. A page's part
// sections (schema "partSections") come before its own.
std::string CppPlanner(const Json& schema, const Json& page, bool isPage)
{
	const std::string name = "CLod" + Text(page, "name"), header = page.at("header");
	const std::string partName = "CLod" + Text(schema.at("partSections"), "name");
	const bool hasMask = page.dump().find("CLOD_PAGE_ATTRIBUTE_") != std::string::npos;
	const uint32_t align = page.value("align", 4u);
	std::string bitsPer;
	for (const Json& section : page.at("sections")) if (section.contains("bitsPer")) bitsPer = section.at("bitsPer");

	std::string out = std::format("// {}: all that its layout depends on.\nstruct {}Counts\n{{\n", isPage ? "How much of everything the page holds" : "How much a page has of what pages of any kind can have", name);
	if (isPage) out += std::format("\t{}Counts part;\n", partName);
	if (hasMask) out += "\tuint32_t attributeMask = 0; // CLOD_PAGE_ATTRIBUTE_*\n";
	for (const Json& count : page.at("counts")) out += std::format("\tuint32_t {} = 0;{}\n", Text(count, "name"), Comment(count));
	if (!bitsPer.empty()) out += std::format("\tstd::span<const uint64_t> bitsPerSet; // one per {}\n", bitsPer);
	out += std::format("}};\n\n// Where the sections are, from the page's start. 0: the page does not have the section.\nstruct {}Plan\n{{\n", name);
	if (isPage) out += std::format("\t{}Plan part;\n", partName);
	for (const Json& section : page.at("sections")) out += std::format("\tuint32_t {} = 0;{}\n", Text(section, "name"), Comment(section));
	out += isPage ? "\tuint64_t totalBytes = 0; // of the whole page; the caller compares it with CLOD_PAGE_SIZE\n};\n\n" : "\tuint64_t endBytes = 0; // where the page's other sections start\n};\n\n";

	out += "// The one place that knows the order, presence and alignment of the sections.";
	if (!bitsPer.empty()) out += " setOffsets, when given, gets the page-relative\n// byte offset of each set's bitstream (what the directory holds).";
	out += std::format("\ninline {}Plan CLodPlan{}(const {}Counts& counts{})\n{{\n", name, Text(page, "name"), name, bitsPer.empty() ? "" : ", std::span<uint32_t> setOffsets = {}");
	if (!page.at("sections").empty()) out += std::format("\tconst auto aligned = [](uint64_t bytes) {{ return (bytes + {}u) & ~uint64_t{{ {} }}; }};\n", align - 1u, align - 1u);
	out += std::format("\t{}Plan plan;\n", name);
	if (isPage) out += std::format("\tplan.part = CLodPlan{}(counts.part);\n\tuint64_t cursor = plan.part.endBytes;\n", Text(schema.at("partSections"), "name"));
	else out += std::format("\tuint64_t cursor = {}u + sizeof({}); // behind the header of the page's kind and this one\n", Record(schema, "CLodPageHeader").at("size").get<uint32_t>(), header);
	for (const Json& section : page.at("sections")) {
		const std::string field = section.at("name"), when = Text(section, "when");
		std::string body;
		if (section.contains("bitsPer")) {
			body = std::format("plan.{0} = static_cast<uint32_t>(cursor);\n"
				"for (uint32_t set = 0; set < counts.{1}; ++set) {{\n"
				"\tif (set < setOffsets.size()) setOffsets[set] = static_cast<uint32_t>(cursor);\n"
				"\tcursor += (set < counts.bitsPerSet.size() ? (counts.bitsPerSet[set] + 31u) / 32u : 0u) * 4u;\n"
				"}}\n", field, bitsPer);
		} else {
			const Json& stride = section.at("stride");
			const uint32_t bytes = stride.is_string() ? Record(schema, stride).at("size").get<uint32_t>() : stride.get<uint32_t>();
			std::string size = std::format("uint64_t{{ {} }}", bytes);
			for (const Json& factor : section.at("count")) size += " * counts." + factor.get<std::string>();
			body = std::format("plan.{} = static_cast<uint32_t>(cursor);\ncursor = aligned(cursor + {});\n", field, size);
		}
		std::string indent = "\t";
		if (!when.empty()) {
			out += when.starts_with("CLOD_") ? std::format("\tif ((counts.attributeMask & {}) != 0u) {{\n", when) : std::format("\tif (counts.{} != 0u) {{\n", when);
			indent = "\t\t";
		}
		for (std::size_t at = 0; at < body.size();) {
			const std::size_t end = body.find('\n', at);
			out += indent + body.substr(at, end - at) + "\n";
			at = end + 1u;
		}
		if (!when.empty()) out += "\t}\n";
	}
	out += std::format("\tplan.{} = cursor;\n\treturn plan;\n}}\n\n", isPage ? "totalBytes" : "endBytes");

	const std::string unused = page.at("sections").empty() ? "[[maybe_unused]] " : "";
	out += std::format("// The header of a page laid out by the plan{}.\ninline {} CLodMake{}Header({}const {}Counts& counts, {}const {}Plan& plan)\n{{\n\t{} header;\n",
		isPage ? "" : "; throws std::out_of_range when a count or place does not fit", header, Text(page, "name"), unused, name, unused, name, header);
	for (const Json& field : Record(schema, header).at("fields")) {
		const std::string to = Text(field, "name");
		const auto assign = [&](const std::string& value) {
			if (field.at("type") != "u16") return std::format("\theader.{} = {};\n", to, value);
			return std::format("\theader.{} = static_cast<uint16_t>(clod_format_detail::Pack({}, 0u, 16u, \"CLod page format: {}.{} does not fit in 16 bits\"));\n", to, value, header, to);
		};
		if (field.contains("countOf")) out += assign("counts." + Text(field, "countOf"));
		if (field.contains("offsetOf")) out += assign("plan." + Text(field, "offsetOf") + (field.at("type") == "u16" ? " / CLOD_PAGE_SECTION_UNIT" : ""));
	}
	return out + "\treturn header;\n}\n";
}

std::string Cpp(const Json& schema)
{
	std::string out = kBanner;
	out += "#pragma once\n\n#include <cstddef>\n#include <cstdint>\n#include <span>\n#include <stdexcept>\n\n#include <DirectXMath.h>\n\n"
		"#include <ORGClusterLOD/clodPageFormat.h>\n\nnamespace org::clod {\n\n";
	out += "inline constexpr uint64_t CLOD_PAGE_LAYOUT_HASH = (uint64_t{ CLOD_PAGE_LAYOUT_HASH_HI } << 32u) | CLOD_PAGE_LAYOUT_HASH_LO;\n\n";
	for (const Json& constant : schema.at("constants")) {
		out += std::format("inline constexpr uint32_t {} = {};{}\n", Text(constant, "name"), ConstantValue(constant), Comment(constant));
	}
	out += "\nnamespace clod_format_detail {\n"
		"\tconstexpr uint32_t Pack(int64_t value, uint32_t shift, uint32_t width, const char* what)\n\t{\n"
		"\t\tif (value < 0 || value >= (int64_t{ 1 } << width)) throw std::out_of_range(what);\n"
		"\t\treturn static_cast<uint32_t>(value) << shift;\n\t}\n}\n";
	for (const Json& record : schema.at("records")) {
		const std::string name = record.at("name");
		out += std::format("\n// {}\nstruct {}\n{{\n", Text(record, "doc"), name);
		uint32_t byte = 0;
		for (const Json& field : record.at("fields")) {
			const std::string array = field.contains("elements") ? std::format("[{}]", ElementsOf(field)) : "";
			out += std::format("\t{} {}{}{}; // [{}{}]{}\n", TypeOf(field.at("type")).cpp, Text(field, "name"), array, array.empty() ? CppDefault(field) : " = {}", byte / 4u,
				byte % 4u != 0u ? " high" : "", Text(field, "doc").empty() ? "" : " " + Text(field, "doc"));
			byte += BytesOf(field);
		}
		out += std::format("}};\nstatic_assert(sizeof({}) == {}u);\n", name, record.at("size").get<uint32_t>());
		byte = 0;
		for (const Json& field : record.at("fields")) {
			out += std::format("static_assert(offsetof({}, {}) == {}u);\n", name, Text(field, "name"), byte);
			byte += BytesOf(field);
		}
		for (const Json& field : record.at("fields")) {
			if (!field.contains("bits")) continue;
			for (const Json& part : field.at("bits")) {
				const std::string value = PartValue(part, "record." + Text(field, "name"));
				const bool biased = part.contains("bias");
				out += std::format("constexpr {} {}(const {}& record) {{ return {}; }}\n", biased ? "int32_t" : "uint32_t", Text(part, "get"), name,
					biased ? std::format("static_cast<int32_t>{} - {}", value, part.at("bias").get<int32_t>()) : Strip(value));
			}
			if (!field.contains("pack")) continue;
			std::string parameters, value;
			for (const Json& part : field.at("bits")) {
				const std::string partName = part.at("name");
				const int32_t bias = part.value("bias", 0);
				parameters += std::format("{}{} {}", parameters.empty() ? "" : ", ", bias ? "int32_t" : "uint32_t", partName);
				value += std::format("{}clod_format_detail::Pack({}, {}u, {}u, \"CLod page format: {}.{} does not fit in {} bits\")", value.empty() ? "" : " |\n\t\t",
					bias ? std::format("int64_t{{ {} }} + {}", partName, bias) : partName, part.at("shift").get<uint32_t>(), part.at("width").get<uint32_t>(), name, partName,
					part.at("width").get<uint32_t>());
			}
			out += std::format("// {}'s word; throws std::out_of_range when a part does not fit.\nconstexpr uint32_t {}({})\n{{\n\treturn {};\n}}\n", Text(field, "name"), Text(field, "pack"), parameters, value);
		}
	}
	out += "\n" + CppPlanner(schema, schema.at("partSections"), false);
	for (const Json& page : schema.at("pages")) out += "\n" + CppPlanner(schema, page, true);
	return out + "\n}\n";
}

std::string Hlsl(const Json& schema)
{
	std::string out = kBanner;
	out += "#ifndef CLOD_PAGE_LAYOUT_HLSLI\n#define CLOD_PAGE_LAYOUT_HLSLI\n\n";
	for (const Json& constant : schema.at("constants")) {
		out += std::format("static const uint {} = {};{}\n", Text(constant, "name"), ConstantValue(constant), Comment(constant));
	}
	for (const Json& record : schema.at("records")) {
		const std::string name = record.at("name");
		out += std::format("\n// {}\n", Text(record, "doc"));
		uint32_t byte = 0;
		for (const Json& field : record.at("fields")) {
			out += std::format("#define {}_{}_BYTE_OFFSET {}u\n", UpperSnake(name), UpperSnake(Capital(Text(field, "name"))), byte);
			byte += BytesOf(field);
		}
		if (record.contains("stride")) out += std::format("static const uint {} = {}u;\n", Text(record, "stride"), record.at("size").get<uint32_t>());
		out += std::format("struct {}\n{{\n", name);
		for (const Json& field : record.at("fields")) {
			out += std::format("    {} {}{};{}\n", TypeOf(field.at("type")).hlsl, Text(field, "name"), field.contains("elements") ? std::format("[{}]", ElementsOf(field)) : "", Comment(field));
		}
		out += "};\n";

		const uint32_t words = record.at("size").get<uint32_t>() / 4u;
		out += std::format("{0} {0}_Load(ByteAddressBuffer slab, uint address)\n{{\n", name);
		for (uint32_t row = 0; row * 4u < words; ++row) {
			const uint32_t n = std::min(4u, words - row * 4u);
			out += std::format("    const uint{0} d{1} = slab.Load{0}(address + {2}u);\n", n == 1u ? "" : std::to_string(n), row, row * 16u);
		}
		out += std::format("    {} record;\n", name);
		byte = 0;
		for (const Json& field : record.at("fields")) {
			const std::string type = field.at("type");
			const uint32_t bytes = TypeOf(type).bytes;
			for (uint32_t element = 0; element < ElementsOf(field); ++element, byte += bytes) {
				const uint32_t n = std::max(bytes / 4u, 1u), row = byte / 16u, rowWords = std::min(4u, words - row * 4u);
				std::string value = std::format("d{}", row);
				if (n != rowWords) value += "." + std::string("xyzw").substr(byte / 4u % 4u, n);
				if (type == "u16") value += byte % 4u != 0u ? " >> 16u" : " & 0xFFFFu";
				if (type == "i32") value = "asint(" + value + ")";
				if (type.starts_with("f")) value = "asfloat(" + value + ")";
				out += std::format("    record.{}{} = {};\n", Text(field, "name"), field.contains("elements") ? std::format("[{}]", element) : "", value);
			}
		}
		out += "    return record;\n}\n";
		for (const Json& field : record.at("fields")) {
			if (!field.contains("bits")) continue;
			for (const Json& part : field.at("bits")) {
				const std::string value = PartValue(part, "record." + Text(field, "name"));
				out += part.contains("bias")
					? std::format("int {}({} record) {{ return (int){} - {}; }}\n", Text(part, "get"), name, value, part.at("bias").get<int32_t>())
					: std::format("uint {}({} record) {{ return {}; }}\n", Text(part, "get"), name, Strip(value));
			}
		}
	}
	return out + "\n#endif // CLOD_PAGE_LAYOUT_HLSLI\n";
}

std::string ReadText(const std::filesystem::path& path)
{
	std::ifstream in(path, std::ios::binary);
	if (!in) return {};
	std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	std::erase(text, '\r'); // git may have converted the line ends
	return text;
}

}

int main(int argc, char** argv)
{
	try {
		if (argc < 2 || (argc > 2 && std::strcmp(argv[2], "--check") != 0)) Fail("usage: CLodFormatGen <module directory> [--check]");
		const std::filesystem::path root = argv[1];
		const bool check = argc > 2;
		const std::string text = ReadText(root / "format/clod_page.format.jsonc");
		if (text.empty()) Fail("no schema in " + root.string());
		const Json schema = Json::parse(text, nullptr, true, true);
		Validate(schema);
		const std::pair<const char*, std::string> outputs[] = {
			{ "include/ORGClusterLOD/clodPageFormat.h", Macros(schema, LayoutHash(schema)) },
			{ "include/ORGClusterLOD/Generated/CLodPageLayout.h", Cpp(schema) },
			{ "shaders/include/generated/clodPageLayout.hlsli", Hlsl(schema) },
		};
		int stale = 0;
		for (const auto& [file, content] : outputs) {
			const std::filesystem::path path = root / file;
			if (ReadText(path) == content) continue;
			++stale;
			std::printf("%s: %s\n", check ? "stale" : "written", file);
			if (check) continue;
			std::filesystem::create_directories(path.parent_path());
			std::ofstream(path, std::ios::binary | std::ios::trunc) << content;
			if (ReadText(path) != content) Fail("could not write " + path.string());
		}
		if (check && stale != 0) Fail("the schema changed: build the target CLodFormatRegenerate and commit its outputs");
		return 0;
	} catch (const std::exception& e) {
		std::fprintf(stderr, "CLodFormatGen: %s\n", e.what());
		return 1;
	}
}
