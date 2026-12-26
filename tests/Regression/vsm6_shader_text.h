#pragma once
// Cuts declarations out of a shader file, for the vsm_*_gpu.cpp tests of round 6.
#include <stdexcept>
#include <string>

namespace vsm_review {

// The function or struct that starts with `head`, to the brace that closes it; a struct also gets its semicolon. Declarations
// without a body (head followed by ';' before any '{') are skipped.
inline std::string Block(const std::string& source, const std::string& head) {
	for (size_t begin = source.find(head); begin != std::string::npos; begin = source.find(head, begin + 1)) {
		size_t end = source.find('{', begin);
		if (end == std::string::npos) {
			break;
		}
		if (source.find(';', begin) < end) {
			continue;
		}
		for (int depth = 0; end < source.size(); ++end) {
			if (source[end] == '{') {
				++depth;
			} else if (source[end] == '}' && --depth == 0) {
				return source.substr(begin, end + 1 - begin) + (head.rfind("struct ", 0) == 0 ? ";\n" : "\n");
			}
		}
	}
	throw std::runtime_error("the shader has no \"" + head + "\"");
}

// The whole line that starts with `head`.
inline std::string Line(const std::string& source, const std::string& head) {
	const size_t begin = source.find(head);
	if (begin == std::string::npos) {
		throw std::runtime_error("the shader has no \"" + head + "\"");
	}
	const size_t end = source.find('\n', begin);
	return source.substr(begin, end == std::string::npos ? end : end + 1 - begin);
}

} // namespace vsm_review
