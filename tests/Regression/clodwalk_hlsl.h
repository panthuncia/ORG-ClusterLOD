#pragma once
// As much of HLSL as the culling walk needs, in C++ (clodwalk_hlsl_to_cpp.cpp). A wave has one lane. Reads and writes past a resource's
// end are counted instead of being dropped.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#define row_major
#define globallycoherent
#define groupshared static

using uint = uint32_t;

struct float2 { float x = 0, y = 0; };
struct float3 {
	float x = 0, y = 0, z = 0;
	float3() = default;
	float3(float a, float b, float c) : x(a), y(b), z(c) {}
};
struct float4 {
	float x = 0, y = 0, z = 0, w = 0;
	float4() = default;
	float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
	float4(float3 v, float d) : x(v.x), y(v.y), z(v.z), w(d) {}
	float3 Xyz() const { return { x, y, z }; }
	float operator[](uint i) const { return i == 0u ? x : i == 1u ? y : i == 2u ? z : w; }
};
struct uint2 {
	uint x = 0, y = 0;
	uint2() = default;
	uint2(uint a, uint b) : x(a), y(b) {}
};
struct uint3 {
	uint x = 0, y = 0, z = 0;
	uint3() = default;
	uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {}
	uint2 Xy() const { return { x, y }; }
	uint2 Yz() const { return { y, z }; }
};
struct uint4 {
	uint x = 0, y = 0, z = 0, w = 0;
	uint4() = default;
	uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
	uint2 Yz() const { return { y, z }; }
	uint2 Zw() const { return { z, w }; }
};
struct float4x4 {
	float4 rows[4];
	float4& operator[](uint i) { return rows[i]; }
	const float4& operator[](uint i) const { return rows[i]; }
};
using matrix = float4x4;

inline float3 operator-(float3 a, float3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline float length(float3 v) { return std::sqrt(dot(v, v)); }
inline float4 mul(float4 v, const float4x4& m)
{
	float4 r;
	const float in[4] = { v.x, v.y, v.z, v.w };
	for (uint i = 0; i < 4u; ++i) {
		r.x += in[i] * m[i].x;
		r.y += in[i] * m[i].y;
		r.z += in[i] * m[i].z;
		r.w += in[i] * m[i].w;
	}
	return r;
}
struct bool3 { bool x, y, z; };
inline bool any(bool3 v) { return v.x || v.y || v.z; }
using std::isinf;
using std::isnan;
inline bool3 isnan(float3 v) { return { std::isnan(v.x), std::isnan(v.y), std::isnan(v.z) }; }
inline bool3 isinf(float3 v) { return { std::isinf(v.x), std::isinf(v.y), std::isinf(v.z) }; }
using std::abs;
using std::floor;
using std::log2;
template <class A, class B> auto min(A a, B b) { using T = std::common_type_t<A, B>; return T(b) < T(a) ? T(b) : T(a); }
template <class A, class B> auto max(A a, B b) { using T = std::common_type_t<A, B>; return T(a) < T(b) ? T(b) : T(a); }
inline float clamp(float v, float low, float high) { return min(max(v, low), high); }
inline float asfloat(uint v) { return std::bit_cast<float>(v); }
inline float3 asfloat(uint3 v) { return { asfloat(v.x), asfloat(v.y), asfloat(v.z) }; }
inline float4 asfloat(uint4 v) { return { asfloat(v.x), asfloat(v.y), asfloat(v.z), asfloat(v.w) }; }
inline float2 asfloat(uint2 v) { return { asfloat(v.x), asfloat(v.y) }; }
inline uint asuint(float v) { return std::bit_cast<uint>(v); }
inline int32_t asint(uint v) { return static_cast<int32_t>(v); }
inline uint countbits(uint v) { return static_cast<uint>(std::popcount(v)); }
inline uint NonUniformResourceIndex(uint v) { return v; }
inline void GroupMemoryBarrierWithGroupSync() {}

// ---- A wave of one lane.
inline uint4 WaveActiveBallot(bool v) { return { v ? 1u : 0u, 0u, 0u, 0u }; }
inline bool WaveIsFirstLane() { return true; }
inline uint WaveGetLaneIndex() { return 0u; }
inline uint WaveFirstLaneFromMask(uint4) { return 0u; }
inline uint GetLaneRankInGroup(uint4, uint) { return 0u; }
inline uint CountBits128(uint4 v) { return countbits(v.x) + countbits(v.y) + countbits(v.z) + countbits(v.w); }
template <class T> T WaveReadLaneAt(T v, uint) { return v; }
template <class T> T WaveReadLaneFirst(T v) { return v; }
template <class T> T WaveActiveSum(T v) { return v; }
template <class T> T WavePrefixSum(T) { return T{}; }

// ---- Resources: words in memory that is the test's.
struct HlslResource {
	std::vector<uint>* words = nullptr;
	static inline uint outOfBounds = 0;
	static inline uint nothing[256] = {};
	uint* At(size_t word, size_t count) const
	{
		if (words == nullptr || word + count > words->size()) {
			++outOfBounds;
			std::fill(std::begin(nothing), std::end(nothing), 0u);
			return nothing;
		}
		return words->data() + word;
	}
};
template <class T> struct RWStructuredBuffer : HlslResource {
	static_assert(sizeof(T) <= sizeof(HlslResource::nothing) && sizeof(T) % 4u == 0u);
	T& operator[](uint i) const { return *reinterpret_cast<T*>(At(size_t{ i } * (sizeof(T) / 4u), sizeof(T) / 4u)); }
	T Load(uint i) const { return (*this)[i]; }
	void GetDimensions(uint& count, uint& stride) const
	{
		stride = sizeof(T);
		count = words == nullptr ? 0u : static_cast<uint>(words->size() * 4u / sizeof(T));
	}
};
template <class T> struct StructuredBuffer : RWStructuredBuffer<T> {};
template <class T> struct ConstantBuffer : T {};
struct ByteAddressBuffer : HlslResource {
	template <class T> T Get(uint offset) const
	{
		T v;
		std::memcpy(&v, At(offset / 4u, sizeof(T) / 4u), sizeof(T));
		return v;
	}
	template <class T> void Put(uint offset, T v) const { std::memcpy(At(offset / 4u, sizeof(T) / 4u), &v, sizeof(T)); }
	uint Load(uint o) const { return Get<uint>(o); }
	uint2 Load2(uint o) const { return Get<uint2>(o); }
	uint3 Load3(uint o) const { return Get<uint3>(o); }
	uint4 Load4(uint o) const { return Get<uint4>(o); }
};
struct RWByteAddressBuffer : ByteAddressBuffer {
	void Store(uint o, uint v) const { Put(o, v); }
	void Store2(uint o, uint2 v) const { Put(o, v); }
	void Store3(uint o, uint3 v) const { Put(o, v); }
	void Store4(uint o, uint4 v) const { Put(o, v); }
	void InterlockedAdd(uint o, uint v, uint& old) const
	{
		old = Load(o);
		Store(o, old + v);
	}
	void InterlockedOr(uint o, uint v, uint& old) const
	{
		old = Load(o);
		Store(o, old | v);
	}
	void InterlockedCompareExchange64(uint o, uint64_t compare, uint64_t v, uint64_t& old) const
	{
		old = Get<uint64_t>(o);
		if (old == compare) Put(o, v);
	}
	void InterlockedCompareExchange(uint o, uint compare, uint v, uint& old) const
	{
		old = Load(o);
		if (old == compare) Store(o, v);
	}
};
inline void InterlockedAdd(uint& at, uint v) { at += v; }
inline void InterlockedAdd(uint& at, uint v, uint& old)
{
	old = at;
	at += v;
}
inline void InterlockedOr(uint& at, uint v) { at |= v; }
inline void InterlockedMax(uint& at, uint v) { at = at < v ? v : at; }
inline void InterlockedOr(uint& at, uint v, uint& old)
{
	old = at;
	at |= v;
}

struct HlslHeapEntry {
	std::vector<uint>* words;
	template <class T> operator RWStructuredBuffer<T>() const { return { { words } }; }
	template <class T> operator StructuredBuffer<T>() const
	{
		StructuredBuffer<T> buffer;
		buffer.words = words;
		return buffer;
	}
	template <class T> operator ConstantBuffer<T>() const
	{
		ConstantBuffer<T> constants;
		static_cast<T&>(constants) = RWStructuredBuffer<T>{ { words } }[0];
		return constants;
	}
	operator ByteAddressBuffer() const { return { { words } }; }
	operator RWByteAddressBuffer() const { return { { { words } } }; }
};
