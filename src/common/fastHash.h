#ifndef EMULATOR_SRC_COMMON_FASTHASH_H_
#define EMULATOR_SRC_COMMON_FASTHASH_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace Common {

inline constexpr uint64_t kFastHashMul     = 0x9e3779b97f4a7c15ull;
inline constexpr size_t   kKeepScratchBytes = 256u * 1024u;

[[nodiscard]] inline constexpr uint64_t FastHash64Mix(uint64_t h, uint64_t x) noexcept {
	h = (h ^ x ^ (x >> 32u)) * kFastHashMul;
	return h ^ (h >> 29u);
}

[[nodiscard]] inline constexpr uint64_t FastHash64(uint64_t a) noexcept {
	return FastHash64Mix(0ull, a);
}

[[nodiscard]] inline constexpr uint64_t FastHash64(uint64_t a, uint64_t b) noexcept {
	return FastHash64Mix(FastHash64Mix(0ull, a), b);
}

[[nodiscard]] inline uint64_t FastHashBytes(const void* data, size_t len) noexcept {
	const auto* bytes = static_cast<const uint8_t*>(data);
	uint64_t    h     = len * kFastHashMul;
	size_t      i     = 0;
	while (i + 8u <= len) {
		uint64_t word = 0;
		std::memcpy(&word, bytes + i, sizeof(word));
		h = FastHash64Mix(h, word);
		i += 8u;
	}
	if (i < len) {
		uint64_t tail = 0;
		std::memcpy(&tail, bytes + i, len - i);
		h = FastHash64Mix(h, tail);
	}
	return h;
}

template <typename T>
struct FastHash {
	[[nodiscard]] size_t operator()(const T& value) const noexcept {
		if constexpr (std::is_integral_v<T> || std::is_enum_v<T>) {
			return static_cast<size_t>(FastHash64(static_cast<uint64_t>(value)));
		} else {
			return static_cast<size_t>(FastHashBytes(&value, sizeof(T)));
		}
	}
};

// Clears a reusable scratch container while capping retained heap capacity to `max_bytes`
// so rare spikes do not permanently pin large allocations.
template <typename Container>
inline void ReuseContainer(Container& c, size_t max_bytes = kKeepScratchBytes) {
	c.clear();
	if (c.capacity() * sizeof(typename Container::value_type) > max_bytes) {
		Container empty {};
		c.swap(empty);
	}
}

} // namespace Common

#endif // EMULATOR_SRC_COMMON_FASTHASH_H_
