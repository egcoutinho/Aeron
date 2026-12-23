#ifndef AERON_BYTE_ORDER_H
#define AERON_BYTE_ORDER_H

/* Reads and writes little-endian values. The address doesn't have to be
 * aligned, and the result is the same on every computer. */

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint16_t Aeron_ReadU16Le(const void* data) {
	const unsigned char* p = (const unsigned char*)data;
	return (uint16_t)(p[0] | (uint32_t)p[1] << 8);
}

static inline uint32_t Aeron_ReadU32Le(const void* data) {
	const unsigned char* p = (const unsigned char*)data;
	return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static inline uint64_t Aeron_ReadU64Le(const void* data) {
	const unsigned char* p = (const unsigned char*)data;
	return (uint64_t)Aeron_ReadU32Le(p) | (uint64_t)Aeron_ReadU32Le(p + 4) << 32;
}

static inline int16_t Aeron_ReadI16Le(const void* data) { return (int16_t)Aeron_ReadU16Le(data); }

static inline int32_t Aeron_ReadI32Le(const void* data) { return (int32_t)Aeron_ReadU32Le(data); }

static inline float Aeron_ReadF32Le(const void* data) {
	const uint32_t bits = Aeron_ReadU32Le(data);
	float value;
	memcpy(&value, &bits, sizeof value);
	return value;
}

static inline void Aeron_WriteU16Le(void* data, uint16_t value) {
	unsigned char* p = (unsigned char*)data;
	p[0] = (unsigned char)value;
	p[1] = (unsigned char)(value >> 8);
}

static inline void Aeron_WriteU32Le(void* data, uint32_t value) {
	unsigned char* p = (unsigned char*)data;
	p[0] = (unsigned char)value;
	p[1] = (unsigned char)(value >> 8);
	p[2] = (unsigned char)(value >> 16);
	p[3] = (unsigned char)(value >> 24);
}

static inline void Aeron_WriteU64Le(void* data, uint64_t value) {
	unsigned char* p = (unsigned char*)data;
	Aeron_WriteU32Le(p, (uint32_t)value);
	Aeron_WriteU32Le(p + 4, (uint32_t)(value >> 32));
}

static inline void Aeron_WriteF32Le(void* data, float value) {
	uint32_t bits;
	memcpy(&bits, &value, sizeof bits);
	Aeron_WriteU32Le(data, bits);
}

#ifdef __cplusplus
}
#endif

#endif
