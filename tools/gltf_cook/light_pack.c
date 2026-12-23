#include "light_pack.h"
#include "aeron/byte_order.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define XXH_INLINE_ALL
#include "xxhash.h"

#define PART_ENTRY_SIZE 16u

static size_t padded(size_t size) { return (size + 3u) & ~(size_t)3u; }

/* Returns whether a pack can have these flags and part ids. */
static bool valid_parts(uint32_t flags, const LightPackPart* parts, uint32_t part_count) {
	if ((flags & ~LIGHT_PACK_NO_LIGHT) || part_count > LIGHT_PACK_MAX_PARTS ||
		((flags & LIGHT_PACK_NO_LIGHT) && part_count))
		return false;
	for (uint32_t i = 0; i < part_count; ++i)
		for (uint32_t j = 0; j < i; ++j)
			if (parts[i].id == parts[j].id)
				return false;
	return true;
}

bool light_pack_write(const uint64_t key[2], uint32_t flags, const LightPackPart* parts, uint32_t part_count,
					  uint8_t** out, size_t* out_size) {
	*out = NULL;
	*out_size = 0;
	if (!valid_parts(flags, parts, part_count))
		return false;
	size_t size = LIGHT_PACK_HEADER_SIZE + (size_t)part_count * PART_ENTRY_SIZE;
	for (uint32_t i = 0; i < part_count; ++i)
		size += padded(parts[i].size);
	/* calloc sets the reserved fields and the padding to zero. */
	uint8_t* bytes = calloc(1, size);
	if (!bytes)
		return false;
	uint8_t* entry = bytes + LIGHT_PACK_HEADER_SIZE;
	uint8_t* data = entry + (size_t)part_count * PART_ENTRY_SIZE;
	for (uint32_t i = 0; i < part_count; ++i, entry += PART_ENTRY_SIZE) {
		Aeron_WriteU32Le(entry, parts[i].id);
		Aeron_WriteU64Le(entry + 8, parts[i].size);
		if (parts[i].size)
			memcpy(data, parts[i].bytes, parts[i].size);
		data += padded(parts[i].size);
	}
	const XXH128_hash_t checksum =
		XXH3_128bits(bytes + LIGHT_PACK_HEADER_SIZE, size - LIGHT_PACK_HEADER_SIZE);
	memcpy(bytes, LIGHT_PACK_MAGIC, 4);
	Aeron_WriteU32Le(bytes + 4, LIGHT_PACK_VERSION);
	Aeron_WriteU32Le(bytes + 8, flags);
	Aeron_WriteU32Le(bytes + 12, part_count);
	Aeron_WriteU64Le(bytes + 16, key[0]);
	Aeron_WriteU64Le(bytes + 24, key[1]);
	Aeron_WriteU64Le(bytes + 32, checksum.low64);
	Aeron_WriteU64Le(bytes + 40, checksum.high64);
	*out = bytes;
	*out_size = size;
	return true;
}

bool light_pack_read(const uint8_t* bytes, size_t size, const uint64_t* key, LightPack* pack, char* error,
					 size_t error_size) {
	memset(pack, 0, sizeof *pack);
	if (size < LIGHT_PACK_HEADER_SIZE || memcmp(bytes, LIGHT_PACK_MAGIC, 4) != 0) {
		snprintf(error, error_size, "the file isn't a light pack");
		return false;
	}
	if (Aeron_ReadU32Le(bytes + 4) != LIGHT_PACK_VERSION) {
		snprintf(error, error_size, "the pack has version %u, and this program reads version %u",
				 Aeron_ReadU32Le(bytes + 4), LIGHT_PACK_VERSION);
		return false;
	}
	pack->flags = Aeron_ReadU32Le(bytes + 8);
	pack->part_count = Aeron_ReadU32Le(bytes + 12);
	pack->key[0] = Aeron_ReadU64Le(bytes + 16);
	pack->key[1] = Aeron_ReadU64Le(bytes + 24);
	if (key && (pack->key[0] != key[0] || pack->key[1] != key[1])) {
		snprintf(error, error_size, "the pack has the key %016llx%016llx, not %016llx%016llx",
				 (unsigned long long)pack->key[1], (unsigned long long)pack->key[0],
				 (unsigned long long)key[1], (unsigned long long)key[0]);
		return false;
	}
	/* The checksum comes before the part table is used, so a damaged file
	 * gets this message whatever was damaged in it. */
	const XXH128_hash_t checksum =
		XXH3_128bits(bytes + LIGHT_PACK_HEADER_SIZE, size - LIGHT_PACK_HEADER_SIZE);
	if (Aeron_ReadU64Le(bytes + 32) != checksum.low64 || Aeron_ReadU64Le(bytes + 40) != checksum.high64) {
		snprintf(error, error_size, "the pack is damaged: its checksum doesn't match its bytes");
		return false;
	}
	const size_t table = (size_t)pack->part_count * PART_ENTRY_SIZE;
	if (pack->part_count > LIGHT_PACK_MAX_PARTS || size - LIGHT_PACK_HEADER_SIZE < table) {
		snprintf(error, error_size, "the pack's part table doesn't fit in the file");
		return false;
	}
	const uint8_t* entry = bytes + LIGHT_PACK_HEADER_SIZE;
	size_t offset = LIGHT_PACK_HEADER_SIZE + table;
	for (uint32_t i = 0; i < pack->part_count; ++i, entry += PART_ENTRY_SIZE) {
		const uint64_t part_size = Aeron_ReadU64Le(entry + 8);
		/* The first test keeps padded() from overflowing. */
		if (part_size > size || padded((size_t)part_size) > size - offset) {
			snprintf(error, error_size, "the pack's part %u doesn't fit in the file", i);
			return false;
		}
		pack->parts[i] = (LightPackPart) { Aeron_ReadU32Le(entry), bytes + offset, (size_t)part_size };
		offset += padded((size_t)part_size);
	}
	if (offset != size) {
		snprintf(error, error_size, "the pack has %zu bytes after its last part", size - offset);
		return false;
	}
	if (!valid_parts(pack->flags, pack->parts, pack->part_count)) {
		snprintf(error, error_size, "the pack's flags and parts don't go together");
		return false;
	}
	return true;
}

const LightPackPart* light_pack_find(const LightPack* pack, uint32_t id) {
	for (uint32_t i = 0; i < pack->part_count; ++i)
		if (pack->parts[i].id == id)
			return &pack->parts[i];
	return NULL;
}
