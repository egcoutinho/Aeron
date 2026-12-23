#ifndef AERON_ASSET_DECODE_INTERNAL_H
#define AERON_ASSET_DECODE_INTERNAL_H

#include "aeron/asset/decode_types.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AERON_DECODE_MAX_ENTRY_SIZE (64u * 1024u * 1024u)

static inline bool decode_error(AeronDecodeError* error, int code, const char* format, ...) {
	if (error) {
		error->code = code;
		va_list args;
		va_start(args, format);
		vsnprintf(error->message, sizeof error->message, format, args);
		va_end(args);
	}
	return false;
}
#endif
