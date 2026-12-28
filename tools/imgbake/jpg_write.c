#include "jpg_write.h"

/* png_write.c has the implementation. */
#include "stb_image_write.h"

#include <stdio.h>

typedef struct JpgFile {
	FILE* file;
	bool failed;
} JpgFile;

static void write_bytes(void* context, void* data, int size) {
	JpgFile* out = context;
	out->failed = out->failed || fwrite(data, 1, (size_t)size, out->file) != (size_t)size;
}

bool write_jpg_rgb(const char* path, int width, int height, const uint8_t* rgb, int quality) {
	if (!path || !rgb || width <= 0 || height <= 0)
		return false;
	JpgFile out = { fopen(path, "wb"), false };
	if (!out.file)
		return false;
	const bool encoded = stbi_write_jpg_to_func(write_bytes, &out, width, height, 3, rgb, quality) != 0;
	const bool closed = fclose(out.file) == 0;
	if (encoded && closed && !out.failed)
		return true;
	remove(path); /* a full disk leaves a part of the picture */
	return false;
}
