/*
 * jpg_write — JPEG writer.
 *
 * Wraps stb_image_write. JPEG has no colour profile here: the values are
 * stored as given, as ldr_read returns them.
 */
#ifndef IMGBAKE_JPG_WRITE_H
#define IMGBAKE_JPG_WRITE_H

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#endif

#include <stdint.h>

/* Writes an image of 3 bytes per pixel, top row first. `quality` goes from
 * 1 to 100; above 90, the colour keeps its whole resolution. Returns false
 * when the file can't be written. */
bool write_jpg_rgb(const char* path, int width, int height, const uint8_t* rgb, int quality);

#ifdef __cplusplus
}
#endif

#endif
