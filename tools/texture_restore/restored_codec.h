#ifndef AERON_RESTORED_CODEC_H
#define AERON_RESTORED_CODEC_H

/*
 * This codec stores the colors that texture_restore.h gives to an 8-bit
 * texture, in about 1.1 bits per texel. It predicts each restored color from
 * the 8-bit texture, and only stores the errors of the prediction. So the
 * decoder needs the same 8-bit texture.
 *
 * The codec loses some precision. Smooth areas stay almost exact, because
 * banding shows there. In busy areas a color can be up to 3 levels off.
 *
 * The codec only uses integers, so every computer decodes the same colors.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Raise this number when a change makes the decoder give other colors for the
 * same data. */
#define RESTORED_CODEC_VERSION 1

/* Encodes the restored colors of a texture. `decoded` is the 8-bit texture, and
 * `restored` is what aeron_texture_restore_run made from it. Both are RGBA8,
 * and alpha is ignored. Changes `restored` to the colors that the decoder will
 * give. Returns the data, which the caller frees, or NULL when out of memory. */
uint8_t* aeron_restored_encode(const uint8_t* decoded, uint8_t* restored, uint32_t width, uint32_t height,
							   size_t* size);

/* Decodes the colors into `restored`, and copies the alpha of `decoded`.
 * Returns false when out of memory. When the data is damaged or belongs to
 * another texture, it returns true and gives wrong colors, so the caller needs
 * a checksum. */
bool aeron_restored_decode(const uint8_t* decoded, uint8_t* restored, uint32_t width, uint32_t height,
						   const uint8_t* data, size_t size);

#ifdef __cplusplus
}
#endif

#endif
