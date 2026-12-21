#ifndef AERON_XWAU_CLOUDS_H
#define AERON_XWAU_CLOUDS_H

/*
 * Converts the [Clouds] section of XWAU's missions (the volumetric clouds of
 * the ddraw wrapper) into the `fog` block of a mission region, in OpenXWA's
 * environment manifest.
 *
 * The section is read from <mission>.ini with the C++ hook rules
 * (xwau_config.h), as Clouds.cpp reads it. Region<N><Key> is the value for
 * region N, and AllRegions<Key> is the default for every region.
 *
 * The two renderers draw clouds differently. The conversion keeps the amount
 * of cloud, its size, its place and its colour:
 *   - XWAU's opacities are for 100 m of cloud. OpenXWA's `opacity` is for a
 *     cloud `size` metres thick, and its `visibility` is the distance where 5%
 *     of the light is left. The `opacity` is 0.98 at most. This limit was
 *     chosen by eye and doesn't come from XWAU: closer to 1, OpenXWA's clouds
 *     have much more contrast than XWAU's.
 *   - XWAU's clouds get thinner toward their edges, over a width set by
 *     Softness. OpenXWA's edges are narrower, and go in the middle of XWAU's.
 *     So `coverage` is lower than XWAU's Coverage.
 *   - XWAU multiplies the clouds' Color by the light of the region's suns.
 *     OpenXWA's clouds have the fog's colour and brightness, whatever the
 *     light. So the fog gets Color multiplied by the region's light, by
 *     LightStrength and by a fixed brightness.
 *   - OpenXWA's clouds change shape and rise by default, and XWAU's don't. The
 *     importer keeps OpenXWA's defaults, so it doesn't write `turbulence` or
 *     `rise`.
 *
 * The import doesn't convert these keys, and counts them as unsupported:
 * AmbientStrength, ForwardScattering, Emitters, EmitterStrength, DetailSize,
 * Evolve, EvolveSpeed and EvolveSize. The quality keys, such as Steps, are
 * ignored.
 */

#include "aeron/scene/environment.h"
#include "util.h"
#include "xwau_config.h"

/* Reads the clouds of region `region` from the lines of [Clouds]. `light` is
 * the region's light (XwauTie_RegionLight). `out` is disabled when the region
 * has no clouds. The values that XwauClouds_Write doesn't write are 0. */
void XwauClouds_Read(const XwauLines* lines, int region, const float light[3], AeronEnvironmentFog* out);

/* Counts the keys of [Clouds] that region `region` uses and that the import
 * doesn't convert. Call it for a region with clouds. */
void XwauClouds_ReportKeys(const XwauLines* lines, int region);

/* Appends the `fog` block of an enabled `fog` to `f`, for a mission region of
 * the manifest. */
void XwauClouds_Write(const AeronEnvironmentFog* fog, TextBuffer* f);

#endif /* AERON_XWAU_CLOUDS_H */
