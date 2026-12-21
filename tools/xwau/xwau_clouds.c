#include "xwau_clouds.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* Radiance in W/m^2/sr of a white cloud in a white light of intensity 1, with a
 * LightStrength of 1. This is the brightness that the game gives to a fog with
 * a colour and no `intensity`. */
#define CLOUD_RADIANCE AERON_ENV_FOG_DEFAULT_INTENSITY
/* XWAU's default DynamicLightStrength, which gives the default `lights`. */
#define CLOUD_DYNAMIC_LIGHT_STRENGTH 10.0f
/* XWAU's opacities are for this many metres of cloud. */
#define CLOUD_OPACITY_METERS 100.0f
/* The most that a cloud `size` metres thick hides. This was chosen by eye and
 * doesn't come from XWAU. Closer to 1, OpenXWA's clouds have much more contrast
 * than XWAU's. */
#define CLOUD_MAX_OPACITY 0.98f

/* The keys of one region, with the defaults and the limits of Clouds.cpp. */
typedef struct CloudKeys {
	bool enabled;
	float color[3];
	float light_strength, dynamic_light_strength;
	float size, opacity, min_opacity, coverage, softness, detail, range;
	float drift[3];
	bool layer; /* FadeStart or FadeEnd is set */
	float fade_axis[3], fade_start, fade_end;
	float upper_coverage;
	float upper_opacity; /* below 0: the same as `opacity` */
	float upper_min_opacity;
} CloudKeys;

/* Returns `v` between `low` and `high`, and `low` when `v` isn't a number. */
static float clamp(float v, float low, float high) { return !(v > low) ? low : v < high ? v : high; }

static void cloud_text(const XwauLines* lines, int region, const char* key, char* out, size_t cap) {
	char name[64];
	if (region < 0)
		snprintf(name, sizeof name, "AllRegions%s", key);
	else
		snprintf(name, sizeof name, "Region%d%s", region, key);
	XwauLines_Value(lines, name, XWAU_RULES_CPP, out, cap);
}

/* Reads a number as GetFileKeyValueFloat does. */
static float cloud_float(const XwauLines* lines, int region, const char* key, float fallback) {
	char value[128];
	float f;
	cloud_text(lines, region, key, value, sizeof value);
	return value[0] && Xwau_Stof(value, &f) ? f : fallback;
}

/* Reads three numbers, or one number for all three, as GetVec3 does. `out`
 * doesn't change when the value has two numbers or none. */
static void cloud_vec3(const XwauLines* lines, int region, const char* key, float out[3]) {
	char value[128];
	float v[3];
	cloud_text(lines, region, key, value, sizeof value);
	const int count = sscanf(value, "%f , %f , %f", &v[0], &v[1], &v[2]);
	if (count != 1 && count != 3)
		return;
	for (int i = 0; i < 3; ++i)
		out[i] = v[count == 3 ? i : 0];
}

/* Reads the keys of region `region`, or the AllRegions keys when it is -1.
 * `keys` holds the defaults. */
static void read_keys(const XwauLines* lines, int region, CloudKeys* keys) {
	char start[128], end[128];
	keys->enabled = cloud_float(lines, region, "Enabled", keys->enabled ? 1.0f : 0.0f) != 0.0f;
	cloud_vec3(lines, region, "Color", keys->color);
	keys->light_strength = clamp(cloud_float(lines, region, "LightStrength", keys->light_strength), 0.0f,
								 AERON_ENV_MAX_RADIANCE);
	keys->dynamic_light_strength = clamp(
		cloud_float(lines, region, "DynamicLightStrength", keys->dynamic_light_strength), 0.0f, INFINITY);
	keys->size = clamp(cloud_float(lines, region, "Size", keys->size), 1.0f, INFINITY);
	keys->opacity = clamp(cloud_float(lines, region, "Opacity", keys->opacity), 0.0f, 0.9999f);
	keys->min_opacity = clamp(cloud_float(lines, region, "MinOpacity", keys->min_opacity), 0.0f, 0.9999f);
	keys->coverage = clamp(cloud_float(lines, region, "Coverage", keys->coverage), 0.0f, 1.0f);
	keys->softness = clamp(cloud_float(lines, region, "Softness", keys->softness), 0.0f, 1.0f);
	keys->detail = clamp(cloud_float(lines, region, "Detail", keys->detail), 0.0f, 1.0f);
	keys->range = clamp(cloud_float(lines, region, "Range", keys->range), 10.0f, INFINITY);
	cloud_vec3(lines, region, "Drift", keys->drift);

	cloud_text(lines, region, "FadeStart", start, sizeof start);
	cloud_text(lines, region, "FadeEnd", end, sizeof end);
	keys->layer |= start[0] || end[0];
	keys->fade_start = cloud_float(lines, region, "FadeStart", keys->fade_start);
	keys->fade_end = cloud_float(lines, region, "FadeEnd", keys->fade_end);
	cloud_vec3(lines, region, "FadeAxis", keys->fade_axis);
	keys->upper_coverage =
		clamp(cloud_float(lines, region, "UpperCoverage", keys->upper_coverage), 0.0f, 1.0f);
	keys->upper_opacity = fminf(cloud_float(lines, region, "UpperOpacity", keys->upper_opacity), 0.9999f);
	keys->upper_min_opacity =
		clamp(cloud_float(lines, region, "UpperMinOpacity", keys->upper_min_opacity), 0.0f, 0.9999f);
}

/* ===== Conversion ======================================================== */

static float srgb_to_linear(float c) {
	return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
}

/* The distance where 5% of the light is left, in a fog that hides
 * `min_opacity` of the light over CLOUD_OPACITY_METERS. `min_opacity` is
 * above 0. */
static float fog_visibility(float min_opacity) {
	return clamp(CLOUD_OPACITY_METERS * logf(20.0f) / -log1pf(-min_opacity), AERON_ENV_FOG_MIN_VISIBILITY,
				 AERON_ENV_FOG_MAX_VISIBILITY);
}

/* How much a cloud `size` metres thick hides, when CLOUD_OPACITY_METERS of it
 * hides `opacity`. */
static float cloud_opacity(float opacity, float size) {
	return clamp(1.0f - powf(1.0f - opacity, size / CLOUD_OPACITY_METERS), 0.0f, CLOUD_MAX_OPACITY);
}

/* The coverage of OpenXWA's clouds. XWAU's density rises from 0 to 1 over the
 * outer `softness` of the clouds. OpenXWA's edges are narrower, so they go in
 * the middle of XWAU's. */
static float cloud_coverage(float coverage, float softness) {
	return coverage - 0.5f * fminf(softness, coverage);
}

void XwauClouds_Read(const XwauLines* lines, int region, const float light[3], AeronEnvironmentFog* out) {
	/* The defaults of Clouds.cpp. */
	CloudKeys keys = {
		.color = { 1.0f, 1.0f, 1.0f },
		.light_strength = 1.0f,
		.dynamic_light_strength = CLOUD_DYNAMIC_LIGHT_STRENGTH,
		.size = 400.0f,
		.opacity = 0.6f,
		.coverage = 0.35f,
		.softness = 0.15f,
		.detail = 0.5f,
		.range = 3000.0f,
		.fade_axis = { 0.0f, 0.0f, 1.0f },
		.upper_opacity = -1.0f,
	};
	memset(out, 0, sizeof *out);
	read_keys(lines, -1, &keys);
	read_keys(lines, region, &keys);
	if (!keys.enabled)
		return;
	out->enabled = true;
	out->visibility_m =
		keys.min_opacity > 0.0f ? fog_visibility(keys.min_opacity) : AERON_ENV_FOG_MAX_VISIBILITY;
	out->lights =
		clamp(keys.dynamic_light_strength / CLOUD_DYNAMIC_LIGHT_STRENGTH, 0.0f, AERON_ENV_FOG_MAX_LIGHTS);

	float radiance[3], brightest = 0.0f;
	for (int c = 0; c < 3; ++c) {
		radiance[c] = srgb_to_linear(clamp(keys.color[c], 0.0f, 100.0f)) * light[c] * keys.light_strength *
					  CLOUD_RADIANCE;
		brightest = fmaxf(brightest, radiance[c]);
	}
	for (int c = 0; c < 3; ++c)
		out->color_linear[c] = brightest > 0.0f ? radiance[c] / brightest : 0.0f;
	out->intensity = fminf(brightest, AERON_ENV_MAX_RADIANCE);

	AeronEnvironmentFogClouds* clouds = &out->clouds;
	clouds->size_m = clamp(keys.size, AERON_ENV_FOG_MIN_CLOUD_SIZE, AERON_ENV_FOG_MAX_CLOUD_SIZE);
	clouds->opacity = cloud_opacity(keys.opacity, clouds->size_m);
	clouds->coverage = cloud_coverage(keys.coverage, keys.softness);
	/* With more detail than this, OpenXWA's clouds would cover more space than
	 * `coverage` says. */
	clouds->detail = fminf(keys.detail, 2.0f * fminf(clouds->coverage, 1.0f - clouds->coverage));
	clouds->range_m = clamp(keys.range, AERON_ENV_FOG_MIN_CLOUD_RANGE, AERON_ENV_FOG_MAX_CLOUD_RANGE);
	for (int axis = 0; axis < 3; ++axis)
		clouds->drift_mps[axis] = clamp(keys.drift[axis], -AERON_ENV_FOG_MAX_DRIFT, AERON_ENV_FOG_MAX_DRIFT);

	AeronEnvironmentFogLayer* layer = &out->layer;
	if (keys.layer) {
		layer->side = keys.fade_end < keys.fade_start ? AERON_ENV_FOG_LAYER_BELOW : AERON_ENV_FOG_LAYER_ABOVE;
		layer->altitude_m =
			fmax(-AERON_ENV_FOG_MAX_ALTITUDE, fmin(keys.fade_start, AERON_ENV_FOG_MAX_ALTITUDE));
		layer->fade_m =
			clamp(fabsf(keys.fade_end - keys.fade_start), AERON_ENV_FOG_MIN_FADE, AERON_ENV_FOG_MAX_FADE);
		/* XWAU uses +Z when the axis has no length. */
		const float* axis = keys.fade_axis;
		const bool has_length =
			(double)axis[0] * axis[0] + (double)axis[1] * axis[1] + (double)axis[2] * axis[2] > 1e-12;
		for (int i = 0; i < 3; ++i)
			layer->up[i] = has_length ? axis[i] : i == 2 ? 1.0f : 0.0f;
		layer->visibility_m = keys.upper_min_opacity > 0.0f ? fog_visibility(keys.upper_min_opacity) : 0.0f;
		layer->clouds_coverage = cloud_coverage(keys.upper_coverage, keys.softness);
		layer->clouds_opacity =
			keys.upper_opacity < 0.0f ? clouds->opacity : cloud_opacity(keys.upper_opacity, clouds->size_m);
	}
	/* Without this, a fog without clouds would cost as much to draw as one
	 * with clouds. */
	clouds->enabled = (clouds->coverage > 0.0f && clouds->opacity > 0.0f) ||
					  (layer->clouds_coverage > 0.0f && layer->clouds_opacity > 0.0f);
}

void XwauClouds_ReportKeys(const XwauLines* lines, int region) {
	static const char* const kKeys[] = {
		"AmbientStrength", "ForwardScattering", "Emitters",   "EmitterStrength", "DetailSize",
		"Evolve",          "EvolveSpeed",       "EvolveSize",
	};
	for (size_t k = 0; k < sizeof kKeys / sizeof kKeys[0]; ++k) {
		char value[128];
		cloud_text(lines, region, kKeys[k], value, sizeof value);
		const bool own = value[0] != '\0';
		if (!own)
			cloud_text(lines, -1, kKeys[k], value, sizeof value);
		if (value[0])
			ReportUnsupported("the [Clouds] key %s%s", own ? "Region<N>" : "AllRegions", kKeys[k]);
	}
}

/* ===== Writing =========================================================== */

/* Writes `v` with 7 digits. %g alone would write 1e+06 for the largest
 * visibility. */
#define NUMBER "%.7g"

static void write_vec3(TextBuffer* f, const char* key, const float v[3]) {
	TextAppend(f, "%s: [" NUMBER ", " NUMBER ", " NUMBER "]\n", key, (double)v[0], (double)v[1],
			   (double)v[2]);
}

void XwauClouds_Write(const AeronEnvironmentFog* fog, TextBuffer* f) {
	const AeronEnvironmentFogClouds* clouds = &fog->clouds;
	const AeronEnvironmentFogLayer* layer = &fog->layer;
	TextAppend(f, "          fog:\n            visibility: " NUMBER "\n", (double)fog->visibility_m);
	write_vec3(f, "            color", fog->color_linear);
	TextAppend(f, "            intensity: " NUMBER "\n            lights: " NUMBER "\n",
			   (double)fog->intensity, (double)fog->lights);
	if (clouds->enabled) {
		TextAppend(f,
				   "            clouds:\n              size: " NUMBER "\n              opacity: " NUMBER
				   "\n              coverage: " NUMBER "\n              detail: " NUMBER
				   "\n              range: " NUMBER "\n",
				   (double)clouds->size_m, (double)clouds->opacity, (double)clouds->coverage,
				   (double)clouds->detail, (double)clouds->range_m);
		write_vec3(f, "              drift", clouds->drift_mps);
	}
	if (layer->side == AERON_ENV_FOG_LAYER_NONE)
		return;
	TextAppend(f,
			   "            %s:\n              altitude: " NUMBER "\n              fade: " NUMBER
			   "\n              visibility: ",
			   layer->side == AERON_ENV_FOG_LAYER_ABOVE ? "above" : "below", layer->altitude_m,
			   (double)layer->fade_m);
	if (layer->visibility_m > 0.0f)
		TextAppend(f, NUMBER "\n", (double)layer->visibility_m);
	else
		TextAppend(f, "none\n");
	if (clouds->enabled)
		TextAppend(f,
				   "              clouds:\n                coverage: " NUMBER
				   "\n                opacity: " NUMBER "\n",
				   (double)layer->clouds_coverage, (double)layer->clouds_opacity);
	write_vec3(f, "            up", layer->up);
}
