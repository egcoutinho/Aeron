/* Fog (AeronScene_SetFog): the values the shaders read, and the volume
 * (AeronScene_SetFogQuality). The shaders are in scene_fog.hlsli, and the
 * pass over the sky is in scene3d.c.
 *
 * The fog has the same density everywhere and stops where it hides `sky`
 * of the sky. The clouds add their density to the fog's within their own
 * range. The sun lights them, and their shadows darken the fog's colour.
 *
 * A fog can have a layer, which is a second fog on the other side of a plane.
 * The draws then compute the fog for each pixel, and the volume only holds
 * the clouds and the fog's colour (scene_fog.hlsli, "The layer").
 *
 * Two compute passes fill the volume for each view. scene_fog_light.comp
 * lights each cell and finds how much cloud it holds, and
 * scene_fog_integrate.comp adds the cells and the fog up along each column,
 * from the camera. With clouds, each frame samples the cell at a different
 * depth and blends it with the previous frame's, at the same point of the
 * world. The point lights come from the clusters built for the view
 * (clustered_lights.c), so the volume is filled after them.
 *
 * Without clouds, scene_fog_upsample.comp then makes the volume that the draws
 * read, at twice the resolution across the view.
 *
 * With clouds, the volume's cells are too large to show their shapes. So the
 * sky and the ships read the fog in front of them from finer pictures.
 * scene_fog_picture.comp draws the sky's, and scene_fog_ships.comp the ships'.
 * They run after the depth prepass, because they need to know where the ships
 * are (scene_fog_ship_depths.comp). The volume is then only for the fog in
 * front of effects, and for the point lights and the ships' shadows in the
 * pictures. */

#include "internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ln(20): a surface at the visibility distance keeps 5% of its light. */
#define FOG_LN_20 2.99573227f
#define FOG_PI 3.14159265f
/* The specular cube's mip that the fog reads, as a fraction of its mip
 * chain. It's close to the end, so the fog has the sky's colours but none of
 * its detail. */
#define FOG_SKY_BLUR 0.85f
/* The volume's range divided by the depth of its first slice boundary. Each
 * later boundary is deeper by the same factor: about 13% with 64 slices. */
#define FOG_VOLUME_DEPTH_RATIO 2048.0f
/* The weight of this frame's clouds when they are blended with the previous
 * frame's. The samples cycle through each cell over 8 frames (fog_jitter), and
 * a running average of that cycle keeps swinging with it, so a larger weight
 * makes the clouds flicker, most of all when the camera moves. The clouds are
 * fixed in the world, so a low weight leaves no trail. */
#define FOG_HISTORY_WEIGHT (1.0f / 32.0f)
/* The volume reaches at most this many visibility distances: farther, a
 * surface keeps less than 20^-3 of its light, and a light's glow in the fog
 * is as hidden. */
#define FOG_VOLUME_REACH 3.0f
/* The weight of this frame's spot lights in their average over frames
 * (scene_fog_spot.comp). Each frame's line differs a lot from the next near
 * a cone's base, so a larger weight made the fog flicker on a still view. A
 * change reaches half its new value in about 13 frames. */
#define FOG_SPOT_WEIGHT 0.05f
/* The weight of this frame's share of sunlight in its average over frames,
 * at quality 2 (scene_fog_spot.comp). Each frame's share comes from 4 shadow
 * tests per cell, which move from frame to frame. */
#define FOG_SHADOW_WEIGHT (1.0f / 16.0f)
/* The jittered lines of the spot lights repeat every this many frames. */
#define FOG_SPOT_JITTER_FRAMES 16u
/* Without clouds, the volume that the draws read has this many columns for each
 * column of the integrated one, across and down (scene_fog_upsample.comp). */
#define FOG_FINE 2u
/* The cells of a column that each thread of the light pass does
 * (scene_fog_light.comp FOG_CELLS). The volume's depth must be a multiple of
 * it at both qualities. */
#define FOG_LIGHT_CELLS 8u
/* The cloud noise tiles a cube FOG_NOISE_SIZE texels wide, with
 * FOG_NOISE_FEATURES large clouds along each side.
 * scene_fog_clouds.hlsli has a copy of both. */
#define FOG_NOISE_SIZE 64
/* The smaller copies are for clouds far away (scene_fog_picture_impl.hlsli). */
#define FOG_NOISE_MIPS 4
#define FOG_NOISE_FEATURES 4
#define FOG_NOISE_OCTAVES AERON_SCENE_FOG_NOISE_OCTAVES
#define FOG_NOISE_RANKS AERON_SCENE_FOG_NOISE_RANKS
/* The octaves are stored from -FOG_NOISE_HIGHEST to FOG_NOISE_HIGHEST. */
#define FOG_NOISE_HIGHEST 1.1f
/* Half the width of a cloud's edge, in noise values, as a fraction of the
 * coverage (or of the clear space when it is smaller), up to 0.1. With a
 * fixed width, the edges of sparse clouds would take more space than the
 * clouds. */
#define FOG_CLOUD_EDGE 0.5f
#define FOG_CLOUD_EDGE_MAX 0.1f
/* With a layer, half of a cloud's edge is at least this wide, so its start
 * and its end are never the same. scene_fog_clouds.hlsli has a copy of these
 * three values. */
#define FOG_CLOUD_EDGE_MIN 0.0005f
/* The clouds are sampled up to this many cloud sizes toward the sun, to find
 * how much sunlight reaches them. */
#define FOG_CLOUD_SUN_REACH 1.5f
/* This is how far the turbulence carries the clouds in the time that the large
 * shapes take to change, in cloud sizes. Above 1, the clouds would fold over
 * themselves. */
#define FOG_CLOUD_SWIRL 0.3
/* This is the most rows that the pictures of the clouds can have, at quality 1
 * and above it (scene_fog_picture_impl.hlsli, scene_fog_ships_impl.hlsli). They
 * never have more than half of the view's. */
#define FOG_PICTURE_ROWS_MEDIUM 240u
#define FOG_PICTURE_ROWS 288u
/* The picture's samples move over this many frames. The shader's pattern needs
 * 16. */
#define FOG_PICTURE_JITTER_FRAMES 16u
/* A pixel without a previous frame has steps this many times shorter than
 * FOG_PICTURE_STEP in the shader. The clouds that a turn brings into view need
 * that to not look speckled. After a camera cut, that is every pixel, so the
 * steps are longer to keep that frame short. */
#define FOG_PICTURE_NEW_STEPS 11.0f
#define FOG_PICTURE_CUT_STEPS 6.0f

static void fog_cloud_edges(float coverage, float edges[2]);
static float fog_layer_camera_density(const AeronScene3D* s);

static int g_fog_quality = 2;

void AeronScene_SetFogQuality(int quality) { g_fog_quality = quality < 0 ? 0 : (quality > 2 ? 2 : quality); }

int AeronScene_FogQuality(void) { return g_fog_quality; }

static int g_fog_cloud_sunlight = 1;

void AeronScene_SetFogCloudSunlight(int enabled) { g_fog_cloud_sunlight = enabled != 0; }

int AeronScene_FogCloudSunlight(void) { return g_fog_cloud_sunlight; }

static float fog_clamp01(float value) { return value > 0.0f ? (value < 1.0f ? value : 1.0f) : 0.0f; }

/* The distance from the camera where the volume's fog stops, or 0 when it
 * never stops. The density rises from 0 to full over `start`, which removes
 * some fog near the camera. The end moves out to make up for it, so the
 * sky is hidden as much as with the formula. */
static float fog_volume_end(const AeronScene3D* s) {
	const float range = s->fog_range;
	if (!(range > 0.0f)) {
		return 0.0f;
	}
	const float start = s->fog.start > 0.0f ? s->fog.start : 0.0f;
	return range >= 0.5f * start ? range + 0.5f * start : sqrtf(2.0f * start * range);
}

/* The volume's range R, in view depth: up to where the fog stops, but no
 * farther than FOG_VOLUME_REACH visibility distances, and at least the
 * clouds' range. The fog past the volume takes the formula.
 *
 * With a layer, the range depends on the density at the camera. Inside thick
 * fog it is short, which keeps the cells small. From a clear side it goes to
 * where the fog stops, so the fog on the other side still gets its lights and
 * clouds. */
static float fog_volume_range(const AeronScene3D* s) {
	const AeronSceneFogDesc* f = &s->fog;
	const float end = fog_volume_end(s);
	float reach = FOG_VOLUME_REACH * f->visibility;
	if (s->fog_layer_set) {
		const float density = fog_layer_camera_density(s);
		if (density > 0.0f) {
			reach = FOG_VOLUME_REACH * FOG_LN_20 / density;
		} else if (end > 0.0f) {
			reach = end;
		} else if (f->layer_visibility > f->visibility) {
			/* The camera is on a clear side, and the fog never stops. */
			reach = FOG_VOLUME_REACH * f->layer_visibility;
		}
	}
	float range = end > 0.0f && end < reach ? end : reach;
	if (f->clouds_size > 0.0f && f->clouds_range > range) {
		range = f->clouds_range;
	}
	return range;
}

float AeronSceneInternal_FogShadowRange(const AeronScene3D* s) {
	const AeronSceneFogDesc* f = &s->fog;
	if (!s->fog_set || g_fog_quality < 2 || s->fog_volume_failed || !(f->sun_glow > 0.0f) ||
		!(f->sun_direction[0] * f->sun_direction[0] + f->sun_direction[1] * f->sun_direction[1] +
			  f->sun_direction[2] * f->sun_direction[2] >
		  1e-12f)) {
		return 0.0f;
	}
	return fog_volume_range(s);
}

/* ---- The layer ----
 *
 * scene_fog.hlsli explains the layer. This code prepares its values for the
 * shaders. It also has a copy of the shaders' formula, which the levels of
 * detail use, so change both together. */

/* This is the extent of a fog that never stops. A density times it must stay
 * finite. scene_fog.hlsli has the same value (kSceneFogNoLimit). */
#define FOG_NO_LIMIT 1.0e30f
/* scene_fog.hlsli explains this value (kSceneFogLayerSmallChange). */
#define FOG_LAYER_SMALL_CHANGE 1.0e-3f
/* This is the sine of 8 degrees. The fog that the camera isn't in fades out
 * along lines closer than this to level (scene_fog.hlsli
 * scene_fog_layer_limits). */
#define FOG_LAYER_FULL_SLOPE 0.139f

/* Sets the scene's layer values from `s->fog`, or removes the layer when it
 * isn't valid. */
static void fog_layer_store(AeronScene3D* s) {
	AeronSceneFogDesc* f = &s->fog;
	const double up[3] = { f->layer_up[0], f->layer_up[1], f->layer_up[2] };
	const double length = sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
	s->fog_layer_set = 0;
	s->fog_layer_density = 0.0f;
	if (!isfinite(f->layer_altitude[0]) || !isfinite(f->layer_altitude[1]) ||
		f->layer_altitude[0] == f->layer_altitude[1] || !isfinite(length) || !(length > 1e-6)) {
		memset(f->layer_up, 0, sizeof f->layer_up);
		f->layer_altitude[0] = f->layer_altitude[1] = 0.0;
		f->layer_visibility = 0.0f;
		f->layer_clouds_coverage = 0.0f;
		f->layer_clouds_opacity = 0.0f;
		return;
	}
	for (int axis = 0; axis < 3; ++axis) {
		f->layer_up[axis] = (float)(up[axis] / length);
	}
	if (!(f->layer_visibility > 0.0f) || !isfinite(f->layer_visibility)) {
		f->layer_visibility = 0.0f;
	}
	f->layer_clouds_coverage = fog_clamp01(f->layer_clouds_coverage);
	f->layer_clouds_opacity = fog_clamp01(f->layer_clouds_opacity);
	/* When the layer is below the plane, measure altitudes downward, so that
	 * the second one is always the larger. */
	const double sign = f->layer_altitude[1] > f->layer_altitude[0] ? 1.0 : -1.0;
	for (int axis = 0; axis < 3; ++axis) {
		s->fog_layer_toward[axis] = sign * up[axis] / length;
	}
	s->fog_layer_first = sign * f->layer_altitude[0];
	s->fog_layer_height = sign * (f->layer_altitude[1] - f->layer_altitude[0]);
	s->fog_layer_density = f->layer_visibility > 0.0f ? FOG_LN_20 / f->layer_visibility : 0.0f;
	s->fog_layer_set = 1;
}

/* Returns the base fog's share of the density at layer position `x`. */
static float fog_layer_share(float x) { return 1.0f - fog_clamp01(x); }

/* Returns the integral of fog_layer_share from 0 to `x`. */
static float fog_layer_share_integral(float x) {
	const float c = fog_clamp01(x);
	return fminf(x, 0.0f) + c - 0.5f * c * c;
}

/* Returns the layer position of the current view's camera. The altitude needs
 * double precision, because the world's origin can be far from the plane. */
static float fog_layer_camera_place(const AeronScene3D* s) {
	double altitude = 0.0;
	for (int axis = 0; axis < 3; ++axis) {
		altitude += (s->fog.world_origin[axis] + (double)s->camera.pos[axis]) * s->fog_layer_toward[axis];
	}
	return (float)((altitude - s->fog_layer_first) / s->fog_layer_height);
}

static float fog_layer_camera_density(const AeronScene3D* s) {
	const float own = fog_layer_share(fog_layer_camera_place(s));
	return own * s->fog_density + (1.0f - own) * s->fog_layer_density;
}

/* Returns the base fog's share of a line that goes from layer position `x0`
 * to `x1`. */
static float fog_layer_line_share(float x0, float x1) {
	const float change = x1 - x0;
	if (fabsf(change) < FOG_LAYER_SMALL_CHANGE) {
		return fog_layer_share(x0 + 0.5f * change);
	}
	return fog_clamp01((fog_layer_share_integral(x1) - fog_layer_share_integral(x0)) / change);
}

/* This is a copy of scene_fog_layer_limits in scene_fog.hlsli. `camera` is the
 * camera's layer position. */
static void fog_layer_limits(const AeronScene3D* s, float camera, float rate, float limits[2]) {
	const float t = fog_clamp01(fabsf(rate) * (float)(s->fog_layer_height / FOG_LAYER_FULL_SLOPE));
	const float smooth = t * t * (3.0f - 2.0f * t);
	const float steep = smooth * smooth;
	const float own = fog_layer_share(camera);
	const float limit = s->fog_range > 0.0f ? s->fog_range : FOG_NO_LIMIT;
	limits[0] = limit * (steep + (1.0f - steep) * own);
	limits[1] = limit * (steep + (1.0f - steep) * (1.0f - own));
}

/* Returns the optical depth of a line that is `distance` long and goes from
 * layer position `x0` to `x1`. */
static float fog_layer_line_depth(const AeronScene3D* s, float distance, float x0, float x1,
								  const float limits[2]) {
	const float own = distance * fog_layer_line_share(x0, x1);
	const float layer = distance - own;
	return s->fog_density * fminf(own, limits[0]) + s->fog_layer_density * fminf(layer, limits[1]);
}

float AeronSceneInternal_FogLeastDepth(const AeronScene3D* s, const AeronSceneInstanceBox* box,
									   float distance) {
	if (!s->fog_set) {
		return 0.0f;
	}
	const float start = s->fog.start > 0.0f ? s->fog.start : 0.0f;
	if (!s->fog_layer_set) {
		const float limit = s->fog_range > 0.0f ? s->fog_range : FOG_NO_LIMIT;
		return s->fog_density * fmaxf(fminf(distance, limit) - start, 0.0f);
	}
	/* Take the lines to the box's lowest and highest points. When the end of a
	 * line moves from one to the other, its fog can rise then fall, but never
	 * fall then rise, so the least fog is at one of the two. The most level
	 * line to the box has the smallest limits, so use those for both. */
	const float per_unit = (float)(1.0 / s->fog_layer_height);
	float middle = 0.0f;
	float reach = 0.0f;
	for (int axis = 0; axis < 3; ++axis) {
		const float toward = (float)s->fog_layer_toward[axis] * per_unit;
		middle += (box->center[axis] - s->camera.pos[axis]) * toward;
		reach += box->half[axis] * fabsf(toward);
	}
	const float camera = fog_layer_camera_place(s);
	float limits[2];
	fog_layer_limits(s, camera, fmaxf(fabsf(middle) - reach, 0.0f) / (distance + 2.0f * box->radius), limits);
	const float low = fog_layer_line_depth(s, distance, camera, camera + middle - reach, limits);
	const float high = fog_layer_line_depth(s, distance, camera, camera + middle + reach, limits);
	/* The clear space can remove fog of either density, so assume the larger. */
	return fmaxf(fminf(low, high) - fmaxf(s->fog_density, s->fog_layer_density) * start, 0.0f);
}

/* Returns the density that clouds add to the fog, so that a cloud `size`
 * thick hides `opacity` of what is behind it. */
static float fog_cloud_density(float opacity, float size) {
	return opacity > 0.0f ? -logf(1.0f - fminf(opacity, 0.9999f)) / size : 0.0f;
}

void AeronScene_SetFog(AeronScene3D* s, const AeronSceneFogDesc* fog) {
	if (!s) {
		return;
	}
	s->fog_set = 0;
	if (!fog || !(fog->visibility > 0.0f) || !isfinite(fog->visibility)) {
		return;
	}
	s->fog = *fog;
	s->fog_set = 1;
	s->fog_density = FOG_LN_20 / fog->visibility;
	/* The fog reaches `extent` around the camera, and the sky is seen
	 * through all of it. */
	if (fog->extent > 0.0f && isfinite(fog->extent)) {
		s->fog_range = fog->extent;
		s->fog_sky_opacity = 1.0f - expf(-s->fog_density * fog->extent);
	} else {
		s->fog_range = 0.0f;
		s->fog_sky_opacity = 1.0f;
	}
	fog_layer_store(s);
	s->fog.clouds_coverage = fog_clamp01(fog->clouds_coverage);
	s->fog.clouds_detail = fog_clamp01(fog->clouds_detail);
	s->fog_cloud_extra = 0.0f;
	s->fog_layer_cloud_extra = 0.0f;
	if (fog->clouds_size > 0.0f && fog->clouds_range > 0.0f && isfinite(fog->clouds_range)) {
		s->fog_cloud_extra = fog_cloud_density(fog->clouds_opacity, fog->clouds_size);
		if (s->fog_layer_set) {
			s->fog_layer_cloud_extra = fog_cloud_density(s->fog.layer_clouds_opacity, fog->clouds_size);
		}
	}
	if (!(s->fog_cloud_extra > 0.0f) && !(s->fog_layer_cloud_extra > 0.0f)) {
		s->fog.clouds_size = 0.0f;
	}
}

static int fog_has_clouds(const AeronScene3D* s) { return s->fog.clouds_size > 0.0f; }

/* Nonzero when the current view's ships can read their fog from a picture. */
static int fog_ships_ready(const AeronScene3D* s) {
	const AeronSceneFogHistory* h = &s->fog_history[s->current_view];
	return s->fog_volume_active && h->ships_frame && h->ships_frame == s->ao_frame;
}

void AeronSceneInternal_FogGPU(const AeronScene3D* s, AeronSceneFogGPU* out) {
	memset(out, 0, sizeof *out);
	AeronSceneEffects_OpacityGPU(s, out);
	if (!s->fog_set) {
		return;
	}
	out->effects_opacity_slots[3] = fog_ships_ready(s) ? 1.0f : 0.0f;
	const AeronSceneFogDesc* f = &s->fog;
	/* Without a specular cube there is no sky to read, so the fog uses its
	 * own colour, as the shaders without an environment do. */
	const AeronScenePbrEnvironment* e = &s->pbr_environment;
	const int sky = f->color_from_sky && f->sky_radiance_scale > 0.0f && s->pbr_environment_set &&
					e->specular && e->specular_mip_count > 0;
	out->params[0] = s->fog_density;
	out->params[1] = s->fog_sky_opacity;
	out->params[2] = sky ? f->sky_radiance_scale : 0.0f;
	out->params[3] = sky ? FOG_SKY_BLUR * (float)(e->specular_mip_count - 1) : 0.0f;
	memcpy(out->color, f->color, sizeof f->color);
	memcpy(out->volume_origin, s->camera.pos, 3 * sizeof(float));
	out->sun_direction[3] = s->fog_range;
	const float length =
		sqrtf(f->sun_direction[0] * f->sun_direction[0] + f->sun_direction[1] * f->sun_direction[1] +
			  f->sun_direction[2] * f->sun_direction[2]);
	if (length > 1e-6f) {
		out->color[3] = f->sun_glow > 0.0f ? f->sun_glow : 0.0f;
		for (int c = 0; c < 3; ++c) {
			out->sun_direction[c] = f->sun_direction[c] / length;
			out->sun_color[c] = f->sun_color[c];
		}
	}
	if (s->fog_volume_active) {
		const AeronSceneCamera* c = &s->camera;
		float rows[9];
		AeronSceneInternal_QuatToMat3(c->ori, rows);
		const float end = fog_volume_end(s);
		const float range = fog_volume_range(s);
		const float first = range / FOG_VOLUME_DEPTH_RATIO;
		out->volume_origin[3] = range;
		memcpy(out->volume_right, &rows[0], 3 * sizeof(float));
		memcpy(out->volume_down, &rows[3], 3 * sizeof(float));
		memcpy(out->volume_forward, &rows[6], 3 * sizeof(float));
		out->volume_right[3] = 1.0f / tanf(c->h_half_rad);
		out->volume_down[3] = 1.0f / tanf(c->v_half_rad);
		out->volume_forward[3] = first;
		out->volume_grid[0] = c->proj_x_offset;
		out->volume_grid[1] = c->proj_y_offset;
		out->volume_grid[2] = (float)(s->fog_volume_dims[2] - 1u) / logf(FOG_VOLUME_DEPTH_RATIO);
		/* Past the volume, the fog's density up to where it stops: the
		 * volume's end, which the clear space around the camera pushes out
		 * (fog_volume_end). */
		out->volume_grid[3] = s->fog_density;
		out->sun_direction[3] = end;
		for (int axis = 0; axis < 3; ++axis) {
			out->volume_size[axis] = (float)s->fog_volume_dims[axis];
		}
		out->volume_size[3] = fog_has_clouds(s) ? 1.0f : (float)FOG_FINE;
	}
	if (s->fog_layer_set) {
		for (int axis = 0; axis < 3; ++axis) {
			out->layer_plane[axis] = (float)(s->fog_layer_toward[axis] / s->fog_layer_height);
		}
		out->layer_plane[3] = fog_layer_camera_place(s);
		out->layer_params[0] = s->fog_layer_density;
		out->layer_params[1] = s->fog_range > 0.0f ? s->fog_range : FOG_NO_LIMIT;
		/* Only the volume has a clear space around the camera. */
		out->layer_params[2] = s->fog_volume_active && f->start > 0.0f ? f->start : 0.0f;
		out->layer_params[3] = (float)(s->fog_layer_height / FOG_LAYER_FULL_SLOPE);
	}
}

int AeronSceneInternal_FogCoversSky(const AeronScene3D* s) {
	return s->fog_set && (s->fog_sky_opacity > 0.0f || (s->fog_volume_active && s->fog.clouds_size > 0.0f));
}

/* The volume's cells for the view being rendered. The quality sets the
 * cells across and in depth, and the view's shape sets the cells down. */
static void fog_volume_dims(const AeronScene3D* s, uint32_t dims[3]) {
	const uint32_t across = g_fog_quality >= 2 ? 160u : 80u;
	const int width = s->camera.viewport.width > 0 ? s->camera.viewport.width : s->render_w;
	const int height = s->camera.viewport.height > 0 ? s->camera.viewport.height : s->render_h;
	uint32_t down = across * 9u / 16u;
	if (width > 0 && height > 0) {
		down = (uint32_t)((float)across * (float)height / (float)width + 0.5f);
	}
	dims[0] = across;
	dims[1] = down < 1u ? 1u : (down > 4u * across ? 4u * across : down);
	dims[2] = g_fog_quality >= 2 ? 64u : 32u;
}

/* Returns where this frame samples the clouds in each part of a cell, from 0
 * to 1. It is the base-2 radical inverse of the frame, which covers the part
 * evenly every 8 frames. */
static float fog_jitter(uint64_t frame) {
	uint32_t i = (uint32_t)(frame % 8u) + 1u;
	float value = 0.0f;
	float weight = 0.5f;
	for (; i; i >>= 1, weight *= 0.5f) {
		if (i & 1u)
			value += weight;
	}
	return value;
}

/* ---- The noise ----
 *
 * Fractal gradient noise (three octaves of Perlin noise) that tiles. Its
 * values are replaced by their rank, so they are spread evenly from 0 to 1.
 * The fraction `coverage` of space is then above 1 - coverage, which is
 * where the clouds are. */

static uint32_t fog_hash(uint32_t x, uint32_t y, uint32_t z) {
	uint32_t h = x * 0x8da6b343u ^ y * 0xd8163841u ^ z * 0xcb1ab31fu;
	h ^= h >> 16;
	h *= 0x7feb352du;
	h ^= h >> 15;
	h *= 0x846ca68bu;
	h ^= h >> 16;
	return h;
}

/* Gradient noise that tiles the unit cube, with `period` lattice cells
 * along each side. */
static float fog_perlin(const float p[3], int period, uint32_t seed) {
	static const float gradients[12][3] = {
		{ 1, 1, 0 },  { -1, 1, 0 },  { 1, -1, 0 }, { -1, -1, 0 }, { 1, 0, 1 },  { -1, 0, 1 },
		{ 1, 0, -1 }, { -1, 0, -1 }, { 0, 1, 1 },  { 0, -1, 1 },  { 0, 1, -1 }, { 0, -1, -1 },
	};
	int cell[3];
	float f[3], w[3];
	for (int axis = 0; axis < 3; ++axis) {
		const float x = p[axis] * (float)period;
		cell[axis] = (int)floorf(x);
		f[axis] = x - (float)cell[axis];
		w[axis] = f[axis] * f[axis] * f[axis] * (f[axis] * (f[axis] * 6.0f - 15.0f) + 10.0f);
	}
	float corners[8];
	for (int c = 0; c < 8; ++c) {
		const int o[3] = { c & 1, (c >> 1) & 1, (c >> 2) & 1 };
		uint32_t k[3];
		for (int axis = 0; axis < 3; ++axis) {
			k[axis] = (uint32_t)(((cell[axis] + o[axis]) % period + period) % period);
		}
		const float* g = gradients[fog_hash(k[0] + seed, k[1], k[2]) % 12u];
		corners[c] = g[0] * (f[0] - (float)o[0]) + g[1] * (f[1] - (float)o[1]) + g[2] * (f[2] - (float)o[2]);
	}
	float x[4];
	for (int i = 0; i < 4; ++i) {
		x[i] = corners[2 * i] + (corners[2 * i + 1] - corners[2 * i]) * w[0];
	}
	const float y0 = x[0] + (x[1] - x[0]) * w[1];
	const float y1 = x[2] + (x[3] - x[2]) * w[1];
	return y0 + (y1 - y0) * w[2];
}

typedef struct FogNoiseRank {
	float value;
	uint32_t index;
} FogNoiseRank;

static int fog_noise_compare(const void* a, const void* b) {
	const float x = ((const FogNoiseRank*)a)->value;
	const float y = ((const FogNoiseRank*)b)->value;
	return (x > y) - (x < y);
}

/* Replaces the noise with a copy that is `size` texels wide, half of what it
 * was. */
static void fog_noise_halve(uint8_t* texels, int size) {
	const int wide = 2 * size;
	uint8_t* out = texels;
	for (int z = 0; z < wide; z += 2) {
		for (int y = 0; y < wide; y += 2) {
			for (int x = 0; x < wide; x += 2) {
				uint32_t sum = 4u;
				for (int c = 0; c < 8; ++c) {
					sum += texels[((z + (c >> 2)) * wide + y + ((c >> 1) & 1)) * wide + x + (c & 1)];
				}
				*out++ = (uint8_t)(sum / 8u);
			}
		}
	}
}

/* Makes what fog_noise_evolve needs. Without it, the clouds keep their shapes.
 * `octaves` holds 4 bytes for each texel, and the last one is unused. */
static void fog_noise_evolving_create(AeronScene3D* s, const uint8_t* octaves) {
	const AeronTextureDesc evolving = {
		.width = FOG_NOISE_SIZE,
		.height = FOG_NOISE_SIZE,
		.mip_count = FOG_NOISE_MIPS,
		.format = AERON_TEXTURE_FORMAT_R8_UNORM,
		.usage = AERON_TEXTURE_USAGE_SAMPLED | AERON_TEXTURE_USAGE_COMPUTE_STORAGE_WRITE,
		.depth = FOG_NOISE_SIZE,
		.debug_name = "scene.fog_noise_evolving",
	};
	if (!Aeron_TextureDescSupported(&evolving)) {
		Aeron_LogWarn("aeron.scene",
					  "this GPU can't change the shapes of the fog's clouds, so they stay fixed");
		return;
	}
	s->fog_noise_evolving = Aeron_CreateTexture(&evolving);
	s->fog_noise_octaves = Aeron_CreateTexture(&(AeronTextureDesc) {
		.width = FOG_NOISE_SIZE,
		.height = FOG_NOISE_SIZE,
		.mip_count = 1,
		.format = AERON_TEXTURE_FORMAT_RGBA8_UNORM,
		.usage = AERON_TEXTURE_USAGE_SAMPLED | AERON_TEXTURE_USAGE_TRANSFER_DST,
		.depth = FOG_NOISE_SIZE,
		.debug_name = "scene.fog_noise_octaves",
	});
	if (s->fog_noise_evolving && s->fog_noise_octaves &&
		Aeron_UploadTextureData(&(AeronTextureUploadDesc) {
			.texture = s->fog_noise_octaves,
			.width = FOG_NOISE_SIZE,
			.height = FOG_NOISE_SIZE,
			.raw_data = octaves,
			.raw_size = 4u * FOG_NOISE_SIZE * FOG_NOISE_SIZE * FOG_NOISE_SIZE,
			.depth = FOG_NOISE_SIZE,
		})) {
		s->fog_noise_pipe = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
			.name = "scene_fog_noise.comp",
			.sampler_count = 1,
			.readwrite_storage_texture_count = FOG_NOISE_MIPS,
			.uniform_buffer_count = 1,
			.thread_count_x = 8,
			.thread_count_y = 8,
			.thread_count_z = 8,
		});
	}
	if (!s->fog_noise_pipe) {
		Aeron_LogWarn("aeron.scene", "can't change the shapes of the fog's clouds, so they stay fixed");
	}
}

/* Sets `up` to the direction that the clouds rise in, with a length of 1. It's
 * the layer's `up`, or the world's +Z when there is no layer. */
static void fog_clouds_up(const AeronSceneFogDesc* f, double up[3]) {
	double length = 0.0;
	for (int axis = 0; axis < 3; ++axis) {
		up[axis] = (double)f->layer_up[axis];
		length += up[axis] * up[axis];
	}
	if (!(length > 0.0)) {
		up[2] = length = 1.0;
	}
	for (int axis = 0; axis < 3; ++axis) {
		up[axis] /= sqrt(length);
	}
}

/* Gives the direction of each of the noise's axes in the world.
 *
 * The noise repeats in every tile. If its axes were the world's, a layer would
 * cut all the tiles at the same height, and from above, the same clouds would
 * repeat on a grid up to the horizon. So the noise is tilted from the clouds' up
 * direction, and a layer cuts each tile at a different height. Some tilts still
 * repeat after 1 or 2 tiles. This one was found by a search: the clouds only
 * look alike again in a few places, more than 4 tiles away. */
static void fog_noise_axes(const AeronSceneFogDesc* f, double axes[3][3]) {
	/* These are the axes from the side, forward and up directions. */
	static const double tilt[3][3] = { { -0.187576, -0.755703, -0.627477 },
									   { 0.625550, 0.400611, -0.669476 },
									   { 0.757299, -0.518096, 0.397586 } };
	double up[3];
	double side[3];
	fog_clouds_up(f, up);
	/* The side direction starts from the world axis that is the farthest from
	 * the up direction. */
	int first = fabs(up[0]) <= fabs(up[1]) ? 0 : 1;
	if (fabs(up[2]) < fabs(up[first])) {
		first = 2;
	}
	const double length = sqrt(1.0 - up[first] * up[first]);
	for (int axis = 0; axis < 3; ++axis) {
		side[axis] = ((axis == first ? 1.0 : 0.0) - up[first] * up[axis]) / length;
	}
	const double forward[3] = { up[1] * side[2] - up[2] * side[1], up[2] * side[0] - up[0] * side[2],
								up[0] * side[1] - up[1] * side[0] };
	for (int row = 0; row < 3; ++row) {
		for (int axis = 0; axis < 3; ++axis) {
			axes[row][axis] =
				tilt[row][0] * side[axis] + tilt[row][1] * forward[axis] + tilt[row][2] * up[axis];
		}
	}
}

/* Returns the length of `v` along `axis`. */
static double fog_along(const double axis[3], const double v[3]) {
	return axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
}

/* Makes `fog_noise`, and what fog_noise_evolve needs to change it. */
static void fog_noise_create(AeronScene3D* s) {
	const uint32_t count = FOG_NOISE_SIZE * FOG_NOISE_SIZE * FOG_NOISE_SIZE;
	FogNoiseRank* ranks = (FogNoiseRank*)malloc(count * sizeof *ranks);
	uint8_t* texels = (uint8_t*)malloc(count);
	uint8_t* octaves = (uint8_t*)calloc(count, 4u);
	AeronTexture* noise = NULL;
	if (ranks && texels && octaves) {
		for (uint32_t i = 0; i < count; ++i) {
			const float p[3] = { ((float)(i % FOG_NOISE_SIZE) + 0.5f) / FOG_NOISE_SIZE,
								 ((float)(i / FOG_NOISE_SIZE % FOG_NOISE_SIZE) + 0.5f) / FOG_NOISE_SIZE,
								 ((float)(i / (FOG_NOISE_SIZE * FOG_NOISE_SIZE)) + 0.5f) / FOG_NOISE_SIZE };
			float value = 0.0f, amplitude = 1.0f;
			for (int octave = 0; octave < FOG_NOISE_OCTAVES; ++octave, amplitude *= 0.5f) {
				const float v = fog_perlin(p, FOG_NOISE_FEATURES << octave, (uint32_t)octave * 7919u);
				value += amplitude * v;
				octaves[4u * i + (uint32_t)octave] =
					(uint8_t)(255.0f * fog_clamp01(0.5f + 0.5f * v / FOG_NOISE_HIGHEST) + 0.5f);
			}
			ranks[i] = (FogNoiseRank) { value, i };
		}
		qsort(ranks, count, sizeof *ranks, fog_noise_compare);
		for (uint32_t r = 0; r < count; ++r) {
			texels[ranks[r].index] = (uint8_t)((r * 255u + (count - 1u) / 2u) / (count - 1u));
		}
		const float lowest = ranks[0].value;
		const float range = ranks[count - 1u].value - lowest;
		s->fog_noise_range[0] = lowest;
		s->fog_noise_range[1] = 1.0f / range;
		for (uint32_t i = 0, r = 0; i < FOG_NOISE_RANKS; ++i) {
			const float value = lowest + range * (float)i / (float)(FOG_NOISE_RANKS - 1);
			while (r < count - 1u && ranks[r].value < value) {
				++r;
			}
			s->fog_noise_ranks[i] = (float)r / (float)(count - 1u);
		}
		noise = Aeron_CreateTexture(&(AeronTextureDesc) {
			.width = FOG_NOISE_SIZE,
			.height = FOG_NOISE_SIZE,
			.mip_count = FOG_NOISE_MIPS,
			.format = AERON_TEXTURE_FORMAT_R8_UNORM,
			.usage = AERON_TEXTURE_USAGE_SAMPLED | AERON_TEXTURE_USAGE_TRANSFER_DST,
			.depth = FOG_NOISE_SIZE,
			.debug_name = "scene.fog_noise",
		});
		for (int mip = 0, size = FOG_NOISE_SIZE; noise && mip < FOG_NOISE_MIPS; ++mip, size /= 2) {
			if (mip) {
				fog_noise_halve(texels, size);
			}
			if (!Aeron_UploadTextureData(&(AeronTextureUploadDesc) {
					.texture = noise,
					.mip_level = mip,
					.width = size,
					.height = size,
					.raw_data = texels,
					.raw_size = (uint32_t)(size * size * size),
					.depth = size,
				})) {
				Aeron_DestroyTexture(noise);
				noise = NULL;
			}
		}
		fog_noise_evolving_create(s, octaves);
	}
	free(ranks);
	free(texels);
	free(octaves);
	s->fog_noise = noise;
}

/* Makes the noise for this frame, and returns the texture that the clouds are
 * read from. Without changing shapes, that's `fog_noise`. `detail_shift` is
 * clouds_detail_shift in scene_fog_clouds.hlsli.
 *
 * Each octave comes from two places in the noise that take turns
 * (scene_fog_noise.comp.hlsl). A place lasts for two of the octave's changes.
 * Its weight is 0 at the start and at the end, and highest in the middle. The
 * movement and the swirl are 0 in the middle, so the place is the least
 * distorted when it shows the most. At time 0, the first place is in the middle
 * and hasn't moved, so the clouds have the same shapes as in `fog_noise`.
 *
 * Everything is computed from the fog's time, so a film shows the same clouds
 * each time it's played. */
static AeronTexture* fog_noise_evolve(AeronScene3D* s, AeronCommandBuffer* cmd, float detail_shift[4]) {
	const AeronSceneFogDesc* f = &s->fog;
	if (!(f->clouds_turbulence > 0.0f) || !s->fog_noise_pipe) {
		return s->fog_noise;
	}

	/* This is how long the large shapes take to change, in seconds. */
	const double turbulence =
		fmin((double)f->clouds_turbulence, (double)AERON_SCENE_FOG_MAX_TURBULENCE * (double)f->clouds_size);
	const double change_time = FOG_CLOUD_SWIRL * (double)f->clouds_size / turbulence;
	/* The small parts of real clouds change faster and move more than the large
	 * ones. The first octave has the large shapes. `speeds` is how many times
	 * an octave changes during `change_time`. `rising` is how fast it rises, as
	 * a fraction of `clouds_rise`. `faster` is the speed it has on top of the
	 * drift, as a fraction of the drift. */
	static const double speeds[FOG_NOISE_OCTAVES] = { 1.0, 1.6, 2.5 };
	static const double rising[FOG_NOISE_OCTAVES] = { 0.3, 1.04, 2.5 };
	static const double faster[FOG_NOISE_OCTAVES] = { 0.0, 0.25, 0.5 };
	const double tile = (double)f->clouds_size * FOG_NOISE_FEATURES;
	const double changes = f->time / change_time;
	/* The noise moves along its own axes. */
	const double world_drift[3] = { (double)f->drift[0], (double)f->drift[1], (double)f->drift[2] };
	double world_up[3];
	double axes[3][3];
	double up[3];
	double drift[3];
	fog_clouds_up(f, world_up);
	fog_noise_axes(f, axes);
	for (int axis = 0; axis < 3; ++axis) {
		up[axis] = fog_along(axes[axis], world_up);
		drift[axis] = fog_along(axes[axis], world_drift);
	}

	AeronSceneFogNoiseMotion motion;
	memset(&motion, 0, sizeof motion);
	for (int octave = 0; octave < FOG_NOISE_OCTAVES; ++octave) {
		const double now = changes * speeds[octave];
		const double middles[2] = { 2.0 * floor(0.5 * now + 0.5), 2.0 * floor(0.5 * now) + 1.0 };
		for (int place = 0; place < 2; ++place) {
			const double age = now - middles[place];
			const uint32_t start = (uint32_t)(int64_t)middles[place];
			float* out = motion.places[place * FOG_NOISE_OCTAVES + octave];
			for (int axis = 0; axis < 3; ++axis) {
				/* This is a whole texel, because the texture's filter blurs the
				 * noise between texels. */
				const uint32_t texel =
					start ? fog_hash(start, (uint32_t)octave, (uint32_t)axis) % FOG_NOISE_SIZE : 0u;
				/* This is in tiles, during one of the octave's changes. */
				const double moved =
					(rising[octave] * (double)f->clouds_rise * up[axis] + faster[octave] * drift[axis]) *
					change_time / speeds[octave] / tile;
				const double from = (double)texel / FOG_NOISE_SIZE - age * moved;
				out[axis] = (float)(from - floor(from));
			}
			out[3] = (float)(cos(0.5 * FOG_PI * age) * 2.0 * FOG_NOISE_HIGHEST / (double)(1 << octave));
			motion.swirls[place][octave] = (float)(age * FOG_CLOUD_SWIRL / FOG_NOISE_FEATURES);
		}
	}
	/* The detail is the same noise at 4 times the frequency, so it already
	 * moves at a quarter of the speed of the smallest octave. This adds the
	 * rest. */
	const int smallest = FOG_NOISE_OCTAVES - 1;
	for (int axis = 0; axis < 3; ++axis) {
		const double speed =
			rising[smallest] * (double)f->clouds_rise * up[axis] + faster[smallest] * drift[axis];
		const double moved = 0.75 * 4.0 * f->time * speed / tile;
		detail_shift[axis] = (float)(moved - floor(moved));
	}
	/* The noise is already right for the frame's other views, and while the
	 * game is paused. */
	if (memcmp(&motion, &s->fog_noise_made, sizeof motion) == 0) {
		return s->fog_noise_evolving;
	}

	struct {
		AeronSceneFogNoiseMotion motion;
		float range[4];
		float ranks[FOG_NOISE_RANKS];
	} noise;

	memset(&noise, 0, sizeof noise);
	noise.motion = motion;
	memcpy(noise.range, s->fog_noise_range, sizeof s->fog_noise_range);
	memcpy(noise.ranks, s->fog_noise_ranks, sizeof noise.ranks);
	AeronComputeTextureBinding mips[FOG_NOISE_MIPS];
	for (int mip = 0; mip < FOG_NOISE_MIPS; ++mip) {
		mips[mip] = (AeronComputeTextureBinding) { s->fog_noise_evolving, (uint32_t)mip, 0, 0 };
	}
	AeronComputePass* pass = Aeron_BeginComputePass(&(AeronComputePassDesc) {
		.command_buffer = cmd,
		.write_textures = mips,
		.write_texture_count = FOG_NOISE_MIPS,
		.debug_label = "Fog noise",
	});
	if (!pass) {
		return s->fog_noise;
	}
	Aeron_BindComputePipeline(pass, s->fog_noise_pipe);
	Aeron_BindComputeTextureSampler(pass, 0, s->fog_noise_octaves, s->fog_noise_sampler);
	Aeron_BindComputeUniformData(pass, 0, &noise, sizeof noise);
	Aeron_DispatchCompute(pass, FOG_NOISE_SIZE / 8, FOG_NOISE_SIZE / 8, FOG_NOISE_SIZE / 8);
	Aeron_EndComputePass(pass);
	s->fog_noise_made = motion;
	return s->fog_noise_evolving;
}

/* The noise values where a cloud's edge starts and ends (scene_fog_clouds.hlsli
 * cloud_amount). With no coverage or full coverage, they are outside the
 * noise's 0 to 1. */
static void fog_cloud_edges(float coverage, float edges[2]) {
	if (coverage <= 0.0f) {
		edges[0] = 2.0f;
		edges[1] = 3.0f;
	} else if (coverage >= 1.0f) {
		edges[0] = -3.0f;
		edges[1] = -2.0f;
	} else {
		const float smaller = coverage < 1.0f - coverage ? coverage : 1.0f - coverage;
		const float edge = fminf(FOG_CLOUD_EDGE * smaller, FOG_CLOUD_EDGE_MAX);
		edges[0] = 1.0f - coverage - edge;
		edges[1] = 1.0f - coverage + edge;
	}
}

/* Returns the noise value in the middle of a cloud's edge, for a fog with a
 * layer. The detail can push the noise past 0 and 1 by half of `detail`. So
 * with no coverage, the value must be higher than that, or some clouds would
 * be left. With full coverage, it must be lower, or there would be holes. */
static float fog_cloud_middle(float coverage, float detail) {
	const float past = 0.5f * detail + 2.0f * FOG_CLOUD_EDGE_MIN;
	if (coverage <= 0.0f) {
		return 1.0f + past;
	}
	return coverage >= 1.0f ? -past : 1.0f - coverage;
}

/* ---- The volume ---- */

static AeronTexture* fog_volume_texture(const uint32_t dims[3], uint32_t usage, const char* name) {
	return Aeron_CreateTexture(&(AeronTextureDesc) {
		.width = (int)dims[0],
		.height = (int)dims[1],
		.mip_count = 1,
		.format = AERON_TEXTURE_FORMAT_RGBA16_FLOAT,
		.usage = usage,
		.depth = (int)dims[2],
		.debug_name = name,
	});
}

static AeronTexture* fog_picture_texture(const uint32_t size[2], AeronTextureFormat format,
										 const char* name) {
	return Aeron_CreateTexture(&(AeronTextureDesc) {
		.width = (int)size[0],
		.height = (int)size[1],
		.mip_count = 1,
		.format = format,
		.usage = AERON_TEXTURE_USAGE_SAMPLED | AERON_TEXTURE_USAGE_COMPUTE_STORAGE_WRITE,
		.debug_name = name,
	});
}

static void fog_picture_release(AeronSceneFogHistory* h) {
	Aeron_DestroyTexture(h->picture);
	h->picture = NULL;
	for (int i = 0; i < 2; ++i) {
		Aeron_DestroyTexture(h->picture_average[i]);
		Aeron_DestroyTexture(h->picture_count[i]);
		h->picture_average[i] = NULL;
		h->picture_count[i] = NULL;
	}
	h->picture_frame = 0;
	Aeron_DestroyTexture(h->ship_depths);
	Aeron_DestroyTexture(h->ships);
	h->ship_depths = NULL;
	h->ships = NULL;
	for (int i = 0; i < 2; ++i) {
		Aeron_DestroyTexture(h->ships_near[i]);
		Aeron_DestroyTexture(h->ships_far[i]);
		Aeron_DestroyTexture(h->ships_info[i]);
		h->ships_near[i] = NULL;
		h->ships_far[i] = NULL;
		h->ships_info[i] = NULL;
	}
	h->ships_frame = 0;
}

static void fog_history_release(AeronSceneFogHistory* h) {
	Aeron_DestroyTexture(h->lit[0]);
	Aeron_DestroyTexture(h->lit[1]);
	Aeron_DestroyTexture(h->spot[0]);
	Aeron_DestroyTexture(h->spot[1]);
	Aeron_DestroyTexture(h->sun[0]);
	Aeron_DestroyTexture(h->sun[1]);
	fog_picture_release(h);
	memset(h, 0, sizeof *h);
}

static void fog_volume_release_textures(AeronScene3D* s) {
	Aeron_DestroyTexture(s->fog_volume);
	Aeron_DestroyTexture(s->fog_volume_fine);
	Aeron_DestroyTexture(s->fog_spot);
	Aeron_DestroyTexture(s->fog_lights);
	s->fog_volume = NULL;
	s->fog_volume_fine = NULL;
	s->fog_spot = NULL;
	s->fog_lights = NULL;
	memset(s->fog_volume_dims, 0, sizeof s->fog_volume_dims);
	for (int view = 0; view < AERON_MAX_VIEWS; ++view) {
		fog_history_release(&s->fog_history[view]);
	}
}

static int fog_volume_fail(AeronScene3D* s, const char* what) {
	Aeron_LogWarn("aeron.scene", "can't use the fog volume (%s); using the fog formula instead", what);
	s->fog_volume_failed = 1;
	fog_volume_release_textures(s);
	return 0;
}

/* Makes the pipelines, the noise and the textures for the view being
 * rendered. */
static int fog_volume_ensure(AeronScene3D* s) {
	if (s->fog_volume_failed) {
		return 0;
	}
	if (!s->fog_volume_tried) {
		s->fog_volume_tried = 1;
		/* The second of each pair also lights the clouds with the sun. */
		for (int sun = 0; sun < 2; ++sun) {
			s->fog_light_pipe[sun] = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
				.name = sun ? "scene_fog_light_sun.comp" : "scene_fog_light.comp",
				.sampler_count = sun ? 4 : 3,
				.readonly_storage_buffer_count = 2,
				.readwrite_storage_texture_count = sun ? 3 : 2,
				.uniform_buffer_count = 2,
				.thread_count_x = 4,
				.thread_count_y = 4,
				.thread_count_z = 4,
			});
			s->fog_integrate_pipe[sun] = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
				.name = sun ? "scene_fog_integrate_sun.comp" : "scene_fog_integrate.comp",
				.sampler_count = 1,
				.readonly_storage_texture_count = sun ? 3 : 2,
				.readwrite_storage_texture_count = 2,
				.uniform_buffer_count = 1,
				.thread_count_x = 8,
				.thread_count_y = 8,
				.thread_count_z = 1,
			});
			s->fog_picture_pipe[sun] = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
				.name = sun ? "scene_fog_picture_sun.comp" : "scene_fog_picture.comp",
				.sampler_count = 7,
				.readwrite_storage_texture_count = 3,
				.uniform_buffer_count = 2,
				.thread_count_x = 8,
				.thread_count_y = 8,
				.thread_count_z = 1,
			});
			s->fog_ships_pipe[sun] = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
				.name = sun ? "scene_fog_ships_sun.comp" : "scene_fog_ships.comp",
				.sampler_count = 8,
				.readwrite_storage_texture_count = 4,
				.uniform_buffer_count = 2,
				.thread_count_x = 8,
				.thread_count_y = 8,
				.thread_count_z = 1,
			});
		}
		s->fog_ship_depths_pipe = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
			.name = "scene_fog_ship_depths.comp",
			.sampler_count = 1,
			.readwrite_storage_texture_count = 1,
			.uniform_buffer_count = 1,
			.thread_count_x = 8,
			.thread_count_y = 8,
			.thread_count_z = 1,
		});
		s->fog_upsample_pipe = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
			.name = "scene_fog_upsample.comp",
			.readonly_storage_texture_count = 1,
			.readwrite_storage_texture_count = 1,
			.uniform_buffer_count = 1,
			.thread_count_x = 8,
			.thread_count_y = 8,
			.thread_count_z = 1,
		});
		s->fog_spot_pipe = Aeron_CreateComputePipeline(&(AeronComputePipelineDesc) {
			.name = "scene_fog_spot.comp",
			.sampler_count = 1,
			.readonly_storage_texture_count = 1,
			.readwrite_storage_texture_count = 1,
			.uniform_buffer_count = 1,
			.thread_count_x = 8,
			.thread_count_y = 8,
			.thread_count_z = 1,
		});
		fog_noise_create(s);
		s->fog_noise_sampler = Aeron_CreateSampler(&(AeronSamplerDesc) {
			.min_filter = AERON_FILTER_LINEAR,
			.mag_filter = AERON_FILTER_LINEAR,
			.mip_filter = AERON_FILTER_NEAREST,
			.address_u = AERON_ADDRESS_REPEAT,
			.address_v = AERON_ADDRESS_REPEAT,
			.address_w = AERON_ADDRESS_REPEAT,
			.max_lod = (float)(FOG_NOISE_MIPS - 1),
		});
		s->fog_history_sampler = Aeron_CreateSampler(&(AeronSamplerDesc) {
			.min_filter = AERON_FILTER_LINEAR,
			.mag_filter = AERON_FILTER_LINEAR,
			.mip_filter = AERON_FILTER_NEAREST,
			.address_u = AERON_ADDRESS_CLAMP_TO_EDGE,
			.address_v = AERON_ADDRESS_CLAMP_TO_EDGE,
			.address_w = AERON_ADDRESS_CLAMP_TO_EDGE,
		});
	}
	if (!s->fog_light_pipe[0] || !s->fog_light_pipe[1] || !s->fog_integrate_pipe[0] ||
		!s->fog_integrate_pipe[1] || !s->fog_upsample_pipe || !s->fog_spot_pipe) {
		return fog_volume_fail(s, "its compute shaders didn't load");
	}
	if (!s->fog_noise || !s->fog_noise_sampler || !s->fog_history_sampler) {
		return fog_volume_fail(s, "its noise can't be made");
	}
	/* The textures that the draws read. */
	const uint32_t drawn = AERON_TEXTURE_USAGE_COMPUTE_STORAGE_WRITE |
						   AERON_TEXTURE_USAGE_COMPUTE_STORAGE_READ |
						   AERON_TEXTURE_USAGE_GRAPHICS_STORAGE_READ;
	uint32_t dims[3];
	fog_volume_dims(s, dims);
	if (!s->fog_volume || memcmp(dims, s->fog_volume_dims, sizeof dims) != 0) {
		Aeron_DestroyTexture(s->fog_volume);
		Aeron_DestroyTexture(s->fog_volume_fine);
		Aeron_DestroyTexture(s->fog_spot);
		Aeron_DestroyTexture(s->fog_lights);
		s->fog_volume_fine = NULL;
		s->fog_volume = fog_volume_texture(dims, drawn, "scene.fog_volume");
		s->fog_spot = fog_volume_texture(
			dims, AERON_TEXTURE_USAGE_COMPUTE_STORAGE_WRITE | AERON_TEXTURE_USAGE_COMPUTE_STORAGE_READ,
			"scene.fog_volume_spot");
		s->fog_lights = fog_picture_texture(dims, AERON_TEXTURE_FORMAT_RGBA16_FLOAT, "scene.fog_lights");
		if (!s->fog_volume || !s->fog_spot || !s->fog_lights) {
			return fog_volume_fail(s, "its textures can't be made");
		}
		memcpy(s->fog_volume_dims, dims, sizeof dims);
	}
	/* The draws only read this one without clouds. */
	if (!fog_has_clouds(s) && !s->fog_volume_fine) {
		const uint32_t fine[3] = { dims[0] * FOG_FINE, dims[1] * FOG_FINE, dims[2] };
		s->fog_volume_fine = fog_volume_texture(fine, drawn, "scene.fog_volume_fine");
		if (!s->fog_volume_fine) {
			return fog_volume_fail(s, "its textures can't be made");
		}
	}
	AeronSceneFogHistory* h = &s->fog_history[s->current_view];
	if (!h->lit[0] || memcmp(dims, h->dims, sizeof dims) != 0) {
		fog_history_release(h);
		const uint32_t usage = AERON_TEXTURE_USAGE_SAMPLED | AERON_TEXTURE_USAGE_COMPUTE_STORAGE_READ |
							   AERON_TEXTURE_USAGE_COMPUTE_STORAGE_WRITE;
		h->lit[0] = fog_volume_texture(dims, usage, "scene.fog_volume_lit");
		h->lit[1] = fog_volume_texture(dims, usage, "scene.fog_volume_lit");
		h->spot[0] = fog_volume_texture(dims, usage, "scene.fog_volume_spot_average");
		h->spot[1] = fog_volume_texture(dims, usage, "scene.fog_volume_spot_average");
		h->sun[0] = fog_volume_texture(dims, usage, "scene.fog_volume_cloud_sun");
		h->sun[1] = fog_volume_texture(dims, usage, "scene.fog_volume_cloud_sun");
		if (!h->lit[0] || !h->lit[1] || !h->spot[0] || !h->spot[1] || !h->sun[0] || !h->sun[1]) {
			return fog_volume_fail(s, "its textures can't be made");
		}
		memcpy(h->dims, dims, sizeof dims);
	}
	return 1;
}

void AeronSceneFogVolume_Prepare(AeronScene3D* s, int meshes) {
	/* The PBR shaders declare the volume, so a texture must be bound even
	 * without fog. */
	if (!s->fog_volume_placeholder) {
		const uint32_t one[3] = { 1u, 1u, 1u };
		s->fog_volume_placeholder = fog_volume_texture(
			one, AERON_TEXTURE_USAGE_GRAPHICS_STORAGE_READ | AERON_TEXTURE_USAGE_COMPUTE_STORAGE_READ,
			"scene.fog_volume_placeholder");
		if (!s->fog_volume_placeholder) {
			Aeron_LogError("aeron.scene", "can't create the fog volume's placeholder");
		}
	}
	s->fog_volume_active = meshes && s->fog_set && g_fog_quality > 0 && fog_volume_ensure(s);
}

/* The light pass and the picture pass read this block (scene_fog_clouds.hlsli
 * FogVolumeLight). */
typedef struct FogLightUniforms {
	AeronSceneFogGPU fog;
	float world_to_cube[3][4];
	float clouds_noise[4];
	float clouds_shape[4];
	float clouds_params[4];
	float history_shift[4];
	AeronSceneFogGPU history;
	float lights_params[4];
	float spot_jitter[4];
	float sun_shadow[16];
	float sun_shadow_params[4];
	float clouds_layer[4];
	float clouds_sun[4];
	float clouds_sun_fog[4];
	float clouds_detail_shift[4];
	float noise_axes[3][4];
} FogLightUniforms;

typedef char FogLightUniformsSizeCheck[sizeof(FogLightUniforms) <= AERON_MAX_UNIFORM_DATA_SIZE ? 1 : -1];

/* The radical inverse of `index` in `base`: the Halton sequence, from 0 to
 * 1. */
static float fog_halton(uint32_t index, uint32_t base) {
	float value = 0.0f;
	float scale = 1.0f / (float)base;
	for (; index; index /= base, scale /= (float)base) {
		value += (float)(index % base) * scale;
	}
	return value;
}

/* Sets how the thicker of the two fogs shadows its clouds
 * (scene_fog_clouds.hlsli clouds_sun_fog). `toward_sun` is a unit
 * vector. */
static void fog_cloud_sun_fog(const AeronScene3D* s, const float toward_sun[3], float out[4]) {
	const float more = fabsf(s->fog_density - s->fog_layer_density);
	const int layer_thicker = s->fog_layer_density > s->fog_density;
	double rate = 0.0;
	for (int axis = 0; axis < 3; ++axis) {
		rate += (double)toward_sun[axis] * s->fog_layer_toward[axis];
	}
	const double toward_thin = layer_thicker ? -rate : rate;
	out[1] = more * (s->fog_range > 0.0f ? s->fog_range : FOG_NO_LIMIT);
	if (toward_thin > 1e-4) {
		out[0] = (float)((double)more * s->fog_layer_height / toward_thin);
		out[2] = layer_thicker ? 1.0f : 0.0f;
	} else {
		out[2] = -1.0f;
	}
}

/* The pictures' passes also read this block (scene_fog_picture_march.hlsli
 * FogPicture). */
typedef struct FogPictureUniforms {
	float path_params[4];
	float path_averages[4];
	float params[4];
	float frame[4];
	float ships[4];
} FogPictureUniforms;

struct AeronSceneFogPictureInputs {
	int set; /* cleared once the pictures are drawn */
	FogLightUniforms light;
	/* The integration pass's integrate_params and integrate_clouds. */
	float path_params[4];
	float path_averages[4];
	AeronTexture* noise; /* the clouds' shapes */
	int cloud_sun;
};

/* Makes the current view's pictures, with the volume's aspect ratio. */
static int fog_picture_ensure(AeronScene3D* s, AeronSceneFogHistory* h) {
	const uint32_t* dims = s->fog_volume_dims;
	const int height = s->camera.viewport.height > 0 ? s->camera.viewport.height : s->render_h;
	const uint32_t half = height > 1 ? (uint32_t)height / 2u : 1u;
	const uint32_t most = g_fog_quality >= 2 ? FOG_PICTURE_ROWS : FOG_PICTURE_ROWS_MEDIUM;
	const uint32_t rows = half < most ? half : most;
	const uint32_t size[2] = { (rows * dims[0] + dims[1] - 1u) / dims[1], rows };
	if (h->picture && size[0] == h->picture_dims[0] && size[1] == h->picture_dims[1]) {
		return 1;
	}
	fog_picture_release(h);
	h->picture = fog_picture_texture(size, AERON_TEXTURE_FORMAT_RGBA16_FLOAT, "scene.fog_picture");
	for (int i = 0; i < 2; ++i) {
		h->picture_average[i] =
			fog_picture_texture(size, AERON_TEXTURE_FORMAT_RGBA16_FLOAT, "scene.fog_picture_average");
		h->picture_count[i] =
			fog_picture_texture(size, AERON_TEXTURE_FORMAT_RGBA8_UNORM, "scene.fog_picture_count");
	}
	if (!h->picture || !h->picture_average[0] || !h->picture_average[1] || !h->picture_count[0] ||
		!h->picture_count[1]) {
		fog_picture_release(h);
		return 0;
	}
	memcpy(h->picture_dims, size, sizeof size);
	return 1;
}

/* Makes the current view's textures for the ships, with the picture's size. */
static int fog_ships_ensure(AeronSceneFogHistory* h) {
	if (h->ships) {
		return 1;
	}
	const uint32_t* size = h->picture_dims;
	const uint32_t slices[3] = { size[0], size[1], 2u };
	int made = 1;
	h->ship_depths = fog_picture_texture(size, AERON_TEXTURE_FORMAT_RGBA32_FLOAT, "scene.fog_ship_depths");
	for (int i = 0; i < 2; ++i) {
		h->ships_near[i] =
			fog_picture_texture(size, AERON_TEXTURE_FORMAT_RGBA16_FLOAT, "scene.fog_ships_near");
		h->ships_far[i] = fog_picture_texture(size, AERON_TEXTURE_FORMAT_RGBA16_FLOAT, "scene.fog_ships_far");
		h->ships_info[i] =
			fog_picture_texture(size, AERON_TEXTURE_FORMAT_RGBA32_FLOAT, "scene.fog_ships_info");
		made = made && h->ships_near[i] && h->ships_far[i] && h->ships_info[i];
	}
	h->ships = fog_volume_texture(
		slices, AERON_TEXTURE_USAGE_COMPUTE_STORAGE_WRITE | AERON_TEXTURE_USAGE_GRAPHICS_STORAGE_READ,
		"scene.fog_ships");
	if (!made || !h->ship_depths || !h->ships) {
		fog_picture_release(h);
		return 0;
	}
	return 1;
}

/* Finds the ships under each pixel of the pictures
 * (scene_fog_ship_depths.comp). */
static int fog_ship_depths_build(AeronScene3D* s, AeronCommandBuffer* cmd, const AeronSceneFogHistory* h) {
	AeronTexture* depth = Aeron_DepthTargetGetTexture(s->depth_rt);
	if (!depth || !s->fog_ship_depths_pipe) {
		return 0;
	}
	const AeronRectI view = s->camera.viewport;

	const struct {
		float view[4];
		float params[4];
	} uniforms = {
		.view = { (float)view.x, (float)view.y, (float)(view.width > 0 ? view.width : s->render_w),
				  (float)(view.height > 0 ? view.height : s->render_h) },
		.params = { (float)h->picture_dims[0], (float)h->picture_dims[1],
					s->camera.near_z > 0.0f ? s->camera.near_z : 0.001f },
	};

	const AeronComputeTextureBinding target = { h->ship_depths, 0, 0, 1 };
	AeronComputePass* pass = Aeron_BeginComputePass(&(AeronComputePassDesc) {
		.command_buffer = cmd,
		.write_textures = &target,
		.write_texture_count = 1,
		.debug_label = "Fog ship depths",
	});
	if (!pass) {
		return 0;
	}
	Aeron_BindComputePipeline(pass, s->fog_ship_depths_pipe);
	Aeron_BindComputeTextureSampler(pass, 0, depth, s->shadow_depth_sampler);
	Aeron_BindComputeUniformData(pass, 0, &uniforms, sizeof uniforms);
	Aeron_DispatchCompute(pass, (h->picture_dims[0] + 7u) / 8u, (h->picture_dims[1] + 7u) / 8u, 1u);
	Aeron_EndComputePass(pass);
	return 1;
}

/* Starts a pass that draws a picture, and binds what both of them read
 * (scene_fog_picture_march.hlsli). `known` is nonzero when the pass can read its
 * result of the previous frame. */
static AeronComputePass* fog_picture_begin(AeronScene3D* s, AeronCommandBuffer* cmd,
										   AeronComputePipeline* pipeline,
										   const AeronComputeTextureBinding* targets, uint32_t target_count,
										   int known, int ships, const char* label) {
	const struct AeronSceneFogPictureInputs* in = s->fog_picture_inputs;
	const AeronSceneFogHistory* h = &s->fog_history[s->current_view];
	AeronComputePass* pass = Aeron_BeginComputePass(&(AeronComputePassDesc) {
		.command_buffer = cmd,
		.write_textures = targets,
		.write_texture_count = target_count,
		.debug_label = label,
	});
	if (!pass) {
		return NULL;
	}
	FogPictureUniforms picture;
	memset(&picture, 0, sizeof picture);
	memcpy(picture.path_params, in->path_params, sizeof picture.path_params);
	memcpy(picture.path_averages, in->path_averages, sizeof picture.path_averages);
	picture.params[0] = known ? FOG_PICTURE_NEW_STEPS : FOG_PICTURE_CUT_STEPS;
	picture.params[1] = fog_halton((uint32_t)(s->ao_frame % FOG_PICTURE_JITTER_FRAMES), 2u);
	picture.params[2] = (float)h->picture_dims[0];
	picture.params[3] = (float)h->picture_dims[1];
	const uint32_t frame = (uint32_t)(s->ao_frame % FOG_PICTURE_JITTER_FRAMES) + 1u;
	const int shadows = in->light.sun_shadow_params[0] > 0.0f && in->light.fog.color[3] > 0.0f;
	picture.frame[0] = fog_halton(frame, 3u) - 0.5f;
	picture.frame[1] = fog_halton(frame, 5u) - 0.5f;
	picture.frame[2] = known ? 1.0f : 0.0f;
	picture.frame[3] = shadows ? 1.0f : 0.0f;
	picture.ships[0] = ships ? 1.0f : 0.0f;

	const int specular = s->pbr_environment_set && s->pbr_environment.specular;
	Aeron_BindComputePipeline(pass, pipeline);
	Aeron_BindComputeTextureSampler(pass, 0, in->noise, s->fog_noise_sampler);
	Aeron_BindComputeTextureSampler(
		pass, 1, specular ? s->pbr_environment.specular : AeronSceneInternal_WhiteCubeTexture(),
		specular ? s->pbr_environment.sampler : s->pbr_sampler);
	Aeron_BindComputeTextureSampler(pass, 2, h->spot[h->read], s->fog_history_sampler);
	Aeron_BindComputeUniformData(pass, 0, &in->light, sizeof in->light);
	Aeron_BindComputeUniformData(pass, 1, &picture, sizeof picture);
	return pass;
}

int AeronSceneFogVolume_NeedsDepth(const AeronScene3D* s) {
	return s->fog_volume_active && fog_has_clouds(s);
}

/* When a picture can't be drawn, the sky or the ships read the volume. */
void AeronSceneFogVolume_BuildPictures(AeronScene3D* s, AeronCommandBuffer* cmd) {
	struct AeronSceneFogPictureInputs* in = s->fog_picture_inputs;
	if (!s->fog_volume_active || !in || !in->set) {
		return;
	}
	in->set = 0;
	AeronSceneFogHistory* h = &s->fog_history[s->current_view];
	const int cloud_sun = in->cloud_sun;
	if (!s->fog_picture_pipe[cloud_sun] || !fog_picture_ensure(s, h)) {
		return;
	}
	/* AeronSceneFogVolume_Build has already swapped the volumes, so `read` is
	 * the one of this frame. */
	const int write = h->read;
	const int before = 1 - write;
	const int known = in->light.history_shift[3] > 0.0f && h->picture_sun == cloud_sun;
	const int picture_known = known && h->picture_frame && h->picture_frame + 1u == s->ao_frame;
	const int ships_known = known && h->ships_frame && h->ships_frame + 1u == s->ao_frame;
	const int ships = fog_ships_ensure(h) && fog_ship_depths_build(s, cmd, h);
	/* fog_ships_ensure releases the pictures when it fails. */
	if (!h->picture) {
		return;
	}
	const uint32_t groups[2] = { (h->picture_dims[0] + 7u) / 8u, (h->picture_dims[1] + 7u) / 8u };

	const AeronComputeTextureBinding picture_targets[3] = { { h->picture_average[write], 0, 0, 1 },
															{ h->picture, 0, 0, 1 },
															{ h->picture_count[write], 0, 0, 1 } };
	AeronComputePass* pass = fog_picture_begin(s, cmd, s->fog_picture_pipe[cloud_sun], picture_targets, 3u,
											   picture_known, ships, "Fog in front of the sky");
	if (!pass) {
		return;
	}
	/* The shader only reads the averages and the counts when it can read the
	 * previous frame's. */
	Aeron_BindComputeTextureSampler(pass, 3, h->picture_average[before], s->fog_history_sampler);
	Aeron_BindComputeTextureSampler(pass, 4, s->fog_lights, s->fog_history_sampler);
	Aeron_BindComputeTextureSampler(pass, 5, h->picture_count[before], s->fog_history_sampler);
	Aeron_BindComputeTextureSampler(pass, 6, h->ship_depths, s->fog_history_sampler);
	Aeron_DispatchCompute(pass, groups[0], groups[1], 1u);
	Aeron_EndComputePass(pass);
	h->picture_frame = s->ao_frame;
	h->picture_sun = cloud_sun;

	if (!ships || !s->fog_ships_pipe[cloud_sun]) {
		return;
	}
	const AeronComputeTextureBinding ship_targets[4] = { { h->ships_near[write], 0, 0, 1 },
														 { h->ships_far[write], 0, 0, 1 },
														 { h->ships_info[write], 0, 0, 1 },
														 { h->ships, 0, 0, 1 } };
	pass = fog_picture_begin(s, cmd, s->fog_ships_pipe[cloud_sun], ship_targets, 4u, ships_known, ships,
							 "Fog in front of ships");
	if (!pass) {
		return;
	}
	Aeron_BindComputeTextureSampler(pass, 3, h->lit[write], s->fog_history_sampler);
	Aeron_BindComputeTextureSampler(pass, 4, h->ship_depths, s->fog_history_sampler);
	Aeron_BindComputeTextureSampler(pass, 5, h->ships_near[before], s->fog_history_sampler);
	Aeron_BindComputeTextureSampler(pass, 6, h->ships_far[before], s->fog_history_sampler);
	Aeron_BindComputeTextureSampler(pass, 7, h->ships_info[before], s->fog_history_sampler);
	Aeron_DispatchCompute(pass, groups[0], groups[1], 1u);
	Aeron_EndComputePass(pass);
	h->ships_frame = s->ao_frame;
}

AeronTexture* AeronSceneFogVolume_Picture(const AeronScene3D* s, uint32_t dims[2]) {
	const AeronSceneFogHistory* h = &s->fog_history[s->current_view];
	if (!s->fog_volume_active || !h->picture || h->picture_frame != s->ao_frame) {
		return NULL;
	}
	memcpy(dims, h->picture_dims, sizeof h->picture_dims);
	return h->picture;
}

void AeronSceneFogVolume_Build(AeronScene3D* s, AeronCommandBuffer* cmd) {
	if (!s->fog_volume_active) {
		return;
	}
	if (!s->point_light_buffer || !s->cluster_data_buffer) {
		s->fog_volume_active = 0;
		return;
	}
	const AeronSceneFogDesc* f = &s->fog;
	AeronSceneFogHistory* h = &s->fog_history[s->current_view];
	const uint32_t* dims = s->fog_volume_dims;
	const int write = 1 - h->read;
	const int clouds = f->clouds_size > 0.0f;
	/* The cells hold the clouds' density relative to the larger of the two
	 * fogs' (scene_fog_light.comp). */
	const float cloud_extra = fmaxf(s->fog_cloud_extra, s->fog_layer_cloud_extra);
	int cloud_sun = 0;

	FogLightUniforms light;
	memset(&light, 0, sizeof light);
	AeronSceneInternal_FogGPU(s, &light.fog);
	const int specular = s->pbr_environment_set && s->pbr_environment.specular;
	if (specular) {
		for (int row = 0; row < 3; ++row) {
			for (int col = 0; col < 3; ++col) {
				light.world_to_cube[row][col] = s->pbr_environment.world_to_local[row * 3 + col];
			}
		}
	}
	light.clouds_params[2] = 0.5f;
	light.clouds_params[3] = 1.0f;
	/* The fog scatters the light equally in all directions. */
	light.lights_params[0] = f->lights > 0.0f ? f->lights / (4.0f * FOG_PI) : 0.0f;
	light.lights_params[1] = f->lights_start > 0.0f ? 1.0f / f->lights_start : 1e30f;
	/* The spot lights' line in its column, from -0.5 to 0.5 of a column. */
	const uint32_t spot_frame = (uint32_t)(s->ao_frame % FOG_SPOT_JITTER_FRAMES) + 1u;
	light.spot_jitter[0] = fog_halton(spot_frame, 2u) - 0.5f;
	light.spot_jitter[1] = fog_halton(spot_frame, 3u) - 0.5f;
	light.spot_jitter[2] = fog_halton(spot_frame, 5u);
	/* The ships' shadows in the sun's glow (directional_shadow.c). */
	AeronTexture* sun_shadow =
		AeronSceneDirectionalShadow_FogMap(s, light.sun_shadow, light.sun_shadow_params);
	if (!sun_shadow || !s->shadow_depth_sampler) {
		s->fog_volume_active = 0;
		return;
	}
	AeronTexture* noise = s->fog_noise;
	if (clouds) {
		noise = fog_noise_evolve(s, cmd, light.clouds_detail_shift);
		const double tile = (double)f->clouds_size * FOG_NOISE_FEATURES;
		double origin[3];
		double axes[3][3];
		fog_noise_axes(f, axes);
		for (int axis = 0; axis < 3; ++axis) {
			origin[axis] = f->world_origin[axis] - (double)f->drift[axis] * f->time;
		}
		for (int row = 0; row < 3; ++row) {
			const double offset = fog_along(axes[row], origin) / tile;
			light.clouds_noise[row] = (float)(offset - floor(offset));
			for (int axis = 0; axis < 3; ++axis) {
				light.noise_axes[row][axis] = (float)axes[row][axis];
			}
		}
		light.clouds_noise[3] = (float)(1.0 / tile);
		fog_cloud_edges(f->clouds_coverage, light.clouds_shape);
		if (s->fog_layer_set) {
			light.clouds_shape[2] = s->fog_cloud_extra / cloud_extra;
			light.clouds_shape[3] = s->fog_layer_cloud_extra / cloud_extra;
			light.clouds_layer[0] = f->clouds_coverage;
			light.clouds_layer[1] = f->layer_clouds_coverage;
			light.clouds_layer[2] = fog_cloud_middle(f->clouds_coverage, f->clouds_detail);
			light.clouds_layer[3] = fog_cloud_middle(f->layer_clouds_coverage, f->clouds_detail);
		}
		light.clouds_params[0] = f->clouds_detail;
		light.clouds_params[1] = f->clouds_range;
		light.clouds_params[2] = fog_jitter(s->ao_frame);
		if (h->clouds && h->frame + 1u == s->ao_frame) {
			light.history = h->mapping;
			for (int axis = 0; axis < 3; ++axis) {
				light.history_shift[axis] = (float)((f->world_origin[axis] - h->world_origin[axis]) -
													(double)f->drift[axis] * (f->time - h->time));
			}
			light.history_shift[3] = 1.0f;
			light.clouds_params[3] = FOG_HISTORY_WEIGHT;
		}
		const float* sun = light.fog.sun_color;
		cloud_sun = g_fog_cloud_sunlight && (sun[0] > 0.0f || sun[1] > 0.0f || sun[2] > 0.0f);
		if (cloud_sun) {
			light.clouds_sun[0] = cloud_extra;
			light.clouds_sun[1] = f->clouds_size * FOG_CLOUD_SUN_REACH;
			if (s->fog_layer_set) {
				fog_cloud_sun_fog(s, light.fog.sun_direction, light.clouds_sun_fog);
			}
			light.clouds_sun_fog[3] = light.history_shift[3] > 0.0f && h->cloud_sun ? 1.0f : 0.0f;
		}
	}

	/* The fog volumes are cycled (the last field), unlike the render targets (Aeron_BeginComposePass),
	 * because it measurably helps: on an XWA flight frame (M4 Pro), their copies take 84 MB and save 0.05 ms
	 * of the 5.7 ms frame, the render targets' copies 700 MB for under 0.02 ms. */
	const AeronComputeTextureBinding lit[3] = { { h->lit[write], 0, 0, 1 },
												{ s->fog_spot, 0, 0, 1 },
												{ h->sun[write], 0, 0, 1 } };
	AeronComputePass* pass = Aeron_BeginComputePass(&(AeronComputePassDesc) {
		.command_buffer = cmd,
		.write_textures = lit,
		.write_texture_count = cloud_sun ? 3u : 2u,
		.debug_label = "Fog volume light",
	});
	if (!pass) {
		s->fog_volume_active = 0;
		return;
	}
	Aeron_BindComputePipeline(pass, s->fog_light_pipe[cloud_sun]);
	Aeron_BindComputeTextureSampler(pass, 0, noise, s->fog_noise_sampler);
	/* Read only when the history is valid. */
	Aeron_BindComputeTextureSampler(pass, 1, h->lit[h->read], s->fog_history_sampler);
	/* Read only when the map was drawn this frame. */
	Aeron_BindComputeTextureSampler(pass, 2, sun_shadow, s->shadow_depth_sampler);
	if (cloud_sun) {
		/* The shader only reads this when the history is valid and the sun lit
		 * the clouds in it. */
		Aeron_BindComputeTextureSampler(pass, 3, h->sun[h->read], s->fog_history_sampler);
	}
	/* The clusters built for this view. The shader reads nothing from them
	 * when there are no point lights. */
	Aeron_BindComputeStorageBuffer(pass, 0, s->point_light_buffer);
	Aeron_BindComputeStorageBuffer(pass, 1, s->cluster_data_buffer);
	Aeron_BindComputeUniformData(pass, 0, &light, sizeof light);
	Aeron_BindComputeUniformData(pass, 1, &s->cluster_uniform, sizeof s->cluster_uniform);
	/* Each thread does FOG_LIGHT_CELLS cells of a column. */
	Aeron_DispatchCompute(pass, (dims[0] + 3u) / 4u, (dims[1] + 3u) / 4u,
						  (dims[2] / FOG_LIGHT_CELLS + 3u) / 4u);
	Aeron_EndComputePass(pass);

	/* The spot lights averaged over frames: the previous frame of this
	 * view, at the same point of the world. */
	struct {
		AeronSceneFogGPU fog;
		AeronSceneFogGPU history;
		float history_shift[4];
		float params[4];
	} spot;

	memset(&spot, 0, sizeof spot);
	spot.fog = light.fog;
	spot.params[0] = FOG_SPOT_WEIGHT;
	spot.params[1] = FOG_SHADOW_WEIGHT;
	if (h->frame && h->frame + 1u == s->ao_frame) {
		spot.history = h->mapping;
		for (int axis = 0; axis < 3; ++axis) {
			spot.history_shift[axis] = (float)(f->world_origin[axis] - h->world_origin[axis]);
		}
		spot.history_shift[3] = 1.0f;
	}
	AeronComputeTextureBinding average = { h->spot[write], 0, 0, 1 };
	pass = Aeron_BeginComputePass(&(AeronComputePassDesc) {
		.command_buffer = cmd,
		.write_textures = &average,
		.write_texture_count = 1,
		.debug_label = "Fog volume spot lights",
	});
	if (!pass) {
		s->fog_volume_active = 0;
		return;
	}
	Aeron_BindComputePipeline(pass, s->fog_spot_pipe);
	/* Read only when the previous frame can be. */
	Aeron_BindComputeTextureSampler(pass, 0, h->spot[h->read], s->fog_history_sampler);
	Aeron_BindComputeStorageTexture(pass, 0, s->fog_spot);
	Aeron_BindComputeUniformData(pass, 0, &spot, sizeof spot);
	Aeron_DispatchCompute(pass, (dims[0] + 7u) / 8u, (dims[1] + 7u) / 8u, dims[2]);
	Aeron_EndComputePass(pass);

	struct {
		AeronSceneFogGPU fog;
		/* See scene_fog_integrate.comp integrate_params, integrate_clouds
		 * and integrate_sun. */
		float params[4];
		float clouds[4];
		float sun[4];
		float world_to_cube[3][4];
	} integrate;

	memset(&integrate, 0, sizeof integrate);
	integrate.fog = light.fog;
	integrate.params[0] = f->start > 0.0f ? f->start : 0.0f;
	integrate.params[1] = fog_volume_end(s);
	integrate.params[2] = cloud_extra;
	integrate.params[3] = clouds ? f->clouds_range : 0.0f;
	if (clouds && s->fog_layer_set) {
		integrate.clouds[0] = f->clouds_coverage * s->fog_cloud_extra / cloud_extra;
		integrate.clouds[1] = f->layer_clouds_coverage * s->fog_layer_cloud_extra / cloud_extra;
	}

	memcpy(integrate.world_to_cube, light.world_to_cube, sizeof integrate.world_to_cube);
	integrate.sun[0] = light.sun_shadow_params[0] > 0.0f && light.fog.color[3] > 0.0f ? 1.0f : 0.0f;

	const AeronComputeTextureBinding sums[2] = { { s->fog_volume, 0, 0, 1 }, { s->fog_lights, 0, 0, 1 } };
	pass = Aeron_BeginComputePass(&(AeronComputePassDesc) {
		.command_buffer = cmd,
		.write_textures = sums,
		.write_texture_count = 2,
		.debug_label = "Fog volume integration",
	});
	if (!pass) {
		s->fog_volume_active = 0;
		return;
	}
	Aeron_BindComputePipeline(pass, s->fog_integrate_pipe[cloud_sun]);
	Aeron_BindComputeTextureSampler(
		pass, 0, specular ? s->pbr_environment.specular : AeronSceneInternal_WhiteCubeTexture(),
		specular ? s->pbr_environment.sampler : s->pbr_sampler);
	Aeron_BindComputeStorageTexture(pass, 0, h->lit[write]);
	Aeron_BindComputeStorageTexture(pass, 1, h->spot[write]);
	if (cloud_sun) {
		Aeron_BindComputeStorageTexture(pass, 2, h->sun[write]);
	}
	Aeron_BindComputeUniformData(pass, 0, &integrate, sizeof integrate);
	Aeron_DispatchCompute(pass, (dims[0] + 7u) / 8u, (dims[1] + 7u) / 8u, 1u);
	Aeron_EndComputePass(pass);

	if (clouds) {
		if (!s->fog_picture_inputs) {
			s->fog_picture_inputs = calloc(1, sizeof *s->fog_picture_inputs);
		}
		struct AeronSceneFogPictureInputs* in = s->fog_picture_inputs;
		if (in) {
			in->set = 1;
			in->light = light;
			memcpy(in->path_params, integrate.params, sizeof in->path_params);
			memcpy(in->path_averages, integrate.clouds, sizeof in->path_averages);
			in->noise = noise;
			in->cloud_sun = cloud_sun;
		}
	} else {
		AeronComputeTextureBinding fine = { s->fog_volume_fine, 0, 0, 1 };
		pass = Aeron_BeginComputePass(&(AeronComputePassDesc) {
			.command_buffer = cmd,
			.write_textures = &fine,
			.write_texture_count = 1,
			.debug_label = "Fog volume upsampling",
		});
		if (!pass) {
			s->fog_volume_active = 0;
			return;
		}
		Aeron_BindComputePipeline(pass, s->fog_upsample_pipe);
		Aeron_BindComputeStorageTexture(pass, 0, s->fog_volume);
		Aeron_BindComputeUniformData(pass, 0, &light.fog, sizeof light.fog);
		Aeron_DispatchCompute(pass, (dims[0] + 7u) / 8u, (dims[1] + 7u) / 8u, 1u);
		Aeron_EndComputePass(pass);
	}

	h->read = write;
	h->frame = s->ao_frame;
	h->clouds = clouds;
	h->cloud_sun = cloud_sun;
	h->mapping = light.fog;
	memcpy(h->world_origin, f->world_origin, sizeof h->world_origin);
	h->time = f->time;
}

AeronTexture* AeronSceneFogVolume_Texture(const AeronScene3D* s) {
	if (!s->fog_volume_active) {
		return s->fog_volume_placeholder;
	}
	return fog_has_clouds(s) ? s->fog_volume : s->fog_volume_fine;
}

AeronTexture* AeronSceneFogVolume_Ships(const AeronScene3D* s) {
	return fog_ships_ready(s) ? s->fog_history[s->current_view].ships : s->fog_volume_placeholder;
}

void AeronSceneFogVolume_Bind(const AeronScene3D* s, AeronRenderPass* pass, AeronShaderStage stage) {
	AeronTexture* texture = AeronSceneFogVolume_Texture(s);
	if (texture) {
		Aeron_BindStorageTexture(pass, stage, 0, texture);
	}
}

void AeronSceneFogVolume_Release(AeronScene3D* s) {
	fog_volume_release_textures(s);
	Aeron_DestroyTexture(s->fog_volume_placeholder);
	Aeron_DestroyTexture(s->fog_noise);
	Aeron_DestroyTexture(s->fog_noise_octaves);
	Aeron_DestroyTexture(s->fog_noise_evolving);
	Aeron_DestroyComputePipeline(s->fog_noise_pipe);
	Aeron_DestroySampler(s->fog_noise_sampler);
	Aeron_DestroySampler(s->fog_history_sampler);
	for (int sun = 0; sun < 2; ++sun) {
		Aeron_DestroyComputePipeline(s->fog_light_pipe[sun]);
		Aeron_DestroyComputePipeline(s->fog_integrate_pipe[sun]);
		s->fog_light_pipe[sun] = NULL;
		s->fog_integrate_pipe[sun] = NULL;
		Aeron_DestroyComputePipeline(s->fog_picture_pipe[sun]);
		Aeron_DestroyComputePipeline(s->fog_ships_pipe[sun]);
		s->fog_picture_pipe[sun] = NULL;
		s->fog_ships_pipe[sun] = NULL;
	}
	Aeron_DestroyComputePipeline(s->fog_ship_depths_pipe);
	s->fog_ship_depths_pipe = NULL;
	free(s->fog_picture_inputs);
	s->fog_picture_inputs = NULL;
	Aeron_DestroyComputePipeline(s->fog_upsample_pipe);
	Aeron_DestroyComputePipeline(s->fog_spot_pipe);
	s->fog_volume_placeholder = NULL;
	s->fog_noise = NULL;
	s->fog_noise_octaves = NULL;
	s->fog_noise_evolving = NULL;
	s->fog_noise_pipe = NULL;
	memset(&s->fog_noise_made, 0, sizeof s->fog_noise_made);
	s->fog_noise_sampler = NULL;
	s->fog_history_sampler = NULL;
	s->fog_upsample_pipe = NULL;
	s->fog_spot_pipe = NULL;
	s->fog_volume_tried = 0;
	s->fog_volume_failed = 0;
	s->fog_volume_active = 0;
}
