/* These functions follow a path away from the camera in steps, and give the
 * optical depth of the fog in each step and how much the clouds shade it. The
 * integration pass (scene_fog_integrate_impl.hlsli) and the picture pass
 * (scene_fog_picture_impl.hlsli) use them.
 *
 * Two of the arguments come from the passes' uniforms (fog.c):
 * - `params`: x is the clear space around the camera, and y is where the fog
 *   stops (0: never), both in world units. z is the density that clouds add to
 *   the fog. With a layer, it's the larger of the two fogs' values. w is the
 *   clouds' range in world units.
 * - `averages` is only set with a layer. x and y hold the average density of
 *   the base fog's clouds and of the layer's clouds. Only their ratio is
 *   used. */

#include "scene_fog.hlsli"

/* Only a fog with a layer uses these. x is for the base fog and y is for the
 * layer. */
struct FogPath
{
    /* This is how much of the path so far is in each fog. */
    float2 lengths;
    /* This is how much of the path can be in each fog before that fog stops. */
    float2 limits;
    float2 cloud_limits;
};

struct FogStep
{
    /* This is the optical depth of the fog outside the clouds. */
    float fog;
    /* This is the clouds' optical depth if they filled the step. */
    float clouds;
};

/* Returns a path that starts at the camera. `rate` is how fast the layer
 * position changes along it. */
FogPath fog_path_start(SceneFog fog, float4 params, float rate)
{
    FogPath path;
    path.lengths = float2(0.0f, 0.0f);
    path.limits  = scene_fog_layer_limits(fog, rate);
    /* The clouds fade out near the horizon over the same angle as the fog.
     * Their own range can be much longer, so scaling it by the same factor
     * would leave a sharp line. This starts like the fog's limit, then
     * rises to the full range. */
    float2 full       = path.limits / max(fog.layer_params.y, 1.0e-6f);
    path.cloud_limits = min(min(fog.layer_params.y, params.w) * full / max(1.0f - full, 1.0e-6f), params.w);
    return path;
}

/* Returns the average density between distances a and b along a ray, as a
 * fraction of the full density, when it rises from 0 at the camera to full
 * at distance `start`. */
float start_share(float a, float b, float start)
{
    if (start <= 0.0f || a >= start)
        return 1.0f;
    float fa = a * a / (2.0f * start);
    float fb = b < start ? b * b / (2.0f * start) : b - 0.5f * start;
    return (fb - fa) / max(b - a, 1.0e-6f);
}

/* Returns the fraction of the distance from a to b along a ray that is before
 * the fog stops. */
float range_share(float a, float b, float range)
{
    if (range <= 0.0f)
        return 1.0f;
    return saturate((range - a) / max(b - a, 1.0e-6f));
}

/* Continues the path from distance `near` to distance `far`. `x_near` and
 * `x_far` are the layer positions there. */
FogStep fog_path_step(SceneFog fog, float4 params, float4 averages, inout FogPath path, float near, float far,
                      float x_near, float x_far)
{
    FogStep result;
    float   share = start_share(near, far, params.x);
    if (scene_fog_layer_on(fog)) {
        float  own     = scene_fog_layer_line_share(x_near, x_far);
        float2 added   = (far - near) * float2(own, 1.0f - own);
        /* Each fog only counts until it reaches its limit. */
        float2 counted = min(path.lengths + added, path.limits) - min(path.lengths, path.limits);
        /* The clouds fade with the fog that they are in, so split the
         * step's clouds between the two. */
        float2 split   = added * averages.xy;
        float2 visible = saturate((path.cloud_limits - path.lengths) / max(added, 1.0e-6f));
        float  fade    = dot(split, visible) / max(split.x + split.y, 1.0e-12f);
        path.lengths += added;
        result.fog    = (fog.params.x * counted.x + fog.layer_params.x * counted.y) * share;
        result.clouds = params.z * (far - near) * fade * share;
    } else {
        result.fog    = fog.params.x * range_share(near, far, params.y) * (far - near) * share;
        result.clouds = params.z * (far - near) * share;
    }
    return result;
}

/* Returns how much of the fog's own colour is left in the clouds and in their
 * shadows, without the light that the sun adds. `extra` is the density that the
 * densest clouds add, and `amount` is how much cloud there is, from 0 to 1.
 * `sun` is what g_sun holds (scene_fog_light_impl.hlsli), and `x` is the layer
 * position. A cell can hold dense clouds in thin fog, and the shadows are deeper
 * in the clouds, so each counts by its density. Empty space returns 1. Its
 * colour is blended with the fog next to it when the picture is enlarged, so 0
 * would draw a dark line along the edge of a layer. */
float cloud_shade(SceneFog fog, float extra, float amount, float4 sun, float x)
{
    float density = fog.params.x;
    if (scene_fog_layer_on(fog))
        density = lerp(density, fog.layer_params.x, saturate(x));
    return (density * sun.z + extra * sun.w + 1.0e-12f) / (density + extra * amount + 1.0e-12f);
}
