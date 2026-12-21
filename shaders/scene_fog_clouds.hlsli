/* These functions give how much cloud there is at a point in the fog, and how
 * the sun lights it. The fog volume's first pass (scene_fog_light_impl.hlsli)
 * and the picture pass (scene_fog_picture_impl.hlsli) use the same uniform
 * block, FogVolumeLight. */

#include "scene_fog.hlsli"

cbuffer FogVolumeLight : register(b0, space2)
{
    SceneFog fog;
    /* World to the specular cube's frame, in rows. */
    float4 world_to_cube[3];
    /* xyz: where the scene's origin is in the noise, in tiles; w: tiles per
     * world unit (0: no clouds). */
    float4 clouds_noise;
    /* x and y hold the noise values where a cloud's edge starts and ends.
     * With a layer, z and w hold the density of the base fog's clouds and of
     * the layer's clouds, divided by the larger of the two. */
    float4 clouds_shape;
    /* x is the detail, and y is the clouds' range in world units. z is where
     * this frame samples in each of the volume's cells, from 0 to 1. w is the
     * weight of this frame in the blend with the previous one. */
    float4 clouds_params;
    /* xyz: the offset from this frame's scene space to the previous
     * frame's; w: 1 when the previous frame can be read. */
    float4 history_shift;
    /* The previous frame's fog. Only its volume fields are set. */
    SceneFog history;
    /* x: the strength of the point lights in the fog, divided by 4 pi for
     * the phase function (0: off); y: 1 / the distance from the camera
     * over which they fade in (huge: no fade). */
    float4 lights_params;
    /* xy: where this frame's line for the spot lights is in its column,
     * across and down, from -0.5 to 0.5 of a column; z: where in its cell
     * the shadow test is, from 0 to 1. */
    float4 spot_jitter;
    /* Scene space to the fog's shadow map: xy from -1 to 1 across it, z
     * from 0 to 1 toward the light. */
    row_major float4x4 sun_shadow;
    /* x: 1 when the map was drawn this frame, y: the depth bias. */
    float4 sun_shadow_params;
    /* This is only set with a layer. x and y hold the clouds' coverage in the
     * base fog and in the layer. z and w hold the noise value in the middle
     * of a cloud's edge, in the same order. */
    float4 clouds_layer;
    /* This and clouds_sun_fog are only set with FOG_CLOUD_SUN. x is the
     * density that the densest clouds add, and y is how far toward the sun
     * the clouds are sampled, in world units. */
    float4 clouds_sun;
    /* With a layer, the thicker of the two fogs shadows its clouds. x is its
     * optical depth toward the sun per unit of layer position, and y is the
     * most that it can be. z is 0 when that fog is the base fog, 1 when it is
     * the layer, and -1 when the sun is on the thick fog's side, so that it
     * always crosses the most fog. w is 1 when the previous frame's sunlight
     * can be read. */
    float4 clouds_sun_fog;
    /* xyz is how far the clouds' detail has moved from the large shapes, in
     * tiles of the detail (fog.c fog_noise_evolve). */
    float4 clouds_detail_shift;
    /* xyz is the direction of each of the noise's axes in the world (fog.c
     * fog_noise_axes). */
    float4 noise_axes[3];
};

Texture3D<float>    g_noise            : register(t0, space0);
SamplerState        g_noise_sampler    : register(s0, space0);

/* These must match the values in fog.c. */
#define FOG_CLOUD_EDGE 0.5f
#define FOG_CLOUD_EDGE_MAX 0.1f
#define FOG_CLOUD_EDGE_MIN 0.0005f

/* This must match the value in fog.c. */
#define FOG_NOISE_FEATURES 4.0f
#define FOG_NOISE_SIZE 64.0f

/* Cells behind fog of this optical depth are skipped. */
#define FOG_HIDDEN_DEPTH 6.0f
/* Each sample of the clouds also takes this many samples toward the sun. */
#define FOG_SUN_TAPS 2
/* A sample toward the sun stands for a whole step, and most steps have both
 * clouds and clear space. So the edges of the clouds are wider for it: by this
 * much, in noise values, for a step as long as a cloud. It also reads the copy
 * of the noise whose texels are about FOG_SUN_NOISE of the step wide. Without
 * these, the shadows were too dark and too sharp. */
#define FOG_SUN_SOFT 0.27f
#define FOG_SUN_NOISE 0.25f
/* The sun lights the clouds in the fog's own colour, so they look the same
 * whether that colour is dark or bright. FOG_CLOUD_SUNLIGHT is how much light
 * the sun adds, and FOG_CLOUD_AMBIENT is how much a cloud in the sun has
 * without it, both relative to the fog's colour. The sum must stay above 1,
 * because clouds as bright as the fog around them look flat. */
#define FOG_CLOUD_SUNLIGHT 2.0f
#define FOG_CLOUD_AMBIENT 0.4f
/* This makes clouds brighter when the camera looks toward the sun
 * (Henyey-Greenstein g). */
#define FOG_CLOUD_ANISOTROPY 0.5f
/* Light that scatters several times in a cloud goes deeper into it and comes
 * out in every direction. These are its strength, relative to light that
 * scatters once in all directions, and the share of the cloud's density that
 * it sees. */
#define FOG_CLOUD_MULTIPLE 1.0f
#define FOG_CLOUD_MULTIPLE_DENSITY 0.35f
/* The clouds block this many times more sunlight than their density says.
 * Without it, the side in the shadow is almost as bright as the side in the
 * sun, and the clouds look flat. */
#define FOG_CLOUD_SHADOW 2.0f
/* The light without the sun comes from all around, so the clouds' shadows only
 * darken it down to this share. Without this limit, thick clouds turn black. */
#define FOG_CLOUD_SHADOW_LEAST 0.5f

/* Returns half the width of a cloud's edge, in noise values. This must match
 * fog_cloud_edges in fog.c. */
float cloud_edge(float coverage)
{
    return min(FOG_CLOUD_EDGE * min(coverage, 1.0f - coverage), FOG_CLOUD_EDGE_MAX);
}

/* Returns the noise values where a cloud's edge starts and ends, for a fog
 * with a layer. `x` is the layer position, from 0 to 1. The values move from
 * the base fog's to the layer's. The clouds then get smaller and break up
 * toward a side without clouds, and none are left there (fog.c
 * fog_cloud_middle). */
float2 cloud_layer_edges(float x)
{
    float middle = lerp(clouds_layer.z, clouds_layer.w, x);
    float edge   = max(cloud_edge(lerp(clouds_layer.x, clouds_layer.y, x)), FOG_CLOUD_EDGE_MIN);
    return float2(middle - edge, middle + edge);
}

/* Returns true when no value of the noise gives a cloud at layer position
 * `x`. */
bool cloud_layer_empty(float x)
{
    return lerp(clouds_shape.z, clouds_shape.w, x) <= 0.0f ||
           cloud_layer_edges(x).x >= 1.0f + 0.5f * clouds_params.x;
}

/* A place in the clouds. */
struct CloudPoint
{
    /* The place in the noise, in tiles. */
    float3 noise;
    /* The layer position. It isn't limited to 0 to 1. */
    float  layer;
};

/* Returns how far `direction` goes in the noise, in tiles, and in the layer. */
CloudPoint cloud_direction(float3 direction)
{
    CloudPoint result;
    result.noise = float3(dot(direction, noise_axes[0].xyz), dot(direction, noise_axes[1].xyz),
                          dot(direction, noise_axes[2].xyz)) * clouds_noise.w;
    result.layer = dot(direction, fog.layer_plane.xyz);
    return result;
}

/* Returns the camera's place. */
CloudPoint cloud_camera()
{
    CloudPoint result = cloud_direction(fog.volume_origin.xyz);
    result.noise += clouds_noise.xyz;
    result.layer = fog.layer_plane.w;
    return result;
}

/* Returns the place that is `distance` from `from` along `direction`. */
CloudPoint cloud_move(CloudPoint from, CloudPoint direction, float distance)
{
    CloudPoint result;
    result.noise = from.noise + direction.noise * distance;
    result.layer = from.layer + direction.layer * distance;
    return result;
}

/* Returns the mip level of the noise whose texels are as wide as `width`, in
 * tiles. It can be below 0. */
float noise_mip(float width)
{
    return log2(max(width * FOG_NOISE_SIZE, 1.0e-30f));
}

/* Returns how much is left of the clouds at `distance` from the camera. They
 * fade out past 70% of their range. */
float cloud_fade(float distance)
{
    return 1.0f - smoothstep(0.7f * clouds_params.y, clouds_params.y, distance);
}

/* Returns how much cloud there is at `at`, from 0 to 1, without cloud_fade. The
 * noise's values are spread evenly from 0 to 1, so the fraction `coverage`
 * of space is above 1 - coverage, and that space is inside the clouds. The
 * detail is the same noise at 4 times the frequency, and makes their edges
 * ragged. `detailed` is false to leave out the detail. `mip` is the noise's mip
 * level (noise_mip). `soft` makes the clouds' edges wider on both sides, in
 * noise values. */
float cloud_amount(CloudPoint at, bool detailed, float mip, float soft)
{
    float2 edges   = clouds_shape.xy;
    float  density = 1.0f;
    [branch] if (scene_fog_layer_on(fog)) {
        float x = saturate(at.layer);
        edges   = cloud_layer_edges(x);
        density = lerp(clouds_shape.z, clouds_shape.w, x);
        if (density <= 0.0f || edges.x >= 1.0f + 0.5f * clouds_params.x)
            return 0.0f;
    }
    edges += float2(-soft, soft);
    float n = g_noise.SampleLevel(g_noise_sampler, at.noise, max(mip, 0.0f));
    /* The detail can't add a cloud here. */
    if (n + 0.5f * clouds_params.x <= edges.x)
        return 0.0f;
    [branch] if (detailed && n - 0.5f * clouds_params.x < edges.y) {
        float3 place  = at.noise * 4.0f + float3(0.37f, 0.61f, 0.13f) - clouds_detail_shift.xyz;
        /* The detail's texels are 4 times smaller, which is 2 mip levels. */
        float  detail = g_noise.SampleLevel(g_noise_sampler, place, max(mip + 2.0f, 0.0f));
        n += clouds_params.x * (detail - 0.5f);
    }
    return density * smoothstep(edges.x, edges.y, n);
}

/* Returns the optical depth of the fog between a point at layer position `x`
 * and the sun, less what both fogs have in common. The light that reaches the
 * ships isn't dimmed by the fog, so only the difference counts. */
float sun_fog_depth(float x)
{
    if (!scene_fog_layer_on(fog) || clouds_sun_fog.z < 0.0f)
        return clouds_sun_fog.y;
    float own = scene_fog_layer_share_integral(x);
    return min(clouds_sun_fog.x * (clouds_sun_fog.z > 0.0f ? x - own : 0.5f - own), clouds_sun_fog.y);
}

/* Returns the optical depth of the clouds between `at` and the sun, multiplied
 * by FOG_CLOUD_SHADOW, without cloud_fade. The steps get longer away from `at`,
 * and each sample is in the middle of its step. When the samples moved from
 * frame to frame, their differences showed as a moire pattern on the clouds
 * while the camera moved. */
float sun_cloud_depth(CloudPoint at, float mip)
{
    CloudPoint sun   = cloud_direction(fog.sun_direction.xyz);
    float      depth = 0.0f;
    float      near  = 0.0f;
    [unroll] for (int i = 1; i <= FOG_SUN_TAPS; i++) {
        float share = (float)i / (float)FOG_SUN_TAPS;
        float far   = clouds_sun.y * share * share;
        float tiles = (far - near) * clouds_noise.w;
        depth += (far - near) * cloud_amount(cloud_move(at, sun, 0.5f * (near + far)), false,
                                             max(mip, noise_mip(FOG_SUN_NOISE * tiles)),
                                             FOG_SUN_SOFT * FOG_NOISE_FEATURES * tiles);
        near = far;
    }
    return FOG_CLOUD_SHADOW * clouds_sun.x * depth;
}

/* Returns how much light that scatters once in a cloud goes toward the camera,
 * relative to light that scatters equally in all directions. `direction` goes
 * from the camera to the cloud. */
float cloud_forward(float3 direction)
{
    const float g    = FOG_CLOUD_ANISOTROPY;
    float       base = 1.0f + g * g - 2.0f * g * dot(direction, fog.sun_direction.xyz);
    return (1.0f - g * g) / (base * sqrt(base));
}

/* Returns the light that the sun adds to a cloud, relative to the fog's
 * colour. `once` and `multiple` are the shares of the sunlight that reach the
 * cloud, for light that scatters once and for light that scatters several
 * times. */
float cloud_light(float forward, float once, float multiple)
{
    return FOG_CLOUD_SUNLIGHT * (forward * once + FOG_CLOUD_MULTIPLE * multiple);
}

/* This is what a cell holds of the clouds. `sun` is g_sun. */
struct CloudCell
{
    float  amount;
    float4 sun;
};

CloudCell no_clouds()
{
    CloudCell cell;
    cell.amount = 0.0f;
    cell.sun    = float4(0.0f, 1.0f, 1.0f, 0.0f);
    return cell;
}

/* Returns a cell with this `amount` of cloud, lit by the sun at `at`. `fade` is
 * cloud_fade there. */
CloudCell cloud_lit(float amount, CloudPoint at, float fade, float forward, float mip)
{
    CloudCell cell = no_clouds();
    cell.amount    = amount;
#if FOG_CLOUD_SUN
    float  clouds  = sun_cloud_depth(at, mip) * fade;
    float  fog_tau = sun_fog_depth(at.layer);
    float2 through = exp(-clouds * float2(1.0f, FOG_CLOUD_MULTIPLE_DENSITY));
    float2 reaches = through * exp(-fog_tau * float2(1.0f, FOG_CLOUD_MULTIPLE_DENSITY));
    /* Deep in thick fog, where no sunlight gets, the clouds are lit like the
     * fog around them. Otherwise they would be dark patches in it. */
    float  ambient = lerp(1.0f, FOG_CLOUD_AMBIENT, exp(-fog_tau * FOG_CLOUD_MULTIPLE_DENSITY));
    float  shade   = lerp(FOG_CLOUD_SHADOW_LEAST, 1.0f, through.y);
    cell.sun       = float4(cell.amount * cloud_light(forward, reaches.x, reaches.y), through.x, shade,
                            ambient * cell.amount * shade);
#endif
    return cell;
}

/* Returns true when a cell has no clouds and no shadows of clouds, for a fog
 * with a layer. `side` is half of the range of layer positions that the cell
 * covers, and `x` is the layer position of its middle. */
bool cell_far_from_clouds(float x, float side)
{
    /* Shadows can reach a cell without clouds, from the clouds toward the sun. */
    float sun = clouds_sun.y * dot(fog.sun_direction.xyz, fog.layer_plane.xyz);
    return cloud_layer_empty(saturate(x - side + min(sun, 0.0f))) &&
           cloud_layer_empty(saturate(x + side + max(sun, 0.0f)));
}

/* Returns true when a cell can't have visible clouds, for a fog with a layer.
 * This is most of the volume when the clouds are only on one side of the
 * layer. `near` and `far` are the view depths of the cell's ends, `x` is the
 * layer position of its middle, and `covered` is the range of layer positions
 * that it covers. */
bool cell_cloudless(float3 ray, float stretch, float near, float far, float x, float covered)
{
    if (cell_far_from_clouds(x, 0.5f * max(covered, abs(dot(ray, fog.layer_plane.xyz)) * (far - near))))
        return true;
    /* Less than 1% of the light behind this much fog gets through. */
    return near * stretch >= clouds_params.y ||
           scene_fog_layer_depth(fog, ray * near, near * stretch) > FOG_HIDDEN_DEPTH;
}
