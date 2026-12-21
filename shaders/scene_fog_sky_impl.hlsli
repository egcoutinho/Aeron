/*
 * This puts the fog in front of the sky (AeronScene_SetFog). Meshes compute
 * their own fog (scene_fog_apply_point), but the sky is made of several
 * draws, so its fog is blended over them once they are done: the sky cube,
 * sun discs, stars, SKY billboards and the overlay. It uses the sky's vertex
 * shader and depth state, so it covers the sky and leaves the meshes alone.
 *
 * The output is the light that the fog adds, and in alpha how much of the sky
 * it hides. It blends with ONE and ONE_MINUS_SRC_ALPHA.
 *
 * The sky is seen through all of the fog. Without the volume, the fog hides
 * fog.params.y of it. With a layer, this depends on the direction instead.
 * With the volume, the sky's light goes through the volume, clouds included,
 * then through the fog past it. A fog that never stops hides the sky
 * completely.
 *
 * This runs for each pixel of the sky at the full resolution, so it only
 * computes the fog's own colour where there is fog past the volume. The volume
 * usually reaches the end of the fog.
 *
 * Four shaders include this file. SCENE_FOG_LAYER is 1 for a fog with a layer,
 * and FOG_SKY_PICTURE is 1 when the fog in front of the sky is in g_picture,
 * which is the case when it has clouds (scene_fog_picture_impl.hlsli). Code
 * that a shader contains but doesn't run still slows it down: testing for a
 * layer took 0.035 ms at 3840x2160, and testing for the picture 0.05 ms at
 * 3108x1748.
 */

#include "scene_fog.hlsli"

cbuffer FogSkyPS : register(b0, space3)
{
    SceneFog fog;
    /* These rows turn a world direction into the specular cube's frame. */
    float4 world_to_cube[3];
    /* xy is the size of g_picture. */
    float4 picture_size;
};

TextureCube<float4> g_specular : register(t0, space2);
SamplerState        g_sampler  : register(s0, space2);
#if FOG_SKY_PICTURE
Texture2D<float4>   g_picture         : register(t1, space2);
SamplerState        g_picture_sampler : register(s1, space2);
#else
/* The fog volume is storage texture 0. */
Texture3D<float4>   g_fog_volume : register(t1, space2);
#endif

/* Fog past the volume with a smaller optical depth than this takes the colour
 * of the fog in the volume. It hides 0.1% of the sky at most, so the
 * difference can't be seen. */
#define FOG_SKY_LEAST_PAST 1.0e-3f

/* Returns the fog's own colour along the unit world direction `direction`. */
float3 own_color(float3 direction)
{
    float3 sky = float3(0.0f, 0.0f, 0.0f);
    [branch] if (fog.params.z > 0.0f) {
        float3 local = float3(dot(direction, world_to_cube[0].xyz), dot(direction, world_to_cube[1].xyz),
                              dot(direction, world_to_cube[2].xyz));
        sky = max(g_specular.SampleLevel(g_sampler, local, fog.params.w).rgb, 0.0f);
    }
    return scene_fog_color(fog, direction, sky);
}

#if FOG_SKY_PICTURE
/* Reads g_picture at view point `uv` through a quadratic B-spline, with 4
 * linear reads. A single one would show the picture's pixels as steps on the clouds'
 * edges. */
float4 picture_fog(float2 uv)
{
    float2 size   = picture_size.xy;
    float2 at     = uv * size;
    float2 middle = floor(at) + 0.5f;
    float2 f      = at - middle;
    /* Each read covers half of the middle pixel and one neighbour. The weights
     * of the three pixels are (0.5 - f)^2 / 2, 0.75 - f^2 and (0.5 + f)^2 / 2,
     * so those of the two reads are simply 0.5 - f / 2 and 0.5 + f / 2. */
    float2 low    = 0.5f - 0.5f * f;
    float2 high   = 0.5f + 0.5f * f;
    float2 p0     = (middle - 0.5f * (0.5f - f) * (0.5f - f) / low) / size;
    float2 p1     = (middle + 0.5f * (0.5f + f) * (0.5f + f) / high) / size;
    float4 top    = lerp(g_picture.SampleLevel(g_picture_sampler, p0, 0.0f),
                         g_picture.SampleLevel(g_picture_sampler, float2(p1.x, p0.y), 0.0f), high.x);
    float4 bottom = lerp(g_picture.SampleLevel(g_picture_sampler, float2(p0.x, p1.y), 0.0f),
                         g_picture.SampleLevel(g_picture_sampler, p1, 0.0f), high.x);
    return lerp(top, bottom, high.y);
}
#endif

/* `ray` goes from the camera to a view depth of 1, in world space. */
float4 main(float4 position : SV_Position, float3 ray : TEXCOORD0) : SV_Target
{
    float stretch = length(ray);
    bool  layer   = scene_fog_layer_on(fog);
    /* a is the share of the sky's light that gets through the volume. */
    float4 cells;
#if FOG_SKY_PICTURE
    float2 uv;
    scene_fog_volume_locate(fog, ray, uv);
    cells = picture_fog(uv);
#else
    if (!scene_fog_volume_on(fog)) {
        float3 direction = ray / stretch;
        float  opacity   = layer ? 1.0f - exp(-scene_fog_layer_sky_depth(fog, direction)) : fog.params.y;
        return float4(own_color(direction) * opacity, opacity);
    }
    cells   = scene_fog_volume_read_far(g_fog_volume, fog, ray);
    cells.a = exp(-cells.a);
#endif

    float past;
    if (layer) {
        /* The volume only holds the clouds and the fog's colour. */
        float2 depths = scene_fog_layer_sky_depths(fog, ray, stretch);
        cells.a      *= exp(-depths.x);
        past          = depths.y;
    } else {
        /* A fog that never stops hides all of the sky. */
        float range = fog.sun_direction.w;
        past        = range > 0.0f ? fog.volume_grid.w * max(range - fog.volume_origin.w * stretch, 0.0f)
                                   : kSceneFogNoLimit;
    }
    float  kept  = cells.a;
    float3 light = scene_fog_volume_light(fog, cells, kept);
    [branch] if (past > FOG_SKY_LEAST_PAST) {
        float past_kept = exp(-past);
        light += own_color(ray / stretch) * (kept * (1.0f - past_kept));
        kept  *= past_kept;
    }
    return float4(light, 1.0f - kept);
}
