/* The fog volume's second pass (fog.c): walks each column of cells from the
 * camera and adds them up.
 *
 * The lit cells (scene_fog_light.comp) only hold the point lights and how much
 * cloud they have. This pass adds the fog's own colour. The fog outside the
 * clouds has a formula, so this pass adds it exactly, up to where it stops.
 *
 * In each output cell, rgb is the light the fog adds between the camera and
 * the cell's far boundary, and a is the optical depth up to there. A cell
 * with radiance L and optical depth tau adds L * (1 - exp(-tau)), times the
 * transmittance in front of it. This is exact when the density and the
 * radiance are constant in the cell.
 *
 * With a layer, the draws compute the fog's depth themselves (scene_fog.hlsli,
 * "The layer"). So a only holds the clouds' optical depth, and rgb holds the
 * fog's colour, which is its light divided by what it hides. The fog's depth
 * is still needed here, to know how much each cell adds to the colour.
 *
 * It also adds up the point lights alone, for the whole column, in g_lights. The
 * picture for the sky (scene_fog_picture_impl.hlsli) takes them from there. */

#include "scene_fog_path.hlsli"

cbuffer FogVolumeIntegrate : register(b0, space2)
{
    SceneFog fog;
    /* These are `params` and `averages` in scene_fog_path.hlsli. */
    float4 integrate_params;
    float4 integrate_clouds;
    /* x is 1 when ships shadow the sun. */
    float4 integrate_sun;
    /* These rows turn a world direction into the specular cube's frame. */
    float4 world_to_cube[3];
};

TextureCube<float4> g_specular         : register(t0, space0);
SamplerState        g_specular_sampler : register(s0, space0);
Texture3D<float4>   g_lit    : register(t1, space0);
/* The spot lights' radiance in rgb, and in a the share of the cell that
 * the sun lights when ships shadow it, both averaged over frames
 * (scene_fog_spot.comp). */
Texture3D<float4>   g_spot   : register(t2, space0);
#if FOG_CLOUD_SUN
/* This is the sunlight on the clouds (scene_fog_light_impl.hlsli g_sun). */
Texture3D<float4>   g_sun    : register(t3, space0);
#endif
RWTexture3D<float4> g_volume : register(u0, space1);
/* rgb is the light that the point lights add in the whole column, and a is the
 * share of the light behind the column that its fog hides. */
RWTexture2D<float4> g_lights : register(u1, space1);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint3 size = (uint3)fog.volume_size.xyz;
    if (any(id.xy >= size.xy))
        return;
    float3 ray           = scene_fog_volume_ray(fog, ((float2)id.xy + 0.5f) / (float2)size.xy);
    float  stretch       = length(ray);
    float3 sun           = scene_fog_sun(fog, ray / stretch);
    float3 sky           = 0.0f.xxx;
    [branch] if (fog.params.z > 0.0f) {
        float3 local = float3(dot(ray, world_to_cube[0].xyz), dot(ray, world_to_cube[1].xyz),
                              dot(ray, world_to_cube[2].xyz));
        sky = max(g_specular.SampleLevel(g_specular_sampler, normalize(local), fog.params.w).rgb, 0.0f);
    }
    float3 color         = scene_fog_ambient(fog, sky);
    float3 light         = float3(0.0f, 0.0f, 0.0f);
    float3 lights        = float3(0.0f, 0.0f, 0.0f);
    float  transmittance = 1.0f;
    float  depth         = 0.0f;
    float  near          = 0.0f;
    bool   layer         = scene_fog_layer_on(fog);
    /* This is how fast the layer position changes along the column. */
    float   rate         = dot(ray, fog.layer_plane.xyz) / stretch;
    FogPath path         = fog_path_start(fog, integrate_params, rate);
    /* `plain` is the darkest cell colour so far, which is close to the fog's
     * colour without lights. */
    float3 plain         = float3(1.0e30f, 1.0e30f, 1.0e30f);
    float  clouds        = 0.0f;
    /* Far away, a cell can be much taller than the transition to the layer.
     * If each cell only used the column's centre line, the edge of the layer
     * would show the columns as steps. So each cell widens the transition by
     * the range of layer positions that it covers. */
    float  spread        = scene_fog_layer_column_spread(fog);
    for (uint k = 0; k < size.z; k++) {
        float  far_depth = scene_fog_boundary_depth(fog, (float)k + 1.0f);
        float  far       = far_depth * stretch;
        float4 cell      = g_lit.Load(int4(id.xy, k, 0));
        float4 spot      = g_spot.Load(int4(id.xy, k, 0));
        float3 points    = cell.rgb + spot.rgb;
        /* This is the share of the sunlight that ships let through. */
        float  ships     = integrate_sun.x > 0.0f ? spot.a : 1.0f;
#if FOG_CLOUD_SUN
        float4 sunlight  = g_sun.Load(int4(id.xy, k, 0));
        float  shade     = cloud_shade(fog, integrate_params.z, cell.a, sunlight,
                                       fog.layer_plane.w + 0.5f * (near + far) * rate);
        cell.rgb         = points + color * shade + sun * (ships * sunlight.y);
#else
        cell.rgb         = points + color + sun * ships;
#endif
        /* Widen the transition around its middle, from 1 to
         * sqrt(1 + covered^2). */
        float   covered  = spread * far_depth;
        float   narrow   = rsqrt(1.0f + covered * covered);
        float   x_near   = (fog.layer_plane.w + near * rate - 0.5f) * narrow + 0.5f;
        float   x_far    = (fog.layer_plane.w + far * rate - 0.5f) * narrow + 0.5f;
        FogStep added    = fog_path_step(fog, integrate_params, integrate_clouds, path, near, far, x_near, x_far);
        float   tau      = added.fog + added.clouds * cell.a;
        clouds += added.clouds * cell.a;
#if FOG_CLOUD_SUN
        /* The sun only lights the clouds' part of the cell. */
        cell.rgb += color * (ships * sunlight.x * added.clouds / max(tau, 1.0e-9f));
#endif
        float  kept    = exp(-tau);
        light         += transmittance * cell.rgb * (1.0f - kept);
        lights        += transmittance * points * (1.0f - kept);
        transmittance *= kept;
        depth         += tau;
        float4 stored  = float4(light, depth);
        if (layer) {
            /* Where the fog hides nothing, this gives `plain` instead of
             * dividing by 0. The draws blend such cells with their
             * neighbours, which can have fog, so they need a valid colour. */
            plain  = min(plain, cell.rgb);
            stored = float4((light + plain * 1.0e-3f) / (1.0f - transmittance + 1.0e-3f), clouds);
        }
        g_volume[uint3(id.xy, k)] = stored;
        near = far;
    }
    g_lights[id.xy] = float4(lights, 1.0f - transmittance);
}
