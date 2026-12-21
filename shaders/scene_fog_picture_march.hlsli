/* These functions follow the line of one pixel through the fog and its clouds,
 * in steps that each sample the clouds once. Two passes use them:
 * scene_fog_picture_impl.hlsli for the fog in front of the sky, and
 * scene_fog_ships_impl.hlsli for the fog in front of ships. Both average their
 * result over frames. */

#include "scene_fog_clouds.hlsli"
#include "scene_fog_path.hlsli"

cbuffer FogPicture : register(b1, space2)
{
    /* These are `params` and `averages` in scene_fog_path.hlsli. */
    float4 path_params;
    float4 path_averages;
    /* A pixel that the previous picture didn't show has no average yet, so its
     * steps are x times shorter than FOG_PICTURE_STEP. y is where this frame
     * samples in each step, as a multiple of 1/16 below 1. z and w are the
     * picture's size. */
    float4 picture_params;
    /* xy is where this frame's lines are in their pixels, from -0.5 to 0.5.
     * z is 1 when the pass can read its result of the previous frame. w is 1
     * when ships shadow the sun. */
    float4 picture_frame;
    /* x is 1 when this frame's ship depths can be read
     * (scene_fog_ship_depths.comp.hlsl). */
    float4 picture_ships;
};

TextureCube<float4> g_specular         : register(t1, space0);
SamplerState        g_specular_sampler : register(s1, space0);
/* rgb is the spot lights' light in each cell. a is the share of the sunlight
 * that ships let through (scene_fog_spot.comp.hlsl). */
Texture3D<float4>   g_spot            : register(t2, space0);
SamplerState        g_spot_sampler    : register(s2, space0);

/* When less light than this gets through the fog in front, what is behind it
 * can't be seen. */
#define FOG_PICTURE_KEPT 0.01f
/* This is the length of a step relative to its distance. With longer steps, the
 * samples miss clouds more often, and the clouds behind show through them. */
#define FOG_PICTURE_STEP 0.1f
/* This is the length of the shortest step, in clouds. The smallest details of
 * the clouds are about 0.06 clouds wide. With 0.2, most samples near the camera
 * missed the thin parts of a cloud, and the average over frames couldn't hide
 * it when the camera moved. Dark areas behind thin clouds were full of noise. */
#define FOG_PICTURE_FIRST_STEP 0.05f
/* A step is also never longer than this many clouds, or than this much of its
 * distance when that is longer. With only FOG_PICTURE_STEP, a step 4 km away was
 * 400 m long. That is half of a 900 m cloud and enough to hide everything behind
 * it, so each frame placed the front of the cloud somewhere else. The average
 * over frames couldn't hide that when the camera moved, and the clouds were
 * covered in blotches. */
#define FOG_PICTURE_CLOUD_STEP 0.1f
#define FOG_PICTURE_FAR_STEP 0.02f
/* When less light than this gets through the clouds in front, that limit grows,
 * because the clouds behind are hard to see. It has to be low: if the limit
 * grows as soon as a cloud starts, lines appear along the edges of clouds. */
#define FOG_PICTURE_LATE 0.25f
#define FOG_PICTURE_MAX_STEPS 1024
/* A step that hides less than this doesn't sample the sunlight. */
#define FOG_PICTURE_HIDDEN 0.002f
/* The average counts each frame the same up to this many frames. After that,
 * this frame's weight stays the same. A longer average has less noise, but the
 * clouds get blurry and the shadows of ships lag behind. Since the steps are
 * short, that is worse than the noise. */
#define FOG_PICTURE_FRAMES 16.0f
/* The average has fewer frames when the camera moves fast through nearby
 * clouds. Otherwise, clouds that the camera has already passed stay in it, and
 * they brighten what is behind them. During the average, the camera moves by up
 * to FOG_PICTURE_PASSED times the distance of the nearby clouds. The average
 * always has at least FOG_PICTURE_LEAST_FRAMES. */
#define FOG_PICTURE_PASSED 0.12f
#define FOG_PICTURE_LEAST_FRAMES 6.0f
/* The clouds' noise is read from the copy whose texels are about this many
 * pixels wide. Finer detail would be lost in the average over frames, and
 * reading it took 0.5 ms longer at 3840x2160. */
#define FOG_PICTURE_NOISE 2.0f
/* The pattern fades out where the clouds slide by up to this many pixels in a
 * frame, and it's gone above that. */
#define FOG_PICTURE_SLIDE 0.25f

/* Returns the position in the previous picture of the point at `distance`
 * along `direction`, and whether that picture shows it. */
bool find_before(float3 direction, float distance, out float2 uv)
{
    float3 p = fog.volume_origin.xyz + direction * distance + history_shift.xyz - history.volume_origin.xyz;
    scene_fog_volume_locate(history, p, uv);
    return picture_frame.z > 0.0f && dot(p, history.volume_forward.xyz) > 0.0f && all(uv >= 0.0f) && all(uv <= 1.0f);
}

/* Returns where the line along `direction` starts in the 16 places to sample
 * in a step, from 0 to 15/16.
 *
 * The cells of this pattern are about as large as the pixels, but they are
 * fixed to directions in the world (on the faces of a cube). So a cloud stays
 * in its cell when the camera turns. With a pattern fixed to the screen, a
 * moving cloud changed cells and missed some of the places, which showed as a
 * flickering grid.
 *
 * Each block of 4x4 cells has all 16 places, in an order that is different in
 * each block. The cells don't line up with the pixels, so a pattern that
 * repeats regularly showed as rings or streaks on the clouds.
 *
 * Without a pattern, thick clouds pulse when the camera is still. But when the
 * camera moves, near clouds slide across the pattern. At some speeds, a cloud
 * then gets the same few places again and again, which showed as rings. So the
 * pattern fades out there (FOG_PICTURE_SLIDE). Clouds that just came into view
 * keep it until they have enough frames in their average, because they would
 * pulse without it. */
float pattern(float3 direction)
{
    float3 size  = abs(direction);
    float2 face  = size.x > size.y && size.x > size.z ? direction.yz / size.x
                   : size.y > size.z                  ? direction.zx / size.y
                                                      : direction.xy / size.z;
    uint2  cell  = (uint2)((face + 1.0f) * 0.5f * fog.volume_right.w * picture_params.z) & 1023u;
    uint2  block = cell >> 2;
    uint   order = block.x * 1664525u + block.y * 1013904223u;
    order        = (order ^ (order >> 16)) * 0x7feb352du;
    order        = (order ^ (order >> 15)) * 0x846ca68bu;
    order ^= order >> 16;
    /* This is a 4x4 Bayer pattern, where near cells get places far apart. */
    uint   mixed = cell.x ^ cell.y;
    uint   place = ((mixed & 1u) << 3) | ((cell.x & 1u) << 2) | (mixed & 2u) | ((cell.x >> 1) & 1u);
    return (place ^ (order & 15u)) / 16.0f;
}

/* What stays the same along a pixel's line. */
struct FogLine
{
    /* This frame's line, which moves inside the pixel from frame to frame. */
    float2 uv;
    float3 direction;
    /* The length of the line for each unit of view depth. */
    float  stretch;
    /* The distance where the fog volume ends. */
    float  end;
    /* The line through the middle of the pixel. */
    float2 middle_uv;
    float3 middle;
    float  middle_stretch;
    bool   layer;
    /* How fast the layer position changes along the line. */
    float  rate;
    /* The distances where the line crosses the planes that the fog changes
     * between. A step ends at each of them. Without that, the first step in the
     * layer started above it by an amount that jumped at certain distances from
     * the camera, which showed as dark rings on the layer. The distances are for
     * the middle of the pixel, because they would otherwise move with this
     * frame's line and add noise. */
    float2 planes;
    /* Set when the camera is in a side without fog or clouds. The first step
     * then goes straight to the other side. This frame's line can cross the
     * plane a bit before the end of that step, but the light there would come
     * from a sample outside the layer, so that fog is ignored. */
    bool   empty;
    /* The width of a large cloud. */
    float  cloud;
    /* The fog's colour, and the light that the sun adds. */
    float3 color;
    float3 glow;
    float  forward;
    float  covered;
    float  mip;
    /* The clouds' noise and the layer change evenly along the line. */
    CloudPoint camera;
    CloudPoint along;
};

/* Returns the line of the pixel whose middle is at `middle_uv`. */
FogLine fog_line(float2 middle_uv)
{
    FogLine result;
    result.uv        = middle_uv + picture_frame.xy / picture_params.zw;
    float3 ray       = scene_fog_volume_ray(fog, result.uv);
    result.stretch   = length(ray);
    result.direction = ray / result.stretch;
    result.end       = fog.volume_origin.w * result.stretch;
    result.layer     = scene_fog_layer_on(fog);
    result.rate      = dot(result.direction, fog.layer_plane.xyz);

    float3 middle         = scene_fog_volume_ray(fog, middle_uv);
    result.middle_uv      = middle_uv;
    result.middle_stretch = length(middle);
    result.middle         = middle / result.middle_stretch;

    float slope   = dot(result.middle, fog.layer_plane.xyz);
    result.planes = (float2(0.0f, 1.0f) - fog.layer_plane.w) / (abs(slope) > 1.0e-12f ? slope : 1.0e-12f);
    float side    = fog.layer_plane.w;
    result.empty  = result.layer && (side <= 0.0f || side >= 1.0f) &&
                   (side >= 1.0f ? fog.layer_params.x : fog.params.x) <= 0.0f && cloud_layer_empty(saturate(side));

    float3 sky = 0.0f.xxx;
    [branch] if (fog.params.z > 0.0f) {
        float3 local = float3(dot(result.direction, world_to_cube[0].xyz), dot(result.direction, world_to_cube[1].xyz),
                              dot(result.direction, world_to_cube[2].xyz));
        sky = max(g_specular.SampleLevel(g_specular_sampler, normalize(local), fog.params.w).rgb, 0.0f);
    }
    result.color = scene_fog_ambient(fog, sky);
    result.glow  = scene_fog_sun(fog, result.direction);

    result.cloud   = 1.0f / (clouds_noise.w * FOG_NOISE_FEATURES);
    result.forward = cloud_forward(result.direction);
    result.covered = scene_fog_layer_column_spread(fog) * fog.volume_size.x / picture_params.z;
    /* The width of a pixel in the noise's tiles, at a distance of 1. */
    float width    = FOG_PICTURE_NOISE * 2.0f / (fog.volume_right.w * picture_params.z) * clouds_noise.w;
    result.mip     = noise_mip(width);
    result.camera  = cloud_camera();
    result.along   = cloud_direction(result.direction);
    return result;
}

/* Returns where this frame samples in each step of the line, from 0 to 1. Over
 * 16 frames, each pixel samples 16 evenly spaced places. `kept` is how much of
 * the pattern is left (FOG_PICTURE_SLIDE). */
float fog_line_offset(FogLine l, float kept)
{
    return frac(picture_params.y + kept * pattern(l.middle) + 0.5f / 16.0f);
}

/* The fog between the camera and the end of the last step. */
struct FogMarch
{
    FogPath path;
    float   near;
    float3  light;
    float   transmittance;
    float   cloud_depth;
    /* The optical depth of the fog outside the clouds. */
    float   smooth_depth;
    /* This is the darkest colour so far (scene_fog_integrate_impl.hlsli). */
    float3  plain;
    /* These give the distance of the clouds' front, to find them in the
     * previous picture (fog_march_front). */
    float2  front;
    /* These give the distance of the clouds near the camera, to limit the number
     * of frames in the average (fog_march_frames). */
    float2  nearby;
};

FogMarch fog_march_start(FogLine l)
{
    FogMarch march;
    march.path          = fog_path_start(fog, path_params, l.rate);
    march.near          = 0.0f;
    march.light         = 0.0f.xxx;
    march.transmittance = 1.0f;
    march.cloud_depth   = 0.0f;
    march.smooth_depth  = 0.0f;
    march.plain         = 1.0e30f.xxx;
    march.front         = 0.0f.xx;
    march.nearby        = 0.0f.xx;
    return march;
}

/* Returns true when no step is left before `end`, or when what is left can't be
 * seen. */
bool fog_march_done(FogMarch march, float end)
{
    return march.near >= end * 0.9999f || march.transmittance < FOG_PICTURE_KEPT;
}

struct FogMarchStep
{
    /* The share of the light that the step hides, of all the light behind the
     * fog. */
    float hidden;
    /* The distance of the middle of the step. */
    float middle;
    /* False when the step hides too little to be seen. */
    bool  seen;
};

/* Goes one step along the line, but not past `stop`. `finer` scales the step's
 * length, and `offset` comes from fog_line_offset. */
FogMarchStep fog_march_step(FogLine l, float finer, float offset, float stop, inout FogMarch march)
{
    float near       = march.near;
    bool  skip       = l.empty && near <= 0.0f;
    float size       = finer * max(FOG_PICTURE_STEP * near, FOG_PICTURE_FIRST_STEP * l.cloud);
    float longest    = max(FOG_PICTURE_FAR_STEP * near, FOG_PICTURE_CLOUD_STEP * l.cloud);
    size             = min(size, longest * max(1.0f, FOG_PICTURE_LATE / march.transmittance));
    float     plane  = min(l.planes.x > near ? l.planes.x : stop, l.planes.y > near ? l.planes.y : stop);
    float     far    = min(skip ? stop : near + size, min(plane, stop));
    float     at     = lerp(near, far, offset);
    float     middle = 0.5f * (near + far);
    float     x      = fog.layer_plane.w + l.rate * middle;
    FogStep   added  = fog_path_step(fog, path_params, path_averages, march.path, near, far,
                                     fog.layer_plane.w + near * l.rate, fog.layer_plane.w + far * l.rate);
    if (skip)
        added.fog = 0.0f;
    CloudCell  cell  = no_clouds();
    CloudPoint place = cloud_move(l.camera, l.along, at);
    float      fade  = cloud_fade(at);
    float      level = l.mip + log2(max(at, 1.0e-6f));
    cell.amount      = cloud_amount(place, true, level, 0.0f) * fade;
    float  tau    = added.fog + added.clouds * cell.amount;
    float  hidden = march.transmittance * (1.0f - exp(-tau));
    bool   seen   = hidden > FOG_PICTURE_HIDDEN;
    float3 lit    = l.color;
    /* The share of the sunlight that ships let through. */
    float  ships  = 1.0f;
    [branch] if (seen) {
        float side = 0.5f * length(float2(l.rate * (far - near), l.covered * middle));
        [branch] if (!l.layer || cell.amount > 0.0f || !cell_far_from_clouds(x, side))
            cell = cloud_lit(cell.amount, place, fade, l.forward, level);
        [branch] if (picture_frame.w > 0.0f) {
            float3 where = float3(l.uv, scene_fog_boundary_index(fog, middle / l.stretch) / fog.volume_size.z);
            ships        = g_spot.SampleLevel(g_spot_sampler, where, 0.0f).a;
        }
    }
#if FOG_CLOUD_SUN
    lit += l.color * (cloud_shade(fog, path_params.z, cell.amount, cell.sun, x) - 1.0f) + l.glow * (cell.sun.y * ships) +
           l.color * (ships * cell.sun.x * added.clouds / max(tau, 1.0e-9f));
#else
    lit += l.glow * ships;
#endif
    /* What is in front counts more. With a plain average, the distance was
     * inside the clouds, and they lagged behind the camera's movement. The
     * distance is the middle of the step, because the sample's own distance
     * changes on each frame and between pixels. The pixels then blended with
     * the wrong places of the previous picture.
     *
     * The weight also grows with the square of the distance. A cloud right
     * in front of the camera is a smooth haze, and the details in the picture
     * come from the clouds behind it. Without this, the picture followed the
     * haze, and the clouds behind it left trails. */
    float weight         = hidden * march.transmittance * march.transmittance * march.transmittance;
    march.front         += weight * float2(middle * middle, middle);
    march.nearby        += weight * float2(1.0f, 1.0f / middle);
    march.light         += hidden * lit;
    march.transmittance -= hidden;
    march.smooth_depth  += added.fog;
    march.cloud_depth   += added.clouds * cell.amount;
    march.plain          = min(march.plain, lit);
    march.near           = far;

    FogMarchStep result;
    result.hidden = hidden;
    result.middle = middle;
    result.seen   = seen;
    return result;
}

/* Returns the share of the light behind the fog that it hides. */
float fog_march_opacity(FogMarch march)
{
    return 1.0f - march.transmittance + 1.0e-3f;
}

/* Returns the fog as the average holds it: rgb is its colour, and a is its
 * optical depth (with a layer, only the clouds'). */
float4 fog_march_value(FogLine l, FogMarch march)
{
    return float4((march.light + march.plain * 1.0e-3f) / fog_march_opacity(march),
                  march.cloud_depth + (l.layer ? 0.0f : march.smooth_depth));
}

/* Returns the distance of the front of the clouds, or `otherwise` without
 * clouds. */
float fog_march_front(FogMarch march, float otherwise)
{
    return march.front.x > 1.0e-6f ? march.front.x / march.front.y : otherwise;
}

/* Returns the most frames that the average can have (FOG_PICTURE_PASSED). */
float fog_march_frames(FogMarch march)
{
    if (march.nearby.x <= 1.0e-6f)
        return FOG_PICTURE_FRAMES;
    /* This is how far the camera moved relative to the clouds. */
    float moved = length(fog.volume_origin.xyz + history_shift.xyz - history.volume_origin.xyz);
    return clamp(FOG_PICTURE_PASSED * march.nearby.x / (march.nearby.y * max(moved, 1.0e-6f)),
                 FOG_PICTURE_LEAST_FRAMES, FOG_PICTURE_FRAMES);
}

/* Adds this frame's `value` to the previous average `old`. `count` is the number
 * of frames in the result. Each colour counts by how much its fog hides.
 * Otherwise, a frame whose samples missed a cloud would darken it. */
float4 fog_march_average(FogLine l, FogMarch march, float4 value, float4 old, float count)
{
    float share      = 1.0f / count;
    float old_hides  = 1.0f - exp(-old.a - (l.layer ? march.smooth_depth : 0.0f)) + 1.0e-3f;
    float new_weight = share * fog_march_opacity(march);
    value.rgb        = lerp(old.rgb, value.rgb, new_weight / (new_weight + (1.0f - share) * old_hides));
    value.a          = lerp(old.a, value.a, share);
    return value;
}
