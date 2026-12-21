/* This pass draws the fog in front of ships, in a picture that their shaders
 * read (scene_fog.hlsli scene_fog_ships_read). It only runs when the fog has
 * clouds. The picture has the same size as the sky's
 * (scene_fog_picture_impl.hlsli).
 *
 * Ships used to read the fog volume. Its cells are about 24 pixels wide at
 * 3840x2160, and 400 m deep at 3 km. Clouds in front of a ship looked blurry
 * and blocky. They also flickered, because all of a cell's fog moved with the
 * one place where the frame sampled the clouds in it.
 *
 * A pixel can hold ships at different depths, and each needs its own amount of
 * fog. So a pixel's line goes to the farthest ship, and the pass also keeps the
 * fog in front of the nearest one. The ships' shaders blend between the two by
 * their depth. Both are averaged over frames.
 *
 * The point lights aren't in the averages, for the same reason as in the sky's
 * picture. They come from the volume's cells. */

#include "scene_fog_picture_march.hlsli"

/* rgb is the light that the point lights add to the fog in each cell, without
 * the spot lights (scene_fog_light_impl.hlsli g_lit). */
Texture3D<float4>   g_points              : register(t3, space0);
SamplerState        g_points_sampler      : register(s3, space0);
/* The depths of the ships (scene_fog_ship_depths.comp.hlsl). */
Texture2D<float4>   g_ship_depths         : register(t4, space0);
SamplerState        g_ship_depths_sampler : register(s4, space0);
/* These are the previous frame's g_near, g_far and g_info. */
Texture2D<float4>   g_near_before         : register(t5, space0);
SamplerState        g_near_sampler        : register(s5, space0);
Texture2D<float4>   g_far_before          : register(t6, space0);
SamplerState        g_far_sampler         : register(s6, space0);
Texture2D<float4>   g_info_before         : register(t7, space0);
SamplerState        g_info_sampler        : register(s7, space0);
/* The averages of the fog in front of the nearest ship and in front of the
 * farthest one, as in scene_fog_picture_impl.hlsli g_average. */
RWTexture2D<float4> g_near                : register(u0, space1);
RWTexture2D<float4> g_far                 : register(u1, space1);
/* x and y are the view depths of the two ships, or 0 without a ship. z and w
 * are how many frames are in the two averages. */
RWTexture2D<float4> g_info                : register(u2, space1);
/* This is the picture for the ships' shaders.
 *
 * Slice 0 is the fog in front of the farthest ship, in the form of the fog
 * volume's cells: rgb is the light that the fog adds (with a layer, the fog's
 * colour), and a is its optical depth.
 *
 * Slice 1 is about the nearest ship. x is the optical depth in front of it, and
 * y is the brightness of that fog as a share of slice 0's. z and w are the base
 * 2 logarithms of the two ships' view depths, as shares of the volume's range,
 * or FOG_SHIPS_NONE without a ship. */
RWTexture3D<float4> g_ships               : register(u3, space1);

/* Two depths closer than this share of each other are one ship surface that
 * faces the camera, and one amount of fog is enough. With 0.97, the fog changed
 * in steps along the edges of hulls. */
#define FOG_SHIPS_SAME 0.9995f
/* The previous average of a pixel only counts for ships that were within its
 * two depths, or closer to them than this share. */
#define FOG_SHIPS_MOVED 0.03f

/* Returns the view depth, in the previous frame, of the point at `distance`
 * along `direction`. */
float depth_before(float3 direction, float distance)
{
    return dot(fog.volume_origin.xyz + direction * distance + history_shift.xyz - history.volume_origin.xyz,
               history.volume_forward.xyz);
}

/* Reads the previous average at `uv` for a ship whose view depth was `depth`.
 * Returns how many frames are in it, or 0 when no ship was there. */
float ship_average_before(float2 uv, float depth, out float4 old)
{
    float2 at      = uv * picture_params.zw - 0.5f;
    int2   base    = (int2)floor(at);
    float2 f       = at - (float2)base;
    float4 sum     = 0.0f.xxxx;
    float  weights = 0.0f;
    float  frames  = FOG_PICTURE_FRAMES;
    [unroll] for (int k = 0; k < 4; k++) {
        int2   corner = int2(k & 1, k >> 1);
        int3   pixel  = int3(clamp(base + corner, 0, (int2)picture_params.zw - 1), 0);
        float4 info   = g_info_before.Load(pixel);
        if (info.y <= 0.0f || depth < info.x * (1.0f - FOG_SHIPS_MOVED) || depth > info.y * (1.0f + FOG_SHIPS_MOVED))
            continue;
        float2 share  = lerp(1.0f - f, f, (float2)corner);
        float  weight = share.x * share.y + 1.0e-4f;
        float  part   = saturate((depth - info.x) / max(info.y - info.x, 1.0e-3f * depth));
        sum          += weight * lerp(g_near_before.Load(pixel), g_far_before.Load(pixel), part);
        weights      += weight;
        frames        = min(frames, lerp(info.z, info.w, part));
    }
    old = sum / max(weights, 1.0e-6f);
    return weights > 0.05f ? frames : 0.0f;
}

/* Averages the fog in front of a ship at `distance` with the previous frames.
 * `points` is the light of the point lights in it. `count` is the number of
 * frames in a new average, and becomes the number in this one. `shown` is the
 * fog in the form of the volume's cells. */
float4 ship_average(FogLine l, FogMarch march, float3 points, float distance, float most, inout float count,
                    out float4 shown)
{
    float4 value = fog_march_value(l, march);
    float2 before;
    [branch] if (find_before(l.middle, min(fog_march_front(march, distance), distance), before)) {
        float4 old;
        float  frames = ship_average_before(before, depth_before(l.middle, distance), old);
        if (frames > 0.0f) {
            count = min(frames + 1.0f, most);
            value = fog_march_average(l, march, value, old, count);
        }
    }
    shown = float4(value.rgb + points / fog_march_opacity(march), value.a);
    if (!l.layer)
        shown.rgb *= 1.0f - exp(-value.a);
    return value;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any((float2)id.xy >= picture_params.zw))
        return;
    /* A ship's shader blends 4 pixels, so each one also needs the fog of the
     * ships next to it. */
    float ship_near = 1.0e30f;
    float ship_far  = 0.0f;
    [unroll] for (int n = 0; n < 9; n++) {
        int2   beside = clamp((int2)id.xy + int2(n % 3, n / 3) - 1, 0, (int2)picture_params.zw - 1);
        float2 depths = g_ship_depths.Load(int3(beside, 0)).xy;
        if (depths.y > 0.0f) {
            ship_near = min(ship_near, depths.x);
            ship_far  = max(ship_far, depths.y);
        }
    }
    [branch] if (ship_far <= 0.0f) {
        g_info[id.xy]            = 0.0f.xxxx;
        g_ships[uint3(id.xy, 0)] = 0.0f.xxxx;
        g_ships[uint3(id.xy, 1)] = float4(0.0f, 0.0f, FOG_SHIPS_NONE, FOG_SHIPS_NONE);
        return;
    }

    FogLine l         = fog_line(((float2)id.xy + 0.5f) / picture_params.zw);
    bool    same      = ship_near > FOG_SHIPS_SAME * ship_far;
    float   near_end  = min(ship_near * l.stretch, l.end);
    float   far_end   = min(ship_far * l.stretch, l.end);
    float   near_away = min(ship_near * l.middle_stretch, l.end);
    float   far_away  = min(ship_far * l.middle_stretch, l.end);
    float2  before;
    float4  unused;
    bool    known = find_before(l.middle, min(5.0f * l.cloud, near_end), before) &&
                 ship_average_before(before, depth_before(l.middle, near_end), unused) > 0.0f;
    float   finer  = known ? 1.0f : 1.0f / picture_params.x;
    float   offset = fog_line_offset(l, 1.0f);

    FogMarch march       = fog_march_start(l);
    FogMarch near_march  = march;
    float3   points      = 0.0f.xxx;
    float3   near_points = 0.0f.xxx;
    bool     near_done   = same;
    [loop] for (int k = 0; k < FOG_PICTURE_MAX_STEPS; k++) {
        if (fog_march_done(march, far_end))
            break;
        /* A step also ends at the nearest ship. */
        float        stop  = !same && near_end > march.near ? near_end : far_end;
        FogMarchStep added = fog_march_step(l, finer, offset, stop, march);
        [branch] if (added.seen) {
            /* This reads the middle of the pixel and of the step, so that the
             * lights don't move from frame to frame. */
            float3 where = float3(l.middle_uv, scene_fog_boundary_index(fog, added.middle / l.stretch) / fog.volume_size.z);
            points      += added.hidden * (g_points.SampleLevel(g_points_sampler, where, 0.0f).rgb +
                                      g_spot.SampleLevel(g_spot_sampler, where, 0.0f).rgb);
        }
        [branch] if (!near_done && march.near >= near_end) {
            near_march  = march;
            near_points = points;
            near_done   = true;
        }
    }
    /* The fog in front of the nearest ship can hide everything behind it. */
    if (!near_done) {
        near_march  = march;
        near_points = points;
    }

    float  most   = fog_march_frames(march);
    float  start  = known ? 1.0f : picture_params.x;
    float2 counts = start.xx;
    float4 far_shown;
    float4 far_value  = ship_average(l, march, points, far_away, most, counts.y, far_shown);
    float4 near_shown = far_shown;
    float4 near_value = far_value;
    [branch] if (same)
        counts.x = counts.y;
    else
        near_value = ship_average(l, near_march, near_points, near_away, most, counts.x, near_shown);
    g_near[id.xy] = near_value;
    g_far[id.xy]  = far_value;
    float2 depths = min(float2(ship_near, ship_far), fog.volume_origin.w);
    g_info[id.xy] = float4(depths, counts);

    float3 grey              = float3(0.299f, 0.587f, 0.114f);
    float  brightness        = min(dot(near_shown.rgb, grey) / max(dot(far_shown.rgb, grey), 1.0e-6f), 8.0f);
    g_ships[uint3(id.xy, 0)] = far_shown;
    g_ships[uint3(id.xy, 1)] = float4(near_shown.a, brightness, log2(depths / fog.volume_origin.w));
}
