/* This pass draws the fog in front of the sky, in a picture that the sky reads
 * (scene_fog_sky_impl.hlsli). It only runs when the fog has clouds.
 *
 * The fog volume's cells are about 24 pixels wide at 3840x2160. That is enough
 * for the fog in front of effects, but clouds against the sky looked blurry, and
 * their horizon was rough and flickered when the camera moved. The pixels of
 * this picture are about 3 times smaller.
 *
 * Each pixel goes along its line in steps and samples the clouds once in each
 * (scene_fog_picture_march.hlsli). The samples move from frame to frame, and the
 * result is averaged over frames. The clouds are fixed in the world, so the pass
 * finds them in the previous picture and the average leaves no trail.
 *
 * The point lights aren't in that average, because lasers move and the clouds
 * would stay lit long after them. Without an average, reading the lights once
 * in each step would show the steps as lines around a light. So the light comes
 * from the volume, which has its exact average in each cell
 * (scene_fog_integrate_impl.hlsli g_lights). It's coarser, but the picture's
 * clouds still give it their edges.
 *
 * In the picture for the sky, a is the share of the light behind the fog that
 * gets through it, and rgb is the light that the fog adds. With a layer, the
 * sky computes the smooth fog's depth itself. So a only counts the clouds, and
 * rgb holds the fog's colour, which is its light divided by what it hides. */

#include "scene_fog_picture_march.hlsli"

/* This is the previous frame's g_average. */
Texture2D<float4>   g_history             : register(t3, space0);
SamplerState        g_history_sampler     : register(s3, space0);
/* This is the point lights' light in each of the volume's columns
 * (scene_fog_integrate_impl.hlsli). */
Texture2D<float4>   g_lights              : register(t4, space0);
SamplerState        g_lights_sampler      : register(s4, space0);
/* This is the previous frame's g_count. */
Texture2D<float4>   g_count_before        : register(t5, space0);
SamplerState        g_count_sampler       : register(s5, space0);
/* z is 1 where the sky shows between the ships
 * (scene_fog_ship_depths.comp.hlsl). */
Texture2D<float4>   g_ship_depths         : register(t6, space0);
SamplerState        g_ship_depths_sampler : register(s6, space0);
/* This is the fog averaged over frames, without the point lights. rgb is its
 * colour, and a is its optical depth (with a layer, only the clouds'). An
 * average of what gets through would let too much light through, because the
 * samples of a frame can miss a cloud. */
RWTexture2D<float4> g_average             : register(u0, space1);
/* This is the picture for the sky. */
RWTexture2D<float4> g_picture             : register(u1, space1);
/* x is how many frames are in the average, divided by 255, or 0 without an
 * average. y is how far the clouds slide across the picture in a frame, as a
 * share of FOG_PICTURE_SLIDE. */
RWTexture2D<float4> g_count               : register(u2, space1);

/* Reads the previous picture through a Catmull-Rom filter, which stays sharp
 * when it is applied again each frame. The result is limited to the range of
 * the 4 nearest pixels. */
float4 history_sample(float2 uv)
{
    float2 size   = picture_params.zw;
    float2 at     = uv * size;
    float2 middle = floor(at - 0.5f) + 0.5f;
    float2 f      = at - middle;
    float2 w0     = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1     = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2     = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3     = f * f * (-0.5f + 0.5f * f);
    float2 w12    = w1 + w2;
    float2 p0     = (middle - 1.0f) / size;
    float2 p12    = (middle + w2 / w12) / size;
    float2 p3     = (middle + 2.0f) / size;
    float4 sum    = g_history.SampleLevel(g_history_sampler, p12, 0.0f) * (w12.x * w12.y) +
                 g_history.SampleLevel(g_history_sampler, float2(p12.x, p0.y), 0.0f) * (w12.x * w0.y) +
                 g_history.SampleLevel(g_history_sampler, float2(p0.x, p12.y), 0.0f) * (w0.x * w12.y) +
                 g_history.SampleLevel(g_history_sampler, float2(p3.x, p12.y), 0.0f) * (w3.x * w12.y) +
                 g_history.SampleLevel(g_history_sampler, float2(p12.x, p3.y), 0.0f) * (w12.x * w3.y);
    sum /= w12.x * w12.y + w12.x * (w0.y + w3.y) + w12.y * (w0.x + w3.x);
    int2   last = (int2)size - 1;
    int2   base = (int2)middle;
    float4 a    = g_history.Load(int3(clamp(base, 0, last), 0));
    float4 b    = g_history.Load(int3(clamp(base + int2(1, 0), 0, last), 0));
    float4 c    = g_history.Load(int3(clamp(base + int2(0, 1), 0, last), 0));
    float4 d    = g_history.Load(int3(clamp(base + int2(1, 1), 0, last), 0));
    return clamp(sum, min(min(a, b), min(c, d)), max(max(a, b), max(c, d)));
}

/* Reads g_lights through a quadratic B-spline, with 4 linear reads. A single
 * one would show the volume's columns as squares. */
float4 lights_sample(float2 uv)
{
    float2 size   = fog.volume_size.xy;
    float2 at     = uv * size;
    float2 middle = floor(at) + 0.5f;
    float2 f      = at - middle;
    float2 before = 0.5f * (0.5f - f) * (0.5f - f);
    float2 after  = 0.5f * (0.5f + f) * (0.5f + f);
    float2 centre = 1.0f - before - after;
    /* Each read covers half of the middle pixel and one neighbour. */
    float2 low    = before + 0.5f * centre;
    float2 high   = after + 0.5f * centre;
    float2 p0     = (middle - before / low) / size;
    float2 p1     = (middle + after / high) / size;
    return g_lights.SampleLevel(g_lights_sampler, p0, 0.0f) * (low.x * low.y) +
           g_lights.SampleLevel(g_lights_sampler, float2(p1.x, p0.y), 0.0f) * (high.x * low.y) +
           g_lights.SampleLevel(g_lights_sampler, float2(p0.x, p1.y), 0.0f) * (low.x * high.y) +
           g_lights.SampleLevel(g_lights_sampler, p1, 0.0f) * (high.x * high.y);
}

/* Returns how many frames were in the previous picture's average at `uv`. */
float frames_before(float2 uv)
{
    int2 pixel = min((int2)(uv * picture_params.zw), (int2)picture_params.zw - 1);
    return g_count_before.Load(int3(pixel, 0)).x * 255.0f;
}

/* Returns true when ships hide the sky in the pixel and in those around it,
 * which the sky's filter also reads. */
bool sky_hidden(int2 pixel)
{
    if (picture_ships.x <= 0.0f)
        return false;
    float open = 0.0f;
    [unroll] for (int k = 0; k < 9; k++) {
        int2 near = clamp(pixel + int2(k % 3, k / 3) - 1, 0, (int2)picture_params.zw - 1);
        open      = max(open, g_ship_depths.Load(int3(near, 0)).z);
    }
    return open <= 0.0f;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any((float2)id.xy >= picture_params.zw))
        return;
    float2 centre = ((float2)id.xy + 0.5f) / picture_params.zw;
    float2 before;
    [branch] if (sky_hidden((int2)id.xy)) {
        /* Nothing shows here, but a ship that moves away can uncover the sky. So
         * the average stays for as many frames as it has. */
        float3 middle = normalize(scene_fog_volume_ray(fog, centre));
        float  cloud  = 1.0f / (clouds_noise.w * FOG_NOISE_FEATURES);
        float4 kept   = 0.0f.xxxx;
        float  left   = 0.0f;
        if (find_before(middle, 5.0f * cloud, before)) {
            kept = history_sample(before);
            left = max(frames_before(before) - 1.0f, 0.0f);
        }
        g_average[id.xy] = kept;
        g_picture[id.xy] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        g_count[id.xy]   = float4(left / 255.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    FogLine l     = fog_line(centre);
    bool    known = find_before(l.middle, min(5.0f * l.cloud, l.end), before);
    if (known)
        known = frames_before(before) > 0.0f;
    float finer = known ? 1.0f : 1.0f / picture_params.x;
    /* How much of the pattern is left depends on the previous frame's g_count,
     * because the distance of the clouds isn't known yet. */
    float2 memory = picture_frame.z > 0.0f ? g_count_before.Load(int3(id.xy, 0)).xy : 0.0f.xx;
    float  offset = fog_line_offset(l, 1.0f - memory.y * saturate(memory.x * 255.0f / FOG_PICTURE_FRAMES));

    FogMarch march = fog_march_start(l);
    [loop] for (int k = 0; k < FOG_PICTURE_MAX_STEPS; k++) {
        if (fog_march_done(march, l.end))
            break;
        fog_march_step(l, finer, offset, l.end, march);
    }

    float4 value = fog_march_value(l, march);
    /* A new pixel's sample is as good as this many frames, because its steps are
     * shorter. */
    float  count = known ? 1.0f : picture_params.x;
    known        = find_before(l.middle, fog_march_front(march, l.end), before) && known;
    /* A turn of the camera alone moves the clouds to `turned`. The pattern moves
     * with them then, so that isn't a slide. */
    float2 turned;
    scene_fog_volume_locate(history, l.middle, turned);
    float  slide = picture_frame.z > 0.0f ? length((before - turned) * picture_params.zw) : 0.0f;
    [branch] if (known) {
        count = min(frames_before(before) + 1.0f, fog_march_frames(march));
        value = fog_march_average(l, march, value, history_sample(before), count);
    }
    g_average[id.xy] = value;
    g_count[id.xy]   = float4(count / 255.0f, saturate(slide / FOG_PICTURE_SLIDE), 0.0f, 0.0f);
    float4 lights    = lights_sample(centre);
    float3 shown     = value.rgb + lights.rgb / (lights.a + 1.0e-3f);
    float  through   = exp(-value.a);
    g_picture[id.xy] = float4(l.layer ? shown : shown * (1.0f - through), through);
}
