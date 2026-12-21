/* This pass changes the shapes of the fog's clouds over time (fog.c
 * fog_noise_evolve). It writes the noise that scene_fog_clouds.hlsli reads the
 * clouds from. Its cost doesn't depend on the resolution or on how many clouds
 * are in view.
 *
 * The noise is a sum of octaves. Each octave comes from two places in the same
 * texture, which take turns. A place fades in, moves with the air, fades out,
 * and starts again somewhere else while it can't be seen. The squares of the
 * two weights add up to 1. The two places are independent, so the sum keeps the
 * same spread of values and the amount of cloud stays about the same.
 *
 * The clouds need values that are spread evenly from 0 to 1. So the pass
 * replaces the sum by its rank, from a table made with the original noise.
 *
 * Each thread group writes a block of 8 x 8 x 8 texels, and the same block in
 * the smaller mips. */

#define FOG_NOISE_OCTAVES 3
#define FOG_NOISE_SIZE 64.0f
/* This must match AERON_SCENE_FOG_NOISE_RANKS in internal.h. */
#define FOG_NOISE_RANKS 128
/* The swirl repeats this many times along each side of a tile, so it turns
 * around once in twice the width of a large cloud. */
#define FOG_NOISE_SWIRLS 2.0f

cbuffer FogNoise : register(b0, space2)
{
    /* This has the first place of each octave, then the second place of each.
     * xyz is what to add to a texel's position to get there, in tiles. w is
     * the weight. */
    float4 places[2 * FOG_NOISE_OCTAVES];
    /* This is for the first place, then for the second. xyz is how far the
     * swirl carries each octave, in tiles. w is unused. */
    float4 swirls[2];
    /* x is the lowest value of the original noise, and y is 1 / its range. */
    float4 range;
    float4 ranks[FOG_NOISE_RANKS / 4];
};

/* This holds an octave in each of its first three channels, with 0 stored as
 * 0.5. */
Texture3D<float4>  g_octaves         : register(t0, space0);
SamplerState       g_octaves_sampler : register(s0, space0);
RWTexture3D<float> g_noise_0         : register(u0, space1);
RWTexture3D<float> g_noise_1         : register(u1, space1);
RWTexture3D<float> g_noise_2         : register(u2, space1);
RWTexture3D<float> g_noise_3         : register(u3, space1);

groupshared float g_block[512];

uint block_index(uint3 p)
{
    return p.z * 64u + p.y * 8u + p.x;
}

/* This is how the swirl moves the air at a point. `speed` is its direction, and
 * `turn` is how that direction changes along the way. */
struct Swirl
{
    float3 speed;
    float3 turn;
};

/* Returns the swirl at `p`, in tiles. The flow never gathers or thins the air
 * (an ABC flow), and it repeats with the tiles. */
Swirl swirl_at(float3 p)
{
    float  scale = FOG_NOISE_SWIRLS * 2.0f * 3.14159265f;
    float3 s     = sin(p * scale);
    float3 c     = cos(p * scale);
    Swirl  swirl;
    swirl.speed = (s.zxy + c.yzx) * 0.577f;
    swirl.turn  = (swirl.speed.zxy * c.zxy - swirl.speed.yzx * s.yzx) * (0.577f * scale);
    return swirl;
}

float noise_rank(float value)
{
    float at     = saturate((value - range.x) * range.y) * (float)(FOG_NOISE_RANKS - 1);
    uint  index  = min((uint)at, (uint)FOG_NOISE_RANKS - 2u);
    float before = ranks[index >> 2u][index & 3u];
    float after  = ranks[(index + 1u) >> 2u][(index + 1u) & 3u];
    return lerp(before, after, at - (float)index);
}

/* Returns the average of the 8 values in g_block that are `apart` from each
 * other, starting at `local`. */
float block_average(uint3 local, uint apart)
{
    float sum = 0.0f;
    [unroll] for (uint c = 0u; c < 8u; c++)
        sum += g_block[block_index(local + apart * uint3(c & 1u, (c >> 1u) & 1u, c >> 2u))];
    return sum * 0.125f;
}

[numthreads(8, 8, 8)]
void main(uint3 id : SV_DispatchThreadID, uint3 local : SV_GroupThreadID)
{
    float3 p     = ((float3)id + 0.5f) / FOG_NOISE_SIZE;
    Swirl  swirl = swirl_at(p);
    float  value = 0.0f;
    [unroll] for (int place = 0; place < 2; place++) {
        [unroll] for (int octave = 0; octave < FOG_NOISE_OCTAVES; octave++) {
            float4 from   = places[place * FOG_NOISE_OCTAVES + octave];
            /* This is where the air was before the swirl carried it here. */
            float  way    = swirls[place][octave];
            float3 before = p + way * (0.5f * way * swirl.turn - swirl.speed);
            float4 texel  = g_octaves.SampleLevel(g_octaves_sampler, before + from.xyz, 0.0f);
            value += (texel[octave] - 0.5f) * from.w;
        }
    }
    float rank                  = noise_rank(value);
    g_noise_0[id]               = rank;
    g_block[block_index(local)] = rank;
    GroupMemoryBarrierWithGroupSync();
    if (all((local & 1u) == 0u)) {
        float average               = block_average(local, 1u);
        g_noise_1[id >> 1u]         = average;
        g_block[block_index(local)] = average;
    }
    GroupMemoryBarrierWithGroupSync();
    if (all((local & 3u) == 0u)) {
        float average               = block_average(local, 2u);
        g_noise_2[id >> 2u]         = average;
        g_block[block_index(local)] = average;
    }
    GroupMemoryBarrierWithGroupSync();
    if (all((local & 7u) == 0u))
        g_noise_3[id >> 3u] = block_average(local, 4u);
}
