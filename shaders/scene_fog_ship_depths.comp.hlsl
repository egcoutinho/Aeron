/* This pass finds which ships are under each pixel of the fog picture
 * (scene_fog_picture_impl.hlsli, scene_fog_ships_impl.hlsli), from the depth
 * that the prepass drew.
 *
 * It reads 4 of every 16 pixels of the view. In a battle and in an asteroid
 * field, reading all of them found less than 10 more ship pixels on the screen
 * and took 0.1 ms longer at 3108x1748. The shaders of the ships that it misses
 * read the fog volume instead. */

cbuffer FogShipDepths : register(b0, space2)
{
    /* xy is the first pixel of the view in the depth, and zw is its size. */
    float4 depths_view;
    /* xy is the size of the fog picture, and z is the depth of the near plane. */
    float4 depths_params;
};

Texture2D<float>    g_depth         : register(t0, space0);
SamplerState        g_depth_sampler : register(s0, space0);
/* x and y are the view depths of the nearest and of the farthest ship, or 0
 * without a ship. z is 1 when the sky shows. */
RWTexture2D<float4> g_ship_depths   : register(u0, space1);

/* Each read covers 2x2 pixels, and the next one is this many pixels away. */
#define DEPTH_STRIDE 4

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any((float2)id.xy >= depths_params.xy))
        return;
    float2 scale = depths_view.zw / depths_params.xy;
    int2   first = (int2)(depths_view.xy + floor((float2)id.xy * scale));
    int2   last  = (int2)(depths_view.xy + ceil((float2)(id.xy + 1u) * scale)) - 1;
    uint2  size;
    g_depth.GetDimensions(size.x, size.y);
    /* The depth is the near plane's divided by the view depth, and 0 in the
     * sky. */
    float  nearest  = 0.0f;
    float  farthest = 1.0e30f;
    float  lowest   = 1.0e30f;
    [loop] for (int y = first.y; y <= last.y; y += DEPTH_STRIDE) {
        [loop] for (int x = first.x; x <= last.x; x += DEPTH_STRIDE) {
            float4 depth = g_depth.GatherRed(g_depth_sampler, float2(x + 1, y + 1) / (float2)size);
            float4 ship  = select(depth > 0.0f, depth, 1.0e30f.xxxx);
            nearest      = max(nearest, max(max(depth.x, depth.y), max(depth.z, depth.w)));
            lowest       = min(lowest, min(min(depth.x, depth.y), min(depth.z, depth.w)));
            farthest     = min(farthest, min(min(ship.x, ship.y), min(ship.z, ship.w)));
        }
    }
    bool ships            = nearest > 0.0f;
    g_ship_depths[id.xy] = float4(ships ? depths_params.z / nearest : 0.0f, ships ? depths_params.z / farthest : 0.0f,
                                  lowest > 0.0f ? 0.0f : 1.0f, 0.0f);
}
