/* The fog volume's last pass (fog.c): the integrated volume at twice its
 * resolution across the view, from a quadratic B-spline of its columns.
 * The meshes, the sky and the effects blend linearly between the finer
 * columns, which looks close to the B-spline itself. Blending linearly
 * between the integrated columns showed them as squares wherever the light
 * changes sharply from one column to the next, such as at the base of a
 * spot light's cone.
 *
 * Each thread goes along a column. It reads each cell's 3 x 3 neighbourhood and
 * writes the 2 x 2 finer cells over it. Their centres are a quarter of a cell
 * from the cell's centre, so the B-spline's weights are the same for every
 * cell.
 *
 * This only runs without clouds. With clouds, the sky and the ships read finer
 * pictures (scene_fog_picture_impl.hlsli, scene_fog_ships_impl.hlsli). */

#include "scene_fog.hlsli"

cbuffer FogVolumeUpsample : register(b0, space2)
{
    SceneFog fog;
};

Texture3D<float4>   g_volume : register(t0, space0);
RWTexture3D<float4> g_fine   : register(u0, space1);

/* The weights of the cells before, at and after the centre, for a finer
 * cell a quarter of a cell before the centre. The one after uses them
 * reversed. */
static const float3 kQuarterBefore = float3(0.28125f, 0.6875f, 0.03125f);

/* Reads the 2 x 2 finer cells over `cell`. */
void finer_cells(int3 cell, int2 last, out float4 fine[4])
{
    float4 cells[3][3];
    [unroll] for (int j = 0; j < 3; j++) {
        [unroll] for (int i = 0; i < 3; i++)
            cells[j][i] = g_volume.Load(int4(clamp(cell.xy + int2(i - 1, j - 1), 0, last), cell.z, 0));
    }
    [unroll] for (int k = 0; k < 4; k++) {
        float3 wx = (k & 1) == 0 ? kQuarterBefore : kQuarterBefore.zyx;
        float3 wy = k < 2 ? kQuarterBefore : kQuarterBefore.zyx;
        fine[k]   = 0.0f.xxxx;
        [unroll] for (int j = 0; j < 3; j++) {
            [unroll] for (int i = 0; i < 3; i++)
                fine[k] += cells[j][i] * (wx[i] * wy[j]);
        }
    }
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    int3 size = (int3)fog.volume_size.xyz;
    if (any((int2)id.xy >= size.xy))
        return;
    [loop] for (int z = 0; z < size.z; z++) {
        float4 fine[4];
        finer_cells(int3(id.xy, z), size.xy - 1, fine);
        [unroll] for (int k = 0; k < 4; k++)
            g_fine[uint3(id.xy * 2u + uint2(k & 1, k >> 1), z)] = max(fine[k], 0.0f);
    }
}
