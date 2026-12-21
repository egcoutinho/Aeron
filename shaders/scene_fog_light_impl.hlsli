/* The fog volume's first pass (fog.c): the light of the point lights that each
 * cell scatters toward the camera, and how much cloud it holds.
 *
 * Output, per cell: rgb is the radiance that the point lights add to the fog
 * in the cell, a how much cloud it holds, from 0 to 1. The integration pass
 * adds the fog's own colour and the fog outside the clouds. With a layer, the
 * clouds of the two fogs can have different densities, and a is relative to
 * the larger one.
 *
 * A cell takes the lights of its cluster (scene_clustered_lights.hlsli). For
 * each light, it takes the illuminance averaged over the cell's length along
 * the column, which has a closed form. This way, a light moving in depth lights
 * the fog smoothly, and a light inside a long cell doesn't flicker. The fog
 * scatters the light equally in every direction. The spot lights go to their
 * own volume, along a line that moves across the column from frame to frame,
 * and scene_fog_spot.comp averages them over frames (main).
 *
 * Each thread does FOG_CELLS cells of a column, one after the other in
 * depth, so the work that depends only on the column is done once for all
 * of them, such as most of each light's terms.
 *
 * At quality 2, ships shadow the sun glow. Each cell tests FOG_SHADOW_TAPS
 * points against the fog's shadow map (directional_shadow.c), one in each
 * quarter of the column and of the cell's depth, and the points move on
 * each frame. The share of them that is lit goes to the alpha of the spot
 * lights' volume, which scene_fog_spot.comp averages over frames, and the
 * integration pass adds the sun times that share. With one point, each
 * frame's result was 0 or 1, and each depth slice showed its own copy of
 * the caster's outline.
 *
 * The clouds come from a noise that is fixed in the world. Each frame
 * samples it at one depth in the cell, which moves on each frame, and blends
 * the result with the previous frame's volume, at the same point of the world.
 * Only the clouds are blended: the lights are exact on each frame, so moving
 * lights leave no trail. The clouds are only for what is in front of the sky.
 * The sky has a finer picture of its own (scene_fog_picture_impl.hlsli).
 *
 * With FOG_CLOUD_SUN (scene_fog_light_sun.comp), the sun lights the clouds.
 * Each cell also samples the clouds at FOG_SUN_TAPS points toward the sun, to
 * find how much sunlight reaches it. The result is blended over frames like the
 * clouds, in a volume of its own (g_sun). The integration pass multiplies it by
 * the fog's colour. That colour is the fog's in full light, so the clouds'
 * shadows also darken it, inside and outside the clouds. They also darken the
 * sun glow. */

#include "scene_fog_clouds.hlsli"
#include "scene_point_light.hlsli"
#define AERON_CLUSTER_UNIFORM_BINDING register(b1, space2)
#define AERON_CLUSTER_NO_FRAGMENT_BUFFERS 1
#include "scene_clustered_lights.hlsli"

Texture3D<float4>   g_history          : register(t1, space0);
SamplerState        g_history_sampler  : register(s1, space0);
/* The fog's shadow map: each texel holds the depth of the caster nearest to
 * the light. */
Texture2D<float>    g_sun_shadow         : register(t2, space0);
SamplerState        g_sun_shadow_sampler : register(s2, space0);
#if FOG_CLOUD_SUN
/* The previous frame's g_sun. */
Texture3D<float4>   g_sun_history         : register(t3, space0);
SamplerState        g_sun_history_sampler : register(s3, space0);
#define FOG_LIGHTS_REGISTER register(t4, space0)
#define FOG_CLUSTERS_REGISTER register(t5, space0)
#else
#define FOG_LIGHTS_REGISTER register(t3, space0)
#define FOG_CLUSTERS_REGISTER register(t4, space0)
#endif
StructuredBuffer<PbrPointLight> g_point_lights : FOG_LIGHTS_REGISTER;
/* The clusters' depth bins and tile masks (scene_clustered_lights.hlsli). */
StructuredBuffer<uint> g_cluster_data : FOG_CLUSTERS_REGISTER;
RWTexture3D<float4> g_lit              : register(u0, space1);
/* The spot lights' radiance in each cell, along this frame's jittered line
 * (scene_fog_spot.comp averages it over frames). */
RWTexture3D<float4> g_spot             : register(u1, space1);
#if FOG_CLOUD_SUN
/* x is the light that the sun adds to the cell's clouds, relative to the
 * fog's colour and per unit of cloud density. y is the share of the sunlight
 * that the clouds let through to the cell. z is how much of the fog's own
 * colour is left in the clouds' shadows, and w is the same inside the clouds,
 * times the amount of cloud. */
RWTexture3D<float4> g_sun              : register(u2, space1);
#endif

#define FOG_LIGHT_SPHERE 0u
#define FOG_LIGHT_SPOT 1u
#define FOG_LIGHT_TUBE 2u

/* The cells of a column that each thread does. The volume's depth must be a
 * multiple of it at both qualities (fog.c). */
#define FOG_CELLS 8

/* How much the square of a tube's half length in depth widens its light in
 * depth. This value is the closest to the exact light of bolts passing the
 * camera. */
#define FOG_TUBE_DEPTH 0.1f

/* The shadow tests in each cell on each frame. */
#define FOG_SHADOW_TAPS 4

/* Cells that the previous frame didn't see take more samples, because the
 * noise of their first frame takes about 30 frames to fade. */
#define FOG_CLOUD_NEW_TAPS 8
/* atan(x1) - atan(x0) for x1 >= x0. Subtracting the two loses precision
 * when both are large. */
float atan_difference(float x0, float x1)
{
    float product = x0 * x1;
    float angle   = atan((x1 - x0) / (1.0f + product));
    return product < -1.0f ? angle + 3.14159265f : angle;
}

/* A spot light's cone, or a one-sided light's side, along a column. Seen
 * from the light, every point of the column lies in one plane, at an angle
 * psi = atan(s / b) from the column's nearest point, s along the column and
 * b away from it. The cosine to the light's axis is then r cos(psi -
 * psi_axis), so the factor is clamp(k cos x + offset, 0, 1), squared for a
 * spot light, with x = psi - psi_axis. Its integral over x has a closed
 * form, and the light's 1 / d^2 is even in psi, so a cell gets the exact
 * average of the factor over its points. Taking the factor at one point per
 * cell made the light pulse as cells slid past it. */
struct FogCone
{
    float k;
    float offset;
    bool  squared;
    /* Where the factor stops being 1, and where it reaches 0. */
    float x_in;
    float x_out;
    /* The primitive (fog_cone_ramp) at both. */
    float ramp_in;
    float ramp_out;
    /* The integral over half a turn. */
    float half_turn;
    float psi_axis;
    float inv_b;
};

/* A primitive of k cos t + offset, or of its square. */
float fog_cone_ramp(FogCone c, float t, float cos_t, float sin_t)
{
    if (c.squared)
        return c.k * c.k * 0.5f * (t + sin_t * cos_t) + 2.0f * c.k * c.offset * sin_t + c.offset * c.offset * t;
    return c.k * sin_t + c.offset * t;
}

/* `v` is the light from the camera, and t0 the distance along the column's
 * unit direction `u` to its point nearest the light. */
FogCone fog_cone(float3 u, float3 v, float t0, float4 direction, float spot_offset, bool spot)
{
    FogCone c;
    /* From its own length: b^2 = |v|^2 - t0^2 loses its precision when the
     * column passes close to the light, and a direction longer than 1 made
     * the closed form overflow into bright squares. */
    float3 nearest = u * t0 - v;
    c.inv_b        = rsqrt(max(dot(nearest, nearest), 1.0e-12f));
    float a        = dot(nearest, direction.xyz) * c.inv_b;
    float b        = dot(u, direction.xyz);
    float r        = sqrt(a * a + b * b);
    c.psi_axis     = atan2(b, a);
    c.squared      = spot;
    c.k            = max(spot ? r * direction.w : r, 1.0e-6f);
    c.offset       = spot ? spot_offset : 0.0f;
    float cos_in   = clamp((1.0f - c.offset) / c.k, -1.0f, 1.0f);
    float cos_out  = clamp(-c.offset / c.k, -1.0f, 1.0f);
    c.x_in         = acos(cos_in);
    c.x_out        = acos(cos_out);
    c.ramp_in      = fog_cone_ramp(c, c.x_in, cos_in, sqrt((1.0f - cos_in) * (1.0f + cos_in)));
    c.ramp_out     = fog_cone_ramp(c, c.x_out, cos_out, sqrt((1.0f - cos_out) * (1.0f + cos_out)));
    c.half_turn    = c.x_in + c.ramp_out - c.ramp_in;
    return c;
}

/* A cone's terms at a point of the column. */
struct FogConePoint
{
    float psi;
    float cos_x;
    /* The factor's integral from x = 0 to the point. */
    float integral;
};

/* Returns the cone's terms at distance `s` along the column. */
FogConePoint fog_cone_point(FogCone c, float s)
{
    FogConePoint at;
    at.psi = atan(s * c.inv_b);
    /* The factor repeats every turn. */
    float x     = at.psi - c.psi_axis;
    float turns = round(x * (0.5f / 3.14159265f));
    x -= turns * 6.28318531f;
    float ax       = abs(x);
    at.cos_x       = cos(ax);
    float ramp     = ax <= c.x_in    ? c.ramp_in
                     : ax >= c.x_out ? c.ramp_out
                                     : fog_cone_ramp(c, ax, at.cos_x, sin(ax));
    float integral = min(ax, c.x_in) + ramp - c.ramp_in;
    at.integral    = 2.0f * turns * c.half_turn + (x < 0.0f ? -integral : integral);
    return at;
}

/* The factor's average over the column between two points. */
float fog_cone_average(FogCone c, FogConePoint near, FogConePoint far)
{
    float turn = far.psi - near.psi;
    if (turn < 1.0e-5f) {
        float factor = saturate(c.k * near.cos_x + c.offset);
        return c.squared ? factor * factor : factor;
    }
    return saturate((far.integral - near.integral) / turn);
}

/* How a tube lights a column (fog_tube). */
struct FogTube
{
    /* The average place of its light along its axis, from its centre. */
    float place;
    /* The average of 1 / h over the tube, h from the column's line. */
    float mean_inv_h;
    /* 1 / the width of the light in depth. */
    float inv_width;
};

/* A tube's light is spread evenly along it, as on surfaces. The column gets pi
 * times the average of 1 / h from it, which has a closed form:
 * log((h0 + h1 + l) / (h0 + h1 - l)) / l, h0 and h1 at the tube's ends, and l
 * the tube's length across the line. The average depth of the light also has
 * one. How the light is spread around that depth has none, so it's taken as a
 * sphere's, widened by the tube's length in depth. The picture hardly depends
 * on it.
 *
 * `v` is the tube's centre from the camera, `u` the column's unit direction,
 * `axis` the tube's unit direction, and `radius2` is added to h^2. */
FogTube fog_tube(float3 u, float3 v, float3 axis, float half_length, float radius2)
{
    FogTube tube;
    float  along   = dot(axis, u);
    /* The limit keeps the terms finite when the column is parallel to the
     * tube. */
    float  across2 = max(1.0f - along * along, 1.0e-4f);
    /* The centre and the axis, across the column. */
    float3 center  = v - u * dot(v, u);
    float3 across  = axis - u * along;
    float3 end0    = center - across * half_length;
    float3 end1    = center + across * half_length;
    float  h0      = sqrt(dot(end0, end0) + radius2);
    float  h1      = sqrt(dot(end1, end1) + radius2);
    float  l       = 2.0f * half_length * sqrt(across2);
    float  sum     = h0 + h1;
    tube.mean_inv_h = l > 0.01f * sum ? log((sum + l) / max(sum - l, 1.0e-6f * sum)) / l : 2.0f / sum;
    tube.place      = clamp(((h1 - h0) / (2.0f * half_length * tube.mean_inv_h) - dot(center, across)) / across2,
                            -half_length, half_length);
    float  depth    = along * half_length;
    tube.inv_width  = rsqrt(1.0f / (tube.mean_inv_h * tube.mean_inv_h) + FOG_TUBE_DEPTH * depth * depth);
    return tube;
}

/* Adds the illuminance of light `index`, integrated over each cell's
 * length, to `lit`. Cell i spans the distances bounds[i] to bounds[i + 1]
 * from the camera, along the unit direction `u`. `spread` is a cell's half
 * width at a distance of 1.
 *
 * A light at distance h from the line gives win / (h^2 + s^2) at distance
 * s along it from its nearest point, with win = 1 - d^4 / range^4 as on
 * surfaces. The integral is atan(s / h) / h - (h^2 s + s^3 / 3) / range^4,
 * over the part of the segment inside the light's range. h is widened by
 * the light's radius and the cell's half width, so the result stays finite
 * when a column passes through a small light. A spot light's cone and a
 * one-sided light's side are averaged over each cell (FogCone).
 *
 * A tube is a sphere at the average place of its light, with another width and
 * strength (fog_tube). These only depend on the column, and change smoothly
 * between columns. When the sphere was at the tube's point nearest the cells,
 * each run of FOG_CELLS cells had its own, and the tube showed as a ball at one
 * or both of its ends. The fog takes a one-sided tube as shining all around,
 * which is faster. */
void fog_point_light(uint index, uint kind, float3 u, float bounds[FOG_CELLS + 1], float spread,
                     inout float3 lit[FOG_CELLS])
{
    float4 position_range = g_point_lights[index].position_range;
    float3 v              = position_range.xyz - fog.volume_origin.xyz;
    float4 direction      = 0.0f.xxxx;
    if (kind != FOG_LIGHT_SPHERE)
        direction = g_point_lights[index].direction;
    FogTube tube = (FogTube)0;
    if (kind == FOG_LIGHT_TUBE) {
        float4 half_axis = g_point_lights[index].half_axis;
        float3 axis      = half_axis.xyz * direction.w;
        float  radius    = g_point_lights[index].color.w;
        float  width     = spread * max(dot(v, u), 0.0f);
        tube             = fog_tube(u, v, axis, half_axis.w, radius * radius + width * width);
        v += axis * tube.place;
    }
    float t0     = dot(v, u);
    float b2     = max(dot(v, v) - t0 * t0, 0.0f);
    float inv_r2 = position_range.w;
    if (!(b2 * inv_r2 < 1.0f))
        return;
    float chord = sqrt(1.0f / inv_r2 - b2);
    if (!(t0 + chord > bounds[0] && t0 - chord < bounds[FOG_CELLS]))
        return;
    float4 color      = g_point_lights[index].color;
    float  width      = spread * max(t0, 0.0f);
    float  inv_h      = rsqrt(b2 + color.w * color.w + width * width);
    /* The column gets pi times this. */
    float  strength   = inv_h;
    if (kind == FOG_LIGHT_TUBE) {
        inv_h    = tube.inv_width;
        strength = tube.mean_inv_h;
    }
    float  window     = inv_r2 * inv_r2;
    bool   oriented   = kind == FOG_LIGHT_SPOT || (kind == FOG_LIGHT_SPHERE && color.w < 0.0f);
    float  spot_offset = 0.0f;
    if (kind == FOG_LIGHT_SPHERE && oriented)
        direction = g_point_lights[index].direction;
    if (kind == FOG_LIGHT_SPOT)
        spot_offset = g_point_lights[index].half_axis.x;
    /* Each boundary's terms serve the cells on both sides of it. */
    FogCone      cone = (FogCone)0;
    FogConePoint near = (FogConePoint)0;
    float        s0   = clamp(bounds[0] - t0, -chord, chord);
    if (oriented) {
        cone = fog_cone(u, v, t0, direction, spot_offset, kind == FOG_LIGHT_SPOT);
        near = fog_cone_point(cone, s0);
    }
    [unroll] for (int i = 0; i < FOG_CELLS; i++) {
        float s1 = clamp(bounds[i + 1] - t0, -chord, chord);
        if (s1 > s0) {
            float integral = atan_difference(s0 * inv_h, s1 * inv_h) * strength -
                             window * (b2 * (s1 - s0) + (s1 * s1 * s1 - s0 * s0 * s0) * (1.0f / 3.0f));
            if (oriented) {
                FogConePoint far = fog_cone_point(cone, s1);
                integral *= fog_cone_average(cone, near, far);
                near = far;
            }
            lit[i] += color.rgb * max(integral, 0.0f);
            s0 = s1;
        }
    }
}

/* Returns whether `range` (first | last << 16) has any lights. */
bool fog_range_any(uint range)
{
    return (range & 0xffffu) <= (range >> 16u);
}

/* Adds the lights of one kind in `range` (first | last << 16) that are set
 * in the tile's mask at `mask_base`. */
void fog_light_range(uint range, uint mask_base, uint kind, float3 u, float bounds[FOG_CELLS + 1], float spread,
                     inout float3 lit[FOG_CELLS])
{
    if (!fog_range_any(range))
        return;
    uint first = range & 0xffffu;
    uint last  = range >> 16u;
    for (uint word = first >> 5u; word <= (last >> 5u); ++word) {
        uint mask = g_cluster_data[mask_base + word] & clustered_light_range_bits(word, first, last);
        while (mask != 0u) {
            uint index = (word << 5u) + firstbitlow(mask);
            mask &= mask - 1u;
            fog_point_light(index, kind, u, bounds, spread, lit);
        }
    }
}

/* The cluster tile's mask base at view point `uv`. */
uint fog_tile_mask_base(float2 uv)
{
    uint2 tile = (uint2)(saturate(uv) * float2(fs_cluster_viewport_width, fs_cluster_viewport_height)) /
                 fs_cluster_tile_size;
    tile = min(tile, uint2(fs_cluster_grid_x, fs_cluster_grid_y) - 1u);
    return clustered_light_mask_base(tile.y * fs_cluster_grid_x + tile.x);
}

/* Returns the lights in all the depth bins between view depths `near` and
 * `far`, as first | last << 16. x is for the spheres, y for the spot lights and
 * z for the tubes. A range is empty when its first light is after its last. */
uint3 fog_light_ranges(float near, float far)
{
    uint3 first = uint3(AERON_CLUSTER_EMPTY_RANGE, AERON_CLUSTER_EMPTY_RANGE, AERON_CLUSTER_EMPTY_RANGE);
    uint3 last  = 0u.xxx;
    [branch] if (lights_params.x > 0.0f && fs_cluster_point_count > 0u) {
        uint end = clustered_light_depth_slice(far);
        for (uint bin = clustered_light_depth_slice(near); bin <= end; ++bin) {
            uint  base   = AERON_CLUSTER_BIN_WORDS * bin;
            uint3 ranges = uint3(g_cluster_data[base], g_cluster_data[base + 1u], g_cluster_data[base + 2u]);
            first        = min(first, ranges & 0xffffu);
            last         = max(last, ranges >> 16u);
        }
    }
    return first | last << 16u;
}

/* Returns the distances from the camera of the cells' boundaries, along a ray
 * that is `stretch` long at a view depth of 1. */
void fog_cell_bounds(float z[FOG_CELLS + 1], float stretch, out float bounds[FOG_CELLS + 1])
{
    [unroll] for (int i = 0; i <= FOG_CELLS; i++)
        bounds[i] = z[i] * stretch;
}

/* Returns what turns the illuminance integrated over the cell between view
 * depths `near` and `far` into the radiance that its fog adds. The point
 * lights fade in near the camera, along a smoothstep. */
float fog_light_scale(float near, float far, float stretch)
{
    float fade = saturate(0.5f * (near + far) * stretch * lights_params.y);
    return lights_params.x * fade * fade * (3.0f - 2.0f * fade) / ((far - near) * stretch);
}

/* Returns the clouds in cell `cell`, between view depths `near` and `far`,
 * blended with the previous frame's. `ray` is the column's ray at a view depth
 * of 1, and `stretch` is its length. `rate` is how much the layer position
 * changes along it, and `spread` is scene_fog_layer_column_spread. */
CloudCell fog_cell_clouds(uint3 cell, float3 ray, float stretch, float near, float far, float rate, float spread,
                          float forward)
{
    CloudCell clouds = no_clouds();
    float  middle = 0.5f * (near + far);
    /* The cell's length and height both cover layer positions. */
    float  covered = length(float2(rate * (far - near), spread * middle));
    bool   cloudy  = clouds_noise.w > 0.0f;
    if (cloudy && scene_fog_layer_on(fog))
        cloudy = !cell_cloudless(ray, stretch, near, far, fog.layer_plane.w + rate * middle, covered);
    /* Where the middle of the cell was in the previous frame's volume. */
    bool   known = false;
    float3 place = 0.0f.xxx;
    [branch] if (cloudy && history_shift.w > 0.0f) {
        float  centre = scene_fog_boundary_depth(fog, (float)cell.z + 0.5f);
        float3 before = fog.volume_origin.xyz + ray * centre + history_shift.xyz - history.volume_origin.xyz;
        float2 before_uv;
        float  depth    = scene_fog_volume_locate(history, before, before_uv);
        float  boundary = scene_fog_boundary_index(history, depth);
        known           = dot(before, history.volume_forward.xyz) > 0.0f && all(before_uv >= 0.0f) &&
                all(before_uv <= 1.0f) && boundary <= history.volume_size.z;
        place           = float3(before_uv, boundary / history.volume_size.z);
    }
    [branch] if (cloudy) {
        int        taps  = known ? 1 : FOG_CLOUD_NEW_TAPS;
        CloudPoint along = cloud_direction(ray);
        clouds.sun = 0.0f.xxxx;
        [loop] for (int tap = 0; tap < taps; tap++) {
            float     part   = ((float)tap + clouds_params.z) / (float)taps;
            float     depth  = scene_fog_boundary_depth(fog, (float)cell.z + part);
            CloudPoint at    = cloud_move(cloud_camera(), along, depth);
            float     fade   = cloud_fade(depth * stretch);
            float     amount = cloud_amount(at, true, noise_mip(0.0f), 0.0f) * fade;
            CloudCell one    = cloud_lit(amount, at, fade, forward, noise_mip(0.0f));
            clouds.amount += one.amount / (float)taps;
            clouds.sun += one.sun / (float)taps;
        }
    }
    [branch] if (known) {
        clouds.amount = lerp(g_history.SampleLevel(g_history_sampler, place, 0.0f).a, clouds.amount, clouds_params.w);
#if FOG_CLOUD_SUN
        [branch] if (clouds_sun_fog.w > 0.0f)
            clouds.sun = lerp(g_sun_history.SampleLevel(g_sun_history_sampler, place, 0.0f), clouds.sun,
                              clouds_params.w);
#endif
    }
    return clouds;
}

/* A SIMD group of 32 threads covers 4 x 4 columns and 2 runs of cells in
 * depth.
 *
 * The clouds, the point lights and the spot lights come one after the other,
 * and each writes its results before the next one starts. When the results of
 * all three were kept until the end, they didn't fit in the registers, and the
 * pass took 0.12 ms longer (M4 Pro, 256 lights). */
[numthreads(4, 4, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint3 size  = (uint3)fog.volume_size.xyz;
    uint  first = id.z * FOG_CELLS;
    if (any(id.xy >= size.xy) || first >= size.z)
        return;
    float2 uv      = ((float2)id.xy + 0.5f) / (float2)size.xy;
    float3 ray     = scene_fog_volume_ray(fog, uv);
    float  stretch = length(ray);
    float  z[FOG_CELLS + 1];
    int    i;
    [unroll] for (i = 0; i <= FOG_CELLS; i++)
        z[i] = scene_fog_boundary_depth(fog, (float)(first + i));

    /* The clouds. */
    float amount[FOG_CELLS];
    {
        float rate   = dot(ray, fog.layer_plane.xyz);
        float spread = scene_fog_layer_column_spread(fog);
        /* Without FOG_CLOUD_SUN, this isn't used. */
        float forward = cloud_forward(ray / stretch);
        [unroll] for (i = 0; i < FOG_CELLS; i++) {
            uint3     cell   = uint3(id.xy, first + i);
            CloudCell clouds = fog_cell_clouds(cell, ray, stretch, z[i], z[i + 1], rate, spread, forward);
            amount[i]        = clouds.amount;
#if FOG_CLOUD_SUN
            g_sun[cell] = clouds.sun;
#endif
        }
    }

    /* The spheres and the tubes. A column is narrower than a cluster tile, so
     * it is inside one tile. The cells take the lights of all the depth bins
     * they span. */
    uint3  ranges = fog_light_ranges(z[0], z[FOG_CELLS]);
    float  width  = 1.0f / (fog.volume_right.w * fog.volume_size.x);
    float  bounds[FOG_CELLS + 1];
    float3 lit[FOG_CELLS];
    [unroll] for (i = 0; i < FOG_CELLS; i++)
        lit[i] = 0.0f.xxx;
    [branch] if (fog_range_any(ranges.x) || fog_range_any(ranges.z)) {
        uint mask_base = fog_tile_mask_base(uv);
        fog_cell_bounds(z, stretch, bounds);
        fog_light_range(ranges.x, mask_base, FOG_LIGHT_SPHERE, ray / stretch, bounds, width, lit);
        fog_light_range(ranges.z, mask_base, FOG_LIGHT_TUBE, ray / stretch, bounds, width, lit);
    }
    [unroll] for (i = 0; i < FOG_CELLS; i++)
        g_lit[uint3(id.xy, first + i)] = float4(lit[i] * fog_light_scale(z[i], z[i + 1], stretch), amount[i]);

    /* The spot lights go to their own volume, along a line that moves across
     * the column from frame to frame (spot_jitter), with the mask of the tile
     * that line is in. Next to a spot light, its light changes much faster
     * across the view than a column, so the column's centre line alone made the
     * cone's base snap from column to column; scene_fog_spot.comp averages the
     * lines over frames. The other lights stay exact on every frame, so moving
     * lights leave no trail. */
    [unroll] for (i = 0; i < FOG_CELLS; i++)
        lit[i] = 0.0f.xxx;
    [branch] if (fog_range_any(ranges.y)) {
        float2 spot_uv      = uv + spot_jitter.xy / fog.volume_size.xy;
        float3 spot_ray     = scene_fog_volume_ray(fog, spot_uv);
        float  spot_stretch = length(spot_ray);
        fog_cell_bounds(z, spot_stretch, bounds);
        fog_light_range(ranges.y, fog_tile_mask_base(spot_uv), FOG_LIGHT_SPOT, spot_ray / spot_stretch, bounds, width,
                        lit);
    }

    /* The share of each cell that the sun lights past the ships. It's 0
     * without shadows.
     *
     * Tap j is in quarter j of the column, moved within it by this frame's
     * jitter, and in quarter (3 j) mod 4 of the cell's depth. The map is
     * orthographic, so a point's place in it changes linearly with its depth
     * along its line. */
    float sun_lit[FOG_CELLS];
    [unroll] for (i = 0; i < FOG_CELLS; i++)
        sun_lit[i] = 0.0f;
    [branch] if (sun_shadow_params.x > 0.0f && fog.color.w > 0.0f) {
        float3 base = mul(sun_shadow, float4(fog.volume_origin.xyz, 1.0f)).xyz;
        [unroll] for (int j = 0; j < FOG_SHADOW_TAPS; j++) {
            float2 offset  = (float2(j & 1, j >> 1) - 0.5f + spot_jitter.xy) * 0.5f;
            float3 step    = mul(sun_shadow, float4(scene_fog_volume_ray(fog, uv + offset / fog.volume_size.xy), 0.0f)).xyz;
            float  stratum = ((float)((3 * j) & 3) + spot_jitter.z) / (float)FOG_SHADOW_TAPS;
            [unroll] for (i = 0; i < FOG_CELLS; i++) {
                float3 p = base + step * scene_fog_boundary_depth(fog, (float)(first + i) + stratum);
                float  through = 1.0f;
                if (all(abs(p.xy) <= 1.0f) && p.z >= 0.0f && p.z <= 1.0f) {
                    float2 map_uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
                    float  caster = g_sun_shadow.SampleLevel(g_sun_shadow_sampler, map_uv, 0.0f);
                    through       = p.z + sun_shadow_params.y >= caster ? 1.0f : 0.0f;
                }
                sun_lit[i] += through / (float)FOG_SHADOW_TAPS;
            }
        }
    }
    [unroll] for (i = 0; i < FOG_CELLS; i++)
        g_spot[uint3(id.xy, first + i)] = float4(lit[i] * fog_light_scale(z[i], z[i + 1], stretch), sun_lit[i]);
}
