/* Fog (AeronScene_SetFog). A surface at distance d keeps
 * T = exp(-density * d) of its light, and the fog's colour makes up the
 * rest: colour * T + fog * (1 - T).
 *
 * The fog's colour is the sky in the same direction, read from the specular
 * cube, or a colour of its own. The sky is read heavily blurred: light from
 * all around lights the fog, so its colour changes slowly across the view
 * and has none of the detail of the sky far behind it. The key
 * light adds a glow toward its direction.
 *
 * The fog reaches a distance from the camera (sun_direction.w, the extent
 * of AeronScene_SetFog). Anything farther, the sky included, is seen through
 * all of it.
 *
 * The fog can have a layer, which is a second fog on the other side of a
 * plane. The amount of fog then depends on the direction of the line of
 * sight (see "The layer" below).
 *
 * With the volume (fog.c, AeronScene_SetFogQuality), a grid that follows the
 * view holds the fog up to depth R: the light the fog adds in front of a
 * point, and how much of the point's light gets through. R is where the fog
 * stops, but at most a few visibility distances. Past R, the formula covers
 * the rest of the fog.
 *
 * Blended effects only fade by T (scene_fog_effect_transmittance), because
 * what is behind them is already fogged. Effects on the sky fade like the
 * sky (scene_fog_sky_transmittance). */

#ifndef SCENE_FOG_HLSLI
#define SCENE_FOG_HLSLI

/* Mirrors AeronSceneFogGPU (src/scene/internal.h). */
struct SceneFog
{
    /* x: the density per world unit (0: no fog), y: the sky's opacity,
     * z: the scale of the specular cube's radiance (0: the fog has its own
     * colour), w: the cube's mip to read. */
    float4 params;
    /* rgb: the fog's own colour, w: the sun glow. */
    float4 color;
    /* xyz: toward the key light, in world space; w: where the fog stops,
     * from the camera (0: never). With the volume, pushed out by the clear
     * space around the camera (fog.c fog_volume_end). */
    float4 sun_direction;
    /* rgb: the key light's illuminance. */
    float4 sun_color;
    /* xyz: the camera position (set without the volume too); w: the
     * volume's range R in view depth (0: no volume). The fields below are
     * zero without the volume. */
    float4 volume_origin;
    /* The world-to-view rows. w: 1 / tan of the half field of view across,
     * then down, then the depth of the first slice boundary. */
    float4 volume_right;
    float4 volume_down;
    float4 volume_forward;
    /* xy: the projection's offsets, z: the slices per unit of log depth,
     * w: the density outside the clouds, also past the volume. */
    float4 volume_grid;
    /* xyz: the cells across, down and in depth, w: how many times more columns
     * the volume that the draws read has, across and down. */
    float4 volume_size;
    /* The effects' opacity targets (scene_effects_opacity.hlsli), which
     * blended effects fade by as they fade by the fog: x the render pixels
     * across one pixel of the volume effects' target, yz the viewport's
     * first render pixel, w 1 when any slot holds a target (also without
     * fog). */
    float4 effects_opacity;
    /* xyz: the camera's position, for the opacity targets (also without
     * fog). */
    float4 effects_opacity_camera;
    /* 1 where a slot holds its kind's target, 0 where it holds a
     * placeholder: x the volume effects', y the sprites', z the particles'.
     * w isn't about the effects: it's 1 when the ships can read their fog from
     * a picture (scene_fog_ships_read). */
    float4 effects_opacity_slots;
    /* This and layer_params are zero without a layer. A point's layer
     * position is 0 where the fog starts to change, and 1 where it has fully
     * changed. xyz holds how fast the layer position changes along each
     * world axis, per world unit, and w holds the camera's layer position. */
    float4 layer_plane;
    /* x holds the layer's density per world unit, or 0 for no fog. y holds
     * the maximum length that a line can cross in each of the two fogs. z
     * holds the clear space around the camera, or 0 without the volume. w is
     * above 0 with a layer, and scales a line's slope in
     * scene_fog_layer_limits. */
    float4 layer_params;
};

/* How much the glow leans toward the light (Henyey-Greenstein g). */
static const float kSceneFogSunAnisotropy = 0.75f;

/* The sunlight that the fog scatters toward the camera along the unit world
 * direction `direction` (the sun glow). */
float3 scene_fog_sun(SceneFog fog, float3 direction)
{
    if (fog.color.w <= 0.0f)
        return float3(0.0f, 0.0f, 0.0f);
    const float g = kSceneFogSunAnisotropy;
    float cos_theta = dot(direction, fog.sun_direction.xyz);
    float base = max(1.0f + g * g - 2.0f * g * cos_theta, 1.0e-4f);
    float phase = (1.0f - g * g) / (4.0f * 3.14159265f * base * sqrt(base));
    return fog.sun_color.rgb * (fog.color.w * phase);
}

/* The fog's colour without the sun glow. `sky` is the specular cube's
 * colour in the fog's direction, read at mip fog.params.w. It is used only
 * when fog.params.z is above 0. */
float3 scene_fog_ambient(SceneFog fog, float3 sky)
{
    return fog.params.z > 0.0f ? sky * fog.params.z : fog.color.rgb;
}

/* The fog's colour along the unit world direction `direction`, from the
 * camera, with `sky` as in scene_fog_ambient. */
float3 scene_fog_color(SceneFog fog, float3 direction, float3 sky)
{
    return scene_fog_ambient(fog, sky) + scene_fog_sun(fog, direction);
}

float3 scene_fog_apply(float3 color, float transmittance, float3 fog_color)
{
    return lerp(fog_color, color, transmittance);
}

/* ---- The volume ----
 *
 * Each column of cells covers a patch of the view. Along a column, boundary 0
 * is the camera, boundary 1 is at view depth z1, and the next boundaries
 * are each deeper by the same factor, up to R. A depth between two
 * boundaries has a fractional index. Cell k holds the fog between the
 * camera and boundary k + 1. */

bool scene_fog_volume_on(SceneFog fog)
{
    return fog.volume_origin.w > 0.0f;
}

float scene_fog_boundary_depth(SceneFog fog, float boundary)
{
    float z1 = fog.volume_forward.w;
    return boundary <= 1.0f ? boundary * z1 : z1 * exp((boundary - 1.0f) / fog.volume_grid.z);
}

float scene_fog_boundary_index(SceneFog fog, float depth)
{
    float z1 = fog.volume_forward.w;
    return depth <= z1 ? depth / z1 : 1.0f + log(depth / z1) * fog.volume_grid.z;
}

/* The world-space ray through the view point `uv` (0 to 1 across and down),
 * scaled to a view depth of 1. */
float3 scene_fog_volume_ray(SceneFog fog, float2 uv)
{
    float2 ndc = uv * 2.0f - 1.0f;
    float  x   = (ndc.x - fog.volume_grid.x) / fog.volume_right.w;
    float  y   = (ndc.y + fog.volume_grid.y) / fog.volume_down.w;
    return fog.volume_right.xyz * x + fog.volume_down.xyz * y + fog.volume_forward.xyz;
}

/* ---- The layer ----
 *
 * The base fog changes into the layer between two parallel planes. A
 * point's layer position is 0 at the first plane and 1 at the second. The
 * base fog's share there is 1 - saturate(position), and the layer has the
 * rest.
 *
 * The layer position changes at a constant rate along a straight line, so
 * the length of the line in each fog has an exact formula. Each length is
 * then capped (scene_fog_layer_limits). fog.c has a copy of this formula
 * (fog_layer_line_depth), so change both together.
 *
 * Each pixel computes the formula. Reading the fog from the volume instead
 * would blur the top of the fog, because the volume's cells are tens of
 * metres tall a few kilometres away. So with a layer, the volume only holds
 * the clouds and the fog's colour (scene_fog_volume_light). */

/* This is the length of an endless line. A density times it must stay
 * finite. fog.c has the same value (FOG_NO_LIMIT). */
static const float kSceneFogNoLimit = 1.0e30f;
/* When the layer position changes by less than this along a line, the line
 * takes the share at its middle. The difference of the two integrals would
 * be too imprecise. */
static const float kSceneFogLayerSmallChange = 1.0e-3f;

/* A shader that only handles one case can define SCENE_FOG_LAYER as 1 (with
 * a layer) or 0 (without) before it includes this file. The compiler then
 * removes the code of the other case. */
bool scene_fog_layer_on(SceneFog fog)
{
#ifdef SCENE_FOG_LAYER
    return SCENE_FOG_LAYER != 0;
#else
    return fog.layer_params.w > 0.0f;
#endif
}

/* Returns the integral of the base fog's share from layer position 0 to
 * `x`. */
float scene_fog_layer_share_integral(float x)
{
    float c = saturate(x);
    return min(x, 0.0f) + c - 0.5f * c * c;
}

/* Returns the base fog's share of a line that goes from layer position `x0`
 * to `x1`. */
float scene_fog_layer_line_share(float x0, float x1)
{
    float change = x1 - x0;
    if (abs(change) < kSceneFogLayerSmallChange)
        return 1.0f - saturate(x0 + 0.5f * change);
    return saturate((scene_fog_layer_share_integral(x1) - scene_fog_layer_share_integral(x0)) / change);
}

/* Returns the maximum length that a line from the camera can cross in the
 * base fog (x) and in the layer (y). `rate` is how much the layer position
 * changes per unit of length along the line.
 *
 * The fog around the camera always gets the full limit. The limit of the
 * other fog falls to 0 as the line gets level with the plane. Otherwise, fog
 * seen from above would end in a sharp line at the horizon. */
float2 scene_fog_layer_limits(SceneFog fog, float rate)
{
    float steep = smoothstep(0.0f, 1.0f, abs(rate) * fog.layer_params.w);
    float own   = 1.0f - saturate(fog.layer_plane.w);
    return fog.layer_params.y * lerp(steep * steep, 1.0f, float2(own, 1.0f - own));
}

/* Returns the range of layer positions across a column of the volume, per
 * unit of view depth. */
float scene_fog_layer_column_spread(SceneFog fog)
{
    float2 column = 2.0f / (float2(fog.volume_right.w, fog.volume_down.w) * fog.volume_size.xy);
    return column.x * abs(dot(fog.volume_right.xyz, fog.layer_plane.xyz)) +
           column.y * abs(dot(fog.volume_down.xyz, fog.layer_plane.xyz));
}

/* Returns the optical depth of a line from the camera that is `distance`
 * long, with `lengths.x` of it in the base fog and `lengths.y` in the layer.
 * `limits` comes from scene_fog_layer_limits.
 *
 * With the volume, the density rises from 0 at the camera to full at the end
 * of the clear space, which removes up to half of that distance of fog. The
 * clear space is usually a few metres, so the shares at the camera are used
 * to split this between the two fogs. */
float scene_fog_layer_lengths_depth(SceneFog fog, float2 lengths, float distance, float2 limits)
{
    float start   = fog.layer_params.z;
    float cleared = distance < start ? distance - distance * distance / (2.0f * start) : 0.5f * start;
    float own     = 1.0f - saturate(fog.layer_plane.w);
    lengths       = min(max(lengths - cleared * float2(own, 1.0f - own), 0.0f), limits);
    return fog.params.x * lengths.x + fog.layer_params.x * lengths.y;
}

/* Returns the optical depth of the fog between the camera and a point.
 * `to_point` goes from the camera to the point and is `distance` long. */
float scene_fog_layer_depth(SceneFog fog, float3 to_point, float distance)
{
    float x0  = fog.layer_plane.w;
    float x1  = x0 + dot(to_point, fog.layer_plane.xyz);
    float own = distance * scene_fog_layer_line_share(x0, x1);
    float2 limits = scene_fog_layer_limits(fog, (x1 - x0) / max(distance, 1.0e-6f));
    return scene_fog_layer_lengths_depth(fog, float2(own, distance - own), distance, limits);
}

/* Returns the optical depth of all the fog along a line from the camera that
 * never ends, so it always reaches the limit of the fog that it goes toward.
 * `rate` and `limits` are those of scene_fog_layer_limits. */
float scene_fog_layer_endless_depth(SceneFog fog, float rate, float2 limits)
{
    float  steep   = max(abs(rate), 1.0e-12f);
    float  x0      = fog.layer_plane.w;
    float  c       = saturate(x0);
    float  own     = (0.5f * (1.0f - c) * (1.0f - c) - min(x0, 0.0f)) / steep;
    float  layer   = (max(x0 - 1.0f, 0.0f) + 0.5f * c * c) / steep;
    float2 lengths = rate < 0.0f ? float2(kSceneFogNoLimit, layer) : float2(own, kSceneFogNoLimit);
    return scene_fog_layer_lengths_depth(fog, lengths, kSceneFogNoLimit, limits);
}

/* Returns the optical depth of all the fog along the unit world direction
 * `direction`. */
float scene_fog_layer_sky_depth(SceneFog fog, float3 direction)
{
    float rate = dot(direction, fog.layer_plane.xyz);
    return scene_fog_layer_endless_depth(fog, rate, scene_fog_layer_limits(fog, rate));
}

/* Returns how much of the distance to `to_point` (from the camera,
 * `distance` long) is fog past the volume. Without a volume, that is all of
 * it up to the range. This is only for a fog without a layer. */
float scene_fog_distance_past_volume(SceneFog fog, float3 to_point, float distance)
{
    float range = fog.sun_direction.w;
    float fog_end = range > 0.0f ? min(distance, range) : distance;
    if (!scene_fog_volume_on(fog))
        return fog_end;
    /* The part of the line that the volume covers. */
    float depth  = dot(to_point, fog.volume_forward.xyz);
    float inside = depth > fog.volume_origin.w ? distance * (fog.volume_origin.w / depth) : distance;
    return max(fog_end - inside, 0.0f);
}

/* The same along the unit world direction `direction`, all the way out:
 * negative when the fog never stops. */
float scene_fog_sky_past_volume(SceneFog fog, float3 direction)
{
    float range = fog.sun_direction.w;
    if (range <= 0.0f)
        return -1.0f;
    float depth = dot(direction, fog.volume_forward.xyz);
    return depth > 0.0f ? max(range - fog.volume_origin.w / depth, 0.0f) : 0.0f;
}

/* Returns the optical depth of the fog in front of a point that isn't in the
 * volume. x is for the part of the line that the volume covers, and y for
 * the part past it. Without a layer, x is 0, because the volume holds that
 * fog. `to_point` goes from the camera to the point and is `distance`
 * long. */
float2 scene_fog_depths(SceneFog fog, float3 to_point, float distance)
{
    if (!scene_fog_layer_on(fog)) {
        /* There are no clouds past the volume, so only the density outside
         * them counts. */
        float density = scene_fog_volume_on(fog) ? fog.volume_grid.w : fog.params.x;
        return float2(0.0f, density * scene_fog_distance_past_volume(fog, to_point, distance));
    }
    float depth = scene_fog_layer_depth(fog, to_point, distance);
    if (!scene_fog_volume_on(fog))
        return float2(0.0f, depth);
    float view_depth = dot(to_point, fog.volume_forward.xyz);
    if (view_depth <= fog.volume_origin.w)
        return float2(depth, 0.0f);
    float share  = fog.volume_origin.w / view_depth;
    float inside = scene_fog_layer_depth(fog, to_point * share, distance * share);
    return float2(inside, max(depth - inside, 0.0f));
}

/* Returns the optical depth of the fog along `ray`, which goes from the
 * camera to a view depth of 1 and is `stretch` long. x is for the part of the
 * line in the volume, and y for the part past it. This is only for a fog with
 * a layer and the volume. */
float2 scene_fog_layer_sky_depths(SceneFog fog, float3 ray, float stretch)
{
    float  rate   = dot(ray, fog.layer_plane.xyz) / stretch;
    float2 limits = scene_fog_layer_limits(fog, rate);
    float  end    = fog.volume_origin.w * stretch;
    float  x0     = fog.layer_plane.w;
    float  own    = end * scene_fog_layer_line_share(x0, x0 + rate * end);
    float  inside = scene_fog_layer_lengths_depth(fog, float2(own, end - own), end, limits);
    return float2(inside, max(scene_fog_layer_endless_depth(fog, rate, limits) - inside, 0.0f));
}

/* Without clouds, the draws read the volume at twice its resolution across the
 * view (scene_fog_upsample.comp), smoothed with a quadratic B-spline. With
 * clouds, the sky and the ships have finer pictures, and the few other draws
 * read the volume itself. Both blend linearly between the columns. */

/* The functions below read the integrated volume (scene_fog_integrate.comp):
 * rgb is the light the fog adds and a is the optical depth, so the
 * transmittance is exp(-a). Half floats can't hold the small transmittances
 * of dense fog, and the optical depth interpolates more evenly.
 *
 * With a layer, a only holds the optical depth of the clouds, and the reader
 * adds the fog's (scene_fog_depths). rgb holds the fog's colour, because the
 * light that the fog adds depends on its exact depth at the pixel. Use
 * scene_fog_volume_light to get that light.
 *
 * Shaders bind the volume as a storage texture and pass it in. shadercross
 * numbers a storage texture after the sampled textures declared before it,
 * whatever its register, so a shader must declare the volume after all of
 * its sampled textures. */

float4 scene_fog_volume_slice(Texture3D<float4> volume, int2 p0, int2 p1, float2 f, int slice)
{
    float4 a = volume.Load(int4(p0.x, p0.y, slice, 0));
    float4 b = volume.Load(int4(p1.x, p0.y, slice, 0));
    float4 c = volume.Load(int4(p0.x, p1.y, slice, 0));
    float4 d = volume.Load(int4(p1.x, p1.y, slice, 0));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

/* The volume at view point `uv` and boundary index `boundary`, filtered
 * between the cells: rgb is the light the fog adds in front of that point,
 * a its optical depth. */
float4 scene_fog_volume_sample(Texture3D<float4> volume, SceneFog fog, float2 uv, float boundary)
{
    float2 size = fog.volume_size.xy * fog.volume_size.w;
    float2 p    = clamp(uv * size - 0.5f, 0.0f, size - 1.0f);
    int2   p0   = (int2)p;
    int2   p1   = min(p0 + 1, (int2)size - 1);
    float2 f    = p - (float2)p0;
    /* Cell k holds boundary k + 1; boundary 0 is the camera, with nothing
     * in front of it. */
    float t = min(boundary, fog.volume_size.z) - 1.0f;
    if (t < 0.0f) {
        /* With a layer, rgb is a colour, so it doesn't fade toward the
         * camera. */
        float4 first = scene_fog_volume_slice(volume, p0, p1, f, 0);
        if (scene_fog_layer_on(fog))
            return float4(first.rgb, first.a * (t + 1.0f));
        return first * (t + 1.0f);
    }
    int k0 = (int)t;
    int k1 = min(k0 + 1, (int)fog.volume_size.z - 1);
    return lerp(scene_fog_volume_slice(volume, p0, p1, f, k0), scene_fog_volume_slice(volume, p0, p1, f, k1),
                t - (float)k0);
}

/* Returns the light that the fog adds. `cells` is the value read from the
 * volume. `kept` is the share of the light behind the fog that gets through
 * it, up to the end of the volume. */
float3 scene_fog_volume_light(SceneFog fog, float4 cells, float kept)
{
    return scene_fog_layer_on(fog) ? cells.rgb * (1.0f - kept) : cells.rgb;
}

/* Returns the view depth of `to_point` (from the camera) and its view
 * point in `uv`. */
float scene_fog_volume_locate(SceneFog fog, float3 to_point, out float2 uv)
{
    float3 view  = float3(dot(to_point, fog.volume_right.xyz), dot(to_point, fog.volume_down.xyz),
                          dot(to_point, fog.volume_forward.xyz));
    float  depth = max(view.z, 1.0e-4f);
    float2 ndc   = float2(view.x / depth * fog.volume_right.w + fog.volume_grid.x,
                          view.y / depth * fog.volume_down.w - fog.volume_grid.y);
    uv = ndc * 0.5f + 0.5f;
    return depth;
}

/* The volume in front of `to_point`, from the camera. */
float4 scene_fog_volume_read(Texture3D<float4> volume, SceneFog fog, float3 to_point)
{
    float2 uv;
    float  depth = scene_fog_volume_locate(fog, to_point, uv);
    return scene_fog_volume_sample(volume, fog, uv, scene_fog_boundary_index(fog, depth));
}

/* The whole volume along the world direction `direction`, which can have any
 * length, for the sky. */
float4 scene_fog_volume_read_far(Texture3D<float4> volume, SceneFog fog, float3 direction)
{
    float2 uv;
    scene_fog_volume_locate(fog, direction, uv);
    /* The last slice holds the whole volume. */
    float2 size = fog.volume_size.xy * fog.volume_size.w;
    float2 p    = clamp(uv * size - 0.5f, 0.0f, size - 1.0f);
    int2   p0   = (int2)p;
    int2   p1   = min(p0 + 1, (int2)size - 1);
    return scene_fog_volume_slice(volume, p0, p1, p - (float2)p0, (int)fog.volume_size.z - 1);
}

/* The value of a pixel without ships, in the picture that scene_fog_ships_read
 * reads. It's far below any real value. */
#define FOG_SHIPS_NONE -100.0f
/* scene_fog_ships_read doesn't use the picture for a point that is farther than
 * this from the depths of the ships in it, in powers of 2. It's 7%. */
#define FOG_SHIPS_REACH 0.1f

/* Reads the fog in front of `to_point`, a point on a ship, from the ships'
 * picture (scene_fog_ships_impl.hlsli g_ships). `cells` has the same form as the
 * result of scene_fog_volume_read. Returns false when the picture doesn't have
 * a ship there, and the point must then read the volume. */
bool scene_fog_ships_read(Texture3D<float4> ships, SceneFog fog, float3 to_point, out float4 cells)
{
    cells = 0.0f.xxxx;
    if (fog.effects_opacity_slots.w <= 0.0f)
        return false;
    float2 uv;
    float  depth = log2(min(scene_fog_volume_locate(fog, to_point, uv) / fog.volume_origin.w, 1.0f));
    uint3  size;
    ships.GetDimensions(size.x, size.y, size.z);
    float2 p    = clamp(uv * (float2)size.xy - 0.5f, 0.0f, (float2)size.xy - 1.0f);
    int2   p0   = (int2)p;
    int2   p1   = min(p0 + 1, (int2)size.xy - 1);
    float2 f    = p - (float2)p0;
    float4 far0 = ships.Load(int4(p0.x, p0.y, 0, 0));
    float4 far1 = ships.Load(int4(p1.x, p0.y, 0, 0));
    float4 far2 = ships.Load(int4(p0.x, p1.y, 0, 0));
    float4 far3 = ships.Load(int4(p1.x, p1.y, 0, 0));
    /* From here, each value has one component for each of the 4 pixels. */
    float4x4 near  = transpose(float4x4(ships.Load(int4(p0.x, p0.y, 1, 0)), ships.Load(int4(p1.x, p0.y, 1, 0)),
                                        ships.Load(int4(p0.x, p1.y, 1, 0)), ships.Load(int4(p1.x, p1.y, 1, 0))));
    float4   first = near[2];
    float4   last  = near[3];
    float4   away  = max(first - depth, depth - last);
    if (min(min(away.x, away.y), min(away.z, away.w)) > FOG_SHIPS_REACH)
        return false;
    float4 share = float4((1.0f - f.x) * (1.0f - f.y), f.x * (1.0f - f.y), (1.0f - f.x) * f.y, f.x * f.y);
    /* The pixels without a ship don't count. */
    share        = (share + 1.0e-4f) * step(0.5f * FOG_SHIPS_NONE, last);
    share       /= dot(share, 1.0f.xxxx);
    /* 0 at the nearest ship, and 1 at the farthest one or when they are the
     * same. */
    float4 apart = last - first;
    float4 part  = select(apart > 5.0e-4f, saturate((depth - first) / max(apart, 5.0e-4f)), 1.0f.xxxx);
    float4 tau   = lerp(near[0], float4(far0.a, far1.a, far2.a, far3.a), part);
    float4 light = lerp(near[1], 1.0f.xxxx, part) * share;
    cells = float4(far0.rgb * light.x + far1.rgb * light.y + far2.rgb * light.z + far3.rgb * light.w, dot(tau, share));
    return true;
}

/* Returns how `color` looks through the fog of `cells`, a value read from the
 * volume or from the ships' picture. `depth` is the layer's part of
 * scene_fog_depths. */
float3 scene_fog_apply_cells(SceneFog fog, float3 color, float4 cells, float depth)
{
    if (scene_fog_layer_on(fog)) {
        float kept = exp(-(cells.a + depth));
        return color * kept + scene_fog_volume_light(fog, cells, kept);
    }
    return color * exp(-cells.a) + cells.rgb;
}

/* Returns how `color` looks through the fog, for a point at `to_point` from
 * the camera. `depths` comes from scene_fog_depths. `fog_color` is the fog's
 * colour toward the point (scene_fog_color). It's only used when `depths.y`
 * is above 0, so the caller can skip reading it otherwise. */
float3 scene_fog_apply_point(Texture3D<float4> volume, SceneFog fog, float3 color, float3 to_point, float2 depths,
                             float3 fog_color)
{
    if (depths.y > 0.0f)
        color = scene_fog_apply(color, exp(-depths.y), fog_color);
    if (scene_fog_volume_on(fog))
        color = scene_fog_apply_cells(fog, color, scene_fog_volume_read(volume, fog, to_point), depths.x);
    return color;
}

/* What a blended effect at `world_position` keeps of its light. */
float scene_fog_effect_transmittance(Texture3D<float4> volume, SceneFog fog, float3 world_position)
{
    if (fog.params.x <= 0.0f)
        return 1.0f;
    float3 to_point = world_position - fog.volume_origin.xyz;
    float2 depths   = scene_fog_depths(fog, to_point, length(to_point));
    float  depth    = depths.x + depths.y;
    if (scene_fog_volume_on(fog))
        depth += scene_fog_volume_read(volume, fog, to_point).a;
    return exp(-depth);
}

/* Returns the share of the sky's light that gets through the fog along the
 * world direction `direction`, which can have any length. */
float scene_fog_sky_transmittance(Texture3D<float4> volume, SceneFog fog, float3 direction)
{
    if (fog.params.x <= 0.0f)
        return 1.0f;
    direction = normalize(direction);
    if (!scene_fog_volume_on(fog))
        return scene_fog_layer_on(fog) ? exp(-scene_fog_layer_sky_depth(fog, direction)) : 1.0f - fog.params.y;
    /* With a layer, the volume only holds the clouds. */
    if (scene_fog_layer_on(fog))
        return exp(-scene_fog_volume_read_far(volume, fog, direction).a - scene_fog_layer_sky_depth(fog, direction));
    /* When the fog never stops, it hides the sky completely. */
    float past = scene_fog_sky_past_volume(fog, direction);
    if (past < 0.0f)
        return 0.0f;
    return exp(-scene_fog_volume_read_far(volume, fog, direction).a - fog.volume_grid.w * past);
}

#endif
