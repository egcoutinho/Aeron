/*
 * Velocity STAMP fragment shader for the alpha-BLEND range of a mesh with
 * animated materials (instance flag velocity_stamp).
 *
 * Like scene_pbr_prepass_stamp.frag, plus the texels that a flipbook's
 * colour frame covers: a crack shows on glass whose own texture is clear.
 *
 * t0/s0 base-color atlas, t1/s1 the effect atlas; storage t2 materials,
 * t3 variant map, t4 the mesh's animation records.
 */

#include "scene_pbr_atlas_sample.hlsli"
#include "scene_pbr_prepass_common.hlsli"
#include "scene_pbr_vsout.hlsli"

#define AERON_PBR_MATERIAL_REGISTER t2
#define AERON_PBR_VARIANT_REGISTER t3
#include "scene_pbr_material_alpha.hlsli"

Texture2DArray g_effect_layer : register(t1, space2);
SamplerState g_effect_layer_sampler : register(s1, space2);
StructuredBuffer<uint4> g_anim_records : register(t4, space2);

/* AeronScenePbrAnimBlock, as in scene_pbr_mesh_impl.hlsli. */
cbuffer PbrAnimFS : register(b0, space3)
{
    float4 fs_anim;
    uint4  fs_anim_state;
    float4 fs_anim_energy;
    float4 fs_anim_onset[8];
};
#define AERON_ANIM_RECORD(i) g_anim_records[i]
#define AERON_ANIM_ONSET(state) fs_anim_onset[(state) >> 2u][(state) & 3u]
#include "material_anim.hlsli"
#include "material_anim_frame.hlsli"

/* As scene_pbr_prepass_stamp.frag. */
static const float STAMP_ALPHA_CUTOFF = 0.5f;
/* A crack's fine lines are faint, and the frame is clear around them. */
static const float STAMP_FRAME_CUTOFF = 0.05f;

struct FSOut
{
    float2 normal   : SV_Target0; /* write-masked by the pipeline */
    float2 velocity : SV_Target1;
};

/* The alpha of the material's colour frame, 0 when none shows. */
float frame_alpha(uint4 anim, float2 uv)
{
    if (anim.y == 0u)
        return 0.0f;
    uint  flipbook, next;
    float blend;
    uint  frame = material_anim_layer_frame(anim, AERON_ANIM_LAYER_COLOUR, fs_anim_state.x, fs_anim.x, flipbook,
                                            next, blend);
    if (frame == 0u)
        return 0.0f;
    uint4  record = g_anim_records[frame];
    float4 rect   = float4(record.y & 0xFFFFu, record.y >> 16, record.z & 0xFFFFu, record.z >> 16) / fs_anim.y;
    return atlas_sample(g_effect_layer, g_effect_layer_sampler, uv, rect, record.x & 0xFFFu,
                        (record.x >> 12) & 0xFu).a;
}

FSOut main(PbrStampVSOut i)
{
    GltfMaterial material = pbr_resolve_material(
        i.material_lookup.x, i.material_lookup.y, i.material_lookup.z, i.material_lookup.w);
    float base  = pbr_base_alpha(material, i.uv);
    float frame = frame_alpha(material.anim, i.uv);
    clip(max(base - STAMP_ALPHA_CUTOFF, frame - STAMP_FRAME_CUTOFF));

    FSOut o;
    o.normal = float2(0.0f, 0.0f);
    o.velocity = pbr_prepass_velocity(i.clip_curr, i.clip_prev);
    return o;
}
