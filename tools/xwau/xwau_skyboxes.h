#ifndef AERON_XWAU_SKYBOXES_H
#define AERON_XWAU_SKYBOXES_H

/*
 * Converts the [SkyBoxes] and [Clouds] sections of XWAU's missions (the cube
 * maps and the clouds of the ddraw wrapper) into entries of OpenXWA's
 * environment manifest, flight/environments/environments.yaml, and writes the
 * manifest.
 *
 * [SkyBoxes] is read from <mission>.ini with the C++ hook rules
 * (xwau_config.h), as the ddraw wrapper reads it:
 *   - AllRegions and Region0 to Region3 name a cube folder in the game
 *     folder. A folder loads when it holds exactly six files (files whose
 *     names start with '.' are not counted). A region uses its own folder
 *     when it loads, with the Region<N>* values and their defaults
 *     (AmbientMin 0.01). Otherwise it uses the AllRegions folder when it
 *     loads, with the AllRegions* values (AmbientMin 0.01). Otherwise it
 *     has no cube.
 *   - A region uses its Region<N>Overlay folder (default <folder>_overlay)
 *     when it loads, otherwise the AllRegions overlay. With its own cube,
 *     the region's overlay angles are Region<N>OverlayRotation*, which
 *     default to the region's angles. Otherwise they are
 *     AllRegionsOverlayRotation*, which default to the AllRegions angles.
 *   - Numbers are read as std::stof reads them: the leading number of the
 *     value, or the default when there is none.
 *   - DisabledBackdrops and EnabledBackdrops list "group-image" images
 *     separated by ';', each side read with atoi. The token ALL or all
 *     means every image and ends the list.
 *
 * The importer converts them this way:
 *   - It writes one environment for each combination of cube folder, ambient
 *     fill and overlay. The first one is named xwau.<folder>, or
 *     xwau.<folder>.<overlay folder> with an overlay. The next ones get .2, .3
 *     and so on. They all have the same intensity and the same diffuse and
 *     specular strengths. AmbientMin becomes the ambient_fill, which is
 *     limited so that the models still take the colour of a bright sky.
 *   - It bakes the textures in flight/environments/xwau/<folder>: sky.ktx2,
 *     diffuse.ktx2 and specular.ktx2 with EnvBake_Sky, and overlay.ktx2 with
 *     EnvBake_Overlay.
 *   - It writes an `xwa.missions` entry for each mission with [SkyBoxes]. A
 *     region without a cube is `none`. A region with a cube keeps its
 *     backdrops, and gets its rotation (XwauSkyboxes_Rotation) and its fog
 *     from [Clouds] (xwau_clouds.h).
 *   - It hides the starfield images that the ddraw wrapper hides and the
 *     DisabledBackdrops, and shows the EnabledBackdrops. A region that hides
 *     backdrops also gets `hidden_backdrop_lights: remove`, so the hidden
 *     backdrops that aren't suns don't light the ships.
 *   - It sets `backdrop_light_scale` to dim the lights of backdrops that
 *     aren't suns, as XWAU's renderer does.
 * The import fails when a hide or show list is longer than the game allows, or
 * when the name of a cube folder is too long. If two cube folders have the
 * same name, the second one gets _2 in <folder>, the third one _3, and so on.
 *
 * The importer doesn't convert these, and counts them as unsupported:
 *   - overlays and clouds in a region that has no cube;
 *   - the Specular, AmbientInt and Illum keys of a region with a cube;
 *   - RenderMode and the Hangar*Rotation* keys;
 *   - the ReflectionRes keys, because the reflection maps have a fixed size.
 * Keys, tokens and folders that the ddraw wrapper ignores are ignored too.
 *
 * A Death Star mission without [SkyBoxes] gets the environment
 * openxwa.death_star in its four regions. It has no sky and no directional
 * light, so the light of the mission's backdrops, which the stock game
 * places as a sun outside the Death Star, doesn't light its inside. Its
 * ambient fill is the game's ambient where no environment gives one. These
 * are the Death Star missions of the mod and of the stock game: the type of
 * the mod's .TIE, or of the game's when the mod has none.
 *
 * The manifest has only these entries.
 *
 * The folder list has one line per sky folder and one per overlay folder:
 * "sky\t<folder path>\t<environment name>\t<texture folder in the mod folder>"
 * or "overlay\t<folder path>\t-\t<texture folder in the mod folder>".
 *
 * <folder> is the folder name in lower case, encoded with Xwau_EncodeName.
 */

#include <stdbool.h>

/* Turns XWAU rotation angles (degrees about X, Y and Z, applied as
 * Rz Ry Rx, or Rx Ry Rz for an overlay) into OpenXWA's rotation_degrees
 * [yaw, pitch, roll]. XWAU reads its cube at Rot (Xw, Zw, Yw) of a world
 * ray, and OpenXWA reads its converted cube at M Q^T B w with
 * M = diag(1, 1, -1), so Q = M Rot^T M (xwau_skyboxes_plan.md, 4.2). */
void XwauSkyboxes_Rotation(const float xyz_degrees[3], bool overlay, float out_degrees[3]);

/* Writes the manifest `manifest` and the folder list `folders`, for the
 * missions of `game` that the mod or the stock game `stock_game` has.
 * Returns false on an error. */
bool XwauSkyboxes_Write(const char* game, const char* stock_game, const char* manifest, const char* folders);

#endif /* AERON_XWAU_SKYBOXES_H */
