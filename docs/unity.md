# Unity: importing a variant's glTF

**Export the variant:** use *Export glTF* in the design page, or
`GET /projects/{id}/variants/{variant_id}/export.glb`. You get one `.glb` (also kept as
`data/<id>/exports/<variant_id>.glb`). The `.glb` contains:

- Hierarchy: `House > Room <id> > {<id>.Walls, <id>.Floor, <id>.Ceiling, <id>.Objects, <id>.Lights}`.
  Leaves are `wall.<id>`, `builtin.<id>`, `object.<id>` and `light.<id>`. Walls and
  things that are in no room go under `Outside`. Saved views are `camera.<name>` under `House`.
- Units are metres and y is up, so the file needs no scale or axis fix in Unity.
- PBR metallic-roughness materials with the textures embedded. `TEXCOORD_0` is in real-world
  metres divided by the material's repeat size.
- `TEXCOORD_1` is a lightmap UV set made with xatlas. It is on walls, floors, ceilings and
  built-ins. Catalogue objects do not have it.
- Lights use `KHR_lights_punctual`: downlights are spots, the other kinds are points, and the
  intensity is in candela.

## Import with glTFast

1. Package Manager > *Add package by name* > `com.unity.cloud.gltfast`. Unity 6 includes it.
2. Drop the `.glb` into `Assets/`. glTFast imports it as a prefab with the hierarchy above.
3. In the importer inspector, keep *Generate Lightmap UVs* **off**. The file already has a
   lightmap UV set, which glTFast reads into Unity's `uv2` channel (mesh UV1).
4. Lights and cameras import with the prefab. Check the light intensities after import: the
   result depends on the light units your render pipeline uses (see below).

## URP

- glTFast's shader graphs (`glTF-pbrMetallicRoughness`) work in URP. You can also switch the
  materials to *URP/Lit* with the material converter.
- Point and spot intensities: URP has no physical light units. Lights import with glTFast's
  conversion, so set the brightness by eye, or scale it with *Lighting > Light Intensity
  Multiplier*.
- For indirect light, use *Baked Indirect* or *Shadowmask* mixed lighting (see Lightmaps below).

## HDRP

- HDRP uses physical light units, so glTFast's candela values are a good starting point. Set
  an *Exposure* override around EV100 6 to 8 for interiors lit only by lamps.
- Use a *Physically Based Sky* or an HDRI Sky for the daylight through the windows. Keep the
  windows open in the mesh: the walls have real cut-outs and no glass.

## Lightmaps (UV2)

1. Select the House root and mark it **Static**: at least *Contribute GI*. Set *Receive GI*
   to *Lightmaps* on walls, floors, ceilings and built-ins. Set catalogue objects
   (`object.*`, which have no UV2) to *Light Probes* and add a Light Probe Group per room.
2. Set baked or mixed lights to *Mode: Baked* or *Mixed*.
3. *Window > Rendering > Lighting*: use the **GPU Progressive** lightmapper with a
   *Lightmap Resolution* of 20–40 texels/m and a *Lightmap Padding* of 4. *Directional Mode:
   Directional* keeps the normal maps visible.
4. Leave *Generate Lightmap UVs* off, so Unity uses the xatlas set from the file. If you see
   seams, set a higher *Lightmap Padding*.
5. Click **Generate Lighting**.
