# SceneGenDeployBench-fr-iqa

Image-quality evaluators for SceneGenDeployBench. The shared image provides five runner catalog entries:

- `fr_iqa` compares an aligned `data.image` and `output.image`.
- `3dgs_render_iqa` renders a Graphdeco-compatible `output.3dgs` at the primary `data.camera_pose` and any available reference camera poses, then compares each view with its image. The primary pose becomes the 3DGS origin.
- `3dgs_scale_calibration` searches for the generated scene scale that best aligns nearby rendered views with reference images and/or depth maps. It writes aggregate and per-reference CSV records for later analysis.
- `mesh_render_iqa` evaluates rendered views of a colored or textured mesh.
- `mesh_scale_calibration` searches for mesh scale using the same objectives and reports as the 3DGS calibration runner.

Mesh inputs use the semantic type `mesh` and support triangle PLY with vertex or face colors, self-contained GLB 2.0, and OBJ with local MTL and base-color texture files. Keep OBJ dependencies beside the input using their relative paths. GLB object transforms are preserved. Only static opaque meshes are supported; animation, skinning, morph targets, compressed geometry and advanced texture-coordinate extensions are rejected. Standalone glTF, FBX, USD and point-cloud inputs are not supported.

Mesh rendering uses Trimesh and Pyrender with headless EGL. It renders both sides of triangles, uses vertex colors or base-color textures without added lighting, and leaves uncovered pixels black. Uncolored meshes use neutral gray. PBR lighting, normal maps and other shading effects are not evaluated. Mesh depth is the nearest visible surface's radial camera distance; Gaussian depth retains gsplat's alpha-weighted expected depth. Both use six cubemap faces to produce 2:1 equirectangular panoramas with dimensions divisible by 8.

Both scale calibration runners return `best_scene_scale` as a numeric result field. A downstream render stage can set `scene_scale_overwrite` to `${{ stages.scale_calibration.outputs.best_scene_scale }}` when its scale calibration stage is named `scale_calibration`.

Scale calibration removes the highest-loss 5% of valid views before computing each objective mean. For each depth view it also excludes the 5% highest loss values.

All scene runners read `primary_output_metadata.scene_coordinate_system` and convert the scene axes to the renderer's FUR convention, where +X is front, +Y is up, and +Z is right. Missing metadata defaults to FUR. Set `scene_coordinate_system_overwrite` to replace missing or incorrect metadata without modifying the asset. Preserve each generator's origin and scale metadata; HunyuanWorld supplies a combined mesh with `BRU` axes and the primary viewpoint as its origin.

The image evaluators compute PSNR, SSIM, LPIPS, WS-PSNR, and DISTS by default. Higher is better for PSNR, WS-PSNR, and SSIM; lower is better for LPIPS and DISTS. WS-PSNR uses equirectangular spherical-area weighting. Render evaluation saves images using sample-based names such as `frame_000003.png`. Set `output_images: false` to calculate metrics without saving those images. References are filtered by `max_distance`, sorted by distance, and capped by `max_references`. When multiple views are available, it also writes a metrics-by-distance chart.

Adapters live in `runner_wrapper/adapter/`; renderers and panorama camera helpers live in `runner_wrapper/renderer/`. Catalogs, the Docker image and `localtest.sh` use the new adapter module paths. Refresh deployed catalogs when using this source layout. Mesh catalogs enable NVIDIA's `graphics` driver capability for EGL alongside `compute` and `utility`. The image selects the NVIDIA EGL vendor explicitly to prevent a silent fallback to Mesa software rendering.

The image uses CUDA 12.8 and builds CUDA extensions for architectures 7.5, 8.0, 8.6, and 8.9, with PTX included for 8.9.

```bash
docker build -f runner_wrapper/Dockerfile -t scenegendeploybench-fr-iqa:local .
```

Run the dependency-free contract tests with `runner_wrapper/localtest.sh test`. After building, run GPU rendering and adapter integration tests with `runner_wrapper/localtest.sh render-test`. These cover PLY/GLB/OBJ, camera orientation, scene transforms, colors/textures, radial depth, coverage, scale recovery and the Gaussian renderer. Example requests are in `runner_wrapper/examples/mesh_render_iqa_job_request.json` and `runner_wrapper/examples/mesh_scale_calibration_job_request.json`; replace the input paths with your generated asset and reference data.
