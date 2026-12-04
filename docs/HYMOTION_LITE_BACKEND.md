> 当前交付配置已选定16步＋LRU，优先参阅[生产说明](HYMOTION_PRODUCTION.md)。以下50/16/8步信息保留为历史评估及可选参数。

# HY-Motion-1.0-Lite optional backend (issue #4)

The default MDM and optional DART paths remain available. HY Lite is stateless,
whole-sequence flow matching, not an autoregressive streaming replacement.
No training repository or original model assets are changed. No IK/hardware test
is part of this phase. Generated artifacts and new downloads remain on data disk.

## Reused and downloaded assets

- Read-only source: /home/cxm2/data/HY-Motion-1.0.
- Worker Python: /home/cxm2/data/conda_envs/hymotion/bin/python (Torch2.5.1cu124).
- Parent API: motion-gen/.dart-env/bin/python; worker isolates dependencies.
- Reuse existing Qwen3-8B and CLIP-L text encoders. Qwen remains a required text
  encoder; disabling prompt rewriting does not remove its weights or memory cost.
- Only the official Lite config/checkpoint are newly downloaded into
  vendor/hymotion_assets/HY-Motion-1.0-Lite, pinned HF revision
  620dd559f8d964aac2f82f1204fe6a35ad8ad14d. See the download SHA256 manifest.
- Source license: Tencent HY-Motion community license, distinct from DART.

No PromptRewriter or duration predictor is constructed or called. The worker calls
generate(text,[seed],duration,length=explicit_frames) directly, equivalent to
--disable_rewrite --disable_duration_est --num_seeds 1. No random-weight fallback
is permitted: checkpoint existence and state-dict compatibility are enforced.
8/16/50 are ordinary Euler step counts on the SAME checkpoint, not distilled
8-step weights. No Lite distilled checkpoint was in the official pinned manifest.

## Start and use

From /home/cxm2/data/motion-gen:

```bash
MOTION_BACKEND=hymotion_lite HYMOTION_DEVICE=cuda:1 \
 .dart-env/bin/python -m uvicorn serve.generate_server:app --host 127.0.0.1 --port 8018

.dart-env/bin/python serve/test_stream_client.py \
 --url http://127.0.0.1:8018/generate_stream \
 --text 'A person stands still and waves their left hand.' \
 --num_frames 90 --sampling_steps 16 --seed 0 --out_dir outputs/hy_demo
```

Optional paths: HYMOTION_ROOT, HYMOTION_PYTHON, HYMOTION_MODEL_DIR,
HYMOTION_WORKER_LOG, HYMOTION_CPU_THREADS. HYMOTION_TEXT_CACHE defaults to0; set1
for optional bounded text-feature caching, whose hits are explicitly logged. Default precision is upstream FP32
motion model and BF16 Qwen encoder, without an added autocast/quantization change.
HF/Transformers are offline in the worker; existing source is not modified.

POST /generate returns results.npy. POST /generate_stream emits ONE NDJSON
packet after the whole sequence is ready, labelled streaming_mode=whole_sequence
and continuation_supported=false. It must not be presented as early streaming.
Session history/prefix/dynamic texts/hand guard are unsupported and rejected.
If continue_from_previous is omitted, HY is stateless; explicitly true is rejected.
reset_session has no retained state to reset. Requests use one text, num_frames
(or motion_length at30fps), optional seed, guidance_scale and sampling_steps1..100.
The supported length is20..360frames; requests outside it are rejected rather
than silently clamped by upstream code. Default:90frames,50steps,CFG5,seed0.

## Geometry and export

The inspected native decoder predicts22 body rotations from the201D representation.
Its fixed52-joint SMPL-H-order rig fills fingers; these are not predicted finger
articulations. We preserve native_rot6d [1,T,22,6] and native head/wrist matrices.
HY uses first two COLUMNS flattened interleaved for6D rotations; this differs
from DART's row6D. Conversion is tested separately.

XYZ is recomputed by FK on the official fixed rig, with world translation added
once. The upstream keypoints3d field omits translation, so it is not blindly used
as a global trajectory. Every actual result is checked against the upstream rig
LBS joint positions plus translation. The rig follows the standard first22 SMPL-H
joint order/parents but is a fixed template, not a newly estimated shaped SMPL-H
body. It differs from existing AMASS neutral rest geometry by up to about5.3cm;
compare step settings on this same rig rather than interpreting cross-model bone
length differences as model quality.

Outputs preserve the motion-gen layout: motion [1,22,3,T], local_rot_mats
[1,T,22,3,3] (root slot identity), global_orient [1,T,3,3], head_rot_mats and
left/right_wrist_rot_mats [1,T,3,3], transl [1,T,3], fps30 and lengths. Head15 is
parent-local relative to neck; wrists20/21 are relative to forearms. World is
right-handed Y-up, metres, with no DART Z-up transform. robot.root_pos is the
actual pelvis; root_rot_ang retains the documented legacy half-angle and
root_yaw supplies the explicit physical yaw. source_metadata records rig/rest
positions and conventions. No HumanML263 vector is fabricated.

Upstream smoothing (SLERP sigma1, Savitzky-Golay11/poly5) and one sequence-global
mesh-floor offset remain enabled and identical across step settings. There is
no extra per-frame floor snapping, time stretching or pose repair in this adapter.

## Evaluation

```bash
.dart-env/bin/python -m unittest discover -s tests -v
.dart-env/bin/python -m serve.benchmark_hymotion \
 --base_url http://127.0.0.1:8018 --out_dir outputs/hymotion_issue4_20261204/audit
```

The audit uses all five exact issue prompts,50/16/8steps, seeds0/1/2,90frames,
plus120frame sit/seated-wave probes. Each request has one seed. Text
encoding is included in resident-model AITS (text cache disabled for this audit);
HTTP end-to-end includes serialization. Startup is separate. Upstream still
samples a fixed360-frame tensor with a valid-length mask; the adapter does not
change this computation to artificially speed short requests. Head/hand/posture
metrics are diagnostics, not complete semantic or naturalness success scores.

Rollback: stop the HY-only service; use MOTION_BACKEND=mdm or dart as before.
This task does not commit/push code, weights, generated NPY or videos.

The checkpoint intentionally omits five fixed-rig buffers (template vertices,
joints, skin weights/indices, parents); these are loaded from existing upstream
assets and validated through FK. Only these named buffers may be absent. Missing
learned weights or unexpected keys cause startup failure.

To re-download the exact Lite files (existing text encoders/source still needed):

```bash
/home/cxm2/data/conda_envs/hymotion/bin/python tools/download_hymotion_lite.py \
 --output vendor/hymotion_assets
```

## HumanML3D duration sweep and memory-bounded decode

The original unbatched mesh LBS ran out of VRAM for360frames on this installation.
The adapter now applies HYMOTION_MESH_BATCH_FRAMES=120 by default to the
frame-independent body mesh forward only. Motion sampling, temporal smoothing,
requested length and the ONE sequence-global floor alignment are unchanged.
No frames are repeated or concatenated from independent generated motions.

A360frame real upstream mesh CPU comparison of unbatched versus120frame batches
is bitexact for vertices, untranslated vertices, joints and global floor minimum.
Prior90/120frame results are unchanged; the repaired360frame GPU preflight passed.
Set HYMOTION_MESH_BATCH_FRAMES=0 to use the original unbatched path, with its
known memory limitation. This is a mesh decode memory control, not AR generation.

```bash
.dart-env/bin/python -m serve.benchmark_hymotion_durations \
 --base_url http://127.0.0.1:8018 \
 --out_dir outputs/hymotion_hml_duration_20261204/audit
```

The sweep preserves8 exact HumanML3D captions (source files/line numbers/hashes),
2/4/6/8/12seconds,50/16/8steps,3 seeds:360 requests,24 per duration/step cell.
Rewriting, duration estimation and text-feature caching remain disabled. All raw
training texts remain unchanged and on server. Useful generation FPS is actual
output frames divided by HTTP time; real-time multiple is target seconds/HTTP
seconds. These are not playback FPS, which stays30. The core still computes its
fixed360frame flow tensor; longer requested output does not imply proportionally
more core diffusion work. Failure counts and the original OOM preflight are
reported separately; no silent truncation is accepted.
