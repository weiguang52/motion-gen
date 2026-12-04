# Optional DART inference backend

GitHub issue #2. MDM remains the default. No training repository, original
checkpoint or dataset was modified. No hardware commands are sent.

## Installed runtime (2026-12-04)

- Upstream https://github.com/zkf1997/DART at bb67ae1ed6ce051080468bf15bc6e54a6c3f8417.
- Python: `/home/cxm2/data/motion-gen/.dart-env/bin/python`, inheriting
  Torch 2.6.0+cu124 from conda_envs/mdm_ld; additions isolated in the venv.
- Source: vendor/DART_upstream. One upstream compatibility edit changes
  deprecated np.float to float in common/quaternion.py.
- BABEL: mld_fps_clip_repeat_euler + mvae_fps_clip, 30 fps.
- HumanML3D: smplh_hml3d_2_8_4 + matching VAE, 20 fps.
- Official inference assets: 16 files, 263882824 bytes. Drive IDs and SHA256
  in configs/dart/pretrained_manifest.json. No training data downloaded.
- Existing CLIP ViT-B/32 and pure PyTorch3D transforms reused.

Body geometry is a compatibility configuration, **not exact official asset reproduction**.
BABEL uses existing motion-diffusion-model/body_models/smplx male/female NPZ
rather than verified smplx_lockedhead_20230207 assets. HumanML3D uses AMASS
SMPL-H G body NPZ with full-matrix SMPLHLayer and identity finger rotations.
Missing MANO PCA metadata is unused by the matrix forward; constructor-only
identity bases and zero means are supplied with PCA disabled. No finger
articulation is generated. Original assets are symlinked and untouched.

## Start

From /home/cxm2/data/motion-gen:

```bash
MOTION_BACKEND=dart DART_VARIANT=babel DART_DEVICE=cuda:0 \
 .dart-env/bin/python -m uvicorn serve.generate_server:app --host 127.0.0.1 --port 8012
# HumanML3D: DART_VARIANT=humanml3d, DART_DEVICE=cuda:1, --port 8013
# MDM: omit MOTION_BACKEND or set MOTION_BACKEND=mdm; existing options apply.
```

Optional settings: DART_ROOT, DART_PYTHON, DART_PYTORCH3D_ROOT,
DART_WORKER_LOG, DART_GUIDANCE (5), DART_SEED (0), DART_CPU_THREADS (4).
Sampling: checkpoint's 10-step ancestral DDPM, FP32, batch one.
A separate worker isolates upstream model/utils/diffusion imports. Model use is
serialized; sessions cache history and accumulated root transform. Up to 32
sessions are retained in insertion order; oldest sessions are evicted. A restart
loses session state. Set environment and restart to change sampling settings.

## Request semantics

```json
{"text":"waves right hand","motion_length":3,"session_id":"demo","reset_session":true}
```

Same session_id continues; reset_session=true or continue_from_previous=false
starts from standing. Reset also seeds Torch with DART_SEED. The RNG is shared
between sessions; interleaving requests changes continuation noise.

texts is an explicit timeline: one text per 8-frame primitive. Without duration,
N texts generate 8*N frames. With num_frames or motion_length, texts apply in
order and the last repeats as needed; unused trailing texts are ignored.
Single text defaults to 8 frames. Limit: 120 seconds/request. Conflicting text
or duration forms return HTTP 400. Nonzero MDM prefix_frames/blend_frames/
lookahead_frames return 400. is_final does not clear the DART session.

Streaming computes and yields one primitive per pull, not a complete trajectory
before the first yield. Last primitives are trimmed; history advances only
through emitted frames. Two cached history frames are never re-emitted as new
motion. On network interruption an in-flight primitive may already be committed;
reset after disconnection if exact client/server alignment matters.

## Export schema

- Stream motion [22,3,T]; saved motion [1,22,3,T].
- local_rot_mats [1,T,22,3,3]: native SMPL parent-local basis. Entry 0 is
  identity; world root orientation is global_orient [1,T,3,3].
- head_rot_mats [1,T,3,3]: joint 15 relative to neck, not neck+head.
- left_wrist_rot_mats/right_wrist_rot_mats: joints 20/21 relative to forearms.
- transl [1,T,3]: SMPL translation; robot.root_pos is actual pelvis XYZ.
- robot.root_rot_ang is the legacy quaternion half-angle, -root_yaw/2.
  robot.root_yaw is explicit physical Y-up yaw in radians. next_root_rot_ang
  holds terminal half-angle, not a prediction of an unavailable next frame.
- fps, lengths, variant, backend, coordinate_system accompany results.
- Z-up world becomes right-handed Y-up [x,z,-y]. World root rotation is
  left-multiplied by this transform. Parent-local matrices remain native.
- Standing feet establish ground origin once at reset. No per-frame floor
  snapping, root-height fixing, trajectory smoothing or time stretching.
- No HumanML263 hml_vec is fabricated. Consumers must use server XYZ.

serve/test_stream_client.py detects DART and preserves matrices in each segment
and merged results.npy; incomplete merged streams are rejected.

```bash
.dart-env/bin/python serve/test_stream_client.py \
 --url http://127.0.0.1:8012/generate_stream --text 'waves right hand' \
 --motion_length 3 --reset_session --session_id demo --out_dir outputs/dart_demo
```

Existing ArmIK is not directly compatible in every convention: its robot-field
loader treats root_rot_ang as full heading, its head target is chest-relative
(neck @ head), and parts assume 20 fps. A downstream adapter is needed before
robot execution. Successful export is not IK or physical robot acceptance.

## Verification and rollback

```bash
.dart-env/bin/python -m unittest discover -s tests -v
.dart-env/bin/python -m serve.test_dart_daily --base_url http://127.0.0.1:8012 \
 --variant babel --out_dir outputs/dart_daily/babel
.dart-env/bin/python serve/benchmark_server.py --base_url http://127.0.0.1:8012 \
 --mode both --runs 5 --text 'waves right hand' --motion_length 3 --reset_session
.dart-env/bin/python -m serve.render_dart_report outputs/dart_daily
```

Current evidence: outputs/dart_issue2_20261204/index.html, raw NPY, metrics.json,
protocol_checks.json, benchmark logs and regression.log. Hand travel and pelvis
height are diagnostics, not action-success judgments. One sampling seed was
used; this is not a multi-seed benchmark.

Rollback: stop only the DART services; start MDM with MOTION_BACKEND=mdm.
Original dirty serve files were backed up in outputs/dart_issue2_20261204.
Do not revert the whole worktree: it contains pre-existing user changes.
No code was committed or pushed by this task.

## Re-download

```bash
.dart-env/bin/python tools/download_dart_models.py --dart-root vendor/DART_upstream
# Optional --proxy http://127.0.0.1:PORT
```

The downloader verifies the frozen SHA256 rather than silently accepting an
updated checkpoint. Body models remain separately licensed local assets.

## Issue #3: bounded unilateral-hand rejection sampling

Set `DART_HAND_GUARD=1` to enable (default off pending quality acceptance).
`DART_HAND_GUARD_RETRIES=3` allows three extra draws (four total), bounded 0..8.
`DART_HAND_GUARD_MARGIN=.12` is the normalized clear-opposite dominance margin.
`DART_GUIDANCE` remains available; per-request `guidance_scale` overrides it.
DART-only request fields: seed (0..2147483646), hand_guard, hand_guard_retries,
guidance_scale (0,20]. MDM explicitly rejects these instead of ignoring them.

Only explicit English right hand/arm or left hand/arm triggers; both sides,
both, no side, or negation skip. There are no extra model draws when skipped;
keyword parsing has a small CPU cost. This heuristic targets raising/waving,
not arbitrary unilateral tasks such as keeping a hand lowered or supporting
body weight. It is not a language understanding or semantic correctness gate.

Geometry is computed in a pelvis/spine/hip torso frame: wrist relative to its
shoulder, normalized by arm length. Score combines mean height, height range,
and speed; only clear opposite-side dominance causes rejection. Ambiguous
motion is retained and labelled ambiguous, not counted as successful action.
Every retry starts from identical history/root state with a deterministic new
seed; fork_rng restores the base RNG stream. Only the chosen candidate advances
history/root once. Exhausted retries choose the highest expected-side dominance,
even if still wrong; fallback is explicit and never silently called success.

Each NDJSON chunk has meta: hand_guard_enabled, hand_guard_triggered,
retries_used, selected_attempt, fallback, final_seed, seed_scope,
candidate_seeds, candidate_dominance, per-hand features, guidance_scale.
Merged and per-segment NPY preserve these as segment_meta. For attempt0,
final_seed identifies the request RNG stream (not a fresh per-primitive reseed);
retry seeds identify a forked primitive draw. Stream history is needed to
reproduce a continuation, not just its final_seed.

The independent whole-clip test uses motion travel and peak relative height,
not this internal score. Fixed test: 4 prompts x 20 seeds x two guard settings
x two checkpoints, 3 seconds each; reset and paired seed for every request.
It measures geometric side dominance, not complete waving semantics. Report
McNemar and seed-cluster permutation statistics, latency and fallback rates;
do not infer that training mirroring caused a failure merely from seed variation.

Candidate blocks: `DART_HAND_GUARD_BLOCK_PRIMITIVES=1..4` (default 1), or the
per-request `hand_guard_block_primitives`. A block can contain up to 32 frames,
never crosses a changed text condition, and is emitted after that bounded block
is generated; the full request is still not precomputed. Candidate histories
inside a block are private transactions. The selected final history is committed
once. With guard off or no unilateral condition, packets remain 8 frames.
Longer blocks improve observation of an emerging gesture but increase first-packet
latency; they are not free. There is no activation guarantee for ambiguous or
inactive arms. Keep default off unless the deployment's quality/latency gate passes.

Client example:

```bash
.dart-env/bin/python serve/test_stream_client.py \
 --url http://127.0.0.1:8016/generate_stream --text 'waves left hand' \
 --motion_length 3 --reset_session --seed 20 --hand_guard 1 \
 --hand_guard_retries 3 --hand_guard_block_primitives 4 --guidance_scale 5 \
 --out_dir outputs/dart_guard_example
```

`hand_guard_triggered` records that an extra candidate was drawn. A reversed
candidate with a zero retry budget is still marked fallback but has no extra draw.
API/rotation conventions are otherwise unchanged. No model weights are retrained.
