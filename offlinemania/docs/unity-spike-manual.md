# Unity spike (P4): manual runbook — install ahead of time, play on your terms

Written 2026-11-12/13 in preparation. Nothing here is executed by the agent; every step is manual. The spike code lives in `docs/unity-spike.md` after the fact; this file is the pre-flight plan. Companion facts: `A13_TRACK_PLAN.md` (appended 2026-11-12 review section) and `.wagent/docs/plans/offlinemania-a13-plan.md` (P4).

## 0. Pre-staged artifact

`C:\Users\eminha\Documents\Projects\RL\.wagent\inbox\unity\UnitySetup64-2021.3.6f1.exe` — the direct Windows editor installer from Unity's CDN, changeset `7da38d85baf6` (the exact `ProjectVersion.txt` revision pinned by IR-Project and stamped in the shipped OfflineMania player's timers metadata).

- Expected size: **2,355,504,576 bytes** (≈2.19 GiB)
- Verify before running: `Get-Item ...\UnitySetup64-2021.3.6f1.exe | Select-Object Length` → `2355504576`
- Changeset path `https://download.unity3d.com/download_unity/7da38d85baf6/Windows64EditorInstaller/UnitySetup64-2021.3.6f1.exe` (Unity does not publish a SHA-256 for this installer; size + first-run signature check by Windows is all you get)
- After installation this file is disposable; the inbox rule is one copy, no duplicates

## 1. Install (choose one route)

**Route A — direct installer (recommended, no Hub needed to install):**
1. Double-click `UnitySetup64-2021.3.6f1.exe`; if Windows SmartScreen warns, More info → Run anyway (Unity-signed).
2. Choose an editor path, e.g. `C:\Program Files\Unity\Editor`. Leave components default (Windows Build Support is included; you need nothing else).
3. The editor lands at `C:\Program Files\Unity\Editor\Unity.exe`.

**Route B — Unity Hub (recommended if you want Hub project management):**
1. Get Unity Hub: https://unity.com/download (accept the cookies page if asked; it is a ~90 MB download from `download.unity3d.com`).
2. Hub → required for **license activation only**; you do not need Hub to install the editor (Route A), but you do need Hub-or-web sign-in for the license.
3. If you use Hub to install the editor anyway, skip Route A and pick 2021.3.6f1 (Archive → LTS). Expect it to re-download ~2.2 GB.

## 2. License activation (manual, you, not me)

1. Create a free Unity ID if you do not have one (unity.com → account). Credentials never go through the chat; sign in directly.
2. Hub → Licenses → **Add** → *Get a free personal license* → *Activate* (or sign in on the editor's first launch and it prompts you).
3. Free licenses activate offline-of-chat in seconds; if Hub reports no license or activates Pro accidentally, stop and fix before opening any project. **Do not** paste license files or credentials anywhere in this repo.

## 3. Project setup (manual)

1. Hub → Projects → New → **3D (Core)**, name `A13Like`, path a sibling of the offlinemania clone, e.g. `...\Projects\A13Like` (outside the clone; the clone stays out of everything TrackMania).
2. **Close the editor.**
3. Replace the template's `Assets/` with IR-Project's `SelfDrivingCars/Assets` (delete template Assets, copy IR-Project's), **and also replace `ProjectSettings/`**. The README flow only mentions Assets, but the tags (`Goal`/`Wall`/`Checkpoint`/`CheckPoint`) and layers (`Walls`=3, `Checkpoints`=6, `Players`=7) live in `ProjectSettings/TagManager.asset` / `ProjectSettings.asset` — without them `CarDriverAgent.OnTriggerEnter` never matches `other.tag == "Checkpoint"` and every checkpoint is ignored. (Copying ProjectSettings wholesale also brings the empty `EditorBuildSettings.asset`, which is fine in-editor.)
4. Delete the junk file `mono_crash.mem.*.blob` if it comes across (harmless either way).
5. Open the project. TMP essentials import prompt → **Import TMP Essentials**. Console must end with zero script compile errors (`Assembly-CSharp.dll` builds; no asmdefs in the repo, so this is the whole compile step).
6. Delete the default `SampleScene` if Unity created one; we open the IR-Project scenes directly.

## 4. ML-Agents package (manual)

**Choose ONE** (they speak the same wire protocol 1.5.0 to `mlagents-envs==0.28.0`):

- **2.0.1 (as-shipped, recommended for the spike):** Package Manager (`Window → Package Manager`) → **+** → *Add package by name…* → `com.unity.ml-agents`, version `2.0.1` (no preview packages needed). Barrcuda 2.0.0 resolves automatically.
- 2.2.1-exp.1 (Release 19 pairing): enable gear → Advanced → *Show preview packages*, then install `com.unity.ml-agents` 2.2.1-exp.1 + `com.unity.ml-agents.extensions` 0.6.1-preview. Only if you want the documented pairing; it changes nothing on the wire.

Do **not** install any ML-Agents version other than these two; a newer one changes the communicator and our `offlinemania` env speaks 0.28.0.

## 5. Scenes, first open (manual)

1. Open `Assets/Scenes/TestScene.unity`: Console clean, car wheels spin in Play mode with heuristics (default Behavior Type = HeuristicOnly → W/S throttle, A/D steer), GUI top-left shows standings WHITE/ORANGE/GREEN/RED.
2. Open `TrainScene.unity` (the IR-Project training scene; OfflineMania's player boots its own TrainScene, built from this lineage).
3. Both scenes reference the **Car**, **Checkpoint** course (checkpoints in order on the "Checkpoints" parent), and the **Starting Grid** spawn. If any prefab shows as "missing script", you copied Assets but not ProjectSettings (see §3.3) or your ML-Agents package failed to install (§4).

## 6. Before touching code: what must change to match OfflineMania

Current IR-Project agent (as shipped): observation = `agentRb.velocity` (3) + `checkpointDistance` (3) + 64-float sensors... measured **64 floats** total (RayPerceptionSensorWall 7×4=28, CheckpointOne 5×3=15, CheckpointTwo 5×3=15, velocity 3, checkpointDistance 3 — the prefab serializes all three sensors). OfflineMania needs **33**: 15 rays × 2 (zero-tag encoding) + velocity 3. And there is **no progress reward** — only −0.01/step + checkpoint bonuses + fixed collision penalties.

Edits, when you decide to start (all in `CarDriverAgent.cs`):

**a. Sensors:** delete `RaySensorCheckpointOne` and `RayPerceptionCheckpointTwo` from the Car prefab; reconfigure `RaySensorWall` to **zero detectable tags** → 15 rays, 2 axes × 15 = 30 floats; or add one dedicated 15-ray zero-tag sensor. Keep velocity (3). Delete the `checkpointDistance` `AddObservation`. Result: 33.

**b. Reward:** replace the `-0.01f` and the checkpoint `+1f/+2f/−0.05f` with a progress term + wall-contact term scaled by velocity magnitude (λ = 50, from the paper):

```csharp
// in OnActionReceived or a FixedUpdate hook, progress-like shaping:
float progressDelta = trackCheckpoints.AdvanceProjection(transform); // your helper: Δ of the car's projection along the next-checkpoint direction
AddReward(progressDelta);

// wall contact (replaces the fixed -0.5f / -0.005f stay):
void OnCollisionEnter(Collision c) {
    if (c.gameObject.CompareTag("Wall")) {
        AddReward(-50f * agentRb.velocity.magnitude);
    }
}
```
(`AdvanceProjection` does not exist yet; the simplest acceptable proxy for the spike is `Vector3.Dot(transform.forward, checkpointDir) * deltaDistance` or distance-to-next-checkpoint decrease per step. Do not gold-plate: the spike's gate is plumbing, not reward design.)

**c. Episode shape:** set the agent's `Max Step` to **2000** (prefab currently 10000); zero/small teams: keep Behavior Name `CarDriver`, TeamId 0 so the wrapper's hardcoded `CarDriver?team=0` still matches; randomize spawn in `OnEpisodeBegin`: random offset inside the start square (e.g. uniform in a 4×4 m box) + random yaw in [−30°, +30°] instead of `SpawnPosition()`'s fixed pose.

**d. Action space:** continuous 2 (steering, throttle), keep `DecisionRequester DecisionPeriod: 2`.

## 7. Build → our harness sees a player like the shipped one

1. `File → Build Settings…` → PC, Mac & Linux Standalone → Windows x86_64 → Build → output e.g. `...\Projects\A13Like\Build\A13Like.exe`.
2. Timers file: the build rewrites `..._Data/ML-Agents/Timers/....json` on first ML-Agents boot (as ours did). That's expected.
3. Spike gate: scene opens, car moves under heuristics/agent, **one `CollectObservations` logs `shape (33,)`** and one `OnActionReceived` logs the action vector. Add a throwaway `Debug.Log` for both. If any of the three fails after the 1-day box, the custom track is closed; the study ends at P3.

## 8. Timing budget (realistic)

| Block | Estimate |
|---|---|
| Install editor (Route A) | 15–25 min (installer already local) |
| License + Hub sign-in | 5–10 min |
| Project copy + tags/layers fix | 15–30 min (this is the classic failure; budget the fix) |
| Package Manager (2.0.1) | 2–5 min |
| First scene open + compile | 2–5 min |
| Observation/reward patch + build | 1–3 h |
| Gate verification | 15–30 min |

## 9. What this does NOT need

- No `ProjectSettings` authoring (copied from IR-Project, with the empty build scene list fixed by closing and re-opening Build Settings if you want a player).
- No kit import (Kenney Racing Kit is vendored under `Assets/FBX format/`).
- No Unity-side tests, no scene authoring beyond §3/§6 — the A13-like vocabulary rebuild is P5, gated on this spike passing.
- No Agent writing from scratch: `CarDriverAgent.cs` is patched surgically, per §6.

## 10. Rollback if you started and want out

Delete the project folder; everything in this clone stays untouched; the installer in `.wagent\inbox\unity\` is the only residue (delete it too if the spike dies). Nothing here touches TrackMania or `linesight`.
