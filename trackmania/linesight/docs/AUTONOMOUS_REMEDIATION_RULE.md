# Autonomous remediation rule

When a training health check finds a stop gate or a clear performance regression, the agent must not merely report and wait.

Required sequence:

1. Stop the run with `scripts\stop_real_run.ps1` and preserve the current save folder under a timestamped backup.
2. Research the cause deeply with independent subagents: at least one ML/code agent on internal logs, config and TensorBoard, and one external research agent on current literature.
3. Synthesize a validated remediation plan from their findings.
4. Implement the fix with red-green tests.
5. Review the full configuration for consistency.
6. Restart training with the fix.
7. Continue hourly monitoring and report evidence at each stage.

Do not delete user data, expose secrets, or make unrelated changes. Healthy runs remain read-only checks.

This rule is also stored in global memory and in the hourly OpenChamber schedule task `b1513b28-709b-4462-85ae-293027960f56` (every full hour, Europe/Warsaw, this session).
