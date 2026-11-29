# Isolated V1.6 grasp snapshot

The source is `Test2_Wrist_Only/V1.6/wrist_tube_sorter/`. `provenance.json` lists source hashes and retained symbols. Detection, optical-flow/TAPIR tracking, high-view verification, stopped multi-frame mouth detection, Jacobian alignment, narrowing verification, contact baseline/closing, vertical high retract and holding verification retain their original helper bodies.

`grasp_interpolated._run_impl` is adapted at the orchestration boundary: destination setup/operations, return-to-source recovery and successful-position writes are excluded. It stops after the original grasp and holding verification. Hardware/camera allocation is inside cleanup; failures request fresh-feedback hold before evidence writes; all resources get independent cleanup attempts. The copied SDK safety guard is private to this package.

`configuration.load_config` resolves paths relative to the new grasp profile; `v1_runtime.save_run_manifest` records this snapshot instead of referencing the old GUI/placement files. Learning is disabled in the copied profile and response caches use a separate path. Original V1.6 files are never imported at runtime or edited. V4 placement code/configuration is not modified.
