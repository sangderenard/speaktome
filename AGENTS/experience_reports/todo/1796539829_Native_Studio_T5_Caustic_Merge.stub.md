# Native Studio T5 camera-side caustic merge

The matched 128 px three-laser gobo comparison in `1796539829_AUDIT_Light_Table_Gobo_Estimators.md` shows three compact colored GPU caustic spots while the exact-context native T5 camera produces broad field values without those spots. Check the existing GPU VCM density and amplitude conventions against CPU T5 on a small controlled fixture, then implement and verify a native camera-side merge that consumes the sampled post-prism screen arrivals. Keep exact T2/T4 scene transport and native material/film laws; repeat the full Studio fixture and browser photo receipts.

Update: Spectral `59b7472` adds the CPU merge and a controlled CPU/GPU VCM
gate. The full fixture now executes merging but its connection field still
dominates the image. Measure the merge-only screen map, compare normalization
and path families with the existing GPU caustic map, and finish the browser
exposure and Phong/ray comparison after account sign-in.
