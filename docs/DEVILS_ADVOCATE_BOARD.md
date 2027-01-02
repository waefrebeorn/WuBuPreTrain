# Devil's Advocate Board

Automated Critic -> Defender/Judge review of WuBu main, with a reproducer for every
confirmed weakness and a permanent gate for every fix. All designs stay ON; BPC is
reported, never a keep/drop gate. The bot does not train (short tests only).

| Date | Finding | Reproducer | Fix commit | Permanent gate |
|---|---|---|---|---|
| 2027-01-02 | Readout backward ran through the ball VAE before the Möbius translation, opposite to the reverse of the forward pass. mobius_proj gradients were about 20 times too small on the tiny fixture. | tests/test_mobius_vae_backward.c central finite differences on ln_f and nonzero mobius_proj | Möbius backward now precedes VAE backward; all designs remain ON | Gate GI: test_mobius_vae_backward |
| 2027-01-02 | test_continual_train dropped from 94/94 to 91 passed, 3 failed at fold c9b0bba5 (8d77b866): the in-ball geodesic readout and calibrated ball-InfoNCE weight changed the recorded BPC values. | git bisect on first-parent main from 69aa944b to c9b0bba5 | Reference values updated to the current all-on model; tolerances unchanged | test_continual_train Test 4 |
| 2027-01-02 | All-designs resume migration (wubu_load_with_all_designs) printed 'migrated resumed checkpoint to all WuBu designs on' but left ball_hops, entailment-cone weight, ball-flow weight and EuclidParam off when the checkpoint stored them off/0; left Huginn off when the checkpoint had n_loops=1; and the stored mobius_proj/einstein_readout keys overwrote the migration override, so archived checkpoints kept Mobius projection and Einstein readout off. | Save a tiny checkpoint with those designs off, reload with wubu_load_with_all_designs; on 976a54d4 real archives e.g. best_step34088.wubu resumed with hops=0 ep=0/0 einst=0 mob=0 (loops=1 huginn=0). | d8fbc5d9 | test_all_designs_on case 5 (resume migration all-on), 42/0 |
| 2027-01-02 | Lorentz readout inert under geodesic shared decoding: the branch required off_lm_w != SIZE_MAX, but geodesic decoding shares tok_emb and sets off_lm_w to SIZE_MAX, so lorentz_readout=1 did not change the loss. | Tiny preset, geodesic_decode=1, lorentz on vs off: loss diff 0 before the fix, 2.120e-04 after. Embedding finite differences match (rel ~1e-4). | 85531e33 | test_all_designs_on case 6 (Lorentz changes loss and mix gradient is nonzero under geodesic decode), 45/0 |
