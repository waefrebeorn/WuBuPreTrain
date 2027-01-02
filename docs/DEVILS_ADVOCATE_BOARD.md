# Devil's Advocate Board

Automated Critic -> Defender/Judge review of WuBu main, with a reproducer for every
confirmed weakness and a permanent gate for every fix. All designs stay ON; BPC is
reported, never a keep/drop gate. The bot does not train (short tests only).

| Date | Finding | Reproducer | Fix commit | Permanent gate |
|---|---|---|---|---|
| 2027-01-02 | All-designs resume migration (wubu_load_with_all_designs) printed 'migrated resumed checkpoint to all WuBu designs on' but left ball_hops, entailment-cone weight, ball-flow weight and EuclidParam off when the checkpoint stored them off/0; left Huginn off when the checkpoint had n_loops=1; and the stored mobius_proj/einstein_readout keys overwrote the migration override, so archived checkpoints kept Mobius projection and Einstein readout off. | Save a tiny checkpoint with those designs off, reload with wubu_load_with_all_designs; on 976a54d4 real archives e.g. best_step34088.wubu resumed with hops=0 ep=0/0 einst=0 mob=0 (loops=1 huginn=0). | COMMIT | test_all_designs_on case 5 (resume migration all-on), 42/0 |
