python -u -m main \
  mmd.group_size=8 \
  loader.batch_size=8 \
  loader.eval_batch_size=8 \
  loader.num_workers=4 \
  eval.start_step=2500 \
  eval.owt_pareto_seeds=5 \
  eval.owt_pareto_num_batches=8 \
  eval.compute_generative_perplexity=True \
  eval.owt_pareto_temp_every_n_validations=1 \
  'eval.owt_pareto_steps=[8,16,32]' \
  'eval.pareto_temperatures=[0.75,0.80,0.85,0.875,0.90,0.925,0.95,0.975,1.00,1.05,1.10,1.20]' \
  trainer.devices="${DEVICES:-2}" \
  trainer.gradient_clip_val=null \
  trainer.precision=bf16-mixed \
  sampling.steps=32 \
  optim.lr=1e-4 \
  trainer.max_steps=3500 \
  trainer.num_sanity_val_steps=0 \
  trainer.val_check_interval=250 \
  trainer.limit_val_batches=0.01 \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=250 \
  callbacks.checkpoint_every_n_steps.save_top_k=0 \
  checkpointing.resume_from_ckpt=False \
  checkpointing.use_periodic_checkpoint=True \
  "$@"
