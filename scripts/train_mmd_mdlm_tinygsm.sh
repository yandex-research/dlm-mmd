set -e

RUN_DIR="${RUN_DIR:-outputs/tinygsm_mmd}"
if [[ "$RUN_DIR" != /* ]]; then RUN_DIR="$PWD/$RUN_DIR"; fi

# The training prompts use a literal backslash followed by n as the separator.
python -u -m main \
  "hydra.run.dir='$RUN_DIR'" \
  "checkpointing.save_dir='$RUN_DIR'" \
  detect_anomaly=False \
  data="tiny-gsm" \
  "data.cache_dir='${CACHE_DIR:-cache_dir}'" \
  'data.separator="\n"' \
  model.length=512 \
  algo.backbone=dit \
  mmd.implementation=fast \
  mmd.feature_batch_size=64 \
  mmd.feature_layer=6 \
  mmd.rbf_alpha=6e-5 \
  mmd.average_candidates=False \
  sampling.steps=64 \
  loader.batch_size=32 \
  loader.eval_batch_size=64 \
  loader.num_workers=4 \
  optim.lr=1e-5 \
  eval.gsm8k_at_validation=True \
  eval.start_step=5500 \
  'eval.gsm8k_pareto_thresholds=[0.325,0.35,0.375,0.4,0.425,0.45,0.475,0.5,0.525,0.55,0.575,0.6,0.625,0.65,0.675,0.7,0.725,0.75,0.775,0.8,0.825,0.85,0.875,0.9,0.925,0.95,0.98]' \
  trainer.devices="${DEVICES:-2}" \
  trainer.precision=bf16-mixed \
  trainer.gradient_clip_val=null \
  trainer.max_steps=8000 \
  trainer.num_sanity_val_steps=0 \
  trainer.val_check_interval=500 \
  trainer.limit_val_batches=500 \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=null \
  '+callbacks.checkpoint_every_n_steps.filename="eval-step={step:08d}"' \
  callbacks.checkpoint_every_n_steps.save_last=False \
  checkpointing.resume_from_ckpt=False \
  checkpointing.ema_only=False \
  "$@"
