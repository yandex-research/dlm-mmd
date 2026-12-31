export TOKENIZERS_PARALLELISM=false

python -u -m main \
  mode=sample_eval \
  data=tiny-gsm \
  model=small model.length=512 \
  algo=mdlm algo.name=mmd algo.backbone=dit \
  eval.checkpoint_path=hf://yresearch/MDLM-MMD-TinyGSM/model.ckpt \
  trainer.devices=1 \
  sampling.predictor=ancestral_cache \
  eval.gsm8k_batch_size=16 \
  eval.gsm8k_pareto_temperature=0.0 \
  'eval.gsm8k_pareto_thresholds=[0.325,0.35,0.375,0.4,0.425,0.45,0.475,0.5,0.525,0.55,0.575,0.6,0.625,0.65,0.675,0.7,0.725,0.75,0.775,0.8,0.825,0.85,0.875,0.9,0.925,0.95,0.98]' \
  eval.generated_samples_path=tinygsm_eval.json \
  "$@"
