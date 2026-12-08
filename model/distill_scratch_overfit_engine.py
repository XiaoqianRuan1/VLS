"""
distill_scratch_overfit_engine.py -- train.py derives the engine module name
from the yaml filename (options/distill_scratch_overfit.yaml -> here), not
from group/name. This config uses the identical architecture/training loop
as distill.yaml (same graph_distill, same Runner) -- only the dataset config
differs (dataset_train=dataset_test=finetune_unseen, for the overfitting/
capacity check), so no new engine logic is needed, just this alias.
"""
from model.distill_engine import Runner
