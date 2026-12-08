import numpy as np
import os, time, datetime
import torch
import torch.utils.tensorboard
import torch.profiler
import importlib
import shutil
import utils.util as util
import utils.util_vis as util_vis
# import utils.eval_3D as eval_3D
import utils.eval_feat as eval_3D
# eval_zeroshape.py is a verbatim copy of ZeroShape-main's utils/eval_3D.py.
# normalize_pc/chamfer_distance/compute_fscore differ between eval_feat.py (this
# project's, bbox-center + 3D-diagonal scale) and the official convention
# (mean-center + XY-extent scale) -- import the official scoring functions from
# here so per-epoch training CD/F-score stay on the same scale as every other
# official-methodology evaluation in this project (see utils/eval_zeroshape.py).
from utils.eval_zeroshape import normalize_pc as official_normalize_pc
from utils.eval_zeroshape import chamfer_distance as official_chamfer_distance
from utils.eval_zeroshape import compute_fscore as official_compute_fscore

from torch.nn.parallel import DistributedDataParallel as DDP
from utils.util import print_eval, setup, cleanup
from utils.util import EasyDict as edict
from copy import deepcopy
from model.compute_graph import graph_distill

# ============================ main engine for training and evaluation ============================

class Runner():

    def __init__(self, opt):
        super().__init__()
        if os.path.isdir(opt.output_path) and opt.resume == False and opt.device == 0:
            for filename in os.listdir(opt.output_path):
                if "tfevents" in filename: os.remove(os.path.join(opt.output_path, filename))
                if "html" in filename: os.remove(os.path.join(opt.output_path, filename))
                if "vis" in filename: shutil.rmtree(os.path.join(opt.output_path, filename))
                if "embedding" in filename: shutil.rmtree(os.path.join(opt.output_path, filename))
        if opt.device == 0: 
            os.makedirs(opt.output_path,exist_ok=True)
        setup(opt.device, opt.world_size, opt.port)
        opt.batch_size = opt.batch_size // opt.world_size
    
    def get_viz_data(self, opt):
        # get data for visualization
        viz_data_list = []
        sample_range = len(self.viz_loader)
        viz_interval = sample_range // opt.eval.n_vis
        for i in range(sample_range):
            current_batch = next(self.viz_loader_iter)
            if i % viz_interval != 0: continue
            viz_data_list.append(current_batch)
        return viz_data_list
    
    def load_dataset(self, opt, eval_split="test"):
        data_train = importlib.import_module('data.{}'.format(opt.data.dataset_train))
        data_test = importlib.import_module('data.{}'.format(opt.data.dataset_test))
        # ShapeNet55/objaverse GT/image coverage is incomplete for some categories
        # (confirmed 2026-07-25) -- Dataset.__getitem__ returns None for samples
        # whose files are missing rather than crashing; collate_skip_none (if the
        # dataset module defines one, e.g. data/synthetic.py) filters those out.
        # getattr keeps this a no-op (falls back to the normal default collate)
        # for any dataset module that doesn't define it.
        train_collate = getattr(data_train, 'collate_skip_none', None)
        test_collate = getattr(data_test, 'collate_skip_none', None)
        if opt.device == 0: print("loading training data...")
        self.train_data = data_train.Dataset(opt, split="train")
        self.train_loader = self.train_data.setup_loader(opt, shuffle=True, use_ddp=True, drop_last=True, collate_fn=train_collate)
        self.num_batches = len(self.train_loader)
        if opt.device == 0: print("loading test data...")
        self.test_data = data_test.Dataset(opt, split=eval_split)
        self.test_loader = self.test_data.setup_loader(opt, shuffle=False, use_ddp=True, drop_last=True, batch_size=opt.eval.batch_size, collate_fn=test_collate)
        self.num_batches_test = len(self.test_loader)
        if len(self.test_loader.sampler) * opt.world_size < len(self.test_data):
            self.aux_test_dataset = torch.utils.data.Subset(self.test_data,
                                    range(len(self.test_loader.sampler) * opt.world_size, len(self.test_data)))
            self.aux_test_loader = torch.utils.data.DataLoader(
                self.aux_test_dataset, batch_size=opt.eval.batch_size, shuffle=False, drop_last=False,
                num_workers=opt.data.num_workers, collate_fn=test_collate)
        if opt.device == 0:
            print("creating data for visualization...")
            self.viz_loader = self.test_data.setup_loader(opt, shuffle=False, use_ddp=False, drop_last=False, batch_size=1, collate_fn=test_collate)
            self.viz_loader_iter = iter(self.viz_loader)
            self.viz_data = self.get_viz_data(opt)

    def build_networks(self, opt):
        if opt.device == 0: print("building networks...")
        self.graph = DDP(graph_distill.Graph(opt).to(opt.device), device_ids=[opt.device], find_unused_parameters=True)

# =================================================== set up training =========================================================

    def setup_optimizer(self, opt):
        if opt.device == 0: print("setting up optimizers...")
        if opt.optim.fix_dpt:
            # when we do not need to train the dpt depth, every param will start from scratch
            # visual_impl_mlp is untrained in this branch (see 'continue' below),
            # so there's nothing for the warmup/freeze logic in train() to toggle.
            self.visual_params = []
            scratch_param_decay = []
            scratch_param_nodecay = []
            # loop over all params
            for name, param in self.graph.named_parameters():
                # skip and fixed params
                if not param.requires_grad or 'visual_impl_mlp' in name:
                # if not param.requires_grad or 'dpt_depth' in name or 'intr_' in name:
                    continue
                # do not add wd on bias or low-dim params
                if param.ndim <= 1 or name.endswith(".bias"):
                    scratch_param_nodecay.append(param)
                    # print("{} -> scratch_param_nodecay".format(name))
                else:
                    scratch_param_decay.append(param)
                    # print("{} -> scratch_param_decay".format(name))
            # create the optim dictionary
            optim_dict = [
                {'params': scratch_param_nodecay, 'lr': opt.optim.lr, 'weight_decay': 0.},
                {'params': scratch_param_decay, 'lr': opt.optim.lr, 'weight_decay': opt.optim.weight_decay}
            ]
        else:
            # when we need to train dpt as well, related params should go to finetune list
            finetune_param_nodecay = []
            scratch_param_nodecay = []
            finetune_param_decay = []
            scratch_param_decay = []
            # impl_network.visual_impl_mlp gets its own LR group + its own
            # freeze toggle (see train()/train_iteration()'s warmup logic
            # below) -- 2026-08-02: this head's weights were found to have
            # diverged in-place (output norm ~25000 vs a ~0.08 target,
            # confirmed on 5 different real batches) after earlier resume
            # cycles that restarted Adam from scratch. After resetting just
            # this submodule (reset_visual_head.py), it needs to relearn its
            # scale with a distinct (typically higher) LR and, for the first
            # opt.optim.visual_warmup_iters iterations, with every other
            # module frozen so it can't immediately re-poison the shared
            # backbone with a bad gradient before it's back in-scale.
            visual_param_nodecay = []
            visual_param_decay = []
            self.visual_params = []
            for name, param in self.graph.named_parameters():
                # skip and fixed params
                if not param.requires_grad:
                    continue
                if 'visual_impl_mlp' in name:
                    self.visual_params.append(param)
                    if param.ndim <= 1 or name.endswith(".bias"):
                        visual_param_nodecay.append(param)
                    else:
                        visual_param_decay.append(param)
                # put dpt params into finetune list
                elif 'dpt_depth' in name or 'intr_' in name:
                    if param.ndim <= 1 or name.endswith(".bias"):
                        # print("{} -> finetune_param_nodecay".format(name))
                        finetune_param_nodecay.append(param)
                    else:
                        finetune_param_decay.append(param)
                        # print("{} -> finetune_param_decay".format(name))
                # all other params go to scratch list
                else:
                    if param.ndim <= 1 or name.endswith(".bias"):
                        scratch_param_nodecay.append(param)
                        # print("{} -> scratch_param_nodecay".format(name))
                    else:
                        scratch_param_decay.append(param)
                        # print("{} -> scratch_param_decay".format(name))
            # create the optim dictionary
            optim_dict = [
                {'params': finetune_param_nodecay, 'lr': opt.optim.lr_ft, 'weight_decay': 0.},
                {'params': finetune_param_decay, 'lr': opt.optim.lr_ft, 'weight_decay': opt.optim.weight_decay},
                {'params': scratch_param_nodecay, 'lr': opt.optim.lr, 'weight_decay': 0.},
                {'params': scratch_param_decay, 'lr': opt.optim.lr, 'weight_decay': opt.optim.weight_decay},
                {'params': visual_param_nodecay, 'lr': opt.optim.lr_visual, 'weight_decay': 0.},
                {'params': visual_param_decay, 'lr': opt.optim.lr_visual, 'weight_decay': opt.optim.weight_decay},
            ]
            
        self.optim = torch.optim.AdamW(optim_dict, betas=(0.9, 0.95))
        if opt.optim.sched: 
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, opt.max_epoch)
        if opt.optim.amp:
            self.scaler = torch.cuda.amp.GradScaler()

    def restore_checkpoint(self, opt, best=False, evaluate=False):
        epoch_start, iter_start = None, None
        if opt.resume:
            if opt.device == 0: print("resuming from previous checkpoint...")
            epoch_start, iter_start, best_val, best_ep = util.restore_checkpoint(opt, self, resume=opt.resume, best=best, evaluate=evaluate)
            self.best_val = best_val
            self.best_ep = best_ep
        elif opt.load is not None:
            if opt.device == 0: print("loading weights from checkpoint {}...".format(opt.load))
            epoch_start, iter_start, best_val, best_ep = util.restore_checkpoint(opt, self, load_name=opt.load)
        else:
            if opt.device == 0: print("initializing weights from scratch...")
        self.epoch_start = epoch_start or 0
        self.iter_start = iter_start or 0
        # head-only warm-up window: [iter_start, iter_start + visual_warmup_iters)
        # trains only impl_network.visual_impl_mlp (see _freeze_non_visual /
        # _unfreeze_non_visual, applied in train()/train_iteration()). 0 (the
        # default) disables this entirely -- normal joint training, unchanged
        # from before 2026-08-02.
        self.visual_warmup_until_it = self.iter_start + int(getattr(opt.optim, 'visual_warmup_iters', 0) or 0)
        self._visual_frozen = False
        self._frozen_params = []

    def _freeze_non_visual(self, opt):
        """Set requires_grad=False on every trainable param NOT in
        impl_network.visual_impl_mlp, remembering exactly which ones so
        _unfreeze_non_visual can restore only those (and not accidentally
        re-enable something that was already frozen for an unrelated reason,
        e.g. fix_clip)."""
        self._frozen_params = [p for n, p in self.graph.named_parameters()
                                if p.requires_grad and 'visual_impl_mlp' not in n]
        for p in self._frozen_params:
            p.requires_grad_(False)
        self._visual_frozen = True
        if opt.device == 0:
            print(f"visual head warm-up: froze {len(self._frozen_params)} non-visual "
                  f"params for iterations [{self.iter_start}, {self.visual_warmup_until_it})")

    def _unfreeze_non_visual(self, opt):
        for p in self._frozen_params:
            p.requires_grad_(True)
        if opt.device == 0 and self._frozen_params:
            print(f"visual head warm-up done at iter {self.it}: unfroze {len(self._frozen_params)} params")
        self._frozen_params = []
        self._visual_frozen = False

    def setup_visualizer(self, opt, test=False):
        if opt.device == 0: 
            print("setting up visualizers...")
            if opt.tb:
                if test == False:
                    self.tb = torch.utils.tensorboard.SummaryWriter(log_dir=opt.output_path, flush_secs=10)
                else:
                    embedding_folder = os.path.join(opt.output_path, 'embedding')
                    os.makedirs(embedding_folder, exist_ok=True)
                    self.tb = torch.utils.tensorboard.SummaryWriter(log_dir=embedding_folder, flush_secs=10)
    
    def train(self, opt):
        # before training
        torch.cuda.set_device(opt.device)
        torch.cuda.empty_cache()
        if opt.device == 0: print("TRAINING START")
        self.train_metric_logger = util.MetricLogger(delimiter="  ")
        self.train_metric_logger.add_meter('lr', util.SmoothedValue(window_size=1, fmt='{value:.6f}'))
        self.train_metric_logger.add_meter('part_norm', util.SmoothedValue(window_size=20, fmt='{value:.2f}'))
        self.iter_skip = self.iter_start % len(self.train_loader)
        self.it = self.iter_start
        self.skip_dis = False
        if not opt.resume:
            self.best_val = np.inf
            self.best_ep = 1
        if self.it < self.visual_warmup_until_it:
            self._freeze_non_visual(opt)
        # training
        # Re-enabled 2026-08-01 per request: baseline eval before the first
        # epoch of this run (whether fresh or resumed), so per-epoch CD/F-score
        # has a starting point to compare against. Was disabled 2026-07-24
        # because it took ~30min against the old dataset_test=synthetic
        # (full ShapeNet55+objaverse val split); dataset_test is now
        # finetune_unseen (160 samples, 16 categories), so this is cheap --
        # comparable cost to any single epoch's own end-of-epoch eval.
        #
        # IMPORTANT (bug fixed 2026-08-01): this must NOT call save_checkpoint.
        # No training iteration has run yet at this point in a resumed process,
        # so self.optim.state_dict() is still completely empty (Adam only
        # creates its per-parameter exp_avg/exp_avg_sq state lazily on the
        # first real .step() call). Saving here overwrote a real, warmed-up
        # (90180-iteration) Adam state with an empty one, causing a huge
        # transient loss spike (~700000, decaying over the next ~100 iters) on
        # every subsequent resume as Adam re-warms up from a cold start with
        # an already-fine-tuned (sharp-gradient) model and no grad clipping.
        # This hook now only reports the baseline number; self.best_val is
        # still updated in memory so train_epoch()'s own end-of-epoch eval can
        # correctly compare against it, but nothing gets persisted to disk
        # until a real post-training-iteration epoch actually improves on it.
        if not opt.debug:
            if opt.device == 0: print("baseline eval before epoch {}".format(self.epoch_start))
            baseline_val = self.evaluate_shape_official(opt, ep=self.epoch_start)
            if baseline_val < self.best_val and opt.device == 0:
                self.best_val = baseline_val
                self.best_ep = self.epoch_start
        for self.ep in range(self.epoch_start, opt.max_epoch):
            self.train_epoch(opt)
        # after training
        if opt.device == 0: self.save_checkpoint(opt, ep=self.ep, it=self.it, best_val=self.best_val, best_ep=self.best_ep)
        if opt.tb and opt.device == 0:
            self.tb.flush()
            self.tb.close()
        if opt.device == 0: 
            print("TRAINING DONE")
            print("Best CD: %.4f @ epoch %d" % (self.best_val, self.best_ep))
        cleanup()
    
    def train_epoch(self, opt):
        # before train epoch
        self.train_loader.sampler.set_epoch(self.ep)
        if opt.device == 0:
            print("training epoch {}".format(self.ep+1))
        batch_progress = range(self.num_batches)
        self.graph.train()
        # train epoch
        loader = iter(self.train_loader)
        
        if opt.debug and opt.profile:
            with torch.profiler.profile(
                    schedule=torch.profiler.schedule(wait=3, warmup=3, active=5, repeat=2),
                    on_trace_ready=torch.profiler.tensorboard_trace_handler('debug/profiler_log'),
                    record_shapes=True,
                    profile_memory=True,
                    with_stack=False
            ) as prof:
                for batch_id in batch_progress:
                    if batch_id >= (1 + 1 + 3) * 2:
                        # exit the program after 2 iterations of the warmup, active, and repeat steps
                        exit()
                    
                    # if resuming from previous checkpoint, skip until the last iteration number is reached
                    if self.iter_skip>0:
                        self.iter_skip -= 1
                        continue
                    batch = next(loader)
                    if batch is None:  # whole batch had no loadable samples -- see collate_skip_none
                        continue
                    # train iteration
                    var = edict(batch)
                    opt.H, opt.W = opt.image_size
                    var = util.move_to_device(var, opt.device)
                    loss = self.train_iteration(opt, var, batch_progress)
                    prof.step()
        else:
            for batch_id in batch_progress:
                # if resuming from previous checkpoint, skip until the last iteration number is reached
                if self.iter_skip>0:
                    self.iter_skip -= 1
                    continue
                batch = next(loader)
                if batch is None:  # whole batch had no loadable samples -- see collate_skip_none
                    continue
                # train iteration
                var = edict(batch)
                opt.H, opt.W = opt.image_size
                var = util.move_to_device(var, opt.device)
                loss = self.train_iteration(opt, var, batch_progress)
            
        # after train epoch

        if opt.optim.sched: self.sched.step()
        # Per-epoch shape-only CD/F-score eval on PartNet+ShapeNetPart
        # (opt.data.dataset_test=finetune, 10 samples/category -- see
        # options/distill.yaml). Uses evaluate_shape_official() below, not the
        # part-IoU evaluate()/eval_metrics() path (irrelevant for graph_distill,
        # no part head) and not a from-scratch metric -- every function called
        # is either the official ZeroShape-main eval_3D.py code verbatim
        # (utils/eval_zeroshape.py) or the architecture-required glue already
        # validated against the official evaluation (utils/eval_feat.py's
        # compute_level_grid, needed because TextFixedDeformImplicit requires
        # is_eval=True to emit plain occupancy instead of the concatenated
        # sdf+text-visual tensor the vanilla 3-arg official call would get).
        if (self.ep + 1) % opt.freq.eval == 0:
            if opt.device == 0: print("validating epoch {}".format(self.ep+1))
            current_val = self.evaluate_shape_official(opt, ep=self.ep+1)
            if opt.device == 0:
                # Bug fixed 2026-08-01: this used to only call save_checkpoint
                # when current_val beat best_val, so latest.ckpt silently froze
                # at whatever epoch last improved -- if a later epoch's eval got
                # WORSE (as happened: an epoch-14 baseline of 0.0824 later saw a
                # 0.227 reading with nothing persisted since), all real training
                # progress in between was unrecoverable once the process
                # stopped, since resuming reloads the stale frozen checkpoint.
                # latest.ckpt must always reflect current progress regardless
                # of improvement; only best.ckpt should be gated on it.
                is_best = current_val < self.best_val
                if is_best:
                    self.best_val = current_val
                    self.best_ep = self.ep + 1
                self.save_checkpoint(opt, ep=self.ep+1, it=self.it, best_val=self.best_val, best_ep=self.best_ep, best=is_best, latest=True)

    def train_iteration(self, opt, var, batch_progress):
        # before train iteration
        torch.distributed.barrier()
        # end of visual-head warm-up window: unfreeze everything else and go
        # back to normal joint training. A no-op (self._visual_frozen is
        # False) whenever opt.optim.visual_warmup_iters is 0 (the default).
        if self._visual_frozen and self.it >= self.visual_warmup_until_it:
            self._unfreeze_non_visual(opt)
        # train iteration
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=opt.optim.amp):
            var, loss = self.graph.forward(opt, var, training=True, get_loss=True)
            loss = self.summarize_loss(opt, var, loss)
            loss_scaled = loss.all / opt.optim.accum

        # Explicit monitoring of the visual/part-output head's scale -- added
        # 2026-08-02 after finding impl_network.visual_impl_mlp's output norm
        # had silently diverged from ~0.1 to ~25,000 over the course of
        # training (see resume_diagnose_distill.py findings in chat). This
        # value should stay roughly in the same ballpark as gt_sample_visual's
        # norm (~0.08-0.1 for this dataset); a sustained climb into the tens
        # or hundreds is the same failure mode recurring.
        if 'pred_sample_part' in var:
            with torch.no_grad():
                part_norm = var.pred_sample_part.detach().float().norm(dim=-1).mean().item()
            self.train_metric_logger.update(part_norm=part_norm)
            if part_norm > 50.0 and (self.it % opt.freq.print == 0):
                print(f"WARNING: iter {self.it} pred_sample_part norm={part_norm:.1f} "
                      f"is far above the healthy ~0.1 scale -- visual head may be diverging again.")
            
        # backward
        if opt.optim.amp:
            self.scaler.scale(loss_scaled).backward()
            # skip update if accumulating gradient
            if (self.it + 1) % opt.optim.accum == 0:
                self.scaler.unscale_(self.optim)
                # gradient clipping
                if opt.optim.clip_norm:
                    norm = torch.nn.utils.clip_grad_norm_(self.graph.parameters(), opt.optim.clip_norm)
                    if opt.debug: print("Grad norm: {}".format(norm))
                self.scaler.step(self.optim)
                self.scaler.update()
                self.optim.zero_grad()
        else:
            loss_scaled.backward()
            if (self.it + 1) % opt.optim.accum == 0:
                if opt.optim.clip_norm:
                    norm = torch.nn.utils.clip_grad_norm_(self.graph.parameters(), opt.optim.clip_norm)
                    if opt.debug: print("Grad norm: {}".format(norm))
                self.optim.step()
                self.optim.zero_grad()
            
        # after train iteration
        # optim_dict's param-group order (see setup_optimizer): with fix_dpt=False
        # it's [finetune_nodecay, finetune_decay, scratch_nodecay, scratch_decay,
        # visual_nodecay, visual_decay] -- index 0 (lr_ft) alone, as this used to
        # print, hides the scratch (lr) and visual (lr_visual) groups that
        # actually drive loss_shape/loss_visual. With fix_dpt=True there's no
        # separate finetune/visual split -- just the 2-group scratch-only list.
        lrs = self.sched.get_last_lr() if opt.optim.sched else None
        if opt.optim.fix_dpt:
            lr = lrs[0] if lrs else opt.optim.lr
            self.train_metric_logger.update(lr=lr)
        else:
            lr_ft     = lrs[0] if lrs else opt.optim.lr_ft
            lr_scratch = lrs[2] if lrs else opt.optim.lr
            lr_visual = lrs[4] if lrs else opt.optim.lr_visual
            self.train_metric_logger.update(lr_ft=lr_ft, lr=lr_scratch, lr_visual=lr_visual)
        self.train_metric_logger.update(loss=loss.all)
        if 'shape' in loss:
            self.train_metric_logger.update(loss_shape=loss.shape.mean())
        if 'visual' in loss:
            self.train_metric_logger.update(loss_visual=loss.visual.mean())
        if opt.device == 0: 
            self.graph.eval()
            # if (self.it) % opt.freq.vis == 0: self.visualize(opt, var, step=self.it, split="train")
            if (self.it) % opt.freq.ckpt_latest == 0 and not opt.debug: 
                self.save_checkpoint(opt, ep=self.ep, it=self.it, best_val=self.best_val, best_ep=self.best_ep, latest=True)
            if (self.it) % opt.freq.scalar == 0 and not opt.debug: 
                self.log_scalars(opt, var, loss, step=self.it, split="train")
            if (self.it) % (opt.freq.save_vis * (self.it//10000*10+1)) == 0 and not opt.debug and getattr(opt.eval, 'dump_results', False):
                self.vis_train_iter(opt)
            if (self.it) % opt.freq.print == 0:
                print('[{}] '.format(datetime.datetime.now().time()), end='')
                print(f'Train Iter {self.it}/{self.num_batches*opt.max_epoch}: {self.train_metric_logger}')
            self.graph.train()
        self.it += 1
        return loss
        
    @torch.no_grad()
    def vis_train_iter(self, opt):
        for i in range(len(self.viz_data)):
            var_viz = edict(deepcopy(self.viz_data[i]))
            var_viz = util.move_to_device(var_viz, opt.device)
            var_viz = self.graph.module(opt, var_viz, training=False, get_loss=False)
            eval_3D.eval_metrics(opt, var_viz, self.graph.module.impl_network, vis_only=False)
            vis_folder = "vis_log/iter_{}".format(self.it)
            os.makedirs("{}/{}".format(opt.output_path, vis_folder), exist_ok=True)
            util_vis.dump_images(opt, var_viz.idx, "image_input", var_viz.rgb_input_map, masks=None, from_range=(0, 1), folder=vis_folder)
            util_vis.dump_images(opt, var_viz.idx, "mask_input", var_viz.mask_input_map, folder=vis_folder)
            util_vis.dump_meshes_viz(opt, var_viz.idx, "mesh_viz", var_viz.mesh_pred, folder=vis_folder)
            if 'depth_pred' in var_viz:
                util_vis.dump_depths(opt, var_viz.idx, "depth_est", var_viz.depth_pred, var_viz.mask_input_map, rescale=True, folder=vis_folder)
            if 'depth_input_map' in var_viz:
                util_vis.dump_depths(opt, var_viz.idx, "depth_input", var_viz.depth_input_map, var_viz.mask_input_map, rescale=True, folder=vis_folder)
            if 'attn_vis' in var_viz:
                util_vis.dump_attentions(opt, var_viz.idx, "attn", var_viz.attn_vis, folder=vis_folder)
            if 'gt_surf_points' in var_viz and 'seen_points' in var_viz:
                util_vis.dump_pointclouds_compare(opt, var_viz.idx, "seen_surface", var_viz.seen_points, var_viz.gt_surf_points, folder=vis_folder)

    def summarize_loss(self, opt, var, loss, non_act_loss_key=[]):
        loss_all = 0.
        assert("all" not in loss)
        # weigh losses
        for key in loss:
            assert(key in opt.loss_weight)
            if opt.loss_weight[key] is not None:
                assert not torch.isinf(loss[key].mean()), "loss {} is Inf".format(key)
                assert not torch.isnan(loss[key].mean()), "loss {} is NaN".format(key)
                loss_all += float(opt.loss_weight[key])*loss[key].mean() if key not in non_act_loss_key else 0.0*loss[key].mean()
        loss.update(all=loss_all)
        return loss

# =================================================== set up evaluation =========================================================
    
    @torch.no_grad()
    def evaluate(self, opt, ep, training=False):
        self.graph.eval()
        
        # lists for metrics
        cd_accs = []
        cd_comps = []
        f_scores = []
        cat_indices = []
        part_ious = []
        part_cds = []
        loss_eval = edict()
        metric_eval = dict(dist_acc=0., dist_cov=0.)
        eval_metric_logger = util.MetricLogger(delimiter="  ")
        
        # result file on the fly
        if not training: 
            assert opt.device == 0
            full_results_file = open(os.path.join(opt.output_path, '{}_full_results.txt'.format(opt.data.dataset_test)), 'w')
            full_results_file.write("IND, CD, ACC, COMP, IOU, PART, ")
            full_results_file.write(", ".join(["F-score@{:.2f}".format(opt.eval.f_thresholds[i]*100) for i in range(len(opt.eval.f_thresholds))]))   
        
        # dataloader on the test set
        with torch.cuda.device(opt.device):
            for it, batch in enumerate(self.test_loader):
                if batch is None:  # whole batch had no loadable samples -- see collate_skip_none
                    continue

                # inference the model
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, it, single_gpu=False)

                # record CD for evaluation
                dist_acc, dist_cov, part_iou, part_cd = eval_3D.eval_metrics(opt, var, self.graph.module.impl_network)
                
                # accumulate the scores
                cd_accs.append(var.cd_acc)
                cd_comps.append(var.cd_comp)
                f_scores.append(var.f_score)
                part_ious.append(var.part_iou)
                part_cds.append(var.part_cd)
                cat_indices.append(var.category_label)
                eval_metric_logger.update(ACC=dist_acc)
                eval_metric_logger.update(COMP=dist_cov)
                eval_metric_logger.update(CD=(dist_acc+dist_cov) / 2)
                eval_metric_logger.update(IOU=part_iou)
                eval_metric_logger.update(PART=part_cd)
                
                if opt.device == 0 and it % opt.freq.print_eval == 0: 
                    print('[{}] '.format(datetime.datetime.now().time()), end='')
                    print(f'Eval Iter {it}/{len(self.test_loader)} @ EP {ep}: {eval_metric_logger}')
                    
                # write to file
                if not training: 
                    full_results_file.write("\n")
                    full_results_file.write("{:d}".format(var.idx.item()))
                    full_results_file.write("\t{:.4f}".format((var.cd_acc.item() + var.cd_comp.item()) / 2))
                    full_results_file.write("\t{:.4f}".format(var.cd_acc.item()))
                    full_results_file.write("\t{:.4f}".format(var.cd_comp.item()))
                    full_results_file.write("\t{:.4f}".format(var.part_iou.item()))
                    full_results_file.write("\t{:.4f}".format(var.part_cd.item()))
                    full_results_file.write("\t" + "\t".join(["{:.4f}".format(var.f_score[0][i].item()) for i in range(len(opt.eval.f_thresholds))]))     
                    full_results_file.flush()
                
                # dump the result if in eval mode
                if not training and getattr(opt.eval, 'dump_results', False):
                    self.dump_results(opt, var, ep, write_new=(it == 0))

                # save the predicted mesh for vis data if in train mode
                if it == 0 and training and opt.device == 0 and getattr(opt.eval, 'dump_results', False):
                    print("visualizing and saving results...")
                    for i in range(len(self.viz_data)):
                        var_viz = edict(deepcopy(self.viz_data[i]))
                        var_viz = self.evaluate_batch(opt, var_viz, ep, it, single_gpu=True)
                        eval_3D.eval_metrics(opt, var_viz, self.graph.module.impl_network, vis_only=False)
                        # self.visualize(opt, var_viz, step=ep, split="eval")
                        self.dump_results(opt, var_viz, ep, train=True)
                    # write html that organizes the results
                    util_vis.create_gif_html(os.path.join(opt.output_path, "vis_{}".format(ep)),
                                             os.path.join(opt.output_path, "results_ep{}.html".format(ep)),
                                             skip_every=1)
            
            # collect the eval results into tensors
            cd_accs = torch.cat(cd_accs, dim=0)
            cd_comps = torch.cat(cd_comps, dim=0)
            f_scores = torch.cat(f_scores, dim=0)
            part_ious = torch.stack(part_ious, dim=0)
            part_cds = torch.stack(part_cds, dim=0)
            cat_indices = torch.cat(cat_indices, dim=0)

        if opt.world_size > 1:
            # empty tensors for gathering
            cd_accs_all = [torch.zeros_like(cd_accs).to(opt.device) for _ in range(opt.world_size)]
            cd_comps_all = [torch.zeros_like(cd_comps).to(opt.device) for _ in range(opt.world_size)]
            f_scores_all = [torch.zeros_like(f_scores).to(opt.device) for _ in range(opt.world_size)]
            cat_indices_all = [torch.zeros_like(cat_indices).long().to(opt.device) for _ in range(opt.world_size)]
            
            # gather the metrics
            torch.distributed.barrier()
            torch.distributed.all_gather(cd_accs_all, cd_accs)
            torch.distributed.all_gather(cd_comps_all, cd_comps)
            torch.distributed.all_gather(f_scores_all, f_scores)
            torch.distributed.all_gather(cat_indices_all, cat_indices)
            cd_accs_all = torch.cat(cd_accs_all, dim=0)
            cd_comps_all = torch.cat(cd_comps_all, dim=0)
            f_scores_all = torch.cat(f_scores_all, dim=0)
            cat_indices_all = torch.cat(cat_indices_all, dim=0)
        else:
            cd_accs_all = cd_accs
            cd_comps_all = cd_comps
            f_scores_all = f_scores
            part_ious_all = part_ious
            part_cds_all = part_cds
            cat_indices_all = cat_indices
        # handle last batch, if any
        if len(self.test_loader.sampler) * opt.world_size < len(self.test_data):
            cd_accs_all = [cd_accs_all]
            cd_comps_all = [cd_comps_all]
            f_scores_all = [f_scores_all]
            part_ious_all = [part_ious_all]
            part_cds_all = [part_cds_all]
            cat_indices_all = [cat_indices_all]
            for batch in self.aux_test_loader:
                # inference the model
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, it, single_gpu=False)

                # record CD for evaluation
                dist_acc, dist_cov, part_iou, part_cd = eval_3D.eval_metrics(opt, var, self.graph.module.impl_network)
                # accumulate the scores
                cd_accs_all.append(var.cd_acc)
                cd_comps_all.append(var.cd_comp)
                f_scores_all.append(var.f_score)
                part_ious.append(var.part_iou)
                part_cds.append(var.part_cd)
                cat_indices_all.append(var.category_label)
                
                # dump the result if in eval mode
                if not training and opt.device == 0 and getattr(opt.eval, 'dump_results', False):
                    self.dump_results(opt, var, ep, write_new=(it == 0))
                    
            cd_accs_all = torch.cat(cd_accs_all, dim=0)
            cd_comps_all = torch.cat(cd_comps_all, dim=0)
            f_scores_all = torch.cat(f_scores_all, dim=0)
            cat_indices_all = torch.cat(cat_indices_all, dim=0)

        assert cd_accs_all.shape[0] == len(self.test_data)
        if not training: 
            full_results_file.close()
        # printout and save the metrics     
        if opt.device == 0:
            metric_eval["dist_acc"] = cd_accs_all.mean()
            metric_eval["dist_cov"] = cd_comps_all.mean()
            metric_eval["part_iou"] = part_ious_all.mean()
            metric_eval["part_cd"] = part_cds.mean()

            # print eval info
            print_eval(opt, loss=None, chamfer=(metric_eval["dist_acc"],
                                                metric_eval["dist_cov"]))
            val_metric = (metric_eval["dist_acc"] + metric_eval["dist_cov"]) / 2
        
            if training:
                # log/visualize results to tb/vis
                self.log_scalars(opt, var, loss_eval, metric=metric_eval, step=ep, split="eval")
            
            if not training:
                # save the per-cat evaluation metrics if on shapenet
                per_cat_cd_file = os.path.join(opt.output_path, 'cd_cat.txt')
                with open(per_cat_cd_file, "w") as outfile:
                    outfile.write("CD     Acc    Comp   Count Cat\n")
                    for i in range(opt.data.num_classes_test):
                        if (cat_indices_all==i).sum() == 0:
                            continue
                        acc_i = cd_accs_all[cat_indices_all==i].mean().item()
                        comp_i = cd_comps_all[cat_indices_all==i].mean().item()
                        counts_cat = torch.sum(cat_indices_all==i)
                        cd_i = (acc_i + comp_i) / 2
                        outfile.write("%.4f %.4f %.4f %5d %s\n" % (cd_i, acc_i, comp_i, counts_cat, self.test_data.label2cat[i]))
                        
                # print f_scores
                f_scores_avg = f_scores_all.mean(dim=0)
                print('##############################')
                for i in range(len(opt.eval.f_thresholds)):
                    print('F-score @ %.2f: %.4f' % (opt.eval.f_thresholds[i]*100, f_scores_avg[i].item()))
                print('##############################')

                # write to file
                result_file = os.path.join(opt.output_path, 'quantitative_{}.txt'.format(opt.data.dataset_test))
                with open(result_file, "w") as outfile:
                    outfile.write('CD     Acc    Comp  IOU  PART  \n')
                    outfile.write('%.4f %.4f %.4f %.4f %.4f \n' % (val_metric, metric_eval["dist_acc"], metric_eval["dist_cov"],metric_eval["part_iou"], metric_eval["part_cd"]))
                    for i in range(len(opt.eval.f_thresholds)):
                        outfile.write('F-score @ %.2f: %.4f\n' % (opt.eval.f_thresholds[i]*100, f_scores_avg[i].item()))

                # write html that organizes the results
                if getattr(opt.eval, 'dump_results', False):
                    util_vis.create_gif_html(os.path.join(opt.output_path, "dump_{}".format(opt.data.dataset_test)), os.path.join(opt.output_path, "results_test.html"), skip_every=10)
                
            # torch.cuda.empty_cache()
            return val_metric.item()
        return float('inf')
    """
    
    @torch.no_grad()
    def evaluate(self, opt, ep, training=False):
        self.graph.eval()
        
        # lists for metrics
        cd_accs = []
        cd_comps = []
        f_scores = []
        cat_indices = []
        loss_eval = edict()
        metric_eval = dict(dist_acc=0., dist_cov=0.)
        eval_metric_logger = util.MetricLogger(delimiter="  ")
        
        # result file on the fly
        if not training: 
            assert opt.device == 0
            full_results_file = open(os.path.join(opt.output_path, '{}_full_results.txt'.format(opt.data.dataset_test)), 'w')
            full_results_file.write("IND, CD, ACC, COMP, ")
            full_results_file.write(", ".join(["F-score@{:.2f}".format(opt.eval.f_thresholds[i]*100) for i in range(len(opt.eval.f_thresholds))]))   
        
        # dataloader on the test set
        with torch.cuda.device(opt.device):
            for it, batch in enumerate(self.test_loader):
                if batch is None:  # whole batch had no loadable samples -- see collate_skip_none
                    continue

                # inference the model
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, it, single_gpu=False)

                # record CD for evaluation
                dist_acc, dist_cov = eval_3D.eval_metrics(opt, var, self.graph.module.impl_network)
                
                # accumulate the scores
                cd_accs.append(var.cd_acc)
                cd_comps.append(var.cd_comp)
                f_scores.append(var.f_score)
                cat_indices.append(var.category_label)
                eval_metric_logger.update(ACC=dist_acc)
                eval_metric_logger.update(COMP=dist_cov)
                eval_metric_logger.update(CD=(dist_acc+dist_cov) / 2)
                
                if opt.device == 0 and it % opt.freq.print_eval == 0: 
                    print('[{}] '.format(datetime.datetime.now().time()), end='')
                    print(f'Eval Iter {it}/{len(self.test_loader)} @ EP {ep}: {eval_metric_logger}')
                    
                # write to file
                if not training: 
                    full_results_file.write("\n")
                    full_results_file.write("{:d}".format(var.idx.item()))
                    full_results_file.write("\t{:.4f}".format((var.cd_acc.item() + var.cd_comp.item()) / 2))
                    full_results_file.write("\t{:.4f}".format(var.cd_acc.item()))
                    full_results_file.write("\t{:.4f}".format(var.cd_comp.item()))
                    full_results_file.write("\t" + "\t".join(["{:.4f}".format(var.f_score[0][i].item()) for i in range(len(opt.eval.f_thresholds))]))     
                    full_results_file.flush()
                
                # dump the result if in eval mode
                if not training and getattr(opt.eval, 'dump_results', False):
                    self.dump_results(opt, var, ep, write_new=(it == 0))

                # save the predicted mesh for vis data if in train mode
                if it == 0 and training and opt.device == 0 and getattr(opt.eval, 'dump_results', False):
                    print("visualizing and saving results...")
                    for i in range(len(self.viz_data)):
                        var_viz = edict(deepcopy(self.viz_data[i]))
                        var_viz = self.evaluate_batch(opt, var_viz, ep, it, single_gpu=True)
                        eval_3D.eval_metrics(opt, var_viz, self.graph.module.impl_network, vis_only=False)
                        # self.visualize(opt, var_viz, step=ep, split="eval")
                        self.dump_results(opt, var_viz, ep, train=True)
                    # write html that organizes the results
                    util_vis.create_gif_html(os.path.join(opt.output_path, "vis_{}".format(ep)),
                                             os.path.join(opt.output_path, "results_ep{}.html".format(ep)),
                                             skip_every=1)
            
            # collect the eval results into tensors
            cd_accs = torch.cat(cd_accs, dim=0)
            cd_comps = torch.cat(cd_comps, dim=0)
            f_scores = torch.cat(f_scores, dim=0)
            cat_indices = torch.cat(cat_indices, dim=0)

        if opt.world_size > 1:
            # empty tensors for gathering
            cd_accs_all = [torch.zeros_like(cd_accs).to(opt.device) for _ in range(opt.world_size)]
            cd_comps_all = [torch.zeros_like(cd_comps).to(opt.device) for _ in range(opt.world_size)]
            f_scores_all = [torch.zeros_like(f_scores).to(opt.device) for _ in range(opt.world_size)]
            cat_indices_all = [torch.zeros_like(cat_indices).long().to(opt.device) for _ in range(opt.world_size)]
            
            # gather the metrics
            torch.distributed.barrier()
            torch.distributed.all_gather(cd_accs_all, cd_accs)
            torch.distributed.all_gather(cd_comps_all, cd_comps)
            torch.distributed.all_gather(f_scores_all, f_scores)
            torch.distributed.all_gather(cat_indices_all, cat_indices)
            cd_accs_all = torch.cat(cd_accs_all, dim=0)
            cd_comps_all = torch.cat(cd_comps_all, dim=0)
            f_scores_all = torch.cat(f_scores_all, dim=0)
            cat_indices_all = torch.cat(cat_indices_all, dim=0)
        else:
            cd_accs_all = cd_accs
            cd_comps_all = cd_comps
            f_scores_all = f_scores
            cat_indices_all = cat_indices
        # handle last batch, if any
        if len(self.test_loader.sampler) * opt.world_size < len(self.test_data):
            cd_accs_all = [cd_accs_all]
            cd_comps_all = [cd_comps_all]
            f_scores_all = [f_scores_all]
            cat_indices_all = [cat_indices_all]
            for batch in self.aux_test_loader:
                # inference the model
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, it, single_gpu=False)

                # record CD for evaluation
                dist_acc, dist_cov = eval_3D.eval_metrics(opt, var, self.graph.module.impl_network)
                # accumulate the scores
                cd_accs_all.append(var.cd_acc)
                cd_comps_all.append(var.cd_comp)
                f_scores_all.append(var.f_score)
                cat_indices_all.append(var.category_label)
                
                # dump the result if in eval mode
                if not training and opt.device == 0 and getattr(opt.eval, 'dump_results', False):
                    self.dump_results(opt, var, ep, write_new=(it == 0))
                    
            cd_accs_all = torch.cat(cd_accs_all, dim=0)
            cd_comps_all = torch.cat(cd_comps_all, dim=0)
            f_scores_all = torch.cat(f_scores_all, dim=0)
            cat_indices_all = torch.cat(cat_indices_all, dim=0)

        assert cd_accs_all.shape[0] == len(self.test_data)
        if not training: 
            full_results_file.close()
        # printout and save the metrics     
        if opt.device == 0:
            metric_eval["dist_acc"] = cd_accs_all.mean()
            metric_eval["dist_cov"] = cd_comps_all.mean()

            # print eval info
            print_eval(opt, loss=None, chamfer=(metric_eval["dist_acc"],
                                                metric_eval["dist_cov"]))
            val_metric = (metric_eval["dist_acc"] + metric_eval["dist_cov"]) / 2
        
            if training:
                # log/visualize results to tb/vis
                self.log_scalars(opt, var, loss_eval, metric=metric_eval, step=ep, split="eval")
            
            if not training:
                # save the per-cat evaluation metrics if on shapenet
                per_cat_cd_file = os.path.join(opt.output_path, 'cd_cat.txt')
                with open(per_cat_cd_file, "w") as outfile:
                    outfile.write("CD     Acc    Comp   Count Cat\n")
                    for i in range(opt.data.num_classes_test):
                        if (cat_indices_all==i).sum() == 0:
                            continue
                        acc_i = cd_accs_all[cat_indices_all==i].mean().item()
                        comp_i = cd_comps_all[cat_indices_all==i].mean().item()
                        counts_cat = torch.sum(cat_indices_all==i)
                        cd_i = (acc_i + comp_i) / 2
                        outfile.write("%.4f %.4f %.4f %5d %s\n" % (cd_i, acc_i, comp_i, counts_cat, self.test_data.label2cat[i]))
                        
                # print f_scores
                f_scores_avg = f_scores_all.mean(dim=0)
                print('##############################')
                for i in range(len(opt.eval.f_thresholds)):
                    print('F-score @ %.2f: %.4f' % (opt.eval.f_thresholds[i]*100, f_scores_avg[i].item()))
                print('##############################')

                # write to file
                result_file = os.path.join(opt.output_path, 'quantitative_{}.txt'.format(opt.data.dataset_test))
                with open(result_file, "w") as outfile:
                    outfile.write('CD     Acc    Comp \n')
                    outfile.write('%.4f %.4f %.4f\n' % (val_metric, metric_eval["dist_acc"], metric_eval["dist_cov"]))
                    for i in range(len(opt.eval.f_thresholds)):
                        outfile.write('F-score @ %.2f: %.4f\n' % (opt.eval.f_thresholds[i]*100, f_scores_avg[i].item()))

                # write html that organizes the results
                if getattr(opt.eval, 'dump_results', False):
                    util_vis.create_gif_html(os.path.join(opt.output_path, "dump_{}".format(opt.data.dataset_test)), os.path.join(opt.output_path, "results_test.html"), skip_every=10)
                
            # torch.cuda.empty_cache()
            return val_metric.item()
        return float('inf')
    """

    def evaluate_shape_official(self, opt, ep):
        self.graph.eval()
        cd_accs, cd_comps, f_scores, cat_indices = [], [], [], []
        eval_metric_logger = util.MetricLogger(delimiter="  ")

        with torch.cuda.device(opt.device):
            for it, batch in enumerate(self.test_loader):
                if batch is None:
                    continue
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, it, single_gpu=False)
                dist_acc, dist_comp = self._eval_shape_official_batch(opt, var)

                cd_accs.append(var.cd_acc)
                cd_comps.append(var.cd_comp)
                f_scores.append(var.f_score)
                cat_indices.append(var.category_label)
                eval_metric_logger.update(ACC=dist_acc)
                eval_metric_logger.update(COMP=dist_comp)
                eval_metric_logger.update(CD=(dist_acc + dist_comp) / 2)

                if opt.device == 0 and it % opt.freq.print_eval == 0:
                    print('[{}] '.format(datetime.datetime.now().time()), end='')
                    print(f'Eval Iter {it}/{len(self.test_loader)} @ EP {ep}: {eval_metric_logger}')

            cd_accs = torch.cat(cd_accs, dim=0)
            cd_comps = torch.cat(cd_comps, dim=0)
            f_scores = torch.cat(f_scores, dim=0)
            cat_indices = torch.cat(cat_indices, dim=0)

        if opt.world_size > 1:
            cd_accs_all = [torch.zeros_like(cd_accs).to(opt.device) for _ in range(opt.world_size)]
            cd_comps_all = [torch.zeros_like(cd_comps).to(opt.device) for _ in range(opt.world_size)]
            f_scores_all = [torch.zeros_like(f_scores).to(opt.device) for _ in range(opt.world_size)]
            cat_indices_all = [torch.zeros_like(cat_indices).long().to(opt.device) for _ in range(opt.world_size)]
            torch.distributed.barrier()
            torch.distributed.all_gather(cd_accs_all, cd_accs)
            torch.distributed.all_gather(cd_comps_all, cd_comps)
            torch.distributed.all_gather(f_scores_all, f_scores)
            torch.distributed.all_gather(cat_indices_all, cat_indices)
            cd_accs_all = torch.cat(cd_accs_all, dim=0)
            cd_comps_all = torch.cat(cd_comps_all, dim=0)
            f_scores_all = torch.cat(f_scores_all, dim=0)
            cat_indices_all = torch.cat(cat_indices_all, dim=0)
        else:
            cd_accs_all, cd_comps_all, f_scores_all, cat_indices_all = cd_accs, cd_comps, f_scores, cat_indices

        if len(self.test_loader.sampler) * opt.world_size < len(self.test_data):
            extra_cd_accs, extra_cd_comps, extra_f_scores, extra_cat = [], [], [], []
            for batch in self.aux_test_loader:
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, 0, single_gpu=False)
                self._eval_shape_official_batch(opt, var)
                extra_cd_accs.append(var.cd_acc)
                extra_cd_comps.append(var.cd_comp)
                extra_f_scores.append(var.f_score)
                extra_cat.append(var.category_label)
            cd_accs_all = torch.cat([cd_accs_all] + extra_cd_accs, dim=0)
            cd_comps_all = torch.cat([cd_comps_all] + extra_cd_comps, dim=0)
            f_scores_all = torch.cat([f_scores_all] + extra_f_scores, dim=0)
            cat_indices_all = torch.cat([cat_indices_all] + extra_cat, dim=0)

        if opt.device == 0:
            val_metric = ((cd_accs_all.mean() + cd_comps_all.mean()) / 2)
            f_scores_avg = f_scores_all.mean(dim=0)
            print(f"=== EPOCH {ep} official shape eval (PartNet+ShapeNetPart, n={len(cd_accs_all)}) ===")
            print(f"  CD = {val_metric.item():.6f}  (acc={cd_accs_all.mean().item():.6f}  comp={cd_comps_all.mean().item():.6f})")
            for i in range(len(opt.eval.f_thresholds)):
                print(f"  F@{opt.eval.f_thresholds[i]:.3f} = {f_scores_avg[i].item()*100:.2f}%")
            for i in range(opt.data.num_classes_test if opt.data.num_classes_test else len(self.test_data.label2cat)):
                if i >= len(self.test_data.label2cat) or (cat_indices_all == i).sum() == 0:
                    continue
                cd_i = ((cd_accs_all[cat_indices_all == i].mean() + cd_comps_all[cat_indices_all == i].mean()) / 2).item()
                n_i = int((cat_indices_all == i).sum().item())
                print(f"    {self.test_data.label2cat[i]:<14s}  n={n_i:>3d}  CD={cd_i:.6f}")
            return val_metric.item()
        return float('inf')

    @torch.no_grad()
    def _eval_shape_official_batch(self, opt, var):
        """Marching-cubes + CD/F-score for one batch, using eval_feat.py's
        get_dense_3D_grid/compute_level_grid/convert_to_explicit (identical to
        ZeroShape-main's, or -- for compute_level_grid -- the is_eval=True
        variant TextFixedDeformImplicit requires) for reconstruction, and the
        official normalize_pc/chamfer_distance/compute_fscore (imported from
        utils/eval_zeroshape.py, ZeroShape-main's eval_3D.py verbatim) for
        scoring, so CD/F-score land on the same scale as every other
        official-methodology evaluation in this project.
        """
        points_3D = eval_3D.get_dense_3D_grid(opt, var)
        batch_size = points_3D.shape[0]
        level_vox, _, _ = eval_3D.compute_level_grid(opt, self.graph.module.impl_network, var.latent_depth,
                                                      var.mask_input_map, points_3D, var.rgb_input_map, False)
        var.eval_vox = points_3D.view(batch_size, -1, 3)
        *level_grids, = level_vox.cpu().numpy()
        meshes, pointclouds = eval_3D.convert_to_explicit(opt, level_grids, isoval=0.5, to_pointcloud=True)
        var.mesh_pred = meshes
        var.dpc_pred = torch.tensor(pointclouds, dtype=torch.float32, device=opt.device)

        R_gt = var.pose_gt[..., :3]
        var.dpc.points = (R_gt @ var.dpc.points.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        if opt.data.dataset_test == 'pix3d':
            var.dpc.points[:, :, :2] *= -1

        var.dpc_pred = official_normalize_pc(var.dpc_pred)
        var.dpc.points = official_normalize_pc(var.dpc.points)

        dist_acc, dist_comp, _, _ = official_chamfer_distance(opt, X1=var.dpc_pred, X2=var.dpc.points)
        var.f_score = official_compute_fscore(dist_acc, dist_comp, opt.eval.f_thresholds)
        var.cd_acc = dist_acc.mean(dim=1)
        var.cd_comp = dist_comp.mean(dim=1)
        return dist_acc.mean(), dist_comp.mean()

    @torch.no_grad()
    def evaluate_batch(self, opt, var, ep=None, it=None, single_gpu=False):
        var = util.move_to_device(var, opt.device)
        if single_gpu:
            var = self.graph.module(opt, var, training=False, get_loss=False)
        else:
            var = self.graph(opt, var, training=False, get_loss=False)
        return var

    @torch.no_grad()
    def log_scalars(self, opt, var, loss, metric=None, step=0, split="train"):
        if split=="train":
            # eval_metrics returns a 4-tuple (dist_acc, dist_cov, part_iou, part_cd) --
            # this used to unpack only 2, which raises ValueError the first time this
            # runs (every opt.freq.scalar iterations). Found + fixed 2026-07-24.
            dist_acc, dist_cov, _, _ = eval_3D.eval_metrics(opt, var, self.graph.module.impl_network)
            metric = dict(dist_acc=dist_acc, dist_cov=dist_cov)
        for key, value in loss.items():
            if key=="all": continue
            self.tb.add_scalar("{0}/loss_{1}".format(split, key), value.mean(), step)
        if 'pred_sample_part' in var:
            self.tb.add_scalar("{0}/part_norm".format(split),
                                var.pred_sample_part.detach().float().norm(dim=-1).mean(), step)
        if metric is not None:
            for key, value in metric.items():
                self.tb.add_scalar("{0}/{1}".format(split, key), value, step)
        # log the attention average values
        if 'attn_geo_avg' in var:
            self.tb.add_scalar("{0}/attn_geo_avg".format(split), var.attn_geo_avg, step)
        if 'attn_geo_seen' in var:
            self.tb.add_scalar("{0}/attn_geo_seen".format(split), var.attn_geo_seen, step)
        if 'attn_geo_occl' in var:
            self.tb.add_scalar("{0}/attn_geo_occl".format(split), var.attn_geo_occl, step)
        if 'attn_geo_bg' in var:
            self.tb.add_scalar("{0}/attn_geo_bg".format(split), var.attn_geo_bg, step)

    @torch.no_grad()
    def visualize(self, opt, var, step=0, split="train"):
        if 'pose_input' in var:
            pose_input = var.pose_input
        elif 'pose_gt' in var:
            pose_input = var.pose_gt
        else:
            pose_input = None
        util_vis.tb_image(opt, self.tb, step, split, "image_input_map", var.rgb_input_map, masks=None, from_range=(0, 1), poses=pose_input)
        util_vis.tb_image(opt, self.tb, step, split, "image_input_map_est", var.rgb_input_map, masks=None, from_range=(0, 1), 
                          poses=var.pose_pred if 'pose_pred' in var else var.pose)
        util_vis.tb_image(opt, self.tb, step, split, "mask_input_map", var.mask_input_map)
        if 'depth_pred' in var:
            util_vis.tb_image(opt, self.tb, step, split, "depth_est_map", var.depth_pred)
        if 'depth_input_map' in var:
            util_vis.tb_image(opt, self.tb, step, split, "depth_input_map", var.depth_input_map)

    @torch.no_grad()
    def dump_results(self, opt, var, ep, write_new=False, train=False):
        # create the dir
        current_folder = "dump_{}".format(opt.data.dataset_test) if train == False else "vis_{}".format(ep)
        os.makedirs("{}/{}/".format(opt.output_path, current_folder), exist_ok=True)
        
        # save the results
        if 'pose_input' in var:
            pose_input = var.pose_input
        elif 'pose_gt' in var:
            pose_input = var.pose_gt
        else:
            pose_input = None
        util_vis.dump_images(opt, var.idx, "image_input", var.rgb_input_map, masks=None, from_range=(0, 1), poses=pose_input, folder=current_folder)
        util_vis.dump_images(opt, var.idx, "mask_input", var.mask_input_map, folder=current_folder)
        util_vis.dump_meshes(opt, var.idx, "mesh", var.mesh_pred, folder=current_folder)
        util_vis.dump_meshes_viz(opt, var.idx, "mesh_viz", var.mesh_pred, folder=current_folder) # image frames + gifs
        if 'depth_pred' in var:
            util_vis.dump_depths(opt, var.idx, "depth_est", var.depth_pred, var.mask_input_map, rescale=True, folder=current_folder)
        if 'depth_input_map' in var:
            util_vis.dump_depths(opt, var.idx, "depth_input", var.depth_input_map, var.mask_input_map, rescale=True, folder=current_folder)
        if 'gt_surf_points' in var and 'seen_points' in var:
            util_vis.dump_pointclouds_compare(opt, var.idx, "seen_surface", var.seen_points, var.gt_surf_points, folder=current_folder)
        if 'attn_vis' in var:
            util_vis.dump_attentions(opt, var.idx, "attn", var.attn_vis, folder=current_folder)
        if 'attn_pc' in var:
            util_vis.dump_pointclouds(opt, var.idx, "attn_pc", var.attn_pc["points"], var.attn_pc["colors"], folder=current_folder)
        if 'dpc' in var:
            util_vis.dump_pointclouds_compare(opt, var.idx, "pointclouds_comp", var.dpc_pred, var.dpc.points, folder=current_folder)

    def save_checkpoint(self, opt, ep=0, it=0, best_val=np.inf, best_ep=1, latest=False, best=False):
        util.save_checkpoint(opt, self, ep=ep, it=it, best_val=best_val, best_ep=best_ep, latest=latest, best=best)
        if not latest:
            print("checkpoint saved: ({0}) {1}, epoch {2} (iteration {3})".format(opt.group, opt.name, ep, it))
        if best:
            print("Saving the current model as the best...")
