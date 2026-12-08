import numpy as np
import os, time, datetime
import torch
import torch.utils.tensorboard
import torch.profiler
import importlib
import shutil
import utils.util as util
import utils.util_vis as util_vis
import utils.eval_feat as eval_3D
import utils.eval_part as eval_part
# import utils.eval_3D as eval_3D

from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from utils.util import print_eval, setup, cleanup
from utils.util import EasyDict as edict
from copy import deepcopy
from model.compute_graph import graph_fine

# ============================ main engine for training and evaluation ============================

class Runner():

    def __init__(self, opt):
        super().__init__()
        if os.path.isdir(opt.output_path) and opt.resume == False and opt.device == 0:
            for filename in os.listdir(opt.output_path):
                if "tfevents" in filename:
                    os.remove(os.path.join(opt.output_path, filename))
                if "html" in filename:
                    os.remove(os.path.join(opt.output_path, filename))
                if "vis" in filename:
                    shutil.rmtree(os.path.join(opt.output_path, filename))
                if "embedding" in filename:
                    shutil.rmtree(os.path.join(opt.output_path, filename))
        if opt.device == 0:
            os.makedirs(opt.output_path, exist_ok=True)
        setup(opt.device, opt.world_size, opt.port)
        opt.batch_size = opt.batch_size // opt.world_size
    
    def get_viz_data(self, opt):
        # get data for visualization
        viz_data_list = []
        sample_range = len(self.viz_loader)
        viz_interval = sample_range // opt.eval.n_vis
        for i in range(sample_range):
            current_batch = next(self.viz_loader_iter)
            if i % viz_interval != 0:
                continue
            viz_data_list.append(current_batch)
        return viz_data_list
    
    def load_dataset(self, opt, eval_split="test"):
        data_train = importlib.import_module('data.{}'.format(opt.data.dataset_train))
        data_test = importlib.import_module('data.{}'.format(opt.data.dataset_test))
        if opt.device == 0:
            print("loading training data...")
        self.train_data = data_train.Dataset(opt, split="train")
        self.train_loader = self.train_data.setup_loader(opt, shuffle=True, use_ddp=True, drop_last=True)
        self.num_batches = len(self.train_loader)
        if opt.device == 0:
            print("loading test data...")
        self.test_data = data_test.Dataset(opt, split=eval_split)
        self.test_loader = self.test_data.setup_loader(
            opt, shuffle=False, use_ddp=True, drop_last=True, batch_size=opt.eval.batch_size
        )
        self.num_batches_test = len(self.test_loader)
        if len(self.test_loader.sampler) * opt.world_size < len(self.test_data):
            self.aux_test_dataset = torch.utils.data.Subset(
                self.test_data,
                range(len(self.test_loader.sampler) * opt.world_size, len(self.test_data))
            )
            self.aux_test_loader = torch.utils.data.DataLoader(
                self.aux_test_dataset,
                batch_size=opt.eval.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=opt.data.num_workers
            )
        if opt.device == 0:
            print("creating data for visualization...")
            self.viz_loader = self.test_data.setup_loader(
                opt, shuffle=False, use_ddp=False, drop_last=False, batch_size=1
            )
            self.viz_loader_iter = iter(self.viz_loader)
            self.viz_data = self.get_viz_data(opt)

    def build_networks(self, opt):
        if opt.device == 0:
            print("building networks...")
        self.graph = DDP(
            graph_fine.Graph(opt).to(opt.device),
            device_ids=[opt.device],
            find_unused_parameters=True,
            static_graph=True,
        )

# =================================================== set up training =========================================================

    def setup_optimizer(self, opt):
        if opt.device == 0:
            print("setting up optimizers...")
        
        if opt.optim.fix_dpt:
            # We need to fix the backbone and the implicit sdf head,
            # and only train selected modules
            scratch_param_decay = []
            scratch_param_nodecay = []

            # Train: visual embedding head only (not SDF branch), gate-attention fuse,
            # part transformer.
            # Keep logit_scale (text_embed) fixed — letting it drift causes
            # sharper softmax peaks and high-variance text loss.
            # Keeps frozen: dpt_depth, coord_encoder, intr_head/proj, rgb_encoder,
            #               sdf_impl_mlp (shape already well-trained).
            train_keywords = ["visual_impl_mlp", "fuse", "part_transformer"]
            self.fix_dpt_train_keywords = train_keywords

            for name, param in self.graph.named_parameters():
                if not any(k in name for k in train_keywords):
                    # BUG FIX (2026-08-01): previously this only excluded the
                    # param from the optimizer's groups, leaving
                    # requires_grad=True. That alone stops weight *updates*,
                    # but train_epoch()'s self.graph.train() call still puts
                    # these "frozen" submodules (coord_encoder, dpt_depth,
                    # sdf_impl_mlp, ...) in training mode, and BatchNorm
                    # layers update their running_mean/running_var on every
                    # forward pass regardless of requires_grad or optimizer
                    # membership -- so shape behavior could still drift via
                    # BN stats even with static weights. Explicitly disabling
                    # requires_grad here (paired with the eval()-mode freeze
                    # in train_epoch(), see freeze_non_trainable_bn()) makes
                    # "fixed" actually mean fixed.
                    param.requires_grad = False
                    continue
                if not param.requires_grad:
                    continue

                # no weight decay on bias or low-dim params
                if param.ndim <= 1 or name.endswith(".bias"):
                    scratch_param_nodecay.append(param)
                else:
                    scratch_param_decay.append(param)

            optim_dict = [
                {'params': scratch_param_nodecay, 'lr': opt.optim.lr, 'weight_decay': 0.},
                {'params': scratch_param_decay, 'lr': opt.optim.lr, 'weight_decay': opt.optim.weight_decay},
            ]
        else:
            # when we need to train dpt as well, related params should go to finetune list
            finetune_param_nodecay = []
            scratch_param_nodecay = []
            finetune_param_decay = []
            scratch_param_decay = []
            for name, param in self.graph.named_parameters():
                # skip fixed params
                if not param.requires_grad:
                    continue
                # put dpt params into finetune list
                if 'dpt_depth' in name or 'intr_' in name:
                    if param.ndim <= 1 or name.endswith(".bias"):
                        finetune_param_nodecay.append(param)
                    else:
                        finetune_param_decay.append(param)
                # all other params go to scratch list
                else:
                    if param.ndim <= 1 or name.endswith(".bias"):
                        scratch_param_nodecay.append(param)
                    else:
                        scratch_param_decay.append(param)

            optim_dict = [
                {'params': finetune_param_nodecay, 'lr': opt.optim.lr_ft, 'weight_decay': 0.},
                {'params': finetune_param_decay, 'lr': opt.optim.lr_ft, 'weight_decay': opt.optim.weight_decay},
                {'params': scratch_param_nodecay, 'lr': opt.optim.lr, 'weight_decay': 0.},
                {'params': scratch_param_decay, 'lr': opt.optim.lr, 'weight_decay': opt.optim.weight_decay}
            ]

        self.optim = torch.optim.AdamW(optim_dict, betas=(0.9, 0.95))
        if opt.optim.sched:
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, opt.max_epoch)
        if opt.optim.amp:
            self.scaler = torch.cuda.amp.GradScaler()

    def freeze_non_trainable_bn(self, opt):
        """Call right after self.graph.train() when opt.optim.fix_dpt: puts
        BatchNorm layers belonging to "frozen" submodules back into eval()
        mode, since .train() mode updates running_mean/running_var on every
        forward pass regardless of requires_grad -- without this, coord_encoder
        (ResNet50 w/ BatchNorm) and other frozen backbones would keep drifting
        during fix_dpt finetuning even with requires_grad=False everywhere else.
        """
        train_keywords = getattr(self, "fix_dpt_train_keywords", None)
        if not train_keywords:
            return
        bn_types = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)
        for name, module in self.graph.named_modules():
            if isinstance(module, bn_types) and not any(k in name for k in train_keywords):
                module.eval()

    def restore_checkpoint(self, opt, best=False, evaluate=False):
        epoch_start, iter_start = None, None
        if opt.resume:
            if opt.device == 0:
                print("resuming from previous checkpoint...")
            epoch_start, iter_start, best_val, best_ep = util.restore_checkpoint(
                opt, self, resume=opt.resume, best=best, evaluate=evaluate
            )
            self.best_val = best_val
            self.best_ep = best_ep
        elif opt.load is not None:
            if opt.device == 0:
                print("loading weights from checkpoint {}...".format(opt.load))
            epoch_start, iter_start, best_val, best_ep = util.restore_checkpoint(
                opt, self, load_name=opt.load
            )
        else:
            if opt.device == 0:
                print("initializing weights from scratch...")
        self.epoch_start = epoch_start or 0
        self.iter_start = iter_start or 0

    def setup_visualizer(self, opt, test=False):
        if opt.device == 0:
            print("setting up visualizers...")
            if opt.tb:
                if test == False:
                    print(opt.output_path)
                    self.tb = torch.utils.tensorboard.SummaryWriter(
                        log_dir=opt.output_path, flush_secs=10
                    )
                else:
                    embedding_folder = os.path.join(opt.output_path, 'embedding')
                    os.makedirs(embedding_folder, exist_ok=True)
                    self.tb = torch.utils.tensorboard.SummaryWriter(
                        log_dir=embedding_folder, flush_secs=10
                    )
    
    def train(self, opt):
        # before training
        torch.cuda.set_device(opt.device)
        torch.cuda.empty_cache()
        if opt.device == 0:
            print("TRAINING START")
        self.train_metric_logger = util.MetricLogger(delimiter="  ")
        self.train_metric_logger.add_meter('lr', util.SmoothedValue(window_size=1, fmt='{value:.6f}'))
        # BUG FIX (2026-08-01): iter_start % len(train_loader) only tells you
        # "how far into the current epoch" when batches-per-epoch (driven by
        # batch_size/world_size) hasn't changed since iter_start was
        # accumulated. Resuming with a different --batch_size (e.g. after
        # switching from single-GPU batch 32 to 4-GPU batch 256) makes that
        # modulo meaningless -- it can skip a large, wrong fraction of the
        # resumed epoch's batches, up to effectively the whole epoch.
        # Confirmed via a real resumed run (2026-08-01): a batch_size change
        # left a snapshot's iter count completely unchanged after a full
        # "train +1 epoch" invocation. Reset to 0 (start the epoch fresh)
        # whenever the checkpoint's saved batch_size is unknown or differs
        # from the current one; worst case this repeats a few already-done
        # batches instead of silently dropping most of a resumed epoch.
        resumed_bs = getattr(opt, "resumed_batch_size", None)
        if opt.resume and resumed_bs != opt.batch_size:
            if opt.device == 0:
                print(f"[iter_skip] batch_size changed across resume "
                      f"(checkpoint={resumed_bs}, current={opt.batch_size}) "
                      f"-- starting resumed epoch fresh instead of skipping "
                      f"into it.")
            self.iter_skip = 0
        else:
            self.iter_skip = self.iter_start % len(self.train_loader)
        self.it = self.iter_start
        self.skip_dis = False
        if not opt.resume:
            self.best_val = np.inf
            self.best_ep = 1

        # training
        for self.ep in range(self.epoch_start, opt.max_epoch):
            self.train_epoch(opt)

        # after training
        if opt.tb and opt.device == 0:
            self.tb.flush()
            self.tb.close()
        if opt.device == 0:
            print("TRAINING DONE")
        cleanup()
    
    def train_epoch(self, opt):
        # before train epoch
        self.train_loader.sampler.set_epoch(self.ep)
        if opt.device == 0:
            print("training epoch {}".format(self.ep + 1))
        batch_progress = range(self.num_batches)
        self.graph.train()
        if opt.optim.fix_dpt:
            self.freeze_non_trainable_bn(opt)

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
                        exit()

                    if self.iter_skip > 0:
                        self.iter_skip -= 1
                        continue

                    batch = next(loader)
                    var = edict(batch)
                    opt.H, opt.W = opt.image_size
                    var = util.move_to_device(var, opt.device)
                    _ = self.train_iteration(opt, var, batch_progress)
                    prof.step()
        else:
            for batch_id in batch_progress:
                if self.iter_skip > 0:
                    self.iter_skip -= 1
                    continue

                batch = next(loader)
                var = edict(batch)
                opt.H, opt.W = opt.image_size
                var = util.move_to_device(var, opt.device)
                _ = self.train_iteration(opt, var, batch_progress)

        # after train epoch
        if opt.optim.sched:
            self.sched.step()

        # validation removed during training to save time
        if opt.device == 0 and not opt.debug:
            self.save_checkpoint(
                opt,
                ep=self.ep,
                it=self.it,
                best_val=self.best_val,
                best_ep=self.best_ep,
                latest=True
            )
            # also keep a non-overwritten snapshot every 10 epochs (checkpoint/ep{N}.ckpt)
            if (self.ep + 1) % 10 == 0:
                self.save_checkpoint(
                    opt,
                    ep=self.ep,
                    it=self.it,
                    best_val=self.best_val,
                    best_ep=self.best_ep,
                    latest=False
                )

    def train_iteration(self, opt, var, batch_progress):
        # before train iteration
        torch.distributed.barrier()

        # train iteration
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=opt.optim.amp):
            var, loss = self.graph.forward(opt, var, training=True, get_loss=True)
            loss = self.summarize_loss(opt, var, loss)
            loss_scaled = loss.all / opt.optim.accum

        # backward
        if opt.optim.amp:
            self.scaler.scale(loss_scaled).backward()
            if (self.it + 1) % opt.optim.accum == 0:
                self.scaler.unscale_(self.optim)
                if opt.optim.clip_norm:
                    norm = torch.nn.utils.clip_grad_norm_(self.graph.parameters(), opt.optim.clip_norm)
                    if opt.debug:
                        print("Grad norm: {}".format(norm))
                self.scaler.step(self.optim)
                self.scaler.update()
                self.optim.zero_grad()
        else:
            loss_scaled.backward()
            if (self.it + 1) % opt.optim.accum == 0:
                if opt.optim.clip_norm:
                    norm = torch.nn.utils.clip_grad_norm_(self.graph.parameters(), opt.optim.clip_norm)
                    if opt.debug:
                        print("Grad norm: {}".format(norm))
                self.optim.step()
                self.optim.zero_grad()

        # after train iteration
        lr = self.sched.get_last_lr()[0] if opt.optim.sched else opt.optim.lr
        self.train_metric_logger.update(lr=lr)
        self.train_metric_logger.update(loss=loss.all)

        if opt.device == 0:
            self.graph.eval()
            if (self.it) % opt.freq.ckpt_latest == 0 and not opt.debug:
                self.save_checkpoint(
                    opt,
                    ep=self.ep,
                    it=self.it,
                    best_val=self.best_val,
                    best_ep=self.best_ep,
                    latest=True
                )
            if (self.it) % opt.freq.scalar == 0 and not opt.debug:
                self.log_scalars(opt, var, loss, step=self.it, split="train")
            if (self.it) % opt.freq.print == 0:
                print('[{}] '.format(datetime.datetime.now().time()), end='')
                print(f'Train Iter {self.it}/{self.num_batches * opt.max_epoch}: {self.train_metric_logger}')
                # Per-loss breakdown for diagnosing convergence
                loss_parts = {k: f"{v.mean().item():.4f}"
                              for k, v in loss.items() if k != "all"}
                print(f'  losses: {loss_parts}')
            self.graph.train()
            if opt.optim.fix_dpt:
                self.freeze_non_trainable_bn(opt)

        self.it += 1
        return loss
        
    @torch.no_grad()
    def vis_train_iter(self, opt):
        for i in range(len(self.viz_data)):
            var_viz = edict(deepcopy(self.viz_data[i]))
            var_viz = util.move_to_device(var_viz, opt.device)
            var_viz = self.graph.module(opt, var_viz, training=False, get_loss=False)
            eval_3D.eval_metrics(opt, var_viz, self.graph.module.impl_network, graph=self.graph.module, vis_only=False)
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
        for key in loss:
            assert(key in opt.loss_weight)
            if opt.loss_weight[key] is not None:
                if torch.isinf(loss[key].mean()) or torch.isnan(loss[key].mean()):
                    print("[WARN] loss {} is {}, skipping batch".format(
                        key, "Inf" if torch.isinf(loss[key].mean()) else "NaN"))
                    loss.update(all=torch.tensor(0.0, requires_grad=True,
                                                  device=loss[key].device))
                    return loss
                loss_all += float(opt.loss_weight[key]) * loss[key].mean() if key not in non_act_loss_key else 0.0 * loss[key].mean()
        loss.update(all=loss_all)
        return loss

    @staticmethod
    def is_main_process():
        return not dist.is_initialized() or dist.get_rank() == 0

# =================================================== set up evaluation =========================================================

    @torch.no_grad()
    def evaluate(self, opt, ep, training=False):
        self.graph.eval()

        cd_accs, cd_comps, f_scores, cat_indices = [], [], [], []
        part_ious = []
        loss_eval = edict()
        metric_eval = dict(dist_acc=0., dist_cov=0.)
        eval_metric_logger = util.MetricLogger(delimiter="  ")

        if not training:
            assert opt.device == 0
            full_results_file = open(
                os.path.join(opt.output_path, '{}_full_results.txt'.format(opt.data.dataset_test)), 'w'
            )
            full_results_file.write("IND\tCD\tACC\tCOMP\t")
            full_results_file.write("\t".join(
                ["F-score@{:.2f}".format(opt.eval.f_thresholds[i] * 100)
                 for i in range(len(opt.eval.f_thresholds))]
            ))

        with torch.cuda.device(opt.device):
            for it, batch in enumerate(self.test_loader):
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, it, single_gpu=False)

                result = eval_3D.eval_metrics(opt, var, self.graph.module.impl_network, graph=self.graph.module)
                if result is None:
                    continue
                dist_acc, dist_cov = result[0], result[1]

                cd_accs.append(var.cd_acc)
                cd_comps.append(var.cd_comp)
                f_scores.append(var.f_score)
                cat_indices.append(var.category_label)
                eval_metric_logger.update(ACC=dist_acc)
                eval_metric_logger.update(COMP=dist_cov)
                eval_metric_logger.update(CD=(dist_acc + dist_cov) / 2)

                miou_list, _ = eval_part.compute_part_iou_batch_hungarian(var)
                if miou_list:
                    batch_miou = float(np.mean(miou_list))
                    part_ious.append(batch_miou)
                    eval_metric_logger.update(PartIoU=batch_miou)

                if opt.device == 0 and it % opt.freq.print_eval == 0:
                    print('[{}] '.format(datetime.datetime.now().time()), end='')
                    print(f'Eval Iter {it}/{len(self.test_loader)} @ EP {ep}: {eval_metric_logger}')

                if not training:
                    full_results_file.write("\n{:d}\t{:.4f}\t{:.4f}\t{:.4f}\t".format(
                        var.idx.item(),
                        (var.cd_acc.item() + var.cd_comp.item()) / 2,
                        var.cd_acc.item(), var.cd_comp.item()))
                    full_results_file.write("\t".join(
                        ["{:.4f}".format(var.f_score[0][i].item())
                         for i in range(len(opt.eval.f_thresholds))]
                    ))
                    full_results_file.flush()
                    if getattr(opt.eval, 'dump_results', False):
                        self.dump_results(opt, var, ep, write_new=(it == 0))

                if it == 0 and training and opt.device == 0 and getattr(opt.eval, 'dump_results', False):
                    print("visualizing and saving results...")
                    for i in range(len(self.viz_data)):
                        var_viz = edict(deepcopy(self.viz_data[i]))
                        var_viz = self.evaluate_batch(opt, var_viz, ep, it, single_gpu=True)
                        eval_3D.eval_metrics(opt, var_viz, self.graph.module.impl_network, graph=self.graph.module)
                        self.dump_results(opt, var_viz, ep, train=True)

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
            cd_accs_all = cd_accs
            cd_comps_all = cd_comps
            f_scores_all = f_scores
            cat_indices_all = cat_indices

        if len(self.test_loader.sampler) * opt.world_size < len(self.test_data):
            cd_accs_all = [cd_accs_all]
            cd_comps_all = [cd_comps_all]
            f_scores_all = [f_scores_all]
            cat_indices_all = [cat_indices_all]
            for batch in self.aux_test_loader:
                var = edict(batch)
                var = self.evaluate_batch(opt, var, ep, it, single_gpu=False)
                result = eval_3D.eval_metrics(opt, var, self.graph.module.impl_network, graph=self.graph.module)
                if result is None:
                    continue
                cd_accs_all.append(var.cd_acc)
                cd_comps_all.append(var.cd_comp)
                f_scores_all.append(var.f_score)
                cat_indices_all.append(var.category_label)
                if not training and opt.device == 0 and getattr(opt.eval, 'dump_results', False):
                    self.dump_results(opt, var, ep, write_new=False)
            cd_accs_all = torch.cat(cd_accs_all, dim=0)
            cd_comps_all = torch.cat(cd_comps_all, dim=0)
            f_scores_all = torch.cat(f_scores_all, dim=0)
            cat_indices_all = torch.cat(cat_indices_all, dim=0)

        assert cd_accs_all.shape[0] == len(self.test_data)
        if not training:
            full_results_file.close()

        if opt.device == 0:
            metric_eval["dist_acc"] = cd_accs_all.mean()
            metric_eval["dist_cov"] = cd_comps_all.mean()

            mean_part_iou = float(np.mean(part_ious)) if part_ious else 0.0
            metric_eval["part_iou"] = mean_part_iou
            print(f"Mean Part IoU: {mean_part_iou:.4f}  (over {len(part_ious)} batches)")

            print_eval(opt, loss=None, chamfer=(metric_eval["dist_acc"], metric_eval["dist_cov"]))
            val_metric = (metric_eval["dist_acc"] + metric_eval["dist_cov"]) / 2

            if training:
                self.log_scalars(opt, var, loss_eval, metric=metric_eval, step=ep, split="eval")

            if not training:
                per_cat_cd_file = os.path.join(opt.output_path, 'cd_cat.txt')
                with open(per_cat_cd_file, "w") as outfile:
                    outfile.write("CD     Acc    Comp   Count Cat\n")
                    for i in range(opt.data.num_classes_test):
                        if (cat_indices_all == i).sum() == 0:
                            continue
                        acc_i = cd_accs_all[cat_indices_all == i].mean().item()
                        comp_i = cd_comps_all[cat_indices_all == i].mean().item()
                        cnt = torch.sum(cat_indices_all == i)
                        outfile.write("%.4f %.4f %.4f %5d %s\n" % (
                            (acc_i + comp_i) / 2, acc_i, comp_i, cnt,
                            self.test_data.label2cat[i]
                        ))

                f_scores_avg = f_scores_all.mean(dim=0)
                print('##############################')
                for i in range(len(opt.eval.f_thresholds)):
                    print('F-score @ %.2f: %.4f' % (
                        opt.eval.f_thresholds[i] * 100, f_scores_avg[i].item()
                    ))
                print('##############################')

                result_file = os.path.join(
                    opt.output_path, 'quantitative_{}.txt'.format(opt.data.dataset_test)
                )
                with open(result_file, "w") as outfile:
                    outfile.write('CD     Acc    Comp   PartIoU\n')
                    outfile.write('%.4f %.4f %.4f  %.4f\n' % (
                        val_metric, metric_eval["dist_acc"], metric_eval["dist_cov"], mean_part_iou
                    ))
                    for i in range(len(opt.eval.f_thresholds)):
                        outfile.write('F-score @ %.2f: %.4f\n' % (
                            opt.eval.f_thresholds[i] * 100, f_scores_avg[i].item()
                        ))

            return val_metric.item()
        return float('inf')

    def evaluate_batch(self, opt, var, ep=None, it=None, single_gpu=False):
        var = util.move_to_device(var, opt.device)
        if single_gpu:
            var = self.graph.module(opt, var, training=False, get_loss=False)
        else:
            var = self.graph(opt, var, training=False, get_loss=False)
        return var

    @torch.no_grad()
    def log_scalars(self, opt, var, loss, metric=None, step=0, split="train"):
        # Skip the expensive 3D eval during training — only log losses.
        for key, value in loss.items():
            if key == "all":
                continue
            self.tb.add_scalar("{0}/loss_{1}".format(split, key), value.mean(), step)
        if metric is not None:
            for key, value in metric.items():
                self.tb.add_scalar("{0}/{1}".format(split, key), value, step)

    @torch.no_grad()
    def visualize(self, opt, var, step=0, split="train"):
        if 'pose_input' in var:
            pose_input = var.pose_input
        elif 'pose_gt' in var:
            pose_input = var.pose_gt
        else:
            pose_input = None
        util_vis.tb_image(opt, self.tb, step, split, "image_input_map", var.rgb_input_map, masks=None, from_range=(0, 1), poses=pose_input)
        util_vis.tb_image(opt, self.tb, step, split, "mask_input_map", var.mask_input_map)

    @torch.no_grad()
    def dump_results(self, opt, var, ep, write_new=False, train=False):
        current_folder = "dump_{}".format(opt.data.dataset_test) if train == False else "vis_{}".format(ep)
        os.makedirs("{}/{}/".format(opt.output_path, current_folder), exist_ok=True)

        if 'pose_input' in var:
            pose_input = var.pose_input
        elif 'pose_gt' in var:
            pose_input = var.pose_gt
        else:
            pose_input = None
        util_vis.dump_images(opt, var.idx, "image_input", var.rgb_input_map, masks=None, from_range=(0, 1), poses=pose_input, folder=current_folder)
        util_vis.dump_images(opt, var.idx, "mask_input", var.mask_input_map, folder=current_folder)
        util_vis.dump_meshes(opt, var.idx, "mesh", var.mesh_pred, folder=current_folder)

        if 'part_feat' in var:
            part_vis_dir = os.path.join(opt.output_path, current_folder, "part_seg")
            sample_id = int(var.idx[0].item()) if hasattr(var.idx, '__len__') else int(var.idx)
            eval_part.visualize_part_hungarian(
                opt, self.graph.module, var, save_dir=part_vis_dir,
                sample_idx=0, prefix=f"sample_{sample_id}"
            )

    def save_checkpoint(self, opt, ep=0, it=0, best_val=np.inf, best_ep=1, latest=False, best=False):
        util.save_checkpoint(opt, self, ep=ep, it=it, best_val=best_val, best_ep=best_ep, latest=latest, best=best)
        if not latest:
            print("checkpoint saved: ({0}) {1}, epoch {2} (iteration {3})".format(opt.group, opt.name, ep, it))
        if best:
            print("Saving the current model as the best...")