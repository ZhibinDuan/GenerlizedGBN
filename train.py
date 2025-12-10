import pdb

import numpy as np
import imageio
import os
import time
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from data import set_up_data
from utils import get_cpu_stats_over_ranks
from train_helpers import set_up_hyperparams, load_vaes, load_opt, accumulate_stats, save_model, update_ema


def training_step(H, data_input, target, vae, ema_vae, optimizer, iterate):
    t0 = time.time()
    vae.zero_grad()
    # pdb.set_trace()
    stats = vae.forward(data_input, target)
    # pdb.set_trace()
    # print(stats)
    stats['elbo'].backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(vae.parameters(), H.grad_clip).item()
    distortion_nans = torch.isnan(stats['distortion']).sum()
    rate_nans = torch.isnan(stats['rate']).sum()
    stats.update(dict(rate_nans=0 if rate_nans == 0 else 1, distortion_nans=0 if distortion_nans == 0 else 1))
    # pdb.set_trace()
    stats = get_cpu_stats_over_ranks(stats)

    skipped_updates = 1
    # only update if no rank has a nan and if the grad norm is below a specific threshold
    if stats['distortion_nans'] == 0 and stats['rate_nans'] == 0 and (H.skip_threshold == -1 or grad_norm < H.skip_threshold):
        optimizer.step()
        skipped_updates = 0
        update_ema(vae, ema_vae, H.ema_rate)

    t1 = time.time()
    stats.update(skipped_updates=skipped_updates, iter_time=t1 - t0, grad_norm=grad_norm)

    return stats


def eval_step(data_input, target, ema_vae):
    with torch.no_grad():
        stats = ema_vae.forward(data_input, target)
    stats = get_cpu_stats_over_ranks(stats)
    return stats


def get_sample_for_visualization(data, preprocess_fn, num, dataset):
    for x in DataLoader(data, batch_size=num):
        break
    orig_image = (x[0] * 255.0).to(torch.uint8).permute(0, 2, 3, 1) if dataset == 'ffhq_1024' else x[0]
    # pdb.set_trace()
    preprocessed = preprocess_fn(x)[0]
    return orig_image, preprocessed


def train_loop(H, data_train, data_valid, preprocess_fn, vae, ema_vae, logprint):
    optimizer, scheduler, cur_eval_loss, iterate, starting_epoch = load_opt(H, vae, logprint)
    # pdb.set_trace()
    train_sampler = DistributedSampler(data_train, num_replicas=H.mpi_size, rank=H.rank)
    viz_batch_original, viz_batch_processed = get_sample_for_visualization(data_valid, preprocess_fn, 64, H.dataset)
    early_evals = set([1] + [2 ** exp for exp in range(3, 14)])
    stats = []
    iters_since_starting = 0
    H.ema_rate = torch.as_tensor(H.ema_rate).cuda()
    for epoch in range(starting_epoch, H.num_epochs):
        train_sampler.set_epoch(epoch)
        for x in DataLoader(data_train, batch_size=H.n_batch, drop_last=True, pin_memory=True,sampler=train_sampler):
        # for (x,y) in DataLoader(data_train, batch_size=H.n_batch, drop_last=True, pin_memory=True, sampler=train_sampler):
            # pdb.set_trace()
            data_input, target = preprocess_fn(x)
            # training_stats = training_step(H, x, x, vae, ema_vae, optimizer, iterate)
            training_stats = training_step(H, data_input, target, vae, ema_vae, optimizer, iterate)
            stats.append(training_stats)
            scheduler.step()
            if iterate % H.iters_per_print == 0 or iters_since_starting in early_evals:
                logprint(model=H.desc, type='train_loss', lr=scheduler.get_last_lr()[0], epoch=epoch, step=iterate, **accumulate_stats(stats, H.iters_per_print))

            if iterate % H.iters_per_images == 0 or (iters_since_starting in early_evals and H.dataset != 'ffhq_1024') and H.rank == 0:
                # pdb.set_trace()
                write_vis_images(H, ema_vae, viz_batch_original, viz_batch_processed, f'{H.save_dir}/samples-{iterate}.png', logprint)

            iterate += 1
            iters_since_starting += 1
            if iterate % H.iters_per_save == 0 and H.rank == 0:
                if np.isfinite(stats[-1]['elbo']):
                    logprint(model=H.desc, type='train_loss', epoch=epoch, step=iterate, **accumulate_stats(stats, H.iters_per_print))
                    fp = os.path.join(H.save_dir, 'latest')
                    logprint(f'Saving model@ {iterate} to {fp}')
                    save_model(fp, vae, ema_vae, optimizer, H)

            if iterate % H.iters_per_ckpt == 0 and H.rank == 0:
                save_model(os.path.join(H.save_dir, f'iter-{iterate}'), vae, ema_vae, optimizer, H)

        if epoch % H.epochs_per_eval == 0:
            valid_stats = evaluate(H, ema_vae, data_valid, preprocess_fn)
            logprint(model=H.desc, type='eval_loss', epoch=epoch, step=iterate, **valid_stats)


def evaluate(H, ema_vae, data_valid, preprocess_fn):
    stats_valid = []
    valid_sampler = DistributedSampler(data_valid, num_replicas=H.mpi_size, rank=H.rank)
    for x in DataLoader(data_valid, batch_size=H.n_batch, drop_last=True, pin_memory=True, sampler=valid_sampler):
        data_input, target = preprocess_fn(x)
        stats_valid.append(eval_step(data_input, target, ema_vae))
    vals = [a['elbo'] for a in stats_valid]
    finites = np.array(vals)[np.isfinite(vals)]
    stats = dict(n_batches=len(vals), filtered_elbo=np.mean(finites), **{k: np.mean([a[k] for a in stats_valid]) for k in stats_valid[-1]})
    return stats

from tqdm import tqdm
def evaluate_ips(H, ema_vae, data_valid, preprocess_fn,num_times=1000):
    stats_valid = []
    valid_sampler = DistributedSampler(data_valid, num_replicas=H.mpi_size, rank=H.rank)
    i = 0

    for x in tqdm(DataLoader(data_valid, batch_size=200, drop_last=True, pin_memory=True, sampler=valid_sampler, num_workers=16)):
        # pdb.set_trace()
        data_input, target = preprocess_fn(x)
        # stats_tmp={}
        # i += 1
        # print('{}/156'.format(i))
        log_iw = []
        for k in tqdm(range(num_times), desc='sampling times'):
            # stats_tmp.append(eval_step(data_input, target, ema_vae))
            log_iw.append(eval_step(data_input, target, ema_vae)['elbo_iw'])
            # pdb.set_trace()
    # vals = [[a['elbo']] for a in stats_valid]
    # finites = np.array(vals)[np.isfinite(vals)]

        log_p = torch.mean(torch.logsumexp(torch.stack(log_iw, dim=1), dim=1) - np.log(num_times))
        stats_valid.append(log_p)
    vals = [a for a in stats_valid]
    finites = np.array(vals)[np.isfinite(vals)]
    # pdb.set_trace()
    # stats = dict(n_batches=len(vals), filtered_elbo=np.mean(finites), **{k: np.mean([a[k] for a in stats_valid]) for k in stats_valid[-1]})
    return np.mean(finites)

def write_images(H, ema_vae, viz_batch_original, viz_batch_processed, fname, logprint):
    zs = [s['z'].cuda() for s in ema_vae.forward_get_latents(viz_batch_processed)]
    # viz_batch_original  8,32,32,3
    batches = [viz_batch_original.numpy()]
    mb = viz_batch_processed.shape[0]  # minibatch 8
    lv_points = np.floor(np.linspace(0, 1, H.num_variables_visualize + 2) * len(zs)).astype(int)[1:-1]
    for i in lv_points:
        batches.append(ema_vae.forward_samples_set_latents(mb, zs[:i], t=0.1))
        # batches.append(ema_vae.forward_samples_set_latents(mb, zs, t=0.6))
    for t in [1.0, 0.9, 0.8, 0.7][:H.num_temperatures_visualize]:
        batches.append(ema_vae.forward_uncond_samples(mb, t=t))
    n_rows = len(batches)
    im = np.concatenate(batches, axis=0).reshape((n_rows, mb, *viz_batch_processed.shape[1:])).transpose([0, 2, 1, 3, 4]).reshape([n_rows * viz_batch_processed.shape[1], mb * viz_batch_processed.shape[2], 3])
    logprint(f'printing samples to {fname}')
    imageio.imwrite(fname, im)

def write_vis_images(H, ema_vae, viz_batch_original, viz_batch_processed, fname, logprint,recon=False):

    mb = viz_batch_processed.shape[0]
    if recon :
        zs = [s['z'].cuda() for s in ema_vae.forward_get_latents(viz_batch_processed)]
        image_array = ema_vae.forward_samples_set_latents(mb, zs, t=0.6)
    else:
        image_array = ema_vae.forward_uncond_samples(n_batch=mb,t=1)
    batches = np.split(image_array,8,axis=0)
    n_rows = len(batches)
    mb=8
    im = np.concatenate(batches, axis=0).reshape((n_rows, mb, *viz_batch_processed.shape[1:])).transpose([0, 2, 1, 3, 4]).reshape([n_rows * viz_batch_processed.shape[1], mb * viz_batch_processed.shape[2], 3])
    logprint(f'printing samples to {fname}')
    imageio.imwrite(fname, im)

def run_test_eval(H, ema_vae, data_test, preprocess_fn, logprint):
    print('evaluating')
    stats = evaluate(H, ema_vae, data_test, preprocess_fn)
    print('test results')
    for k in stats:
        print(k, stats[k])
    logprint(type='test_loss', **stats)

def test_importance_sampling(H, ema_vae, data_test, preprocess_fn, logprint):
    print('evaluating though importance sampling')
    stats = evaluate_ips(H, ema_vae, data_test, preprocess_fn)
    print('test results')
    print('log_p', stats)

def visualize_final_result(H,ema_vae,data_valid_or_test,preprocess_fn,logprint,recon=True):
    viz_batch_original, viz_batch_processed = get_sample_for_visualization(data_valid_or_test, preprocess_fn,
                                                                           64, H.dataset)
    # pdb.set_trace()
    write_vis_images(H, ema_vae, viz_batch_original, viz_batch_processed, f'{H.save_dir}/final_result.png', logprint,recon)


def gen_samples_fid(H,ema_vae,data, preprocess_fn, num=1, dataset = 'cifar10',gen=True):
    if gen:
        count = 10001
        for x in DataLoader(data, batch_size=num):
            orig_image = (x[0] * 255.0).to(torch.uint8).permute(0, 2, 3, 1) if dataset == 'ffhq_1024' else x[0]
            preprocessed = preprocess_fn(x)[0]
            gen_sample(H, ema_vae, orig_image, preprocessed, f'/mnt/wwn-0x5000c500e040f04e-part1/wts/2024_ICML_Gamma_VAE/vdvae_Gamma_deep/saved_models/fid_gen/{count}.png',
                       recon=False)
            # pdb.set_trace()
            count+=1
            print('{}/50000',count)
            if count == 50000:
                break
def gen_sample(H, ema_vae, viz_batch_original, viz_batch_processed, fname,recon=False):
    mb = viz_batch_processed.shape[0]
    if recon :
        zs = [s['z'].cuda() for s in ema_vae.forward_get_latents(viz_batch_processed)]
        image_array = ema_vae.forward_samples_set_latents(mb, zs, t=0.6)
    else:
        image_array = ema_vae.forward_uncond_samples(n_batch=mb,t=1)
    # pdb.set_trace()
    im = image_array.squeeze()

    imageio.imwrite(fname, im)

def main():
    H, logprint = set_up_hyperparams()

    H, data_train, data_valid_or_test, preprocess_fn = set_up_data(H)
    vae, ema_vae = load_vaes(H, logprint)
    # pdb.set_trace()
    print(H.test_eval)
    if H.test_eval:
        # if H.ips:
        #     test_importance_sampling(H, ema_vae, data_valid_or_test, preprocess_fn, logprint)
        # else:
        #     run_test_eval(H, ema_vae, data_valid_or_test, preprocess_fn, logprint)
        # visualize_final_result(H,ema_vae,data_valid_or_test,preprocess_fn,logprint,recon=False)
        gen_samples_fid(H,ema_vae,data_valid_or_test,preprocess_fn)

    else:
        train_loop(H, data_train, data_valid_or_test, preprocess_fn, vae, ema_vae, logprint)


if __name__ == "__main__":
    main()
