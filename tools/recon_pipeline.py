# -*- coding: utf-8 -*-
# derived from code created by Simon Dahan, on Fri Oct 01 2021
#

import os
import argparse
import yaml
import sys
import time
#import timm
from datetime import datetime

sys.path.append('./')
sys.path.append('../')

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

from einops.layers.torch import Rearrange
from einops import rearrange

from models.sit_recon_encoder import SiT
from models.mlp_recon_autoencoder import MLPAutoencoder as MLP
from models.samuel_autoencoder import SurfaceImageTransformer_ICArecon as Samuel_AE
from models.lucas_autoencoder import SurfaceImageTransformer_ICArecon as LuSiT
import wandb
from scipy.stats import pearsonr

from utils.utils import get_dataloaders, calculate_correlation, individual_correlation, cortex_mask, group_mean_maps, hemisphere_index, masked_mae, save_reconstruction_lucas, save_reconstruction_samuel, display_single_scatter
from utils.experiment_log import hparam_summary


def _set_nested(d, path, value):
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value


def apply_sweep_overrides(config, sweep_cfg):
    '''
    Write the values a W&B sweep chose back into the nested YAML config.

    Sweep parameters are named after their place in hparams_recon.yml, either nested
    (training: {parameters: {LR: ...}}) or dotted ("training.LR"). Only keys whose first
    part is a top-level section of the YAML are used. A value may only replace a single
    setting, never a whole section: that would mean a non-sweep key slipped in.
    Returns the list of paths that changed.
    '''
    changed = []

    def walk(prefix, value):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(prefix + [k], v)
        else:
            existing = config
            for k in prefix:
                existing = existing.get(k) if isinstance(existing, dict) else None
            if isinstance(existing, dict):
                raise ValueError(
                    f"sweep value {value!r} for '{'.'.join(prefix)}' would replace a whole config "
                    f"section; sweep parameters must name a single setting, e.g. "
                    f"'{'.'.join(prefix)}.<key>'")
            _set_nested(config, prefix, value)
            changed.append('.'.join(prefix))

    for key, value in sweep_cfg.items():
        path = key.split('.')
        if path[0] not in config or not isinstance(config[path[0]], dict):
            continue
        walk(path, value)

    return changed


def run(config, folder_to_save, run, sweep=False):
    '''
    run: wandb object to record relevant metrics + configs about a run
    sweep: train and validate only (no test set, no reconstruction export), for W&B sweeps
    '''
    
    seed = config['training'].get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    #mesh_resolution
    ico_res = config['mesh_resolution']['ico_res']
    ico_down_res = config['mesh_resolution']['ico_down_res']
    num_patches = config['sub_ico_{}'.format(ico_down_res)]['num_patches']
    num_vertices = config['sub_ico_{}'.format(ico_down_res)]['num_vertices']

    #training
    gpu = config['training']['gpu']
    LR = config['training']['LR']
    loss = config['training']['loss']
    epochs = config['training']['epochs']
    val_epoch = config['training']['val_epoch']
    bs = config['training']['bs']
    bs_val = config['training']['bs_val']
    dim = config['transformer']['dim']
    config['transformer']['mlp_dim'] = dim * 4



    folder_to_save_model = config['logging']['folder_to_save_model']
    
    device = torch.device("cuda:{}".format(gpu) if torch.cuda.is_available() else "cpu")

    print('')
    print('#'*30)
    print('Config')
    print('#'*30)
    print('')

    print('gpu: {}'.format(device))
    print('model: {}'.format(config['MODEL']))

    print('Mesh resolution - ico {}'.format(ico_res))
    print('Grid resolution - ico {}'.format(ico_down_res))
    print('Number of patches - {}'.format(num_patches))
    print('Number of vertices - {}'.format(num_vertices))


    ##############################
    ######     DATASET      ######
    ##############################

    print('')
    print('#'*30)
    print('Loading data')
    print('#'*30)
    print('')

    print(f'LOADING DATA: ICO {ico_res} - sub-res ICO {ico_down_res}')


    data_path = config['data']['path_to_workdir']
    train_loader, val_loader, test_loader = get_dataloaders(data_path, config)

    # Everything below is per hemisphere: arrays are [2, C, N, V], index 0 = L, 1 = R, and
    # x[hemisphere_index(labels)] picks each row's own hemisphere -> [B, C, N, V].
    train_inputs = train_loader.dataset.tensors[0].numpy()
    train_labels = train_loader.dataset.tensors[1].numpy()

    # Train vertex-wise mean: "group mean" a collapsed model would output.
    group_mean = group_mean_maps(train_inputs, train_labels)

    # Medial wall (no cortex; 0 in every training row of that hemisphere) is left out of the
    # loss and all metrics.
    cortex = cortex_mask(train_inputs, train_labels)
    cortex_t = torch.from_numpy(cortex).to(device)
    for h, name in enumerate(('L', 'R')):
        print(f'Cortex mask {name}: {cortex[h].sum()} of {cortex[h].size} positions '
              f'({1 - cortex[h].mean():.2%} medial wall excluded from loss and metrics)')

    val_inputs = val_loader.dataset.tensors[0].numpy()
    # the val loader is not shuffled, so these also line up with the val predictions
    val_hemi = hemisphere_index(val_loader.dataset.tensors[1].numpy())
    val_cortex, val_group_mean = cortex[val_hemi], group_mean[val_hemi]
    baseline_val_mae = masked_mae(val_inputs, val_group_mean, val_cortex)
    print(f'Baseline val MAE (predict train group mean for everyone): {baseline_val_mae:.6f}')
    print('A model is only learning individual structure if it beats this.')

    run.config['baseline_val_mae'] = float(baseline_val_mae)
    run.config['cortex_fraction'] = float(cortex.mean())
    run.config['n_train'] = len(train_loader.dataset)
    run.config['n_val'] = len(val_loader.dataset)
    run.config['n_test'] = len(test_loader.dataset)


    ##############################
    ######      LOGGING     ######
    ##############################

    # creating folders for logging. 
        
    if not os.path.exists(folder_to_save_model):
        os.mkdir(folder_to_save_model)
        print('Creating folder: {}'.format(folder_to_save_model))

    date = datetime.today().strftime('%Y-%m-%d-%H:%M:%S')

    # folder time
    folder_to_save_model = os.path.join(folder_to_save_model,date)

    folder_to_save_model = f"{folder_to_save_model}-epoch_{epochs}-LR_{LR}-dims_{dim}-optim_{config['optimisation']['optimiser']}"

    # parallel sweep trials can start in the same second: keep their checkpoints apart
    if sweep:
        folder_to_save_model = f"{folder_to_save_model}-run_{run.id}"

    if not os.path.exists(folder_to_save_model):
        os.mkdir(folder_to_save_model)
        print('Creating folder: {}'.format(folder_to_save_model))

    ##############################
    #######     MODEL      #######
    ##############################

    print('')
    print('#'*30)
    print('Init model')
    print('#'*30)
    print('')

    if config['transformer']['model'] == 'SiT':

        model = SiT(dim=config['transformer']['dim'],
                        depth=config['transformer']['depth'],
                        dec_depth=config['transformer']['dec_depth'],
                        heads=config['transformer']['heads'],
                        mlp_dim=config['transformer']['mlp_dim'],
                        latent_dim=config['transformer']['latent_dim'],
                        pool=config['transformer']['pool'], 
                        num_patches=num_patches,
                        num_channels=config['transformer']['num_channels'],
                        num_vertices=num_vertices,
                        dim_head=config['transformer']['dim_head'],
                        dropout=config['transformer']['dropout'],
                        emb_dropout=config['transformer']['emb_dropout'],
                        bottleneck=config['transformer'].get('bottleneck', 'cls'),
                        bottleneck_k=config['transformer'].get('bottleneck_k', 8))
    
    if config['transformer']['model'] == 'mlp':
    
        model = MLP(latent_dim=config['transformer']['latent_dim'],
                    num_patches=num_patches,
                    num_channels=config['transformer']['num_channels'],
                    num_vertices=num_vertices)

    if config['transformer']['model'] == 'Samuel_SiT':

        model = Samuel_AE(dim=config['transformer']['dim'],
                      depth=config['transformer']['depth'],
                      heads=config['transformer']['heads'],
                      num_patches=num_patches,
                      num_vertices=num_vertices,
                      dim_head=config['transformer']['dim_head'],
                      dropout=config['transformer']['dropout'],
                      emb_dropout=config['transformer']['emb_dropout'])

    if config['transformer']['model'] == 'Lucas_SiT':
    
        model = LuSiT(dim=config['transformer']['dim'],
                    depth=config['transformer']['depth'],
                    heads=config['transformer']['heads'],
                    num_patches=num_patches,
                    num_vertices=num_vertices,
                    dim_head=config['transformer']['dim_head'],
                    dropout=config['transformer']['dropout'],
                    emb_dropout=config['transformer']['emb_dropout'],
                    bottleneck_k=config['transformer']['bottleneck_k'],
                    decoder=config['transformer'].get('decoder', 'dense'),
                    dec_depth=config['transformer'].get('dec_depth', 4))
        
    

    if config['training']['init_weights']=='recon':
        print('Loading weights from self-supervision training SiT')
        # this pipeline saves a plain state_dict; older checkpoints wrapped it in 'model_state_dict'
        state = torch.load(os.path.join(config['training']['weights_source'],'best_model.pth'), map_location='cpu')
        if 'model_state_dict' in state:
            state = state['model_state_dict']
        model.load_state_dict(state, strict=True)
    else:
        print('Training from scratch')

        
    model.to(device)

    
    if config['optimisation']['optimiser']=='Adam':
        print('using Adam optimiser')
        optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=config['Adam']['weight_decay'])
    elif config['optimisation']['optimiser']=='SGD':
        print('using SGD optimiser')
        optimizer = optim.SGD(model.parameters(), lr=LR, 
                                                weight_decay=config['SGD']['weight_decay'],
                                                momentum=config['SGD']['momentum'],
                                                nesterov=config['SGD']['nesterov'])
    elif config['optimisation']['optimiser']=='AdamW':
        print('using AdamW optimiser')
        optimizer = optim.AdamW(model.parameters(),
                                lr=LR,
                                weight_decay=config['AdamW']['weight_decay'],
                                fused=config['AdamW']['fused'],)
    else:
        raise ValueError(f"optimiser '{config['optimisation']['optimiser']}' not implemented")



    if loss == 'mse':
        criterion = nn.MSELoss(reduction='mean')
    elif loss == 'l1':
        criterion = nn.L1Loss(reduction='mean')
    else:
        raise ValueError(f"loss '{loss}' not implemented (use mse or l1)")



    ###############################
    #####     PRETRAINING     #####
    ###############################

    # gradient clipping (max global L2 norm); null/0 in config disables it
    grad_clip = config['training'].get('grad_clip', None)

    # LR schedule, stepped once per optimiser step (batch), not per epoch
    sched_cfg = config.get('scheduler', {}) or {}
    sched_name = sched_cfg.get('name', 'none')
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch

    if sched_name == 'warmup_cosine':
        warmup_steps = int(sched_cfg.get('warmup_epochs', 0) * steps_per_epoch)
        min_lr_ratio = float(sched_cfg.get('min_lr', 0.0)) / LR

        def lr_lambda(step):
            # linear warmup 0 -> LR, then cosine decay LR -> min_lr
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            progress = min(progress, 1.0)
            return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + np.cos(np.pi * progress))

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        print(f'Using warmup + cosine schedule: {warmup_steps} warmup steps, '
              f'{total_steps} total steps, min LR {sched_cfg.get("min_lr", 0.0)}')
    elif sched_name == 'none':
        scheduler = None
        print('No LR scheduler (constant LR)')
    else:
        raise ValueError(f"scheduler '{sched_name}' not implemented (use warmup_cosine or none)")

    print(f'Gradient clipping: {grad_clip if grad_clip else "off"}')


    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    run.config['n_params'] = n_params
    print('Number of parameters: {:,}'.format(n_params))
    print('')

    print(f'Using {criterion} criterion')

    ##############################
    ######     TRAINING     ######
    ##############################

    print('')
    print('#'*30)
    print('Starting training')
    print('#'*30)
    print('')

    best_mae = float('inf')
    best_epoch = None
    best_corr = -1
    best_corr_ind = None

    for epoch in range(epochs):

        # ---------------- TRAINING ----------------
        model.train()

        targets_ = []
        preds_ = []
        labels_ = []
        train_loss_sum = 0.0
        grad_norm_sum = 0.0

        for i, data in enumerate(train_loader):
            inputs, labels, _ = data[0].to(device).float(), data[1].to(device).float(), data[2].to(device).float()

            optimizer.zero_grad(set_to_none=True)

            outputs = model(inputs)
            batch_cortex = cortex_t[hemisphere_index(labels)]   # [B, C, N, V]
            loss_value = criterion(outputs[batch_cortex], inputs[batch_cortex])

            loss_value.backward()

            if grad_clip:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))  # just measures
            grad_norm_sum += grad_norm.item()

            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            train_loss_sum += loss_value.item()

            targets_.append(inputs.cpu().numpy())
            preds_.append(outputs.cpu().detach().numpy())
            labels_.append(labels.cpu().numpy())


        # rows are shuffled every epoch, so look up their hemispheres in the order they were seen
        train_hemi = hemisphere_index(np.concatenate(labels_))
        row_cortex = cortex[train_hemi]

        train_loss = train_loss_sum / (i + 1)
        train_mae = masked_mae(np.concatenate(targets_), np.concatenate(preds_), row_cortex)

        train_corr = np.nanmean(calculate_correlation(targets_, preds_, row_cortex))
        train_corr_ind = individual_correlation(targets_, preds_, group_mean[train_hemi], row_cortex)

        run.log(
            {
                'epochs_completed' : epoch + 1,
                'train_loss': float(train_loss),
                'train_mae': float(train_mae),
                'train_corr': float(train_corr),
                'grad_norm': float(grad_norm_sum / (i + 1)),
                'lr': float(optimizer.param_groups[0]['lr']),
            }
        )

        # ---------------- VALIDATION ----------------
        if (epoch + 1) % val_epoch == 0 or epoch == epochs - 1:

            model.eval()


            val_targets_ = []
            val_preds_ = []
            val_loss_sum = 0.0

            with torch.no_grad():

                for i, data in enumerate(val_loader):

                    inputs, labels, _ = data[0].to(device).float(), data[1].to(device).float(), data[2].to(device).float()

                    outputs = model(inputs)
                    batch_cortex = cortex_t[hemisphere_index(labels)]
                    val_loss = criterion(outputs[batch_cortex], inputs[batch_cortex])



                    val_loss_sum += val_loss.item()

                    val_targets_.append(inputs.cpu().numpy())
                    val_preds_.append(outputs.cpu().detach().numpy())

            val_loss = val_loss_sum / (i + 1)
            val_mae = masked_mae(np.concatenate(val_targets_), np.concatenate(val_preds_), val_cortex)


            ## mean of subject-level correlations
            val_corr = np.nanmean(calculate_correlation(val_targets_, val_preds_, val_cortex))
            val_corr_ind = individual_correlation(val_targets_, val_preds_, val_group_mean, val_cortex)

            print(
                f'Epoch {epoch + 1}/{epochs} | '
                f'Train loss: {train_loss:.6f} | '
                f'Train MAE: {train_mae:.6f} | '
                f'Train corr: {train_corr:.6f} | '
                f'Train indiv corr: {train_corr_ind:.6f} | '
                f'Val loss: {val_loss:.6f} | '
                f'Val MAE: {val_mae:.6f} (baseline {baseline_val_mae:.6f}) | '
                f'Val corr: {val_corr:.6f} | '
                f'Val indiv corr: {val_corr_ind:.6f}'
            )

            run.log(
                {
                    'val_loss': float(val_loss),
                    'val_mae': float(val_mae),
                    'val_corr': float(val_corr)
                }
            )

            # Save the best model
            if val_corr > best_corr:
                best_mae = val_mae
                best_corr = val_corr
                best_epoch = epoch + 1
                best_corr_ind = val_corr_ind

                torch.save(
                    model.state_dict(),
                    os.path.join(folder_to_save_model, 'best_model.pth')
                )

    run.log({
        'best_epoch': best_epoch + 1,
        'best_mae': best_mae,
        'best_corr': best_corr,
    })

    if best_epoch is None:
        raise RuntimeError("No valid best model was selected.")

    print(
        f'Best model: epoch {best_epoch}, '
        f'validation MAE {best_mae:.6f}, '
        f'validation Corr {best_corr:.6f}'
    )


    config['logging']['folder_model_saved'] = folder_to_save_model
    config['results'] = {}
    config['results']['best_mae'] = float(best_mae)
    config['results']['best_corr'] = float(best_corr)
    config['results']['best_epoch'] = best_epoch
    config['results']['baseline_val_mae'] = float(baseline_val_mae)
    config['results']['training_finished'] = True

    with open(os.path.join(folder_to_save_model,'hparams.yml'), 'w') as yaml_file:
        yaml.dump(config, yaml_file)

    # This file intentionally represents the last epoch, not the best.
    torch.save(
        model.state_dict(),
        os.path.join(folder_to_save_model, 'model_final.pth')
    )

    # Sweep trials stop here: hyperparameters are chosen on validation only. Run the
    # full pipeline (run_recon_pipeline.sh) on the winning config to get test results.
    if sweep:
        print(f'Sweep mode: skipping testing. Checkpoints in {folder_to_save_model}')
        run.finish()
        return

    ##############################
    ####  TEST PREPROCESSING  ####
    ##############################

    bulk_data_folder = f"{folder_to_save}/bulk_data"
    if not os.path.exists(bulk_data_folder):
        os.mkdir(bulk_data_folder)
        print('Creating folder: {}'.format(bulk_data_folder))

    resample_paradigm = config['testing']['export_mode']

    ##############################
    ######     TESTING      ######
    ##############################

    print('')
    print('#'*30)
    print('Starting testing')
    print('#'*30)
    print('')

    del model
    torch.cuda.empty_cache()

    if config['transformer']['model'] == 'SiT':
        test_model = SiT(dim=config['transformer']['dim'],
            depth=config['transformer']['depth'],
            dec_depth=config['transformer']['dec_depth'],
            heads=config['transformer']['heads'],
            mlp_dim=config['transformer']['mlp_dim'],
            latent_dim=config['transformer']['latent_dim'],
            pool=config['transformer']['pool'], 
            num_patches=num_patches,
            num_channels=config['transformer']['num_channels'],
            num_vertices=num_vertices,
            dim_head=config['transformer']['dim_head'],
            dropout=config['transformer']['dropout'],
            emb_dropout=config['transformer']['emb_dropout'],
                        bottleneck=config['transformer'].get('bottleneck', 'cls'),
                        bottleneck_k=config['transformer'].get('bottleneck_k', 8))

    if config['transformer']['model'] == 'mlp':
        
        test_model = MLP(latent_dim=config['transformer']['latent_dim'],
                    num_patches=num_patches,
                    num_channels=config['transformer']['num_channels'],
                    num_vertices=num_vertices)

    if config['transformer']['model'] == 'Samuel_SiT':

        test_model = Samuel_AE(dim=config['transformer']['dim'],
                    depth=config['transformer']['depth'],
                    heads=config['transformer']['heads'],
                    num_patches=num_patches,
                    num_vertices=num_vertices,
                    dim_head=config['transformer']['dim_head'],
                    dropout=config['transformer']['dropout'],
                    emb_dropout=config['transformer']['emb_dropout'])

    if config['transformer']['model'] == 'Lucas_SiT':
        
        test_model = LuSiT(dim=config['transformer']['dim'],
                    depth=config['transformer']['depth'],
                    heads=config['transformer']['heads'],
                    num_patches=num_patches,
                    num_vertices=num_vertices,
                    dim_head=config['transformer']['dim_head'],
                    dropout=config['transformer']['dropout'],
                    emb_dropout=config['transformer']['emb_dropout'],
                    bottleneck_k=config['transformer']['bottleneck_k'],
                    decoder=config['transformer'].get('decoder', 'dense'),
                    dec_depth=config['transformer'].get('dec_depth', 4))


    print('**** loading checkpoint ****')
    test_model.load_state_dict(torch.load(os.path.join(folder_to_save_model,'best_model.pth'), map_location=device))

    test_model.to(device)

    test_model.eval()

    with torch.no_grad():

        test_targets_ = []
        test_preds_ = []
        test_subjects_ = []
        test_labels_ = []

        for data in test_loader:

            inputs, labels, subjects = data[0].to(device).float(), data[1].to(device).float(), data[2].to(device).int()

            outputs = test_model(inputs)

            test_targets_.append(inputs.cpu().numpy())
            test_preds_.append(outputs.cpu().detach().numpy())
            test_subjects_.append(subjects.cpu().numpy())
            test_labels_.append(labels.cpu().numpy())

    ##############################
    ###  TEST POSTPROCESSING   ###
    ##############################

    t = np.concatenate(test_targets_)
    p = np.concatenate(test_preds_)
    # the medial wall is not trained (masked from the loss), so its output is arbitrary:
    # set it to 0 like the targets, so saved files and brain-space maps show no cortex there
    s = np.concatenate(test_subjects_)
    l = np.concatenate(test_labels_)
    test_hemi = hemisphere_index(l)
    test_cortex, test_group_mean = cortex[test_hemi], group_mean[test_hemi]
    p = np.where(test_cortex, p, 0).astype(p.dtype)

    np.save(f"{bulk_data_folder}/targets_data.npy", t)
    np.save(f"{bulk_data_folder}/predicted_data.npy", p)
    np.save(f"{bulk_data_folder}/subjects_data.npy", s)
    np.save(f"{bulk_data_folder}/cortex_labels_data.npy", l)

    test_mae = masked_mae(t, p, test_cortex)


    test_corr = calculate_correlation(test_targets_, test_preds_, test_cortex)

    test_corr_ind = calculate_correlation([t - test_group_mean], [p - test_group_mean], test_cortex)


    # test_corr / test_corr_ind are per-subject arrays; report their means
    print('| TESTING RESULTS | MAE - {:.4f} | Corr - {:.4f} | Indiv corr - {:.4f}'.format(
        test_mae, np.nanmean(test_corr), np.nanmean(test_corr_ind)))

    config['results']['test_accuracy'] = float(test_mae)
    config['results']['test_correlation'] = float(np.nanmean(test_corr))
    config['results']['test_individual_correlation'] = float(np.nanmean(test_corr_ind))
    
    with open(os.path.join(folder_to_save_model,'hparams.yml'), 'w') as yaml_file:
        yaml.dump(config, yaml_file)



    run.log({
        'test_mae': float(test_mae),
        'test_corr_mean': float(np.nanmean(test_corr)),
        'test_corr_median': float(np.nanmedian(test_corr)),
        'test_corr_min': float(np.nanmin(test_corr)),
        'test_corr_max': float(np.nanmax(test_corr)),
    })

    df = pd.DataFrame({'subject': np.arange(len(test_corr)), 'corr': test_corr})
    df.to_csv(f'{bulk_data_folder}/subject_correlations.csv', index=False)

    # once we have the correlations dataframe, sort by correlation so we can identify highest/lowest/median
    df_sorted = df.sort_values('corr')



    ## create new folders for better organization
    specific_recons = f"{folder_to_save}/recons_snapshot"
    if not os.path.exists(specific_recons):
        os.mkdir(specific_recons)
        print('Creating folder: {}'.format(specific_recons))
    

    # metadata list of tuples, stores the indicator (for naming purposes) and the associated index
    metadata = [("high", -1), ("median", int(len(df)/2)), ("low", 0)]
    for name, i in metadata:

        idx = int(df_sorted.iloc[i].subject)
        corr_value = float(df_sorted.iloc[i]['corr'])
        print(f"{name} correlation {corr_value}, found at id {idx}")
    
        target_brain_data = t[idx]
        recon_brain_data = p[idx]

        subject = s[idx][0]
        label = l[idx][0]
        print(subject)

        crtx = "R" if label else "L"
        print(f"cortex {crtx}")

        run.log({f'{name}_subject': int(subject),
                 f'{name}_cortex_label': crtx,
                 f'{name}_corr': corr_value})

        np.save(f"{specific_recons}/{name}_target_subj-{subject}-{crtx}-.npy", target_brain_data)
        np.save(f"{specific_recons}/{name}_recon_subj-{subject}-{crtx}-.npy", recon_brain_data)


        brain_modifier = f"{name}_corr-{subject}-{crtx}"
        print(f"saving {brain_modifier}...")

        row_cortex = test_cortex[idx]
        display_single_scatter(target_brain_data[row_cortex][None], recon_brain_data[row_cortex][None],
                               f"{specific_recons}/{brain_modifier}")
        
        if resample_paradigm == "lucas":
            save_reconstruction_lucas(folder_to_save, recon_brain_data, target_brain_data, config, brain_modifier, crtx)
        

    ## w&b run stuff
    run.finish()

if __name__ == '__main__':


    parser = argparse.ArgumentParser(description='E2E reconstruction pipeline')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='folder to write the .shape.gii files into (required unless --sweep)')


    parser.add_argument('--config', type=str, default='../config/hparams_recon.yml',
                        help='path where the configs are stored')

    parser.add_argument('--sweep', action='store_true',
                        help='W&B sweep trial: apply the sweep\'s hyperparameters on top of --config, '
                             'train + validate only (no testing or reconstruction export)')


    args = parser.parse_args()
    out_dir = args.out_dir
    config_file = args.config

    if out_dir is None and not args.sweep:
        parser.error('--out_dir is required unless --sweep is given')

    with open(config_file) as f:
        config = yaml.safe_load(f)


    # Under `wandb agent`, the sweep's entity/project and hyperparameters take precedence.
    # In sweep mode, init WITHOUT our own config, so run.config holds only the sweep's
    # choices. Passing hparam_summary() here would mix its flat keys in, and one of them
    # ('scheduler': 'warmup_cosine') has the same name as a YAML section, so it would be
    # read as an override and replace config['scheduler'] with a string.
    run_record = wandb.init(
        entity="PersonomicsLab",
        project="new_project_1",
        config=None if args.sweep else hparam_summary(config),
    )

    if args.sweep:
        sweep_params = dict(run_record.config)
        changed = apply_sweep_overrides(config, sweep_params)
        print('Sweep overrides: ' + (', '.join(changed) if changed else 'none'))
        # show the values actually used in the W&B table (base yml + sweep); skip summary
        # keys that clash with a swept section name, so the sweep's own values stay visible
        summary = {k: v for k, v in hparam_summary(config).items() if k not in sweep_params}
        run_record.config.update(summary, allow_val_change=True)
        if out_dir is None:
            out_dir = os.path.join(config['logging']['folder_to_save_recons'], 'sweeps', run_record.id)

    # create the output folder up front, so a bad path fails before training rather than after
    os.makedirs(out_dir, exist_ok=True)

    # One record per run goes to experiment_log.csv, including failed/killed runs.

    try:
        run(config, out_dir, run_record, sweep=args.sweep)
    except BaseException as e:
        print(f'{type(e).__name__}: {e}')
        raise