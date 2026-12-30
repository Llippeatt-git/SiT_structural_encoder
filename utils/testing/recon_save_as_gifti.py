import pandas as pd
import nibabel as nib
import numpy as np
import yaml
import os
import sys
import torch
from datetime import datetime
import argparse
import time

# make imports work from any working directory
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from models.sit_recon_encoder import SiT
from models.mlp_recon_autoencoder import MLPAutoencoder as MLP
from models.samuel_autoencoder import SurfaceImageTransformer_ICArecon as Samuel_AE
from models.lucas_autoencoder import SurfaceImageTransformer_ICArecon as LuSiT
from utils import get_dataloaders, calculate_correlation, cortex_mask, masked_mae, save_reconstruction_lucas, display_single_scatter
from experiment_log import log_experiment, hparam_summary, raise_on_sigterm, status_from_exception


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



'''
Given a trained model, and the associated dataset it was trained on, we run the model on the test set to obtain the
target/reconstruction pairs. 
We take the pairs that have the highest, lowest, and median correlations, then we save them as giftis to be
inflated back into ico6, then brain

Test rows can be left or right hemispheres. The high / median / low rows are picked over all
of them together, and each file is named after its hemisphere (.L.shape.gii / .R.shape.gii),
which is what reinflate_recon.sh uses to choose the matching spheres.
'''


def build_model(config):
    '''Same models and arguments as tools/recon_pipeline.py.'''
    tf = config['transformer']
    sub_ico = config['sub_ico_{}'.format(config['mesh_resolution']['ico_down_res'])]
    size = dict(num_patches=sub_ico['num_patches'], num_vertices=sub_ico['num_vertices'])

    if tf['model'] == 'mlp':
        return MLP(latent_dim=tf['latent_dim'], num_channels=tf['num_channels'], **size)

    common = dict(dim=tf['dim'], depth=tf['depth'], heads=tf['heads'], dim_head=tf['dim_head'],
                  dropout=tf['dropout'], emb_dropout=tf['emb_dropout'], **size)

    if tf['model'] == 'SiT':
        return SiT(dec_depth=tf['dec_depth'],
                   mlp_dim=tf['mlp_dim'],
                   latent_dim=tf['latent_dim'],
                   pool=tf['pool'],
                   num_channels=tf['num_channels'],
                   bottleneck=tf.get('bottleneck', 'cls'),
                   bottleneck_k=tf.get('bottleneck_k', 8),
                   **common)
    if tf['model'] == 'Samuel_SiT':
        return Samuel_AE(**common)
    if tf['model'] == 'Lucas_SiT':
        return LuSiT(bottleneck_k=tf['bottleneck_k'],
                     decoder=tf.get('decoder', 'dense'),
                     dec_depth=tf.get('dec_depth', 4),
                     **common)
    raise ValueError(f"unknown model '{tf['model']}'")


def find_hemisphere(target, subject, cortex, data_path, config, min_corr=0.1):
    '''
    'L' or 'R': which hemisphere of `subject` the test row `target` [C, N, V] came from.

    The saved arrays do not record this, so the row is compared with the subject's own
    <data_path>/resampled_icos/<id>/<id>_ico6.{L,R}.shape.gii, which the arrays are cut from.
    It correlates positively with (L - R) if it is the left one and negatively if it is the
    right one, whatever the row order and with or without demeaning. Raises instead of
    guessing if the answer is not clear.
    '''
    ico_res = config['mesh_resolution']['ico_res']
    ico_down_res = config['mesh_resolution']['ico_down_res']
    triangles = pd.read_csv(f'{REPO_ROOT}/patch_extraction/triangle_indices_ico_{ico_res}_sub_ico_{ico_down_res}.csv')
    indices = np.stack([triangles[str(j)].to_numpy() for j in range(target.shape[1])])   # [N, V]

    mask = cortex[0]
    source = {}
    for hemi in ('L', 'R'):
        path = f"{data_path}/resampled_icos/{subject}/{subject}_ico{ico_res}.{hemi}.shape.gii"
        x = np.asarray(nib.load(path).agg_data(), dtype=np.float64)[indices][mask]
        source[hemi] = (x - x.mean()) / x.std()

    r = np.corrcoef(target[0][mask], source['L'] - source['R'])[0, 1]
    if not abs(r) >= min_corr:
        raise ValueError(f"cannot tell which hemisphere the test row of subject {subject} is "
                         f"(r = {r:.3f} with L - R); check that {data_path}/resampled_icos holds "
                         f"the files the test data was made from")
    hemi = 'L' if r > 0 else 'R'
    print(f"subject {subject}: hemisphere {hemi} (r = {r:.3f} with L - R)")
    return hemi


def main(model_path, folder_to_save, config, run_record=None):
    if run_record is None:
        run_record = {}
    metrics = run_record.setdefault('metrics', {})
    data_path = config['data']['path_to_workdir']
    config['training'].setdefault('num_workers', 0)   # missing in older hparams.yml files

    bulk_data_folder = f"{folder_to_save}/bulk_data"
    if not os.path.exists(bulk_data_folder):
        os.mkdir(bulk_data_folder)
        print('Creating folder: {}'.format(bulk_data_folder))

    train_loader, _, test_loader = get_dataloaders(data_path, config)
    # train vertex-wise mean, for the individual-differences correlation
    group_mean = train_loader.dataset.tensors[0].mean(dim=0, keepdim=True).numpy()
    # same cortex mask as training: the medial wall is left out of every metric
    cortex = cortex_mask(train_loader.dataset.tensors[0].numpy())

    test_model = build_model(config)
    test_model.load_state_dict(torch.load(os.path.join(model_path,'best_model.pth'), map_location=device))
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
        p = np.where(cortex, p, 0).astype(p.dtype)
        s = np.concatenate(test_subjects_)
        l = np.concatenate(test_labels_)

        np.save(f"{bulk_data_folder}/targets_data.npy", t)
        np.save(f"{bulk_data_folder}/predicted_data.npy", p)
        np.save(f"{bulk_data_folder}/subjects_data.npy", s)
        np.save(f"{bulk_data_folder}/cortex_labels_data.npy", l)

        test_mae = masked_mae(t, p, cortex)
        print('| TESTING RESULTS | MAE - {:.4f}'.format( test_mae ))
        
        test_corr = calculate_correlation(test_targets_, test_preds_, cortex)

        test_corr_ind = calculate_correlation([x - group_mean for x in test_targets_],
                                              [x - group_mean for x in test_preds_], cortex)

        metrics['n_test'] = int(len(test_corr))
        metrics['test_mae'] = float(test_mae)
        metrics['test_corr_mean'] = float(np.nanmean(test_corr))
        metrics['test_corr_median'] = float(np.nanmedian(test_corr))
        metrics['test_corr_min'] = float(np.nanmin(test_corr))
        metrics['test_corr_max'] = float(np.nanmax(test_corr))
        metrics['test_corr_individual'] = float(np.nanmean(test_corr_ind))

        df = pd.DataFrame({'subject': np.arange(len(test_corr)), 'corr': test_corr})
        df.to_csv(f'{bulk_data_folder}/subject_correlations.csv', index=False)

        # once we have the correlations dataframe, sort by correlation so we can identify highest/lowest/median
        df_sorted = df.sort_values('corr')



        ## create new folders for better organization
        specific_recons = f"{folder_to_save}/recons_snapshot"
        if not os.path.exists(specific_recons):
            os.mkdir(specific_recons)
            print('Creating folder: {}'.format(specific_recons))
        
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

        np.save(f"{specific_recons}/{name}_target_subj-{subject}-{crtx}-.npy", target_brain_data)
        np.save(f"{specific_recons}/{name}_recon_subj-{subject}-{crtx}-.npy", recon_brain_data)


        brain_modifier = f"{name}_corr-{subject}-{crtx}"
        print(f"saving {brain_modifier}...")

        display_single_scatter(target_brain_data[cortex][None], recon_brain_data[cortex][None],
                               f"{specific_recons}/{brain_modifier}")
        
        save_reconstruction_lucas(folder_to_save, recon_brain_data, target_brain_data, config, brain_modifier, crtx)

        

        
        

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Save reconstructions as GIFTI')
    parser.add_argument('--out_dir', type=str, required=True,
                        help='folder to write the .shape.gii files into')
    
    parser.add_argument('--model_dir', type=str, required=True,
                        help='folder to pull configs and data from')
    args = parser.parse_args()
    out_dir = args.out_dir
    model_path = args.model_dir

    if not os.path.exists(out_dir):
        os.mkdir(out_dir)
        print('Creating folder: {}'.format(out_dir))

    config_path = model_path + "/hparams.yml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # One record per run goes to experiment_log.csv, including failed/killed runs.
    run_record = {
        'run_type': 'test_export',
        'status': 'running',
        'hparams': hparam_summary(config),
        'metrics': {},
        'model_dir': os.path.abspath(model_path),
        'out_dir': os.path.abspath(out_dir),
    }
    raise_on_sigterm()
    start = time.time()
    try:
        main(model_path, out_dir, config, run_record)
        run_record['status'] = 'completed'
    except BaseException as e:
        run_record['status'] = status_from_exception(e)
        run_record['error'] = f'{type(e).__name__}: {e}'
        raise
    finally:
        run_record['duration_s'] = round(time.time() - start, 1)
        log_experiment(run_record, config.get('logging', {}).get('experiment_log'))
