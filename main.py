import torch
import numpy as np
import argparse
from Model.Trainer import Trainer

# Default model configuration
model_config = {
    'dataset_name': 'wbc',
    'data_dim': 30,
    'epochs': 200,
    'learning_rate': 0.05,
    'sche_gamma': 0.98,
    'mask_num': 15,
    'lambda': 5,
    'device': 'cuda:0',
    'data_dir': 'Data/',
    'runs': 1,
    'batch_size': 512, 
    'en_nlayers': 3,
    'de_nlayers': 3,
    'hidden_dim': 256,
    'z_dim': 128,
    'mask_nlayers': 3,
    'random_seed': 42,
    'num_workers': 0
}

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='MCM Model Training and Evaluation')
    
    # Existing parameters
    parser.add_argument('--dataset_name', type=str, default=model_config['dataset_name'], help='Dataset name')
    parser.add_argument('--data_dim', type=int, default=model_config['data_dim'], help='Data dimension')
    parser.add_argument('--epochs', type=int, default=model_config['epochs'], help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=model_config['learning_rate'], help='Learning rate')
    parser.add_argument('--sche_gamma', type=float, default=model_config['sche_gamma'], help='Scheduler gamma')
    parser.add_argument('--mask_num', type=int, default=model_config['mask_num'], help='Number of masks')
    parser.add_argument('--lambda', type=float, default=model_config['lambda'], help='Lambda parameter')
    parser.add_argument('--device', type=str, default=model_config['device'], help='Device to use')
    parser.add_argument('--data_dir', type=str, default=model_config['data_dir'], help='Data directory')
    parser.add_argument('--runs', type=int, default=model_config['runs'], help='Number of runs')
    parser.add_argument('--batch_size', type=int, default=model_config['batch_size'], help='Batch size')
    parser.add_argument('--en_nlayers', type=int, default=model_config['en_nlayers'], help='Encoder layers')
    parser.add_argument('--de_nlayers', type=int, default=model_config['de_nlayers'], help='Decoder layers')
    parser.add_argument('--hidden_dim', type=int, default=model_config['hidden_dim'], help='Hidden dimension')
    parser.add_argument('--z_dim', type=int, default=model_config['z_dim'], help='Z dimension')
    parser.add_argument('--mask_nlayers', type=int, default=model_config['mask_nlayers'], help='Mask layers')
    parser.add_argument('--random_seed', type=int, default=model_config['random_seed'], help='Random seed')
    parser.add_argument('--num_workers', type=int, default=model_config['num_workers'], help='Number of workers')
    
    # New parameters for robust evaluation
    parser.add_argument('--robust_eval', action='store_true', help='Enable robust calibration evaluation')
    parser.add_argument('--risk_target', type=float, default=0.02, help='Risk target')
    parser.add_argument('--window_size', type=int, default=1024, help='Window size for drift detection')
    parser.add_argument('--drift_guard', action='store_true', help='Enable drift guard')
    parser.add_argument('--timeout_s', type=int, default=3600, help='Timeout in seconds')
    parser.add_argument('--max_mem_mb', type=int, default=4096, help='Max memory in MB')
    
    args = parser.parse_args()
    
    # Update model_config with command-line arguments
    model_config.update(vars(args))
    
    # Set random seeds for reproducibility
    torch.manual_seed(model_config['random_seed'])
    torch.cuda.manual_seed(model_config['random_seed'])
    np.random.seed(model_config['random_seed'])
    
    if model_config['num_workers'] > 0:
        torch.multiprocessing.set_start_method('spawn')
    
    result = []
    runs = model_config['runs']
    mse_rauc, mse_ap, mse_f1 = np.zeros(runs), np.zeros(runs), np.zeros(runs)
    
    for i in range(runs):
        trainer = Trainer(run=i, model_config=model_config)
        trainer.training(model_config['epochs'])
        trainer.evaluate(mse_rauc, mse_ap, mse_f1)
        
        # Run robust calibration evaluation if enabled
        if model_config['robust_eval']:
            trainer.robust_calib_evaluate()
    
    mean_mse_auc , mean_mse_pr , mean_mse_f1 = np.mean(mse_rauc), np.mean(mse_ap), np.mean(mse_f1)

    print('##########################################################################')
    print("mse: average AUC-ROC: %.4f  average AUC-PR: %.4f" % (mean_mse_auc, mean_mse_pr))
    print("mse: average f1: %.4f" % (mean_mse_f1))
    
    results_name = './results/' + model_config['dataset_name'] + '.txt'

    with open(results_name,'a') as file:
        file.write("epochs: %d lr: %.4f gamma: %.2f masks: %d lambda: %.1f " % (model_config['epochs'], model_config['learning_rate'], model_config['sche_gamma'], model_config['mask_num'], model_config['lambda']))
        file.write('\n')
        file.write("de_layer: %d  hidden_dim: %d z_dim: %d mask_layer: %d" % (model_config['de_nlayers'], model_config['hidden_dim'], model_config['z_dim'], model_config['mask_nlayers']))
        file.write('\n')
        file.write("mse: average AUC-ROC: %.4f  average AUC-PR: %.4f average f1: %.4f" % (mean_mse_auc, mean_mse_pr, mean_mse_f1))
        file.write('\n')