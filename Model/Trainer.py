import torch
import torch.optim as optim
import numpy as np
import pandas as pd
import json
import os
import time
import psutil
from sklearn.cluster import KMeans
from river.drift import ADWIN
from DataSet.DataLoader import get_dataloader
from Model.Model import MCM
from Model.Loss import LossFunction
from Model.Score import ScoreFunction
from utils import aucPerformance, get_logger, F1Performance

class Trainer(object):
    def __init__(self, run: int, model_config: dict):
        self.run = run
        self.model_config = model_config  # Store model_config as instance variable
        self.sche_gamma = model_config['sche_gamma']
        self.device = model_config['device']
        self.learning_rate = model_config['learning_rate']
        self.model = MCM(model_config).to(self.device)
        self.loss_fuc = LossFunction(model_config).to(self.device)
        self.score_func = ScoreFunction(model_config).to(self.device)
        self.train_loader, self.test_loader = get_dataloader(model_config)

    def training(self, epochs):
        train_logger = get_logger('train_log.log')
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.sche_gamma)
        self.model.train()
        print("Training Start.")
        min_loss = 100
        for epoch in range(epochs):
            for step, (x_input, y_label) in enumerate(self.train_loader):
                x_input = x_input.to(self.device)
                x_pred, z, masks = self.model(x_input)
                loss, mse, divloss = self.loss_fuc(x_input, x_pred, masks)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()
            info = 'Epoch:[{}]\t loss={:.4f}\t mse={:.4f}\t divloss={:.4f}\t'
            train_logger.info(info.format(epoch,loss.cpu(),mse.cpu(),divloss.cpu()))
            if loss < min_loss:
                torch.save(self.model, 'model.pth')
                min_loss = loss
        print("Training complete.")
        train_logger.handlers.clear()

    def evaluate(self, mse_rauc, mse_ap, mse_f1):
        model = torch.load('model.pth')
        model.eval()
        mse_score, test_label = [], []
        for step, (x_input, y_label) in enumerate(self.test_loader):
            x_input = x_input.to(self.device)
            x_pred, z, masks = self.model(x_input)
            mse_batch = self.score_func(x_input, x_pred)
            mse_batch = mse_batch.data.cpu()
            mse_score.append(mse_batch)
            test_label.append(y_label)
        mse_score = torch.cat(mse_score, axis=0).numpy()
        test_label = torch.cat(test_label, axis=0).numpy()
        mse_rauc[self.run], mse_ap[self.run] = aucPerformance(mse_score, test_label)
        mse_f1[self.run] = F1Performance(mse_score, test_label)

    def robust_calib_evaluate(self):
        # Load the trained model
        model = torch.load('model.pth')
        model.eval()
        
        # Get the configuration parameters
        risk_target = self.model_config.get('risk_target', 0.02)
        window_size = self.model_config.get('window_size', 1024)
        drift_guard = self.model_config.get('drift_guard', False)
        timeout_s = self.model_config.get('timeout_s', 3600)
        max_mem_mb = self.model_config.get('max_mem_mb', 4096)
        dataset_name = self.model_config.get('dataset_name', 'wbc')
        
        # Start time tracking
        start_time = time.time()
        
        # Get all training data for grouping and calibration
        all_train_data = []
        for step, (x_input, y_label) in enumerate(self.train_loader):
            all_train_data.append(x_input.cpu().numpy())
        all_train_data = np.concatenate(all_train_data, axis=0)
        
        # Grouping: KMeans with 5 clusters since no categorical features are mentioned
        kmeans = KMeans(n_clusters=5, random_state=self.model_config['random_seed'])
        groups = kmeans.fit_predict(all_train_data)
        
        # Calculate scores for all training data
        all_train_scores = []
        for step, (x_input, y_label) in enumerate(self.train_loader):
            x_input = x_input.to(self.device)
            x_pred, z, masks = self.model(x_input)
            mse_batch = self.score_func(x_input, x_pred)
            mse_batch = mse_batch.data.cpu().numpy().flatten()
            all_train_scores.append(mse_batch)
        all_train_scores = np.concatenate(all_train_scores, axis=0)
        
        # Calculate global threshold
        global_threshold = np.percentile(all_train_scores, 100 * (1 - risk_target))
        
        # Calculate group thresholds
        group_thresholds = {}  # group_id: threshold
        for group_id in range(5):
            group_scores = all_train_scores[groups == group_id]
            if len(group_scores) > 0:
                group_thresholds[group_id] = np.percentile(group_scores, 100 * (1 - risk_target))
            else:
                group_thresholds[group_id] = global_threshold  # Fall back to global if group is empty
        
        # Initialize ADWIN for drift detection
        adwin = ADWIN()
        drift_events = 0
        
        # Initialize window for recalibration
        recent_samples = []
        recent_scores = []
        recent_groups = []
        
        # Evaluate on test data
        test_scores = []
        test_labels = []
        test_groups = []
        pred_flags = []
        drift_flags = []
        qhat_g_list = []
        
        for step, (x_input, y_label) in enumerate(self.test_loader):
            x_input = x_input.to(self.device)
            x_pred, z, masks = self.model(x_input)
            mse_batch = self.score_func(x_input, x_pred)
            mse_batch = mse_batch.data.cpu().numpy().flatten()
            x_input_np = x_input.cpu().numpy()
            y_label_np = y_label.cpu().numpy().flatten()
            
            # Predict groups for test samples
            batch_groups = kmeans.predict(x_input_np)
            
            # Update recent samples for drift detection and recalibration
            recent_samples.append(x_input_np)
            recent_scores.append(mse_batch)
            recent_groups.append(batch_groups)
            
            # Keep only the most recent W samples
            if len(recent_samples) > window_size:
                recent_samples.pop(0)
                recent_scores.pop(0)
                recent_groups.pop(0)
            
            # Check for drift
            drift_detected = False
            if drift_guard:
                for score in mse_batch:
                    adwin.update(score)
                    if adwin.drift_detected:
                        drift_detected = True
                        drift_events += 1
                        adwin.reset()  # Reset ADWIN after detecting drift
                        break
            
            # Recalibrate if drift detected
            if drift_detected:
                # Combine recent samples
                recalib_data = np.concatenate(recent_samples, axis=0)
                recalib_scores = np.concatenate(recent_scores, axis=0)
                recalib_groups = np.concatenate(recent_groups, axis=0)
                
                # Recalculate group thresholds
                for group_id in range(5):
                    group_scores = recalib_scores[recalib_groups == group_id]
                    if len(group_scores) > 0:
                        group_thresholds[group_id] = np.percentile(group_scores, 100 * (1 - risk_target))
                    else:
                        group_thresholds[group_id] = global_threshold  # Fall back to global if group is empty
            
            # Make predictions for this batch
            for i in range(len(mse_batch)):
                score = mse_batch[i]
                group_id = batch_groups[i]
                threshold = group_thresholds[group_id]
                pred = 1 if score > threshold else 0
                
                test_scores.append(score)
                test_labels.append(y_label_np[i])
                test_groups.append(group_id)
                pred_flags.append(pred)
                drift_flags.append(1 if drift_detected else 0)
                qhat_g_list.append(threshold)
        
        # Convert lists to numpy arrays
        test_scores = np.array(test_scores)
        test_labels = np.array(test_labels)
        test_groups = np.array(test_groups)
        pred_flags = np.array(pred_flags)
        drift_flags = np.array(drift_flags)
        qhat_g_list = np.array(qhat_g_list)
        
        # Calculate AUROC and AUPRC
        auc_roc, auc_pr = aucPerformance(test_scores, test_labels)
        
        # Calculate coverage and FPR for each group
        coverage_dict = {}
        fpr_dict = {}
        for group_id in range(5):
            group_mask = test_groups == group_id
            group_size = np.sum(group_mask)
            
            if group_size == 0:
                coverage_dict[group_id] = 1.0  # No samples, coverage is 100%
                fpr_dict[group_id] = 0.0  # No samples, FPR is 0%
                continue
            
            # Calculate coverage: percentage of anomalous samples correctly identified
            group_anomalies = test_labels[group_mask] == 1
            group_correct = pred_flags[group_mask] == group_anomalies
            coverage_dict[group_id] = np.mean(group_correct)
            
            # Calculate FPR: percentage of normal samples incorrectly identified as anomalous
            group_normal = test_labels[group_mask] == 0
            if np.sum(group_normal) == 0:
                fpr_dict[group_id] = 0.0  # No normal samples, FPR is 0%
            else:
                group_false_positive = (pred_flags[group_mask] == 1) & group_normal
                fpr_dict[group_id] = np.mean(group_false_positive)
        
        # Check for unstable calibration
        degraded = False
        note = ""
        
        # Check memory usage
        mem_usage_mb = psutil.Process().memory_info().rss / 1024 / 1024
        if mem_usage_mb > max_mem_mb:
            degraded = True
            note += "Memory usage exceeded, using global threshold. "
            
            # Fall back to global threshold
            for group_id in range(5):
                group_thresholds[group_id] = global_threshold
        
        # Calculate average coverage
        avg_coverage = np.mean(list(coverage_dict.values()))
        
        # Check coverage for each group
        coverage_degraded = False
        for group_id in range(5):
            group_coverage = coverage_dict[group_id]
            if group_coverage < (1 - risk_target - 0.005):  # Allow 0.5% statistical波动
                coverage_degraded = True
                break
        
        if coverage_degraded:
            degraded = True
            note += "Coverage below threshold for some groups, using global threshold. "
            
            # Fall back to global threshold
            for group_id in range(5):
                group_thresholds[group_id] = global_threshold
        
        # Check worst group FPR
        worst_group_fpr = max(list(fpr_dict.values()))
        fpr_threshold = min(2 * risk_target, risk_target + 0.02)
        if worst_group_fpr > fpr_threshold:
            degraded = True
            note += f"Worst group FPR ({worst_group_fpr:.4f}) above threshold ({fpr_threshold:.4f}), using global threshold. "
            
            # Fall back to global threshold
            for group_id in range(5):
                group_thresholds[group_id] = global_threshold
        
        # Check time usage
        elapsed_time = time.time() - start_time
        if elapsed_time > timeout_s:
            degraded = True
            note += "Timeout exceeded, using global threshold. "
            
            # Fall back to global threshold
            for group_id in range(5):
                group_thresholds[group_id] = global_threshold
        
        if note == "":
            note = "No issues detected."
        
        # Create results directory if it doesn't exist
        results_dir = f'./results/{dataset_name}'
        os.makedirs(results_dir, exist_ok=True)
        
        # Write robust scores to CSV
        robust_scores_df = pd.DataFrame({
            'id': range(len(test_scores)),
            'score': test_scores,
            'pred': pred_flags,
            'group': test_groups,
            'qhat_g': qhat_g_list,
            'drift_flag': drift_flags
        })
        robust_scores_df.to_csv(f'{results_dir}/robust_scores.csv', index=False)
        
        # Write robust report to JSON
        report = {
            'group_sample_counts': {str(group_id): int(np.sum(groups == group_id)) for group_id in range(5)},
            'coverage': {str(group_id): float(coverage_dict[group_id]) for group_id in range(5)},
            'fpr': {str(group_id): float(fpr_dict[group_id]) for group_id in range(5)},
            'thresholds': {str(group_id): float(group_thresholds[group_id]) for group_id in range(5)},
            'global_threshold': float(global_threshold),
            'drift_events': drift_events,
            'note': note
        }
        
        with open(f'{results_dir}/robust_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Write to summary CSV
        summary_file = './results/robust_summary.csv'
        summary_data = {
            'dataset': dataset_name,
            'auroc': float(auc_roc),
            'auprc': float(auc_pr),
            'avg_coverage': float(avg_coverage),
            'worst_group_fpr': float(worst_group_fpr),
            'drift_events': drift_events,
            'note': note
        }
        
        if os.path.exists(summary_file):
            df_summary = pd.read_csv(summary_file)
            df_summary = pd.concat([df_summary, pd.DataFrame([summary_data])], ignore_index=True)
        else:
            df_summary = pd.DataFrame([summary_data])
        
        df_summary.to_csv(summary_file, index=False)