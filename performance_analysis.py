import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import os

class PerformanceAnalyzer:
    """Advanced performance analysis utilities for RL training data."""
    
    def __init__(self, metrics_file=None, metrics_data=None):
        """Initialize with either a metrics file or direct metrics data."""
        if metrics_file:
            self.load_metrics_file(metrics_file)
        elif metrics_data:
            self.metrics_data = metrics_data
        else:
            self.metrics_data = None
    
    def load_metrics_file(self, filepath):
        """Load metrics from JSON file."""
        with open(filepath, 'r') as f:
            self.metrics_data = json.load(f)
        print(f"Loaded metrics from {filepath}")
    
    def get_learning_curve_analysis(self):
        """Analyze the learning curve and identify key phases."""
        if not self.metrics_data or not self.metrics_data.get('episode_rewards'):
            return None
        
        rewards = np.array(self.metrics_data['episode_rewards'])
        episodes = np.arange(len(rewards))
        
        # Calculate moving averages with different windows
        windows = [10, 50, 100]
        moving_avgs = {}
        
        for window in windows:
            if len(rewards) > window:
                ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
                moving_avgs[window] = ma
        
        # Find learning phases
        analysis = {
            'total_episodes': len(rewards),
            'final_performance': np.mean(rewards[-100:]) if len(rewards) > 100 else np.mean(rewards),
            'peak_performance': np.max(rewards),
            'peak_episode': np.argmax(rewards),
            'initial_performance': np.mean(rewards[:100]) if len(rewards) > 100 else np.mean(rewards),
            'improvement': None,
            'stability_score': None,
            'learning_phases': [],
            'moving_averages': moving_avgs
        }
        
        if len(rewards) > 100:
            analysis['improvement'] = analysis['final_performance'] - analysis['initial_performance']
            
            # Calculate stability (inverse of variance in last 20% of episodes)
            last_20_percent = int(0.2 * len(rewards))
            recent_rewards = rewards[-last_20_percent:]
            analysis['stability_score'] = 1.0 / (1.0 + np.var(recent_rewards))
        
        # Identify learning phases using change points
        if len(rewards) > 200:
            analysis['learning_phases'] = self._identify_learning_phases(rewards)
        
        return analysis
    
    def _identify_learning_phases(self, rewards, min_phase_length=50):
        """Identify distinct learning phases in the reward curve."""
        # Smooth the curve
        window = min(50, len(rewards) // 10)
        smooth_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
        
        # Find significant changes in slope
        gradients = np.gradient(smooth_rewards)
        gradient_changes = np.abs(np.gradient(gradients))
        
        # Find change points (peaks in gradient changes)
        threshold = np.percentile(gradient_changes, 80)
        change_points = []
        
        for i in range(min_phase_length, len(gradient_changes) - min_phase_length):
            if gradient_changes[i] > threshold:
                # Check if it's a local maximum
                local_max = True
                for j in range(i-10, i+11):
                    if 0 <= j < len(gradient_changes) and gradient_changes[j] > gradient_changes[i]:
                        local_max = False
                        break
                if local_max:
                    change_points.append(i + window // 2)  # Adjust for convolution offset
        
        # Create phases
        phases = []
        start = 0
        
        for cp in change_points:
            if cp - start >= min_phase_length:
                phase_rewards = rewards[start:cp]
                phases.append({
                    'start_episode': start,
                    'end_episode': cp,
                    'duration': cp - start,
                    'avg_reward': np.mean(phase_rewards),
                    'trend': 'improving' if np.polyfit(range(len(phase_rewards)), phase_rewards, 1)[0] > 0 else 'declining'
                })
                start = cp
        
        # Add final phase
        if len(rewards) - start >= min_phase_length:
            final_rewards = rewards[start:]
            phases.append({
                'start_episode': start,
                'end_episode': len(rewards),
                'duration': len(rewards) - start,
                'avg_reward': np.mean(final_rewards),
                'trend': 'improving' if np.polyfit(range(len(final_rewards)), final_rewards, 1)[0] > 0 else 'declining'
            })
        
        return phases
    
    def get_exploration_analysis(self):
        """Analyze exploration strategy effectiveness."""
        if not self.metrics_data:
            return None
        
        exploration_rates = self.metrics_data.get('exploration_rates', [])
        rewards = self.metrics_data.get('episode_rewards', [])
        success_episodes = set(self.metrics_data.get('success_episodes', []))
        
        if not exploration_rates or not rewards:
            return None
        
        # Correlate exploration rate with performance
        min_length = min(len(exploration_rates), len(rewards))
        exp_rates = exploration_rates[:min_length]
        episode_rewards = rewards[:min_length]
        
        correlation, p_value = stats.pearsonr(exp_rates, episode_rewards)
        
        # Analyze performance at different exploration levels
        exp_bins = np.linspace(min(exp_rates), max(exp_rates), 10)
        binned_performance = []
        
        for i in range(len(exp_bins) - 1):
            low, high = exp_bins[i], exp_bins[i+1]
            mask = (np.array(exp_rates) >= low) & (np.array(exp_rates) < high)
            if np.any(mask):
                binned_rewards = np.array(episode_rewards)[mask]
                binned_episodes = np.arange(len(episode_rewards))[mask]
                success_rate = sum(1 for ep in binned_episodes if ep in success_episodes) / len(binned_episodes)
                
                binned_performance.append({
                    'exp_rate_range': (low, high),
                    'avg_reward': np.mean(binned_rewards),
                    'success_rate': success_rate,
                    'episode_count': len(binned_rewards)
                })
        
        return {
            'exploration_reward_correlation': correlation,
            'correlation_p_value': p_value,
            'binned_performance': binned_performance,
            'optimal_exploration_range': self._find_optimal_exploration_range(binned_performance)
        }
    
    def _find_optimal_exploration_range(self, binned_performance):
        """Find the exploration rate range with best performance."""
        if not binned_performance:
            return None
        
        # Weight by both reward and success rate
        best_performance = -float('inf')
        best_range = None
        
        for perf in binned_performance:
            if perf['episode_count'] >= 10:  # Require sufficient samples
                # Composite score: reward + 1000 * success_rate (to weight success highly)
                score = perf['avg_reward'] + 1000 * perf['success_rate']
                if score > best_performance:
                    best_performance = score
                    best_range = perf['exp_rate_range']
        
        return best_range
    
    def get_efficiency_analysis(self):
        """Analyze training efficiency metrics."""
        if not self.metrics_data:
            return None
        
        rewards = self.metrics_data.get('episode_rewards', [])
        lengths = self.metrics_data.get('episode_lengths', [])
        times = self.metrics_data.get('episode_times', [])
        success_episodes = set(self.metrics_data.get('success_episodes', []))
        
        if not rewards:
            return None
        
        analysis = {
            'sample_efficiency': self._calculate_sample_efficiency(rewards, success_episodes),
            'time_efficiency': self._calculate_time_efficiency(times, rewards) if times else None,
            'convergence_analysis': self._analyze_convergence(rewards),
            'episode_length_analysis': self._analyze_episode_lengths(lengths) if lengths else None
        }
        
        return analysis
    
    def _calculate_sample_efficiency(self, rewards, success_episodes):
        """Calculate how efficiently the agent learns from samples."""
        if not rewards:
            return None
        
        # Episodes to reach various performance thresholds
        thresholds = [0, 100, 500, 1000, 5000]  # Reward thresholds
        episodes_to_threshold = {}
        
        for threshold in thresholds:
            for i, reward in enumerate(rewards):
                if reward >= threshold:
                    episodes_to_threshold[threshold] = i
                    break
        
        # Episodes to first success
        first_success = min(success_episodes) if success_episodes else None
        
        # Learning rate (improvement per episode)
        if len(rewards) > 100:
            early_perf = np.mean(rewards[:50])
            late_perf = np.mean(rewards[-50:])
            learning_rate = (late_perf - early_perf) / len(rewards)
        else:
            learning_rate = None
        
        return {
            'episodes_to_threshold': episodes_to_threshold,
            'first_success_episode': first_success,
            'learning_rate': learning_rate,
            'total_successes': len(success_episodes),
            'success_rate': len(success_episodes) / len(rewards) if rewards else 0
        }
    
    def _calculate_time_efficiency(self, times, rewards):
        """Calculate time efficiency metrics."""
        if not times or not rewards:
            return None
        
        total_time = sum(times)
        reward_per_hour = (sum(rewards) / (total_time / 3600)) if total_time > 0 else 0
        episodes_per_hour = len(rewards) / (total_time / 3600) if total_time > 0 else 0
        
        return {
            'total_training_time_hours': total_time / 3600,
            'avg_episode_time_seconds': np.mean(times),
            'reward_per_hour': reward_per_hour,
            'episodes_per_hour': episodes_per_hour
        }
    
    def _analyze_convergence(self, rewards):
        """Analyze if and when the learning converged."""
        if len(rewards) < 100:
            return None
        
        # Look for convergence in the last portion of training
        window_size = min(100, len(rewards) // 10)
        convergence_threshold = 0.1  # 10% coefficient of variation
        
        converged = False
        convergence_episode = None
        
        for i in range(len(rewards) - window_size):
            window = rewards[i:i+window_size]
            mean_reward = np.mean(window)
            std_reward = np.std(window)
            
            if mean_reward != 0:
                cv = std_reward / abs(mean_reward)
                if cv < convergence_threshold:
                    converged = True
                    convergence_episode = i
                    break
        
        return {
            'converged': converged,
            'convergence_episode': convergence_episode,
            'convergence_window_size': window_size,
            'convergence_threshold': convergence_threshold,
            'final_stability': np.std(rewards[-window_size:]) / abs(np.mean(rewards[-window_size:])) if np.mean(rewards[-window_size:]) != 0 else float('inf')
        }
    
    def _analyze_episode_lengths(self, lengths):
        """Analyze episode length patterns."""
        if not lengths:
            return None
        
        return {
            'mean_length': np.mean(lengths),
            'std_length': np.std(lengths),
            'min_length': np.min(lengths),
            'max_length': np.max(lengths),
            'length_trend': 'increasing' if stats.spearmanr(range(len(lengths)), lengths)[0] > 0.1 else 'stable',
            'early_vs_late_length': {
                'early_mean': np.mean(lengths[:100]) if len(lengths) > 100 else np.mean(lengths),
                'late_mean': np.mean(lengths[-100:]) if len(lengths) > 100 else np.mean(lengths)
            }
        }
    
    def generate_performance_report(self, save_path='performance_report.txt'):
        """Generate a comprehensive text report of performance analysis."""
        if not self.metrics_data:
            print("No metrics data available for analysis")
            return
        
        # Ensure reports directory exists
        reports_dir = 'reports'
        os.makedirs(reports_dir, exist_ok=True)
        
        # Add reports/ prefix if not already present
        if not save_path.startswith('reports/'):
            save_path = os.path.join(reports_dir, save_path)
        
        # Get all analyses
        learning_analysis = self.get_learning_curve_analysis()
        exploration_analysis = self.get_exploration_analysis()
        efficiency_analysis = self.get_efficiency_analysis()
        
        # Generate report
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("COMPREHENSIVE PERFORMANCE ANALYSIS REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Learning Curve Analysis
        if learning_analysis:
            report_lines.append("LEARNING CURVE ANALYSIS")
            report_lines.append("-" * 40)
            report_lines.append(f"Total Episodes: {learning_analysis['total_episodes']:,}")
            report_lines.append(f"Initial Performance: {learning_analysis['initial_performance']:.2f}")
            report_lines.append(f"Final Performance: {learning_analysis['final_performance']:.2f}")
            report_lines.append(f"Peak Performance: {learning_analysis['peak_performance']:.2f} (Episode {learning_analysis['peak_episode']})")
            
            if learning_analysis['improvement'] is not None:
                report_lines.append(f"Total Improvement: {learning_analysis['improvement']:.2f}")
                report_lines.append(f"Stability Score: {learning_analysis['stability_score']:.4f}")
            
            if learning_analysis['learning_phases']:
                report_lines.append(f"\nLearning Phases Identified: {len(learning_analysis['learning_phases'])}")
                for i, phase in enumerate(learning_analysis['learning_phases']):
                    report_lines.append(f"  Phase {i+1}: Episodes {phase['start_episode']}-{phase['end_episode']} "
                                      f"(Avg Reward: {phase['avg_reward']:.2f}, {phase['trend']})")
            report_lines.append("")
        
        # Exploration Analysis
        if exploration_analysis:
            report_lines.append("EXPLORATION ANALYSIS")
            report_lines.append("-" * 40)
            report_lines.append(f"Exploration-Reward Correlation: {exploration_analysis['exploration_reward_correlation']:.4f}")
            report_lines.append(f"Statistical Significance (p-value): {exploration_analysis['correlation_p_value']:.4f}")
            
            if exploration_analysis['optimal_exploration_range']:
                opt_range = exploration_analysis['optimal_exploration_range']
                report_lines.append(f"Optimal Exploration Range: {opt_range[0]:.4f} - {opt_range[1]:.4f}")
            
            report_lines.append("")
        
        # Efficiency Analysis
        if efficiency_analysis:
            report_lines.append("EFFICIENCY ANALYSIS")
            report_lines.append("-" * 40)
            
            sample_eff = efficiency_analysis['sample_efficiency']
            if sample_eff:
                report_lines.append(f"Success Rate: {sample_eff['success_rate']:.3f}")
                report_lines.append(f"Total Successes: {sample_eff['total_successes']}")
                if sample_eff['first_success_episode']:
                    report_lines.append(f"First Success at Episode: {sample_eff['first_success_episode']}")
                if sample_eff['learning_rate']:
                    report_lines.append(f"Learning Rate (reward/episode): {sample_eff['learning_rate']:.4f}")
            
            time_eff = efficiency_analysis['time_efficiency']
            if time_eff:
                report_lines.append(f"Total Training Time: {time_eff['total_training_time_hours']:.2f} hours")
                report_lines.append(f"Episodes per Hour: {time_eff['episodes_per_hour']:.1f}")
                report_lines.append(f"Reward per Hour: {time_eff['reward_per_hour']:.2f}")
            
            conv_analysis = efficiency_analysis['convergence_analysis']
            if conv_analysis:
                if conv_analysis['converged']:
                    report_lines.append(f"Training Converged: Yes (Episode {conv_analysis['convergence_episode']})")
                else:
                    report_lines.append("Training Converged: No")
                report_lines.append(f"Final Stability: {conv_analysis['final_stability']:.4f}")
            
            report_lines.append("")
        
        # Save report
        report_text = "\n".join(report_lines)
        with open(save_path, 'w') as f:
            f.write(report_text)
        
        print(f"Performance report saved to {save_path}")
        print("\n" + "="*50)
        print("REPORT PREVIEW:")
        print("="*50)
        print(report_text)
        
        return report_text
    
    def compare_training_runs(self, other_metrics_files):
        """Compare current training run with others."""
        if not self.metrics_data:
            print("No primary metrics data loaded")
            return
        
        comparisons = []
        
        for filepath in other_metrics_files:
            try:
                with open(filepath, 'r') as f:
                    other_data = json.load(f)
                
                comparison = {
                    'file': os.path.basename(filepath),
                    'episodes': len(other_data.get('episode_rewards', [])),
                    'final_performance': np.mean(other_data.get('episode_rewards', [])[-100:]) if len(other_data.get('episode_rewards', [])) > 100 else np.mean(other_data.get('episode_rewards', [])),
                    'peak_performance': np.max(other_data.get('episode_rewards', [])) if other_data.get('episode_rewards') else 0,
                    'success_rate': len(other_data.get('success_episodes', [])) / len(other_data.get('episode_rewards', [])) if other_data.get('episode_rewards') else 0
                }
                comparisons.append(comparison)
                
            except Exception as e:
                print(f"Failed to load {filepath}: {e}")
        
        # Add current run
        current_rewards = self.metrics_data.get('episode_rewards', [])
        current_comparison = {
            'file': 'current_run',
            'episodes': len(current_rewards),
            'final_performance': np.mean(current_rewards[-100:]) if len(current_rewards) > 100 else np.mean(current_rewards),
            'peak_performance': np.max(current_rewards) if current_rewards else 0,
            'success_rate': len(self.metrics_data.get('success_episodes', [])) / len(current_rewards) if current_rewards else 0
        }
        comparisons.append(current_comparison)
        
        # Create comparison DataFrame
        df = pd.DataFrame(comparisons)
        print("\nTRAINING RUN COMPARISON:")
        print("="*60)
        print(df.to_string(index=False, float_format='%.3f'))
        
        return df