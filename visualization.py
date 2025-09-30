import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import numpy as np
import threading
import time
import os
from collections import deque
import seaborn as sns

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class RealTimeVisualizer:
    """Real-time visualization dashboard for RL training progress."""
    
    def __init__(self, metrics_tracker, update_interval=1000):
        self.metrics_tracker = metrics_tracker
        self.update_interval = update_interval  # milliseconds
        
        # Setup the figure and subplots
        self.fig = plt.figure(figsize=(16, 12))
        self.fig.suptitle('RL Training Dashboard - Racing Car Q-Learning', fontsize=16, fontweight='bold')
        
        # Create grid layout
        gs = GridSpec(3, 3, figure=self.fig, hspace=0.3, wspace=0.3)
        
        # Define subplots
        self.ax_reward = self.fig.add_subplot(gs[0, :2])  # Reward plot (large)
        self.ax_success = self.fig.add_subplot(gs[0, 2])   # Success rate
        self.ax_length = self.fig.add_subplot(gs[1, 0])   # Episode length
        self.ax_params = self.fig.add_subplot(gs[1, 1])   # Learning parameters
        self.ax_progress = self.fig.add_subplot(gs[1, 2]) # Training progress
        self.ax_qvals = self.fig.add_subplot(gs[2, 0])    # Q-values
        self.ax_distance = self.fig.add_subplot(gs[2, 1]) # Distance traveled
        self.ax_checkpoints = self.fig.add_subplot(gs[2, 2]) # Checkpoints reached
        
        self.axes = [self.ax_reward, self.ax_success, self.ax_length, self.ax_params, 
                    self.ax_progress, self.ax_qvals, self.ax_distance, self.ax_checkpoints]
        
        # Animation object
        self.animation = None
        self.is_running = False
        
        # Setup plots
        self.setup_plots()
    
    def setup_plots(self):
        """Initialize all subplot configurations."""
        
        # Reward plot
        self.ax_reward.set_title('Episode Rewards & Moving Average', fontweight='bold')
        self.ax_reward.set_xlabel('Episode')
        self.ax_reward.set_ylabel('Reward')
        self.ax_reward.grid(True, alpha=0.3)
        
        # Success rate plot
        self.ax_success.set_title('Success Rate', fontweight='bold')
        self.ax_success.set_xlabel('Episode')
        self.ax_success.set_ylabel('Success Rate')
        self.ax_success.set_ylim(0, 1)
        self.ax_success.grid(True, alpha=0.3)
        
        # Episode length plot
        self.ax_length.set_title('Episode Length', fontweight='bold')
        self.ax_length.set_xlabel('Episode')
        self.ax_length.set_ylabel('Steps')
        self.ax_length.grid(True, alpha=0.3)
        
        # Learning parameters plot
        self.ax_params.set_title('Learning Parameters', fontweight='bold')
        self.ax_params.set_xlabel('Episode')
        self.ax_params.set_ylabel('Rate')
        self.ax_params.grid(True, alpha=0.3)
        
        # Training progress plot
        self.ax_progress.set_title('Training Progress', fontweight='bold')
        self.ax_progress.axis('off')
        
        # Q-values plot
        self.ax_qvals.set_title('Q-Value Statistics', fontweight='bold')
        self.ax_qvals.set_xlabel('Episode')
        self.ax_qvals.set_ylabel('Q-Value')
        self.ax_qvals.grid(True, alpha=0.3)
        
        # Distance traveled plot
        self.ax_distance.set_title('Distance Traveled', fontweight='bold')
        self.ax_distance.set_xlabel('Episode')
        self.ax_distance.set_ylabel('Distance')
        self.ax_distance.grid(True, alpha=0.3)
        
        # Checkpoints reached plot
        self.ax_checkpoints.set_title('Checkpoints Reached', fontweight='bold')
        self.ax_checkpoints.set_xlabel('Episode')
        self.ax_checkpoints.set_ylabel('Checkpoints')
        self.ax_checkpoints.set_ylim(0, 6)  # Assuming 6 checkpoints max
        self.ax_checkpoints.grid(True, alpha=0.3)
    
    def update_plots(self, frame):
        """Update all plots with latest data."""
        if not self.metrics_tracker.episode_rewards:
            return
        
        # Clear all axes
        for ax in self.axes:
            ax.clear()
        
        # Re-setup plot configurations
        self.setup_plots()
        
        # Get data
        moving_avg_data, raw_data = self.metrics_tracker.get_moving_averages()
        
        if not moving_avg_data:
            return
        
        episodes = moving_avg_data['episodes']
        
        # 1. Reward plot
        self.ax_reward.plot(episodes, raw_data['raw_rewards'], 'lightblue', alpha=0.3, label='Raw Rewards')
        self.ax_reward.plot(episodes, moving_avg_data['reward_ma'], 'darkblue', linewidth=2, label=f'Moving Avg ({self.metrics_tracker.window_size})')
        self.ax_reward.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        self.ax_reward.legend()
        
        # Highlight best performance
        if self.metrics_tracker.best_episode < len(episodes):
            self.ax_reward.scatter([self.metrics_tracker.best_episode], [self.metrics_tracker.best_reward], 
                                 color='gold', s=100, zorder=5, label='Best')
        
        # 2. Success rate plot
        self.ax_success.plot(episodes, moving_avg_data['success_ma'], 'green', linewidth=2)
        self.ax_success.fill_between(episodes, moving_avg_data['success_ma'], alpha=0.3, color='green')
        
        # 3. Episode length plot
        self.ax_length.plot(episodes, raw_data['raw_lengths'], 'orange', alpha=0.5)
        self.ax_length.plot(episodes, moving_avg_data['length_ma'], 'darkorange', linewidth=2)
        
        # 4. Learning parameters plot
        if self.metrics_tracker.learning_rates:
            lr_episodes = list(range(len(self.metrics_tracker.learning_rates)))
            self.ax_params.plot(lr_episodes, self.metrics_tracker.learning_rates, 'red', label='Learning Rate')
        
        if self.metrics_tracker.exploration_rates:
            er_episodes = list(range(len(self.metrics_tracker.exploration_rates)))
            self.ax_params.plot(er_episodes, self.metrics_tracker.exploration_rates, 'purple', label='Exploration Rate')
        
        self.ax_params.legend()
        
        # 5. Training progress (text info)
        stats = self.metrics_tracker.get_current_stats()
        progress_text = f"""
Episodes: {stats.get('episodes_completed', 0):,}
Total Steps: {stats.get('total_steps', 0):,}
Success Rate: {stats.get('current_success_rate', 0):.3f}
Best Reward: {stats.get('best_reward', 0):.1f}
Avg Reward: {stats.get('current_avg_reward', 0):.1f}
Episodes/Hour: {stats.get('episodes_per_hour', 0):.1f}
Training Time: {stats.get('training_time', 0)/3600:.1f}h
        """.strip()
        
        self.ax_progress.text(0.1, 0.5, progress_text, transform=self.ax_progress.transAxes,
                            fontsize=10, verticalalignment='center', fontfamily='monospace',
                            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
        
        # 6. Q-values statistics
        if self.metrics_tracker.q_value_stats:
            q_episodes = list(range(len(self.metrics_tracker.q_value_stats)))
            q_means = [stat['mean'] for stat in self.metrics_tracker.q_value_stats]
            q_stds = [stat['std'] for stat in self.metrics_tracker.q_value_stats]
            q_maxs = [stat['max'] for stat in self.metrics_tracker.q_value_stats]
            q_mins = [stat['min'] for stat in self.metrics_tracker.q_value_stats]
            
            self.ax_qvals.plot(q_episodes, q_means, 'blue', label='Mean')
            self.ax_qvals.fill_between(q_episodes, 
                                     [m - s for m, s in zip(q_means, q_stds)],
                                     [m + s for m, s in zip(q_means, q_stds)],
                                     alpha=0.2, color='blue')
            self.ax_qvals.plot(q_episodes, q_maxs, 'green', alpha=0.7, label='Max')
            self.ax_qvals.plot(q_episodes, q_mins, 'red', alpha=0.7, label='Min')
            self.ax_qvals.legend()
        
        # 7. Distance traveled
        if self.metrics_tracker.distance_traveled:
            self.ax_distance.plot(episodes, self.metrics_tracker.distance_traveled, 'brown', alpha=0.6)
            # Add moving average for distance
            if len(self.metrics_tracker.distance_traveled) > 10:
                distance_ma = []
                for i in range(len(self.metrics_tracker.distance_traveled)):
                    start_idx = max(0, i - 20 + 1)
                    end_idx = i + 1
                    distance_ma.append(np.mean(self.metrics_tracker.distance_traveled[start_idx:end_idx]))
                self.ax_distance.plot(episodes, distance_ma, 'darkred', linewidth=2)
        
        # 8. Checkpoints reached
        if self.metrics_tracker.checkpoints_reached:
            self.ax_checkpoints.plot(episodes, self.metrics_tracker.checkpoints_reached, 'purple', alpha=0.6)
            # Add moving average for checkpoints
            if len(self.metrics_tracker.checkpoints_reached) > 10:
                cp_ma = []
                for i in range(len(self.metrics_tracker.checkpoints_reached)):
                    start_idx = max(0, i - 20 + 1)
                    end_idx = i + 1
                    cp_ma.append(np.mean(self.metrics_tracker.checkpoints_reached[start_idx:end_idx]))
                self.ax_checkpoints.plot(episodes, cp_ma, 'darkviolet', linewidth=2)
        
        # Adjust layout
        plt.tight_layout()
    
    def start_animation(self):
        """Start the real-time animation."""
        if not self.is_running:
            self.is_running = True
            self.animation = animation.FuncAnimation(
                self.fig, self.update_plots, interval=self.update_interval, blit=False
            )
            plt.show()
    
    def stop_animation(self):
        """Stop the real-time animation."""
        if self.animation:
            self.animation.event_source.stop()
            self.is_running = False
    
    def save_current_plot(self, filename=None):
        """Save the current visualization to file."""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f'training_visualization_{timestamp}.png'
        
        # Ensure reports directory exists
        reports_dir = 'reports'
        os.makedirs(reports_dir, exist_ok=True)
        
        # Add reports/ prefix if not already present
        if not filename.startswith('reports/'):
            filepath = os.path.join(reports_dir, filename)
        else:
            filepath = filename
        
        self.fig.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {filepath}")

class StaticVisualizer:
    """Static visualization for analyzing completed training data."""
    
    def __init__(self, metrics_data=None):
        self.metrics_data = metrics_data
        
    def create_comprehensive_report(self, save_path='training_report.png'):
        """Create a comprehensive training report with multiple visualizations."""
        if not self.metrics_data:
            print("No metrics data available for visualization")
            return
        
        # Ensure reports directory exists
        reports_dir = 'reports'
        os.makedirs(reports_dir, exist_ok=True)
        
        # Add reports/ prefix if not already present
        if not save_path.startswith('reports/'):
            save_path = os.path.join(reports_dir, save_path)
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('Comprehensive Training Analysis Report', fontsize=16, fontweight='bold')
        
        episodes = list(range(len(self.metrics_data['episode_rewards'])))
        
        # 1. Reward progression
        axes[0,0].plot(episodes, self.metrics_data['episode_rewards'], alpha=0.6)
        if len(episodes) > 100:
            # Calculate moving average
            window = min(100, len(episodes) // 10)
            rewards_ma = np.convolve(self.metrics_data['episode_rewards'], 
                                   np.ones(window)/window, mode='valid')
            axes[0,0].plot(episodes[window-1:], rewards_ma, 'red', linewidth=2)
        axes[0,0].set_title('Reward Progression')
        axes[0,0].set_xlabel('Episode')
        axes[0,0].set_ylabel('Reward')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Reward distribution
        axes[0,1].hist(self.metrics_data['episode_rewards'], bins=50, alpha=0.7, edgecolor='black')
        axes[0,1].axvline(np.mean(self.metrics_data['episode_rewards']), color='red', 
                         linestyle='--', label=f'Mean: {np.mean(self.metrics_data["episode_rewards"]):.2f}')
        axes[0,1].set_title('Reward Distribution')
        axes[0,1].set_xlabel('Reward')
        axes[0,1].set_ylabel('Frequency')
        axes[0,1].legend()
        
        # 3. Episode length progression
        axes[0,2].plot(episodes, self.metrics_data['episode_lengths'])
        axes[0,2].set_title('Episode Length Progression')
        axes[0,2].set_xlabel('Episode')
        axes[0,2].set_ylabel('Steps')
        axes[0,2].grid(True, alpha=0.3)
        
        # 4. Success rate over time
        if self.metrics_data['success_episodes']:
            success_binary = [1 if i in self.metrics_data['success_episodes'] else 0 for i in episodes]
            window = min(100, len(episodes) // 10)
            if len(success_binary) >= window:
                success_rate = np.convolve(success_binary, np.ones(window)/window, mode='valid')
                axes[1,0].plot(episodes[window-1:], success_rate)
                axes[1,0].fill_between(episodes[window-1:], success_rate, alpha=0.3)
        axes[1,0].set_title('Success Rate Over Time')
        axes[1,0].set_xlabel('Episode')
        axes[1,0].set_ylabel('Success Rate')
        axes[1,0].set_ylim(0, 1)
        axes[1,0].grid(True, alpha=0.3)
        
        # 5. Learning parameters
        if self.metrics_data['learning_rates']:
            axes[1,1].plot(self.metrics_data['learning_rates'], 'red', label='Learning Rate')
        if self.metrics_data['exploration_rates']:
            axes[1,1].plot(self.metrics_data['exploration_rates'], 'purple', label='Exploration Rate')
        axes[1,1].set_title('Learning Parameters')
        axes[1,1].set_xlabel('Episode')
        axes[1,1].set_ylabel('Rate')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        # 6. Distance vs Checkpoints
        if self.metrics_data['distance_traveled'] and self.metrics_data['checkpoints_reached']:
            scatter = axes[1,2].scatter(self.metrics_data['checkpoints_reached'], 
                                      self.metrics_data['distance_traveled'],
                                      alpha=0.6, c=self.metrics_data['episode_rewards'], 
                                      cmap='viridis')
            axes[1,2].set_title('Distance vs Checkpoints (colored by reward)')
            axes[1,2].set_xlabel('Checkpoints Reached')
            axes[1,2].set_ylabel('Distance Traveled')
            plt.colorbar(scatter, ax=axes[1,2], label='Reward')
        
        # 7. Q-value evolution
        if self.metrics_data['q_value_stats']:
            q_means = [stat['mean'] for stat in self.metrics_data['q_value_stats']]
            q_stds = [stat['std'] for stat in self.metrics_data['q_value_stats']]
            q_episodes = list(range(len(q_means)))
            
            axes[2,0].plot(q_episodes, q_means, 'blue')
            axes[2,0].fill_between(q_episodes, 
                                 [m - s for m, s in zip(q_means, q_stds)],
                                 [m + s for m, s in zip(q_means, q_stds)],
                                 alpha=0.3)
            axes[2,0].set_title('Q-Value Evolution (Mean ± Std)')
            axes[2,0].set_xlabel('Step')
            axes[2,0].set_ylabel('Q-Value')
            axes[2,0].grid(True, alpha=0.3)
        
        # 8. Training efficiency
        if self.metrics_data['episode_times']:
            cumulative_time = np.cumsum(self.metrics_data['episode_times'])
            axes[2,1].plot(episodes, cumulative_time / 3600)  # Convert to hours
            axes[2,1].set_title('Cumulative Training Time')
            axes[2,1].set_xlabel('Episode')
            axes[2,1].set_ylabel('Time (hours)')
            axes[2,1].grid(True, alpha=0.3)
        
        # 9. Performance summary
        stats_text = self._generate_summary_stats()
        axes[2,2].text(0.1, 0.5, stats_text, transform=axes[2,2].transAxes,
                      fontsize=10, verticalalignment='center', fontfamily='monospace',
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
        axes[2,2].set_title('Training Summary')
        axes[2,2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"Comprehensive report saved to {save_path}")
    
    def _generate_summary_stats(self):
        """Generate summary statistics text."""
        if not self.metrics_data:
            return "No data available"
        
        rewards = self.metrics_data['episode_rewards']
        lengths = self.metrics_data['episode_lengths']
        success_count = len(self.metrics_data.get('success_episodes', []))
        total_episodes = len(rewards)
        
        stats = f"""
TRAINING SUMMARY
================
Episodes: {total_episodes:,}
Success Rate: {success_count/total_episodes:.3f}
Successful Episodes: {success_count}

REWARDS
-------
Mean: {np.mean(rewards):.2f}
Std: {np.std(rewards):.2f}
Min: {np.min(rewards):.2f}
Max: {np.max(rewards):.2f}

EPISODE LENGTHS  
---------------
Mean: {np.mean(lengths):.1f}
Std: {np.std(lengths):.1f}
Min: {np.min(lengths)}
Max: {np.max(lengths)}

PERFORMANCE
-----------
Best Reward: {max(rewards):.2f}
Best Episode: {np.argmax(rewards)}
        """.strip()
        
        return stats