import numpy as np
import matplotlib.pyplot as plt
import json
import os
import time
from collections import deque, defaultdict
from datetime import datetime
import logging

class MetricsTracker:
    """Comprehensive metrics tracking system for reinforcement learning training."""
    
    def __init__(self, save_dir='metrics', window_size=100):
        self.save_dir = save_dir
        self.window_size = window_size
        os.makedirs(save_dir, exist_ok=True)
        
        # Core metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_times = []
        self.losses = []
        
        # Learning progress metrics
        self.learning_rates = []
        self.exploration_rates = []
        self.q_value_stats = []
        
        # Performance metrics
        self.success_episodes = []  # Episodes where car completed lap
        self.collision_episodes = []  # Episodes ending in collision
        self.checkpoints_reached = []  # Number of checkpoints reached per episode
        self.distance_traveled = []  # Distance covered per episode
        
        # Moving averages for smoother visualization
        self.reward_window = deque(maxlen=window_size)
        self.length_window = deque(maxlen=window_size)
        self.success_window = deque(maxlen=window_size)
        
        # Timing
        self.training_start_time = time.time()
        self.episode_start_time = None
        
        # Statistics
        self.best_reward = float('-inf')
        self.best_episode = 0
        self.total_steps = 0
        self.successful_episodes = 0
        
        # Setup logging
        self.setup_logging()
        
    def setup_logging(self):
        """Setup logging for training events."""
        log_file = os.path.join(self.save_dir, f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("Metrics tracking initialized")
    
    def start_episode(self, episode_num):
        """Mark the start of a new episode."""
        self.current_episode = episode_num
        self.episode_start_time = time.time()
        self.episode_reward = 0
        self.episode_steps = 0
        
    def step(self, reward, q_values=None):
        """Record a single step."""
        self.episode_reward += reward
        self.episode_steps += 1
        self.total_steps += 1
        
        if q_values is not None:
            self.q_value_stats.append({
                'mean': np.mean(q_values),
                'std': np.std(q_values),
                'max': np.max(q_values),
                'min': np.min(q_values)
            })
    
    def end_episode(self, done_reason='timeout', checkpoints_reached=0, distance=0, 
                   learning_rate=None, exploration_rate=None):
        """Record the end of an episode."""
        episode_time = time.time() - self.episode_start_time
        
        # Store episode metrics
        self.episode_rewards.append(self.episode_reward)
        self.episode_lengths.append(self.episode_steps)
        self.episode_times.append(episode_time)
        self.checkpoints_reached.append(checkpoints_reached)
        self.distance_traveled.append(distance)
        
        # Update moving windows
        self.reward_window.append(self.episode_reward)
        self.length_window.append(self.episode_steps)
        
        # Track success/failure
        success = done_reason == 'goal'
        self.success_window.append(1 if success else 0)
        
        if success:
            self.successful_episodes += 1
            self.success_episodes.append(self.current_episode)
        elif done_reason == 'collision':
            self.collision_episodes.append(self.current_episode)
        
        # Update best performance
        if self.episode_reward > self.best_reward:
            self.best_reward = self.episode_reward
            self.best_episode = self.current_episode
            self.logger.info(f"New best reward: {self.best_reward:.2f} at episode {self.current_episode}")
        
        # Store learning parameters
        if learning_rate is not None:
            self.learning_rates.append(learning_rate)
        if exploration_rate is not None:
            self.exploration_rates.append(exploration_rate)
        
        # Log episode summary
        if self.current_episode % 100 == 0 or success:
            avg_reward = np.mean(self.reward_window) if self.reward_window else 0
            success_rate = np.mean(self.success_window) if self.success_window else 0
            self.logger.info(
                f"Episode {self.current_episode}: Reward={self.episode_reward:.2f}, "
                f"Steps={self.episode_steps}, Success={success}, "
                f"Avg Reward (last {len(self.reward_window)})={avg_reward:.2f}, "
                f"Success Rate={success_rate:.3f}"
            )
    
    def get_current_stats(self):
        """Get current training statistics."""
        if not self.episode_rewards:
            return {}
        
        total_time = time.time() - self.training_start_time
        avg_reward = np.mean(self.reward_window) if self.reward_window else 0
        success_rate = np.mean(self.success_window) if self.success_window else 0
        
        return {
            'episodes_completed': len(self.episode_rewards),
            'total_steps': self.total_steps,
            'training_time': total_time,
            'best_reward': self.best_reward,
            'best_episode': self.best_episode,
            'current_avg_reward': avg_reward,
            'current_success_rate': success_rate,
            'successful_episodes': self.successful_episodes,
            'episodes_per_hour': len(self.episode_rewards) / (total_time / 3600) if total_time > 0 else 0
        }
    
    def save_metrics(self, filename=None):
        """Save all metrics to file."""
        if filename is None:
            filename = f'metrics_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        filepath = os.path.join(self.save_dir, filename)
        
        metrics_data = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'episode_times': self.episode_times,
            'learning_rates': self.learning_rates,
            'exploration_rates': self.exploration_rates,
            'q_value_stats': self.q_value_stats,
            'success_episodes': self.success_episodes,
            'collision_episodes': self.collision_episodes,
            'checkpoints_reached': self.checkpoints_reached,
            'distance_traveled': self.distance_traveled,
            'training_stats': self.get_current_stats(),
            'metadata': {
                'window_size': self.window_size,
                'save_timestamp': datetime.now().isoformat(),
                'total_training_time': time.time() - self.training_start_time
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        self.logger.info(f"Metrics saved to {filepath}")
        return filepath
    
    def load_metrics(self, filepath):
        """Load metrics from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Restore metrics
        self.episode_rewards = data.get('episode_rewards', [])
        self.episode_lengths = data.get('episode_lengths', [])
        self.episode_times = data.get('episode_times', [])
        self.learning_rates = data.get('learning_rates', [])
        self.exploration_rates = data.get('exploration_rates', [])
        self.q_value_stats = data.get('q_value_stats', [])
        self.success_episodes = data.get('success_episodes', [])
        self.collision_episodes = data.get('collision_episodes', [])
        self.checkpoints_reached = data.get('checkpoints_reached', [])
        self.distance_traveled = data.get('distance_traveled', [])
        
        # Restore windows
        if self.episode_rewards:
            recent_rewards = self.episode_rewards[-self.window_size:]
            self.reward_window = deque(recent_rewards, maxlen=self.window_size)
            
            recent_lengths = self.episode_lengths[-self.window_size:]
            self.length_window = deque(recent_lengths, maxlen=self.window_size)
            
            # Reconstruct success window
            recent_successes = []
            for i, ep_num in enumerate(range(len(self.episode_rewards) - len(recent_rewards), len(self.episode_rewards))):
                recent_successes.append(1 if ep_num in self.success_episodes else 0)
            self.success_window = deque(recent_successes, maxlen=self.window_size)
        
        self.logger.info(f"Metrics loaded from {filepath}")
        
    def get_moving_averages(self):
        """Get moving averages for visualization."""
        if not self.episode_rewards:
            return {}, {}
        
        episodes = list(range(len(self.episode_rewards)))
        
        # Calculate moving averages
        reward_ma = []
        length_ma = []
        success_ma = []
        
        for i in range(len(self.episode_rewards)):
            start_idx = max(0, i - self.window_size + 1)
            end_idx = i + 1
            
            reward_ma.append(np.mean(self.episode_rewards[start_idx:end_idx]))
            length_ma.append(np.mean(self.episode_lengths[start_idx:end_idx]))
            
            # Success rate calculation
            success_count = sum(1 for ep in range(start_idx, end_idx) 
                              if ep in self.success_episodes)
            success_ma.append(success_count / (end_idx - start_idx))
        
        return {
            'episodes': episodes,
            'reward_ma': reward_ma,
            'length_ma': length_ma,
            'success_ma': success_ma
        }, {
            'raw_rewards': self.episode_rewards,
            'raw_lengths': self.episode_lengths,
            'raw_success': [1 if i in self.success_episodes else 0 for i in episodes]
        }