import sys
import numpy as np
import math
import random
import matplotlib.pyplot as plt
import gymnasium as gym
import gym_race
import os
import glob
import threading
from metrics_tracker import MetricsTracker
from visualization import RealTimeVisualizer

def simulate():
    learning_rate = get_learning_rate(0)
    explore_rate = get_explore_rate(0)
    discount_factor = 0.99
    total_reward = 0
    total_rewards = []
    
    # Performance tracking for epsilon reset
    performance_window = []
    best_performance_episode = 0
    best_performance_reward = -10000
    performance_decline_counter = 0
    last_reset_episode = 0
    
    # Initialize metrics tracking
    global metrics_tracker, visualizer
    metrics_tracker = MetricsTracker(save_dir='metrics', window_size=100)
    visualizer = RealTimeVisualizer(metrics_tracker, update_interval=2000)
    
    env.set_view(True)
    for episode in range(NUM_EPISODES):
        metrics_tracker.start_episode(episode)
        
        total_rewards.append(total_reward)
        if episode == 50000:
            metrics_filepath = metrics_tracker.save_metrics(f'metrics_episode_{episode}.json')
            visualizer.save_current_plot(f'training_progress_{episode}.png')
            env.save_memory('50000')
            break

        # periodic checkpoint with metrics
        if episode > 0 and episode % SAVE_EVERY == 0:
            q_path = os.path.join(CHECKPOINT_DIR, f'q_table_{episode}.npy')
            np.save(q_path, q_table)
            try:
                env.save_memory(os.path.join(CHECKPOINT_DIR, f'memory_{episode}.npy'))
            except Exception:
                np.save(os.path.join(CHECKPOINT_DIR, f'memory_{episode}.npy'), np.array(env.memory, dtype=object), allow_pickle=True)
            
            metrics_tracker.save_metrics(f'metrics_checkpoint_{episode}.json')
            visualizer.save_current_plot(f'progress_checkpoint_{episode}.png')

        obv = env.reset()
        state_0 = state_to_bucket(obv)
        total_reward = 0

        for t in range(MAX_T):
            action = select_action(state_0, explore_rate)
            obv, reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            env.remember(state_0, action, reward, state, done)
            total_reward += reward

            # Update Q-table
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (reward + discount_factor * (best_q) - q_table[state_0 + (action,)])

            # Track metrics
            current_q_values = q_table[state_0]
            metrics_tracker.step(reward, current_q_values)

            state_0 = state
            env.render()
            
            if done or t >= MAX_T - 1:
                done_reason = 'goal' if env.pyrace.car.goal else ('collision' if not env.pyrace.car.is_alive else 'timeout')
                checkpoints_reached = env.pyrace.car.current_check
                distance_traveled = env.pyrace.car.distance
                
                metrics_tracker.end_episode(
                    done_reason=done_reason,
                    checkpoints_reached=checkpoints_reached,
                    distance=distance_traveled,
                    learning_rate=learning_rate,
                    exploration_rate=explore_rate
                )
                
                print("Episode %d finished after %i time steps with total reward = %f. Checkpoints: %d, Exploration: %.4f"
                      % (episode, t, total_reward, checkpoints_reached, explore_rate))
                break
        
        # CRITICAL: Performance monitoring and epsilon reset logic
        performance_window.append(total_reward)
        if len(performance_window) > 100:  # Keep window of last 100 episodes
            performance_window.pop(0)
        
        # Track best performance
        if total_reward > best_performance_reward:
            best_performance_reward = total_reward
            best_performance_episode = episode
            performance_decline_counter = 0
        
        # Check for performance decline (every 50 episodes after episode 1000)
        if episode > 1000 and episode % 50 == 0 and len(performance_window) >= 50:
            recent_avg = np.mean(performance_window[-50:])  # Last 50 episodes
            overall_avg = np.mean(performance_window)       # Last 100 episodes
            
            # Detect significant performance decline
            if recent_avg < overall_avg * 0.85:  # 15% worse than overall average
                performance_decline_counter += 1
                
                # Reset epsilon if performance has been declining
                if performance_decline_counter >= 2 and (episode - last_reset_episode) > 200:
                    # Reset to optimal exploration range from your report (0.05-0.08)
                    old_explore_rate = explore_rate
                    explore_rate = random.uniform(0.05, 0.08)  # Reset to optimal range
                    last_reset_episode = episode
                    performance_decline_counter = 0
                    
                    print(f"\n🔄 EPSILON RESET at Episode {episode}!")
                    print(f"   Performance decline detected: {recent_avg:.1f} vs {overall_avg:.1f}")
                    print(f"   Epsilon: {old_explore_rate:.4f} → {explore_rate:.4f}")
                    print(f"   Best performance was {best_performance_reward:.1f} at episode {best_performance_episode}")
                    print(f"   Resetting exploration to recover performance!\n")
            else:
                performance_decline_counter = 0
                
        # Update parameters (but don't override if we just reset epsilon)
        if episode != last_reset_episode:
            explore_rate = get_explore_rate(episode)
        learning_rate = get_learning_rate(episode)

def get_explore_rate(t):
    # Based on your report: optimal range 0.0100 - 0.0978
    # Slower decay to stay in optimal range longer
    return max(MIN_EXPLORE_RATE, min(0.1, 1.0 - math.log10((t+1)/(DECAY_FACTOR*1.5))))

def get_learning_rate(t):
    return max(MIN_LEARNING_RATE, min(0.8, 1.0 - math.log10((t+1)/DECAY_FACTOR)))

def select_action(state, explore_rate):
    if random.random() < explore_rate:
        action = env.action_space.sample()
    else:
        action = int(np.argmax(q_table[state]))
    return action

def state_to_bucket(state):
    bucket_indice = []
    for i in range(len(state)):
        if state[i] <= STATE_BOUNDS[i][0]:
            bucket_index = 0
        elif state[i] >= STATE_BOUNDS[i][1]:
            bucket_index = NUM_BUCKETS[i] - 1
        else:
            bound_width = STATE_BOUNDS[i][1] - STATE_BOUNDS[i][0]
            offset = (NUM_BUCKETS[i]-1)*STATE_BOUNDS[i][0]/bound_width
            scaling = (NUM_BUCKETS[i]-1)/bound_width
            bucket_index = int(round(scaling*state[i] - offset))
        bucket_indice.append(bucket_index)
    return tuple(bucket_indice)

def load_data(file):
    np_load_old = np.load
    np.load = lambda *a,**k: np_load_old(*a, allow_pickle=True, **k)
    data = np.load(file)
    np.load = np_load_old
    return data

if __name__ == "__main__":
    env = gym.make("Pyrace-v0").unwrapped
    NUM_BUCKETS = tuple((env.observation_space.high + np.ones(env.observation_space.shape)).astype(int))
    NUM_ACTIONS = env.action_space.n
    STATE_BOUNDS = list(zip(env.observation_space.low, env.observation_space.high))

    # Based on your report's optimal exploration range
    MIN_EXPLORE_RATE = 0.01  # Lower bound from your report
    MIN_LEARNING_RATE = 0.1
    DECAY_FACTOR = np.prod(NUM_BUCKETS, dtype=float) / 10.0
    print(f"Epsilon Reset Strategy - Decay Factor: {DECAY_FACTOR}")
    print(f"Optimal Exploration Range: {MIN_EXPLORE_RATE} - 0.0978 (from your report)")

    NUM_EPISODES = 9999999
    MAX_T = 2000
    SAVE_EVERY = 1000

    q_table = np.zeros(NUM_BUCKETS + (NUM_ACTIONS,), dtype=float)
    CHECKPOINT_DIR = 'checkpoints'
    
    # Load the successful 2000-episode model
    print("=== LOADING THE SUCCESSFUL 2000-EPISODE MODEL ===")
    successful_q_table = os.path.join(CHECKPOINT_DIR, 'q_table_2000.npy')
    successful_memory = os.path.join(CHECKPOINT_DIR, 'memory_2000.npy')
    
    if os.path.exists(successful_q_table):
        q_table = np.load(successful_q_table)
        print(f"✅ Loaded SUCCESSFUL q_table from {successful_q_table}")
        print(f"   Q-table stats: {np.count_nonzero(q_table)} trained states")
    
    if os.path.exists(successful_memory):
        try:
            memory_data = load_data(successful_memory)
            env.memory.extend(memory_data)
            print(f"✅ Loaded SUCCESSFUL memory from {successful_memory}")
            print(f"   Memory: {len(memory_data)} experiences loaded")
        except Exception as e:
            print(f"❌ Could not load successful memory: {e}")
    
    print("=== EPSILON RESET STRATEGY ACTIVE ===")
    print("Will monitor performance and reset epsilon when decline is detected!")

    # Graceful shutdown handler
    def signal_handler(sig, frame):
        print("\nInterrupted — saving q_table, memory, and metrics to checkpoints/")
        np.save(os.path.join(CHECKPOINT_DIR, 'q_table_interrupt.npy'), q_table)
        try:
            env.save_memory(os.path.join(CHECKPOINT_DIR, 'memory_interrupt.npy'))
        except Exception:
            np.save(os.path.join(CHECKPOINT_DIR, 'memory_interrupt.npy'), np.array(env.memory, dtype=object), allow_pickle=True)
        
        metrics_tracker.save_metrics('metrics_interrupt.json')
        visualizer.save_current_plot('training_interrupt.png')
        print("Training interrupted, all progress saved!")
        sys.exit(0)

    import signal
    signal.signal(signal.SIGINT, signal_handler)

    try:
        simulate()
    except KeyboardInterrupt:
        signal_handler(None, None)