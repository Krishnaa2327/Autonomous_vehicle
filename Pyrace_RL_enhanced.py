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
    training_done = False
    threshold = 1000
    
    # Initialize metrics tracking
    global metrics_tracker, visualizer
    metrics_tracker = MetricsTracker(save_dir='metrics', window_size=100)
    visualizer = RealTimeVisualizer(metrics_tracker, update_interval=2000)  # Update every 2 seconds
    
    # Note: Visualization will be available but not auto-started due to threading issues
    # You can manually start it by calling visualizer.start_animation() if needed
    
    env.set_view(True)
    for episode in range(NUM_EPISODES):
        # Start episode tracking
        metrics_tracker.start_episode(episode)
        
        total_rewards.append(total_reward)
        if episode == 50000:
            # Save comprehensive metrics and visualization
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
            
            # Save metrics checkpoint
            metrics_tracker.save_metrics(f'metrics_checkpoint_{episode}.json')
            visualizer.save_current_plot(f'progress_checkpoint_{episode}.png')

        obv = env.reset()
        state_0 = state_to_bucket(obv)
        total_reward = 0

        # ENHANCED: Dynamic exploration strategy
        if episode >= threshold:
            # Instead of fixed low exploration, use adaptive exploration
            if episode % 500 == 0:  # Exploration boost every 500 episodes
                explore_rate = max(0.1, explore_rate + 0.05)  # Temporary exploration boost
                print(f"Exploration boost at episode {episode}: {explore_rate:.4f}")
            else:
                explore_rate = max(MIN_EXPLORE_RATE, get_explore_rate(episode))
        else:
            explore_rate = get_explore_rate(episode)

        for t in range(MAX_T):
            # ENHANCED: Epsilon-greedy with curiosity bonus
            action = select_action_enhanced(state_0, explore_rate, episode)
            
            obv, reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            env.remember(state_0, action, reward, state, done)
            total_reward += reward

            # ENHANCED: Adaptive learning rate
            current_learning_rate = get_adaptive_learning_rate(episode, total_reward, learning_rate)

            # Update the Q based on the result
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += current_learning_rate * (reward + discount_factor * (best_q) - q_table[state_0 + (action,)])

            # Track step in metrics
            current_q_values = q_table[state_0]
            metrics_tracker.step(reward, current_q_values)

            # Setting up for the next iteration
            state_0 = state
            env.render()
            if done or t >= MAX_T - 1:
                # Determine done reason and track metrics
                done_reason = 'goal' if env.pyrace.car.goal else ('collision' if not env.pyrace.car.is_alive else 'timeout')
                checkpoints_reached = env.pyrace.car.current_check
                distance_traveled = env.pyrace.car.distance
                
                metrics_tracker.end_episode(
                    done_reason=done_reason,
                    checkpoints_reached=checkpoints_reached,
                    distance=distance_traveled,
                    learning_rate=current_learning_rate,
                    exploration_rate=explore_rate
                )
                
                print("Episode %d finished after %i time steps with total reward = %f."
                      % (episode, t, total_reward))
                break
        # Update parameters with enhanced strategies
        explore_rate = get_enhanced_explore_rate(episode, total_reward)
        learning_rate = get_enhanced_learning_rate(episode, total_reward)

def select_action_enhanced(state, explore_rate, episode):
    """Enhanced action selection with curiosity and performance-based exploration."""
    
    # Standard epsilon-greedy
    if random.random() < explore_rate:
        action = env.action_space.sample()
    else:
        # ENHANCEMENT: Add small random noise to Q-values to prevent getting stuck
        q_values = q_table[state] + np.random.normal(0, 0.01, q_table[state].shape)
        action = int(np.argmax(q_values))
    
    return action

def get_adaptive_learning_rate(episode, current_reward, base_learning_rate):
    """Adaptive learning rate based on performance."""
    
    # If performance is declining, increase learning rate to adapt faster
    if episode > 100:
        recent_avg = np.mean(metrics_tracker.episode_rewards[-50:]) if len(metrics_tracker.episode_rewards) >= 50 else current_reward
        if current_reward < recent_avg * 0.9:  # Performance dropped by 10%
            return min(0.5, base_learning_rate * 1.5)  # Increase learning rate
    
    return base_learning_rate

def get_enhanced_explore_rate(episode, current_reward):
    """Enhanced exploration rate that adapts to performance."""
    
    # Base exploration rate
    base_rate = max(MIN_EXPLORE_RATE, min(0.8, 1.0 - math.log10((episode+1)/DECAY_FACTOR)))
    
    # ENHANCEMENT 1: Performance-based exploration
    if episode > 100:
        recent_rewards = metrics_tracker.episode_rewards[-20:] if len(metrics_tracker.episode_rewards) >= 20 else [current_reward]
        recent_avg = np.mean(recent_rewards)
        
        # If performance is stagnating or declining, increase exploration
        if len(recent_rewards) >= 10:
            trend = np.polyfit(range(len(recent_rewards)), recent_rewards, 1)[0]
            if trend < -10:  # Declining trend
                base_rate = min(0.3, base_rate * 2.0)  # Double exploration
                print(f"Episode {episode}: Declining performance detected, increasing exploration to {base_rate:.4f}")
    
    # ENHANCEMENT 2: Cyclical exploration
    if episode > 1000:
        cycle_length = 200
        cycle_position = (episode - 1000) % cycle_length
        if cycle_position < 20:  # First 20 episodes of each cycle
            base_rate = max(base_rate, 0.15)  # Minimum 15% exploration
    
    return base_rate

def get_enhanced_learning_rate(episode, current_reward):
    """Enhanced learning rate that maintains adaptability."""
    
    # Base learning rate with slower decay
    base_rate = max(MIN_LEARNING_RATE, min(0.8, 1.0 - math.log10((episode+1)/(DECAY_FACTOR*2))))  # Slower decay
    
    # ENHANCEMENT: Never let learning rate go below a minimum threshold
    return max(0.1, base_rate)  # Always maintain at least 10% learning rate

def select_action(state, explore_rate):
    if random.random() < explore_rate:
        action = env.action_space.sample()
    else:
        action = int(np.argmax(q_table[state]))
    return action

def get_explore_rate(t):
    # ENHANCED: Slower exploration decay
    return max(MIN_EXPLORE_RATE, min(0.8, 1.0 - math.log10((t+1)/(DECAY_FACTOR*1.5))))

def get_learning_rate(t):
    # ENHANCED: Slower learning rate decay
    return max(MIN_LEARNING_RATE, min(0.8, 1.0 - math.log10((t+1)/(DECAY_FACTOR*2))))

def state_to_bucket(state):
    bucket_indice = []
    for i in range(len(state)):
        if state[i] <= STATE_BOUNDS[i][0]:
            bucket_index = 0
        elif state[i] >= STATE_BOUNDS[i][1]:
            bucket_index = NUM_BUCKETS[i] - 1
        else:
            # Mapping the state bounds to the bucket array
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

    # ENHANCED: Better exploration and learning parameters
    MIN_EXPLORE_RATE = 0.02  # Increased from 0.001
    MIN_LEARNING_RATE = 0.1  # Increased from 0.2 but with minimum threshold
    DECAY_FACTOR = np.prod(NUM_BUCKETS, dtype=float) / 10.0
    print(f"Decay Factor: {DECAY_FACTOR}")

    NUM_EPISODES = 9999999
    MAX_T = 2000

    q_table = np.zeros(NUM_BUCKETS + (NUM_ACTIONS,), dtype=float)
    # checkpoint config
    CHECKPOINT_DIR = 'checkpoints'
    SAVE_EVERY = 1000
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # try load most recent q_table by modification time, excluding *_interrupt.npy
    q_files = [f for f in glob.glob(os.path.join(CHECKPOINT_DIR, 'q_table_*.npy')) if 'interrupt' not in os.path.basename(f)]
    if q_files:
        q_files.sort(key=lambda x: os.path.getmtime(x))
        try:
            q_table = np.load(q_files[-1])
            print('Loaded q_table from', q_files[-1])
        except Exception as e:
            print('Failed to load q_table:', e)

    # try load most recent memory by modification time, excluding *_interrupt.npy
    mem_files = [f for f in glob.glob(os.path.join(CHECKPOINT_DIR, 'memory_*.npy')) if 'interrupt' not in os.path.basename(f)]
    if mem_files:
        mem_files.sort(key=lambda x: os.path.getmtime(x))
        try:
            env.memory = list(np.load(mem_files[-1], allow_pickle=True))
            print('Loaded memory from', mem_files[-1])
        except Exception as e:
            print('Failed to load memory:', e)
            bad = mem_files[-1] + '.bad'
            try:
                os.replace(mem_files[-1], bad)
                print('Renamed bad memory file to', bad)
            except Exception:
                print('Please remove corrupted memory file:', mem_files[-1])

    try:
        simulate()
    except KeyboardInterrupt:
        print('\nInterrupted — saving q_table, memory, and metrics to checkpoints/')
        try:
            np.save(os.path.join(CHECKPOINT_DIR, 'q_table_interrupt.npy'), q_table)
        except Exception as e:
            print('Failed to save q_table:', e)
        try:
            np.save(os.path.join(CHECKPOINT_DIR, 'memory_interrupt.npy'), np.array(env.memory, dtype=object), allow_pickle=True)
        except Exception as e:
            print('Failed to save memory:', e)
        
        # Save metrics and final visualization
        try:
            if 'metrics_tracker' in globals():
                metrics_tracker.save_metrics('metrics_interrupt.json')
                print('Metrics saved to metrics_interrupt.json')
        except Exception as e:
            print('Failed to save metrics:', e)
        
        try:
            if 'visualizer' in globals():
                visualizer.save_current_plot('training_interrupt.png')
                print('Final visualization saved to reports/training_interrupt.png')
        except Exception as e:
            print('Failed to save visualization:', e)
        
        raise