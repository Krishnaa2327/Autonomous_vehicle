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
        
        # Track previous values for reward calculation
        prev_distance = 0
        prev_checkpoint = 0
        prev_alive_steps = 0

        for t in range(MAX_T):
            action = select_action(state_0, explore_rate)
            obv, base_reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            
            # FIXED REWARD SHAPING: Give continuous feedback
            enhanced_reward = calculate_enhanced_reward(
                base_reward, env, t, prev_distance, prev_checkpoint
            )
            
            env.remember(state_0, action, enhanced_reward, state, done)
            total_reward += enhanced_reward

            # Update Q-table
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (enhanced_reward + discount_factor * (best_q) - q_table[state_0 + (action,)])

            # Track metrics
            current_q_values = q_table[state_0]
            metrics_tracker.step(enhanced_reward, current_q_values)
            
            # Update tracking variables
            prev_distance = env.pyrace.car.distance
            prev_checkpoint = env.pyrace.car.current_check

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
                
                print("Episode %d finished after %i time steps with total reward = %f."
                      % (episode, t, total_reward))
                break
                
        # Update parameters
        explore_rate = get_explore_rate(episode)
        learning_rate = get_learning_rate(episode)

def calculate_enhanced_reward(base_reward, env, timestep, prev_distance, prev_checkpoint):
    """Enhanced reward function with proper continuous feedback."""
    
    car = env.pyrace.car
    reward = base_reward
    
    # REWARD 1: Survival bonus (small but consistent)
    if car.is_alive:
        reward += 1  # Small reward for staying alive each step
    
    # REWARD 2: Progress reward (distance covered)
    if car.distance > prev_distance:
        distance_progress = car.distance - prev_distance
        reward += distance_progress * 0.1  # Reward proportional to distance covered
    
    # REWARD 3: Checkpoint progress reward
    if car.current_check > prev_checkpoint:
        reward += 100  # Good bonus for reaching checkpoint
        
    # REWARD 4: Speed reward (encourage faster driving)
    if car.speed >= 5:
        reward += car.speed * 0.5  # Reward for maintaining good speed
    
    # REWARD 5: Checkpoint proximity reward
    if len(env.pyrace.car.radars) > 0:
        # Get current checkpoint position
        checkpoints = ((1200, 660), (1250, 120), (190, 200), (1030, 270), (250, 475), (650, 690))
        if car.current_check < len(checkpoints):
            target_checkpoint = checkpoints[car.current_check]
            car_pos = car.center
            
            # Calculate distance to checkpoint
            checkpoint_dist = math.sqrt(
                (target_checkpoint[0] - car_pos[0])**2 + 
                (target_checkpoint[1] - car_pos[1])**2
            )
            
            # Give small reward for getting closer to checkpoint
            if checkpoint_dist < 200:  # Within reasonable range
                proximity_bonus = (200 - checkpoint_dist) / 200 * 2  # Max 2 points
                reward += proximity_bonus
    
    # PENALTY 1: Collision penalty (keep original but less harsh)
    if not car.is_alive:
        reward -= 50  # Penalty for crashing but not overwhelming
    
    # PENALTY 2: Timeout penalty
    if timestep >= 1999:  # Close to MAX_T
        reward -= 10  # Small penalty for timeout
        
    return reward

# Standard Q-learning functions
def get_explore_rate(t):
    return max(MIN_EXPLORE_RATE, min(0.8, 1.0 - math.log10((t+1)/DECAY_FACTOR)))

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

    MIN_EXPLORE_RATE = 0.01
    MIN_LEARNING_RATE = 0.1
    DECAY_FACTOR = np.prod(NUM_BUCKETS, dtype=float) / 10.0
    print(f"Fixed Decay Factor: {DECAY_FACTOR}")

    NUM_EPISODES = 9999999
    MAX_T = 2000
    SAVE_EVERY = 1000

    q_table = np.zeros(NUM_BUCKETS + (NUM_ACTIONS,), dtype=float)
    CHECKPOINT_DIR = 'checkpoints'
    
    # Load existing model if available
    if os.path.exists(CHECKPOINT_DIR):
        checkpoint_files = glob.glob(os.path.join(CHECKPOINT_DIR, 'q_table_*.npy'))
        if checkpoint_files:
            latest_file = max(checkpoint_files, key=os.path.getctime)
            q_table = np.load(latest_file)
            print(f"Loaded q_table from {latest_file}")
            
        memory_files = glob.glob(os.path.join(CHECKPOINT_DIR, 'memory_*.npy'))
        if memory_files:
            latest_memory_file = max(memory_files, key=os.path.getctime)
            try:
                memory_data = load_data(latest_memory_file)
                env.memory.extend(memory_data)
                print(f"Loaded memory from {latest_memory_file}")
            except Exception as e:
                print(f"Could not load memory: {e}")
    else:
        os.makedirs(CHECKPOINT_DIR)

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