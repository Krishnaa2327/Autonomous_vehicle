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

def replay_memory_experiences(memory_data, num_replays=5):
    """Replay loaded memory experiences to reinforce past learning."""
    if not memory_data or len(memory_data) == 0:
        print("No memory data to replay")
        return
    
    print(f"Replaying {len(memory_data)} memory experiences ({num_replays} times each)...")
    
    replay_learning_rate = 0.5  # Higher learning rate for memory replay
    discount_factor = 0.99
    
    for replay_round in range(num_replays):
        random.shuffle(memory_data)  # Shuffle for better learning
        
        for i, experience in enumerate(memory_data):
            state_0, action, reward, next_state, done = experience
            
            # Skip invalid experiences
            if state_0 is None or next_state is None:
                continue
                
            try:
                # Convert states to bucket format if needed
                if isinstance(state_0, (list, np.ndarray)) and len(state_0) == 5:
                    state_0_bucket = state_to_bucket(state_0)
                else:
                    state_0_bucket = state_0
                    
                if isinstance(next_state, (list, np.ndarray)) and len(next_state) == 5:
                    next_state_bucket = state_to_bucket(next_state)
                else:
                    next_state_bucket = next_state
                
                # Update Q-table based on this experience
                if done:
                    target = reward  # Terminal state
                else:
                    target = reward + discount_factor * np.amax(q_table[next_state_bucket])
                
                current_q = q_table[state_0_bucket + (action,)]
                q_table[state_0_bucket + (action,)] += replay_learning_rate * (target - current_q)
                
            except (IndexError, ValueError, TypeError) as e:
                # Skip invalid experiences
                continue
    
    print(f"Memory replay completed! Processed {len(memory_data)} experiences {num_replays} times.")

def simulate():
    learning_rate = get_learning_rate(0)
    explore_rate = get_explore_rate(0)
    discount_factor = 0.99
    total_reward = 0
    total_rewards = []
    
    # Initialize metrics tracking
    global metrics_tracker, visualizer
    metrics_tracker = MetricsTracker(save_dir='metrics', window_size=100)
    visualizer = RealTimeVisualizer(metrics_tracker, update_interval=2000)
    
    # CRITICAL FIX: Replay loaded memory before starting new training
    if hasattr(env, 'memory') and len(env.memory) > 0:
        print(f"Found {len(env.memory)} loaded experiences. Replaying to refresh Q-table...")
        replay_memory_experiences(env.memory, num_replays=3)
        print("Memory replay completed. Q-table updated with past experiences.")
    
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
        
        # Experience replay during training (every 10 episodes)
        if episode % 10 == 0 and len(env.memory) > 100:
            mini_replay_experiences = random.sample(env.memory, min(50, len(env.memory)))
            replay_memory_experiences(mini_replay_experiences, num_replays=1)

        for t in range(MAX_T):
            action = select_action(state_0, explore_rate)
            obv, reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            
            # Enhanced reward shaping (simple version)
            enhanced_reward = calculate_simple_enhanced_reward(reward, env, t)
            
            env.remember(state_0, action, enhanced_reward, state, done)
            total_reward += enhanced_reward

            # Update Q-table
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (enhanced_reward + discount_factor * (best_q) - q_table[state_0 + (action,)])

            # Track metrics
            current_q_values = q_table[state_0]
            metrics_tracker.step(enhanced_reward, current_q_values)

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

def calculate_simple_enhanced_reward(base_reward, env, timestep):
    """Simple enhanced reward to encourage progress."""
    car = env.pyrace.car
    reward = base_reward
    
    # Small survival bonus
    if car.is_alive:
        reward += 1
    
    # Speed bonus
    if car.speed >= 5:
        reward += car.speed * 0.2
    
    # Distance bonus
    if car.distance > 0:
        reward += car.distance * 0.01
        
    # Crash penalty (less harsh than original)
    if not car.is_alive:
        reward -= 100  # Much less than original -10000
        
    return reward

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
    print(f"Memory-Enhanced Decay Factor: {DECAY_FACTOR}")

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
                print(f"Loaded {len(memory_data)} experiences from {latest_memory_file}")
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