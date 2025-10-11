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
    global metrics_tracker, visualizer, episode_speeds, episode_progress
    metrics_tracker = MetricsTracker(save_dir='metrics', window_size=100)
    visualizer = RealTimeVisualizer(metrics_tracker, update_interval=2000)
    episode_speeds = []  # Track speed progress
    episode_progress = []  # Track race progress
    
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

        # RACING ENHANCEMENT: Dynamic exploration based on performance type
        explore_rate = get_racing_explore_rate(episode, total_reward)

        # Track episode-specific metrics
        episode_distance = 0
        episode_checkpoints = 0
        episode_time = 0
        speed_bonus_total = 0

        for t in range(MAX_T):
            # RACING ENHANCEMENT: Racing-optimized action selection
            action = select_racing_action(state_0, explore_rate, episode, t)
            
            obv, base_reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            
            # RACING ENHANCEMENT: Comprehensive reward shaping
            enhanced_reward = calculate_racing_reward(
                base_reward, env, t, episode, 
                episode_checkpoints, episode_distance
            )
            
            env.remember(state_0, action, enhanced_reward, state, done)
            total_reward += enhanced_reward

            # RACING ENHANCEMENT: Performance-adaptive learning rate
            current_learning_rate = get_racing_learning_rate(episode, enhanced_reward, learning_rate, t)

            # Update Q-table with enhanced reward
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += current_learning_rate * (enhanced_reward + discount_factor * (best_q) - q_table[state_0 + (action,)])

            # Track racing metrics
            episode_distance = env.pyrace.car.distance
            episode_checkpoints = env.pyrace.car.current_check
            episode_time = t

            current_q_values = q_table[state_0]
            metrics_tracker.step(enhanced_reward, current_q_values)

            state_0 = state
            env.render()
            
            if done or t >= MAX_T - 1:
                done_reason = 'goal' if env.pyrace.car.goal else ('collision' if not env.pyrace.car.is_alive else 'timeout')
                checkpoints_reached = env.pyrace.car.current_check
                distance_traveled = env.pyrace.car.distance
                
                # Calculate racing performance metrics
                avg_speed = distance_traveled / (t + 1) if t > 0 else 0
                episode_speeds.append(avg_speed)
                episode_progress.append(checkpoints_reached)
                
                metrics_tracker.end_episode(
                    done_reason=done_reason,
                    checkpoints_reached=checkpoints_reached,
                    distance=distance_traveled,
                    learning_rate=current_learning_rate,
                    exploration_rate=explore_rate
                )
                
                # RACING ENHANCEMENT: Performance feedback
                if episode % 100 == 0:
                    recent_speeds = episode_speeds[-50:] if len(episode_speeds) >= 50 else episode_speeds
                    recent_progress = episode_progress[-50:] if len(episode_progress) >= 50 else episode_progress
                    avg_speed = np.mean(recent_speeds) if recent_speeds else 0
                    avg_progress = np.mean(recent_progress) if recent_progress else 0
                    
                    print(f"Episode {episode}: Reward={total_reward:.1f}, Speed={avg_speed:.2f}, "
                          f"Progress={avg_progress:.2f}, Exploration={explore_rate:.4f}")
                else:
                    print(f"Episode {episode} finished after {t} time steps with total reward = {total_reward:.2f}")
                break

        # Update parameters with racing-specific strategies
        explore_rate = get_racing_explore_rate(episode, total_reward)
        learning_rate = get_racing_learning_rate(episode, total_reward, learning_rate, episode_time)

def calculate_racing_reward(base_reward, env, timestep, episode, checkpoints, distance):
    """Enhanced reward function specifically designed for racing performance."""
    
    car = env.pyrace.car
    enhanced_reward = base_reward
    
    # RACING ENHANCEMENT 1: Speed reward (encourage faster driving)
    if car.speed > 5:  # Reward for maintaining good speed
        speed_bonus = (car.speed - 5) * 2  # Bonus for speed above 5
        enhanced_reward += speed_bonus
    
    # RACING ENHANCEMENT 2: Progress reward (encourage forward movement)
    if timestep > 0:
        distance_bonus = min(50, distance / timestep)  # Reward for distance per timestep
        enhanced_reward += distance_bonus
    
    # RACING ENHANCEMENT 3: Checkpoint efficiency reward
    if checkpoints > 0 and timestep > 0:
        checkpoint_efficiency = (checkpoints * 1000) / timestep  # Reward fast checkpoint reaching
        enhanced_reward += checkpoint_efficiency
    
    # RACING ENHANCEMENT 4: Straight-line penalty (discourage boring driving)
    if episode > 1000:  # Only apply after basic learning
        # Penalize if car is going too straight for too long
        if abs(car.angle) < 5 and car.speed < 7:  # Going straight but slow
            enhanced_reward -= 20  # Penalty for conservative driving
    
    # RACING ENHANCEMENT 5: Corner taking reward
    if car.speed > 6 and abs(car.angle) > 10:  # Fast cornering
        enhanced_reward += 30  # Reward for aggressive but controlled driving
    
    # RACING ENHANCEMENT 6: Survival bonus with diminishing returns
    if timestep > 100:
        survival_bonus = min(100, math.log(timestep) * 10)  # Logarithmic survival bonus
        enhanced_reward += survival_bonus
    
    return enhanced_reward

def select_racing_action(state, explore_rate, episode, timestep):
    """Racing-optimized action selection with strategic exploration."""
    
    if random.random() < explore_rate:
        # RACING ENHANCEMENT: Intelligent exploration
        if episode > 1000:
            # Bias exploration towards steering actions (more racing-like)
            if random.random() < 0.6:  # 60% chance for steering
                action = random.choice([1, 2])  # Turn left or right
            else:
                action = 0  # Accelerate
        else:
            action = env.action_space.sample()  # Random during early learning
    else:
        # Greedy action with racing-oriented tie-breaking
        q_values = q_table[state]
        max_q = np.max(q_values)
        
        # If multiple actions have similar Q-values, prefer steering
        if episode > 1000:
            best_actions = np.where(q_values >= max_q - 0.1)[0]  # Actions within 0.1 of best
            if len(best_actions) > 1:
                # Prefer steering actions if available
                steering_actions = [a for a in best_actions if a in [1, 2]]
                if steering_actions:
                    action = random.choice(steering_actions)
                else:
                    action = int(np.argmax(q_values))
            else:
                action = int(np.argmax(q_values))
        else:
            action = int(np.argmax(q_values))
    
    return action

def get_racing_explore_rate(episode, current_reward):
    """Racing-specific exploration rate that encourages continued racing improvement."""
    
    # Base exploration rate with slower decay
    base_rate = max(MIN_EXPLORE_RATE, min(0.8, 1.0 - math.log10((episode+1)/(DECAY_FACTOR*2))))
    
    # RACING ENHANCEMENT 1: Speed-based exploration
    if episode > 1000 and len(episode_speeds) >= 20:
        recent_speeds = episode_speeds[-20:]
        avg_speed = np.mean(recent_speeds)
        
        # If speed is too low, increase exploration
        if avg_speed < 3:  # Slow driving
            base_rate = min(0.4, base_rate * 3)  # Triple exploration
            if episode % 100 == 0:
                print(f"Episode {episode}: Low speed detected ({avg_speed:.2f}), boosting exploration to {base_rate:.4f}")
    
    # RACING ENHANCEMENT 2: Progress-based exploration
    if episode > 1000 and len(episode_progress) >= 20:
        recent_progress = episode_progress[-20:]
        avg_progress = np.mean(recent_progress)
        
        # If not making good progress through checkpoints, increase exploration
        if avg_progress < 2:  # Not reaching many checkpoints
            base_rate = min(0.3, base_rate * 2)  # Double exploration
    
    # RACING ENHANCEMENT 3: Performance stagnation detection
    if episode > 500 and len(metrics_tracker.episode_rewards) >= 50:
        recent_rewards = metrics_tracker.episode_rewards[-50:]
        reward_std = np.std(recent_rewards)
        
        # If rewards are too stable (not improving), increase exploration
        if reward_std < 200:  # Very stable rewards indicate stagnation
            base_rate = min(0.25, base_rate * 1.5)
    
    # RACING ENHANCEMENT 4: Periodic racing exploration bursts
    if episode > 1500:
        burst_cycle = 300
        cycle_pos = (episode - 1500) % burst_cycle
        if cycle_pos < 30:  # First 30 episodes of each cycle
            base_rate = max(base_rate, 0.2)  # Minimum 20% exploration during bursts
    
    return base_rate

def get_racing_learning_rate(episode, current_reward, base_learning_rate, episode_length):
    """Racing-optimized learning rate that adapts to performance and racing metrics."""
    
    # Base learning rate with slower decay for sustained learning
    base_rate = max(MIN_LEARNING_RATE, min(0.8, 1.0 - math.log10((episode+1)/(DECAY_FACTOR*3))))
    
    # RACING ENHANCEMENT 1: Performance-based learning rate
    if episode > 100 and len(metrics_tracker.episode_rewards) >= 20:
        recent_avg = np.mean(metrics_tracker.episode_rewards[-20:])
        if current_reward < recent_avg * 0.8:  # Significant performance drop
            base_rate = min(0.6, base_rate * 2)  # Double learning rate
    
    # RACING ENHANCEMENT 2: Episode length adaptive learning
    if episode_length < 50:  # Very short episodes (early crashes)
        base_rate = min(0.7, base_rate * 1.5)  # Increase learning from crashes
    elif episode_length > 500:  # Very long episodes
        base_rate = max(base_rate * 0.8, 0.15)  # Slightly reduce but maintain minimum
    
    # RACING ENHANCEMENT 3: Never let learning rate go too low
    return max(0.15, base_rate)  # Always maintain at least 15% learning rate

# Standard functions with racing enhancements
def get_explore_rate(t):
    return max(MIN_EXPLORE_RATE, min(0.8, 1.0 - math.log10((t+1)/(DECAY_FACTOR*2))))

def get_learning_rate(t):
    return max(MIN_LEARNING_RATE, min(0.8, 1.0 - math.log10((t+1)/(DECAY_FACTOR*3))))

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

    # RACING OPTIMIZED: Parameters tuned for racing performance
    MIN_EXPLORE_RATE = 0.03  # Higher minimum for continued racing exploration
    MIN_LEARNING_RATE = 0.15  # Higher minimum for sustained racing learning
    DECAY_FACTOR = np.prod(NUM_BUCKETS, dtype=float) / 10.0
    print(f"Racing-Optimized Decay Factor: {DECAY_FACTOR}")

    NUM_EPISODES = 9999999
    MAX_T = 2000

    q_table = np.zeros(NUM_BUCKETS + (NUM_ACTIONS,), dtype=float)
    CHECKPOINT_DIR = 'checkpoints'
    SAVE_EVERY = 1000
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Load existing progress
    q_files = [f for f in glob.glob(os.path.join(CHECKPOINT_DIR, 'q_table_*.npy')) if 'interrupt' not in os.path.basename(f)]
    if q_files:
        q_files.sort(key=lambda x: os.path.getmtime(x))
        try:
            q_table = np.load(q_files[-1])
            print('Loaded q_table from', q_files[-1])
        except Exception as e:
            print('Failed to load q_table:', e)

    mem_files = [f for f in glob.glob(os.path.join(CHECKPOINT_DIR, 'memory_*.npy')) if 'interrupt' not in os.path.basename(f)]
    if mem_files:
        mem_files.sort(key=lambda x: os.path.getmtime(x))
        try:
            env.memory = list(np.load(mem_files[-1], allow_pickle=True))
            print('Loaded memory from', mem_files[-1])
        except Exception as e:
            print('Failed to load memory:', e)

    try:
        simulate()
    except KeyboardInterrupt:
        print('\nInterrupted — saving racing-optimized training progress...')
        try:
            np.save(os.path.join(CHECKPOINT_DIR, 'q_table_interrupt.npy'), q_table)
        except Exception as e:
            print('Failed to save q_table:', e)
        try:
            np.save(os.path.join(CHECKPOINT_DIR, 'memory_interrupt.npy'), np.array(env.memory, dtype=object), allow_pickle=True)
        except Exception as e:
            print('Failed to save memory:', e)
        
        try:
            if 'metrics_tracker' in globals():
                metrics_tracker.save_metrics('metrics_interrupt.json')
                print('Racing metrics saved to metrics_interrupt.json')
        except Exception as e:
            print('Failed to save metrics:', e)
        
        try:
            if 'visualizer' in globals():
                visualizer.save_current_plot('training_interrupt.png')
                print('Final racing visualization saved to reports/training_interrupt.png')
        except Exception as e:
            print('Failed to save visualization:', e)
        
        raise