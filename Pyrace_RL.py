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

        if episode >= threshold:
            explore_rate = 0.01

        for t in range(MAX_T):
            action = select_action(state_0, explore_rate)
            obv, reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            env.remember(state_0, action, reward, state, done)
            total_reward += reward

            # Update the Q based on the result
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (reward + discount_factor * (best_q) - q_table[state_0 + (action,)])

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
                    learning_rate=learning_rate,
                    exploration_rate=explore_rate
                )
                
                print("Episode %d finished after %i time steps with total reward = %f."
                      % (episode, t, total_reward))
                break
        # Update parameters
        explore_rate = get_explore_rate(episode)
        learning_rate = get_learning_rate(episode)

def load_and_play():
    print("Start loading history")
    history_list = ['30000.npy']

    # load data from history file
    print("Start updating q_table")
    discount_factor = 0.99
    for list in history_list:
        history = load_data(list)
        learning_rate = get_learning_rate(0)
        print(list)
        file_size = len(history)
        print("file size : " + str(file_size))
        i = 0
        for data in history:
            state_0, action, reward, state, done = data
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (reward + discount_factor * (best_q) - q_table[state_0 + (action,)])
            if done == True:
                i += 1
                learning_rate = get_learning_rate(i)

    print("Updating q_table is complete")


    # play game
    env.set_view(True)
    reward_count = 0
    for episode in range(NUM_EPISODES):
        obv = env.reset()
        state_0 = state_to_bucket(obv)
        total_reward = 0
        for t in range(MAX_T):
            action = select_action(state_0, 0.01)
            obv, reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            total_reward += reward
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (reward + discount_factor * (best_q) - q_table[state_0 + (action,)])
            state_0 = state
            env.render()
            if done or t >= MAX_T - 1:
                print("Episode %d finished after %i time steps with total reward = %f."
                      % (episode, t, total_reward))
                break
        if total_reward >= 1000:
            reward_count += 1
        else:
            reward_count = 0

        if reward_count >= 10:
            env.set_view(True)

        learning_rate = get_learning_rate(i + episode)


def load_and_simulate():
    print("Start loading history")
    history_list = ['30000.npy']

    # load data from history file
    print("Start updating q_table")
    discount_factor = 0.99
    i = 0
    for list in history_list:
        history = load_data(list)
        learning_rate = get_learning_rate(0)
        print(list)
        file_size = len(history)
        print("file size : " + str(file_size))
        for data in history:
            state_0, action, reward, state, done = data
            env.remember(state_0, action, reward, state, done)
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (reward + discount_factor * (best_q) - q_table[state_0 + (action,)])
            if done == True:
                i += 1
                learning_rate = get_learning_rate(i)

    print("Updating q_table is complete")


    # simulate
    env.set_view(False)
    for episode in range(NUM_EPISODES):
        obv = env.reset()
        state_0 = state_to_bucket(obv)
        total_reward = 0

        if episode > 3000 and episode <= 3010:
            if episode == 3001:
                env.save_memory('3000_aft')
            env.set_view(True)
        elif episode > 5000 and episode <= 5010:
            if episode == 5001:
                env.save_memory('5000_aft')
            env.set_view(True)

        for t in range(MAX_T):
            action = select_action(state_0, 0.01)
            obv, reward, done, _ = env.step(action)
            state = state_to_bucket(obv)
            env.remember(state_0, action, reward, state, done)
            state_0 = state
            total_reward += reward
            best_q = np.amax(q_table[state])
            q_table[state_0 + (action,)] += learning_rate * (reward + discount_factor * (best_q) - q_table[state_0 + (action,)])
            env.render()
            if done or t >= MAX_T - 1:
                print("Episode %d finished after %i time steps with total reward = %f."
                      % (episode, t, total_reward))
                break

        learning_rate = get_learning_rate(i + episode)



def select_action(state, explore_rate):
    if random.random() < explore_rate:
        action = env.action_space.sample()
    else:
        action = int(np.argmax(q_table[state]))
    return action

def get_explore_rate(t):
    return max(MIN_EXPLORE_RATE, min(0.8, 1.0 - math.log10((t+1)/DECAY_FACTOR)))

def get_learning_rate(t):
    return max(MIN_LEARNING_RATE, min(0.8, 1.0 - math.log10((t+1)/DECAY_FACTOR)))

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

    MIN_EXPLORE_RATE = 0.001
    MIN_LEARNING_RATE = 0.2
    DECAY_FACTOR = np.prod(NUM_BUCKETS, dtype=float) / 10.0
    print(DECAY_FACTOR)

    NUM_EPISODES = 9999999
    MAX_T = 2000
    #MAX_T = np.prod(NUM_BUCKETS, dtype=int) * 100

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
    #load_and_play()