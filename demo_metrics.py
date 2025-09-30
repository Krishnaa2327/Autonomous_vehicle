#!/usr/bin/env python3
"""
Demo script to test the metrics and visualization system.
This creates sample training data to demonstrate the functionality.
"""

import numpy as np
import time
from metrics_tracker import MetricsTracker
from visualization import RealTimeVisualizer, StaticVisualizer
from performance_analysis import PerformanceAnalyzer

def generate_sample_training_data():
    """Generate realistic sample training data for demonstration."""
    print("Generating sample training data...")
    
    # Initialize metrics tracker
    metrics_tracker = MetricsTracker(save_dir='demo_metrics', window_size=50)
    
    # Simulate training for 500 episodes
    num_episodes = 500
    
    for episode in range(num_episodes):
        metrics_tracker.start_episode(episode)
        
        # Simulate episode parameters
        learning_rate = max(0.1, 0.8 - episode * 0.001)
        exploration_rate = max(0.01, 0.9 - episode * 0.002)
        
        # Simulate episode progression
        episode_length = np.random.randint(20, 200)
        total_reward = 0
        
        # Simulate improving performance over time
        base_performance = -5000 + episode * 10  # Gradual improvement
        noise = np.random.normal(0, 1000)  # Random variation
        
        for step in range(episode_length):
            # Simulate step reward (improving over time)
            step_reward = base_performance / episode_length + np.random.normal(0, 10)
            total_reward += step_reward
            
            # Simulate Q-values
            q_values = np.random.random(3) * (100 + episode)  # Improving Q-values
            
            metrics_tracker.step(step_reward, q_values)
        
        # Simulate episode ending conditions
        if episode > 100 and np.random.random() < min(0.3, episode / 2000):  # Increasing success rate
            done_reason = 'goal'
            checkpoints_reached = 6
            total_reward += 10000  # Success bonus
        elif np.random.random() < 0.7:
            done_reason = 'collision'
            checkpoints_reached = np.random.randint(0, 5)
        else:
            done_reason = 'timeout'
            checkpoints_reached = np.random.randint(1, 6)
        
        distance = np.random.randint(100, 2000) + episode * 2  # Improving distance
        
        metrics_tracker.end_episode(
            done_reason=done_reason,
            checkpoints_reached=checkpoints_reached,
            distance=distance,
            learning_rate=learning_rate,
            exploration_rate=exploration_rate
        )
        
        if episode % 50 == 0:
            print(f"Episode {episode}: Reward={total_reward:.1f}, Reason={done_reason}")
    
    # Save metrics
    metrics_file = metrics_tracker.save_metrics('demo_training_metrics.json')
    print(f"Demo metrics saved to: {metrics_file}")
    
    return metrics_tracker, metrics_file

def demo_static_visualization(metrics_file):
    """Demonstrate static visualization capabilities."""
    print("\n" + "="*60)
    print("DEMONSTRATING STATIC VISUALIZATION")
    print("="*60)
    
    # Load metrics and create visualizer
    analyzer = PerformanceAnalyzer(metrics_file=metrics_file)
    visualizer = StaticVisualizer(analyzer.metrics_data)
    
    # Create comprehensive report
    print("Creating comprehensive visualization report...")
    visualizer.create_comprehensive_report('demo_training_analysis.png')
    
    # Generate performance analysis
    print("Generating performance analysis report...")
    analyzer.generate_performance_report('demo_performance_report.txt')
    
    print("Static visualization demo completed!")

def demo_analysis_tools(metrics_file):
    """Demonstrate analysis tools."""
    print("\n" + "="*60)
    print("DEMONSTRATING ANALYSIS TOOLS")
    print("="*60)
    
    analyzer = PerformanceAnalyzer(metrics_file=metrics_file)
    
    # Learning curve analysis
    learning_analysis = analyzer.get_learning_curve_analysis()
    print("\n📈 Learning Curve Analysis:")
    print(f"  Total Episodes: {learning_analysis['total_episodes']}")
    print(f"  Initial Performance: {learning_analysis['initial_performance']:.2f}")
    print(f"  Final Performance: {learning_analysis['final_performance']:.2f}")
    print(f"  Peak Performance: {learning_analysis['peak_performance']:.2f}")
    print(f"  Improvement: {learning_analysis['improvement']:.2f}")
    
    # Exploration analysis
    exploration_analysis = analyzer.get_exploration_analysis()
    if exploration_analysis:
        print("\n🔍 Exploration Analysis:")
        print(f"  Exploration-Reward Correlation: {exploration_analysis['exploration_reward_correlation']:.4f}")
        print(f"  Statistical Significance: {exploration_analysis['correlation_p_value']:.4f}")
    
    # Efficiency analysis
    efficiency_analysis = analyzer.get_efficiency_analysis()
    sample_eff = efficiency_analysis['sample_efficiency']
    print("\n⚡ Efficiency Analysis:")
    print(f"  Success Rate: {sample_eff['success_rate']:.3f}")
    print(f"  Total Successes: {sample_eff['total_successes']}")
    if sample_eff['first_success_episode']:
        print(f"  First Success Episode: {sample_eff['first_success_episode']}")
    
    print("Analysis tools demo completed!")

def main():
    """Main demo function."""
    print("🎯 METRICS AND VISUALIZATION SYSTEM DEMO")
    print("="*60)
    print("This demo will:")
    print("1. Generate sample training data")
    print("2. Demonstrate static visualization")
    print("3. Show analysis tools")
    print("4. Create sample reports")
    print()
    
    input("Press Enter to start the demo...")
    
    # Generate sample data
    metrics_tracker, metrics_file = generate_sample_training_data()
    
    # Demo static visualization
    demo_static_visualization(metrics_file)
    
    # Demo analysis tools
    demo_analysis_tools(metrics_file)
    
    print("\n" + "="*60)
    print("DEMO COMPLETED! 🎉")
    print("="*60)
    print("Files created:")
    print("  - demo_metrics/demo_training_metrics.json (metrics data)")
    print("  - reports/demo_training_analysis.png (comprehensive visualization)")
    print("  - reports/demo_performance_report.txt (detailed analysis)")
    print()
    print("To analyze your own training data:")
    print("  python analyze_training.py                    # Interactive mode")
    print("  python analyze_training.py your_metrics.json  # Analyze specific file")
    print()
    print("To start training with metrics:")
    print("  python Pyrace_RL.py")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted. Goodbye! 👋")
    except Exception as e:
        print(f"\nDemo error: {e}")
        import traceback
        traceback.print_exc()