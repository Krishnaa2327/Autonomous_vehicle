#!/usr/bin/env python3
"""
Standalone script to analyze and visualize historical training data.

Usage:
    python analyze_training.py [metrics_file.json]
    python analyze_training.py --compare file1.json file2.json file3.json
    python analyze_training.py --report [metrics_file.json]
"""

import argparse
import sys
import os
import json
import glob
from datetime import datetime

# Import our analysis modules
from metrics_tracker import MetricsTracker
from visualization import StaticVisualizer
from performance_analysis import PerformanceAnalyzer


def find_latest_metrics_file():
    """Find the most recent metrics file."""
    metrics_files = glob.glob('metrics/*.json') + glob.glob('*.json')
    metrics_files = [f for f in metrics_files if 'metrics' in os.path.basename(f)]
    
    if not metrics_files:
        return None
    
    # Sort by modification time
    metrics_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return metrics_files[0]


def load_metrics_data(filepath):
    """Load metrics data from JSON file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


def analyze_single_file(filepath):
    """Analyze a single metrics file."""
    print(f"Analyzing training data from: {filepath}")
    print("=" * 60)
    
    # Load data
    metrics_data = load_metrics_data(filepath)
    if not metrics_data:
        return
    
    # Create analyzer and visualizer
    analyzer = PerformanceAnalyzer(metrics_data=metrics_data)
    visualizer = StaticVisualizer(metrics_data=metrics_data)
    
    # Generate comprehensive report
    report_filename = f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    analyzer.generate_performance_report(report_filename)
    
    # Create comprehensive visualization
    viz_filename = f"training_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    visualizer.create_comprehensive_report(viz_filename)
    
    # Display key statistics
    print("\nKEY STATISTICS:")
    print("-" * 30)
    
    rewards = metrics_data.get('episode_rewards', [])
    if rewards:
        print(f"Total Episodes: {len(rewards):,}")
        print(f"Average Reward: {sum(rewards)/len(rewards):.2f}")
        print(f"Best Reward: {max(rewards):.2f}")
        print(f"Success Rate: {len(metrics_data.get('success_episodes', [])) / len(rewards):.3f}")
        
        # Training stats
        stats = metrics_data.get('training_stats', {})
        if stats:
            print(f"Training Time: {stats.get('training_time', 0) / 3600:.2f} hours")
            print(f"Episodes/Hour: {stats.get('episodes_per_hour', 0):.1f}")


def compare_multiple_files(filepaths):
    """Compare multiple training runs."""
    print("COMPARING MULTIPLE TRAINING RUNS")
    print("=" * 60)
    
    if not filepaths:
        print("No files provided for comparison")
        return
    
    # Load the first file as primary
    primary_data = load_metrics_data(filepaths[0])
    if not primary_data:
        return
    
    analyzer = PerformanceAnalyzer(metrics_data=primary_data)
    
    # Compare with other files
    other_files = filepaths[1:]
    comparison_df = analyzer.compare_training_runs(other_files)
    
    # Save comparison results
    reports_dir = 'reports'
    os.makedirs(reports_dir, exist_ok=True)
    comparison_filename = f"training_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    comparison_filepath = os.path.join(reports_dir, comparison_filename)
    comparison_df.to_csv(comparison_filepath, index=False)
    print(f"\nComparison saved to: {comparison_filepath}")


def generate_detailed_report(filepath):
    """Generate a detailed analysis report."""
    print(f"Generating detailed report for: {filepath}")
    print("=" * 60)
    
    metrics_data = load_metrics_data(filepath)
    if not metrics_data:
        return
    
    analyzer = PerformanceAnalyzer(metrics_data=metrics_data)
    
    # Get detailed analyses
    learning_analysis = analyzer.get_learning_curve_analysis()
    exploration_analysis = analyzer.get_exploration_analysis()
    efficiency_analysis = analyzer.get_efficiency_analysis()
    
    # Print detailed results
    print("\nDETAILED ANALYSIS RESULTS:")
    print("=" * 40)
    
    if learning_analysis:
        print("\n📈 LEARNING CURVE ANALYSIS:")
        print(f"  • Total Episodes: {learning_analysis['total_episodes']:,}")
        print(f"  • Initial Performance: {learning_analysis['initial_performance']:.2f}")
        print(f"  • Final Performance: {learning_analysis['final_performance']:.2f}")
        print(f"  • Peak Performance: {learning_analysis['peak_performance']:.2f}")
        print(f"  • Total Improvement: {learning_analysis.get('improvement', 'N/A')}")
        print(f"  • Stability Score: {learning_analysis.get('stability_score', 'N/A')}")
        
        if learning_analysis.get('learning_phases'):
            print(f"  • Learning Phases: {len(learning_analysis['learning_phases'])}")
            for i, phase in enumerate(learning_analysis['learning_phases'][:3]):  # Show first 3
                print(f"    Phase {i+1}: Episodes {phase['start_episode']}-{phase['end_episode']} ({phase['trend']})")
    
    if exploration_analysis:
        print("\n🔍 EXPLORATION ANALYSIS:")
        print(f"  • Exploration-Reward Correlation: {exploration_analysis['exploration_reward_correlation']:.4f}")
        print(f"  • Statistical Significance: {exploration_analysis['correlation_p_value']:.4f}")
        if exploration_analysis.get('optimal_exploration_range'):
            opt_range = exploration_analysis['optimal_exploration_range']
            print(f"  • Optimal Exploration Range: {opt_range[0]:.4f} - {opt_range[1]:.4f}")
    
    if efficiency_analysis:
        sample_eff = efficiency_analysis.get('sample_efficiency')
        time_eff = efficiency_analysis.get('time_efficiency')
        conv_analysis = efficiency_analysis.get('convergence_analysis')
        
        print("\n⚡ EFFICIENCY ANALYSIS:")
        if sample_eff:
            print(f"  • Success Rate: {sample_eff['success_rate']:.3f}")
            print(f"  • First Success Episode: {sample_eff.get('first_success_episode', 'None')}")
            print(f"  • Learning Rate: {sample_eff.get('learning_rate', 'N/A')}")
        
        if time_eff:
            print(f"  • Training Time: {time_eff['total_training_time_hours']:.2f} hours")
            print(f"  • Episodes/Hour: {time_eff['episodes_per_hour']:.1f}")
        
        if conv_analysis:
            converged = conv_analysis['converged']
            print(f"  • Converged: {'Yes' if converged else 'No'}")
            if converged:
                print(f"  • Convergence Episode: {conv_analysis['convergence_episode']}")
    
    # Generate comprehensive report file
    reports_dir = 'reports'
    os.makedirs(reports_dir, exist_ok=True)
    report_filename = f"detailed_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    report_filepath = os.path.join(reports_dir, report_filename)
    analyzer.generate_performance_report(report_filepath)
    
    print(f"\n📄 Full report saved to: {report_filepath}")


def interactive_mode():
    """Interactive mode for exploring training data."""
    print("\n🎯 INTERACTIVE TRAINING ANALYSIS")
    print("=" * 50)
    
    # Find available metrics files
    metrics_files = glob.glob('metrics/*.json') + glob.glob('*metrics*.json')
    
    if not metrics_files:
        print("No metrics files found!")
        print("Make sure you have JSON files with training metrics.")
        return
    
    print("Available metrics files:")
    for i, filepath in enumerate(metrics_files):
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            episodes = len(data.get('episode_rewards', []))
            timestamp = data.get('metadata', {}).get('save_timestamp', 'Unknown')
            print(f"  {i+1}. {os.path.basename(filepath)} ({episodes:,} episodes, {timestamp})")
        except:
            print(f"  {i+1}. {os.path.basename(filepath)} (corrupted file)")
    
    print("\nWhat would you like to do?")
    print("  a) Analyze a single file")
    print("  b) Compare multiple files") 
    print("  c) Generate detailed report")
    print("  d) Quit")
    
    choice = input("\nEnter your choice (a/b/c/d): ").strip().lower()
    
    if choice == 'a':
        try:
            file_idx = int(input(f"Enter file number (1-{len(metrics_files)}): ")) - 1
            if 0 <= file_idx < len(metrics_files):
                analyze_single_file(metrics_files[file_idx])
            else:
                print("Invalid file number!")
        except ValueError:
            print("Invalid input!")
    
    elif choice == 'b':
        try:
            indices_input = input(f"Enter file numbers to compare (e.g., 1,2,3): ")
            indices = [int(x.strip()) - 1 for x in indices_input.split(',')]
            selected_files = [metrics_files[i] for i in indices if 0 <= i < len(metrics_files)]
            if len(selected_files) >= 2:
                compare_multiple_files(selected_files)
            else:
                print("Please select at least 2 files for comparison!")
        except (ValueError, IndexError):
            print("Invalid input!")
    
    elif choice == 'c':
        try:
            file_idx = int(input(f"Enter file number (1-{len(metrics_files)}): ")) - 1
            if 0 <= file_idx < len(metrics_files):
                generate_detailed_report(metrics_files[file_idx])
            else:
                print("Invalid file number!")
        except ValueError:
            print("Invalid input!")
    
    elif choice == 'd':
        print("Goodbye! 👋")
        return
    
    else:
        print("Invalid choice!")
        return
    
    # Ask if user wants to continue
    if input("\nAnalyze more data? (y/n): ").strip().lower() == 'y':
        interactive_mode()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze and visualize RL training metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_training.py                           # Interactive mode
  python analyze_training.py metrics.json             # Analyze single file
  python analyze_training.py --compare file1.json file2.json
  python analyze_training.py --report metrics.json    # Detailed report
        """
    )
    
    parser.add_argument('files', nargs='*', help='Metrics JSON files to analyze')
    parser.add_argument('--compare', action='store_true', help='Compare multiple training runs')
    parser.add_argument('--report', action='store_true', help='Generate detailed analysis report')
    parser.add_argument('--latest', action='store_true', help='Use the latest metrics file')
    
    args = parser.parse_args()
    
    # If no arguments provided, start interactive mode
    if not args.files and not args.latest and not any([args.compare, args.report]):
        interactive_mode()
        return
    
    # Handle --latest flag
    if args.latest:
        latest_file = find_latest_metrics_file()
        if not latest_file:
            print("No metrics files found!")
            return
        args.files = [latest_file]
        print(f"Using latest metrics file: {latest_file}")
    
    # Handle different modes
    if not args.files:
        print("No metrics files specified!")
        return
    
    if args.compare:
        if len(args.files) < 2:
            print("Need at least 2 files for comparison!")
            return
        compare_multiple_files(args.files)
    
    elif args.report:
        for filepath in args.files:
            generate_detailed_report(filepath)
    
    else:
        # Default: analyze each file
        for filepath in args.files:
            analyze_single_file(filepath)
            if len(args.files) > 1:
                print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user. Goodbye! 👋")
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)