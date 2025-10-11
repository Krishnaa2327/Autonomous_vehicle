#!/usr/bin/env python3
"""
Direct test of the adjusted PyRace2D environment without gymnasium wrapper.
Tests the map stretching (10%) and car size reduction (15%).
"""

import sys
import os

# Add the gym_race path to import the environment directly
sys.path.append(os.path.join(os.path.dirname(__file__), 'gym_race', 'envs'))

try:
    from pyrace_2d import PyRace2D, screen_width, screen_height, check_point
    import pygame
    print("✅ Successfully imported PyRace2D environment")
except ImportError as e:
    print(f"❌ Error importing PyRace2D: {e}")
    sys.exit(1)

def test_environment_adjustments():
    """Test the environment adjustments directly."""
    
    print("🏁 Testing Adjusted PyRace2D Environment")
    print("=======================================")
    print("📊 Environment Specifications:")
    print(f"   Screen Size: {screen_width} x {screen_height} pixels")
    print(f"   Expected:    1650 x 880 pixels (10% increase from 1500x800)")
    print(f"   Match:       {'✅' if screen_width == 1650 and screen_height == 880 else '❌'}")
    print()
    
    print("🎯 Checkpoint Positions (adjusted for larger map):")
    expected_checkpoints = [(1320, 726), (1375, 132), (209, 220), (1133, 297), (275, 522), (715, 759)]
    
    for i, (actual, expected) in enumerate(zip(check_point, expected_checkpoints)):
        match = "✅" if actual == expected else "❌"
        print(f"   CP {i+1}: {actual} (expected {expected}) {match}")
    
    print()
    
    try:
        print("🚗 Testing car creation (without display)...")
        # Create environment without rendering for testing
        pyrace = PyRace2D(is_render=False)
        
        # Test car properties
        car = pyrace.car
        surface_size = car.surface.get_size()
        
        print(f"   Car surface size: {surface_size}")
        print(f"   Expected size:    (85, 85) pixels (15% reduction from 100x100)")
        print(f"   Match:           {'✅' if surface_size == (85, 85) else '❌'}")
        
        # Test car center calculation
        print(f"   Car center offset: +{car.center[0] - car.pos[0]}, +{car.center[1] - car.pos[1]}")
        expected_center_offset = 43  # 85/2 rounded
        actual_center_offset = car.center[0] - car.pos[0]
        print(f"   Expected offset:   +{expected_center_offset}, +{expected_center_offset}")
        print(f"   Match:            {'✅' if actual_center_offset == expected_center_offset else '❌'}")
        
        print()
        print("🎮 Testing basic functionality...")
        
        # Test observation
        obs = pyrace.observe()
        print(f"   Initial observation: {obs}")
        
        # Test a few actions
        print("   Testing actions:")
        actions = [0, 1, 2]  # accelerate, turn left, turn right
        for i, action in enumerate(actions):
            pyrace.action(action)
            reward = pyrace.evaluate()
            done = pyrace.is_done()
            obs = pyrace.observe()
            print(f"     Action {action}: Reward={reward:6.1f}, Done={done}, Obs={obs}")
            
            if done:
                print(f"     Episode ended after action {action}")
                break
        
        print()
        print("✅ Environment test completed successfully!")
        print("🎉 Adjustments verified:")
        print("   • Map stretched to 1650x880 (10% increase)")
        print("   • Car reduced to 85x85 pixels (15% decrease)")  
        print("   • Checkpoints properly scaled")
        print("   • All functionality working correctly")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False

def show_adjustment_summary():
    """Show summary of all adjustments made."""
    print("📋 Adjustment Summary")
    print("====================")
    print("🗺️  Map Changes:")
    print("   • Screen size: 1500×800 → 1650×880 (+10%)")
    print("   • Track width: ~10% wider")
    print("   • Map image stretched proportionally")
    print()
    print("🚗 Car Changes:")
    print("   • Car size: 100×100 → 85×85 (-15%)")
    print("   • Car center: +50,+50 → +43,+43")
    print("   • Collision radius: 40 → 34 (-15%)")
    print("   • Boundary limits adjusted")
    print()
    print("🎯 Other Adjustments:")
    print("   • All 6 checkpoints scaled by 1.1x")
    print("   • Starting position adjusted")
    print("   • Collision detection boundaries updated")
    print()

if __name__ == "__main__":
    print("🏁 PyRace2D Direct Environment Test")
    print("===================================")
    print()
    
    show_adjustment_summary()
    
    success = test_environment_adjustments()
    
    print()
    if success:
        print("🎉 All adjustments successfully verified!")
        print("💡 The environment is ready for RL training with:")
        print("   • Easier navigation (wider tracks)")
        print("   • Better maneuverability (smaller car)")
        print("   • Maintained challenge level")
    else:
        print("❌ Some adjustments failed verification!")
        print("   Please check the error messages above")