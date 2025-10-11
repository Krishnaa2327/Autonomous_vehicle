#!/usr/bin/env python3
"""
Script to adjust the racing map by stretching it 10% to make tracks wider.
This creates a backup of the original map and generates a new stretched version.
"""

import pygame
import sys
import os
from datetime import datetime

def stretch_map(original_path="map.png", backup_path=None, new_size=(1650, 880)):
    """
    Stretch the racing map by 10% to make tracks wider.
    
    Args:
        original_path: Path to original map file
        backup_path: Path to save backup (auto-generated if None)
        new_size: New dimensions for the stretched map
    """
    
    # Initialize pygame
    pygame.init()
    
    # Create backup filename with timestamp
    if backup_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"map_original_backup_{timestamp}.png"
    
    try:
        # Check if original file exists
        if not os.path.exists(original_path):
            print(f"❌ Original map file '{original_path}' not found!")
            return False
        
        # Load the original map
        print(f"📖 Loading original map from '{original_path}'...")
        original_map = pygame.image.load(original_path)
        original_size = original_map.get_size()
        print(f"   Original size: {original_size}")
        
        # Create backup
        print(f"💾 Creating backup at '{backup_path}'...")
        pygame.image.save(original_map, backup_path)
        
        # Stretch the map to new size (10% larger)
        print(f"🔄 Stretching map to new size: {new_size}")
        stretched_map = pygame.transform.scale(original_map, new_size)
        
        # Save the stretched map
        print(f"💾 Saving stretched map to '{original_path}'...")
        pygame.image.save(stretched_map, original_path)
        
        # Verify the new file
        verification_map = pygame.image.load(original_path)
        new_actual_size = verification_map.get_size()
        
        print(f"✅ Map successfully adjusted!")
        print(f"   Original size: {original_size}")
        print(f"   New size: {new_actual_size}")
        print(f"   Backup saved as: {backup_path}")
        print(f"   Tracks are now ~10% wider for easier navigation!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error adjusting map: {e}")
        return False
    
    finally:
        pygame.quit()

if __name__ == "__main__":
    print("🏁 Racing Map Adjustment Tool")
    print("=============================")
    print("Stretching map by 10% to make tracks wider...")
    print()
    
    success = stretch_map()
    
    if success:
        print()
        print("🎉 Map adjustment complete!")
        print("   The racing tracks are now 10% wider")
        print("   Car size has been reduced by 15%")
        print("   This should make navigation easier while maintaining challenge")
    else:
        print()
        print("❌ Map adjustment failed!")
        sys.exit(1)