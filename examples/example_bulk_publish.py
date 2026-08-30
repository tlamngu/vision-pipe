#!/usr/bin/env python3
"""
Example: Using Bulk Frame Sink and Active Event Callbacks

This demonstrates how to:
  1. Define a pipeline that produces multiple frames (e.g. left and right).
  2. Pack and publish them together using bulk_frame_sink_rt().
  3. Register callbacks for the individual sub-frames.
  4. Rely on the new background event dispatcher thread to automatically invoke callbacks.
"""

import sys
import time
import signal

try:
    import visionpipe
except ImportError:
    import pyvisionpipe as visionpipe

running = True

def signal_handler(sig, frame):
    global running
    running = False

signal.signal(signal.SIGINT, signal_handler)

def main():
    print("=== Bulk Frame Sink & Active Event Callback Example ===")
    
    vp = visionpipe.VisionPipe()
    vp.set_no_display(True)
    
    if not vp.is_available():
        print("Error: visionpipe executable not found in PATH")
        return 1
        
    # VSP pipeline definition using bulk_frame_sink_rt
    vsp_script = """
    # Create test pattern sources representing left & right cameras
    zeros(480, 640, "8uc3")
    promote_global("left")
    
    zeros(480, 640, "8uc3")
    promote_global("right")
    
    # Pack left and right frames together and publish to a single bulk sink
    bulk_frame_sink_rt(["left", "right"], "bulk_output")
    """
    
    print("Launching pipeline...")
    with vp.run_string(vsp_script, "bulk_demo") as session:
        print(f"Session started: {session.session_id}")
        
        # Register a single callback for the bulk sink to get both frames synchronized
        def on_bulk_frame(frames, seq):
            left = frames["left"]
            right = frames["right"]
            print(f"  [Bulk Callback] seq={seq} | left shape={left.shape} | right shape={right.shape}")
            
        session.on_bulk_frame("bulk_output", on_bulk_frame)
        
        print("\nCallbacks registered. Background thread is automatically receiving and dispatching frames.")
        print("Main thread is sleeping. Press Ctrl+C to exit.\n")
        
        # Note: No session.spin() is required! Active event threads execute in the background.
        while running and session.is_running():
            time.sleep(0.1)
            
    print("\nSession stopped cleanly.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
