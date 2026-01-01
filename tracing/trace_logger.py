import json
import os
from datetime import datetime
from typing import Dict, Any, Optional
from uuid import uuid4


class TraceLogger:
    """Simple trace logger that saves events to JSON file and can stream to external apps."""
    
    def __init__(self, run_id: Optional[str] = None, save_to_file: bool = True, output_dir: str = "trace_logs", verbose: bool = False):
        """
        Initialize the trace logger.
        
        Args:
            run_id: Unique identifier for this run. If None, generates a UUID.
            save_to_file: If True, save trace to JSON file (default: True)
            output_dir: Directory to save trace files (default: "trace_logs")
            verbose: If True, print trace events to console (default: False)
        """
        self.run_id = run_id or str(uuid4())
        self.save_to_file = save_to_file
        self.output_dir = output_dir
        self.verbose = verbose
        self.events = []
        self.started_at = datetime.now().isoformat()
        
        # Create output directory if it doesn't exist
        if self.save_to_file:
            os.makedirs(self.output_dir, exist_ok=True)
    
    def log(self, step: str, message: str, data: Optional[Dict[str, Any]] = None):
        """
        Log a trace event.
        
        Args:
            step: Step name (e.g., "DECOMPOSE", "SEARCH", "SYNTHESIZE")
            message: Log message
            data: Optional additional data to include
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "step": step,
            "message": message,
            "data": data or {}
        }
        self.events.append(event)
        
        # Print to console if verbose (later can be replaced with Streamlit streaming)
        if self.verbose:
            print(f"[{step}] {message}")
            if data:
                for key, value in data.items():
                    print(f"  {key}: {value}")
    
    def save(self):
        """Save trace events to JSON file."""
        if not self.save_to_file:
            return
        
        trace_data = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "completed_at": datetime.now().isoformat(),
            "events": self.events
        }
        
        filename = os.path.join(self.output_dir, f"trace_{self.run_id}.json")
        with open(filename, "w") as f:
            json.dump(trace_data, f, indent=2)
        
        if self.verbose:
            print(f"Trace saved to {filename}")
    
    def get_events(self) -> list:
        """Get all trace events."""
        return self.events
    
    def get_trace_data(self) -> Dict[str, Any]:
        """Get complete trace data including metadata."""
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "completed_at": datetime.now().isoformat(),
            "events": self.events
        }

