"""
PEAS Specification for the Energy-Aware Data Centre Agent
- Performance: Minimize energy usage, keep rack temperatures below 30C, minimize workload migrations.
- Environment: Simulated data centre with 10 racks. Each rack has a temperature, load, and fan speed. 
- Actuators: Fan speed control (0-100%), workload migration between racks.
- Sensors: Rack temperature sensors, CPU load monitors.
"""

import time
from environment import DataCentreEnv

def run_agent_baseline():
    # 1. Initialize the environment
    env = DataCentreEnv(num_racks=10)
    
    # This is our "Crisp Baseline" (Week 4/8 comparison)
    # It's a simple if/else rule.
    
    print("Starting Agent Simulation (Crisp Baseline)...")
    
    for step in range(50): # Run for 50 steps
        # PERCEIVE: Get current state
        current_state = env.state
        temps = current_state[:, 0]
        
        # REASON & ACT: Check the guardrail (Week 2 Requirement)
        # If any rack is above the safe limit (30C), max out the fan.
        for i in range(env.num_racks):
            if temps[i] > env.max_safe_temp:
                print(f"Step {step}: Rack {i} is too hot ({temps[i]:.2f}C)! Maxing fan.")
                env.state[i, 2] = 100.0 # Set fan to 100%
            else:
                # If it's safe, keep fan at a normal speed
                env.state[i, 2] = 50.0 
                
        # Step the simulation forward
        env.step_vectorized()
        
    print("Simulation Complete.")

if __name__ == "__main__":
    run_agent_baseline()