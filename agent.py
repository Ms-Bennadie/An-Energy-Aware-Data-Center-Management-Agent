"""
PEAS Specification for the Energy-Aware Data Centre Agent
- Performance: Minimize energy usage, keep rack temperatures below 30C, minimize workload migrations.
- Environment: Simulated data centre with 10 racks. Each rack has a temperature, load, and fan speed. 
- Actuators: Fan speed control (0-100%), workload migration between racks.
- Sensors: Rack temperature sensors, CPU load monitors.
"""

import numpy as np
from environment import DataCentreEnv
from fuzzy_control import get_fan_speed
from search import a_star

def run_integrated_agent():
    env = DataCentreEnv(num_racks=5) # 5 racks keeps the search algorithm fast
    print("Starting Integrated Agent Simulation (Search + Fuzzy Logic)...\n")
    
    total_energy = 0
    migrations = 0
    
    for step in range(30): 
        temps = env.state[:, 0]
        loads = env.state[:, 1]
        
        # --- REASON (Week 3: Search) ---
        # If any rack is critically hot (> 35C), use A* to migrate workload
        if max(temps) > 35.0:
            state_tuple = tuple(np.round(loads).astype(int))
            path, nodes = a_star(state_tuple, max_load=60.0)
            
            if path:
                action = path[0]
                src, dest, amount = action
                print(f"Step {step}: [SEARCH] Migrating {amount}% load from Rack {src} to Rack {dest}.")
                env.state[src, 1] -= amount
                env.state[dest, 1] += amount
                migrations += 1
        
        # --- ACT (Week 4: Fuzzy Logic) ---
        for i in range(env.num_racks):
            temp = env.state[i, 0]
            load = env.state[i, 1]
            
            # Use Fuzzy Logic instead of hard if/else!
            fan_speed = get_fan_speed(temp, load)
            env.state[i, 2] = fan_speed
            total_energy += fan_speed # Proxy for energy use
            
        # Step simulation
        env.step_vectorized()
        
    print("\nSimulation Complete.")
    print(f"Total Energy Used: {total_energy:.2f} (Lower is better)")
    print(f"Total Migrations: {migrations}")

# --- BASELINE FOR COMPARISON ---
def run_baseline():
    env = DataCentreEnv(num_racks=5)
    print("\nStarting Baseline Simulation (Crisp Rules)...")
    total_energy = 0
    
    for step in range(30):
        temps = env.state[:, 0]
        for i in range(env.num_racks):
            # Dumb baseline rule
            if temps[i] > 30.0:
                env.state[i, 2] = 100.0
            else:
                env.state[i, 2] = 50.0
            total_energy += env.state[i, 2]
        env.step_vectorized()
        
    print(f"Baseline Energy Used: {total_energy:.2f}")

if __name__ == "__main__":
    # Run the smart agent
    run_integrated_agent()
    
    # Run the dumb agent to compare
    run_baseline()