import numpy as np
import time

class DataCentreEnv:
    def __init__(self, num_racks=10):
        self.num_racks = num_racks
        # State: [Temperature, Load, Fan_Speed]
        # Initialize with random temps (20-25C), loads (10-80%), fans (20-50%)
        self.state = np.zeros((num_racks, 3))
        self.state[:, 0] = np.random.uniform(20, 25, num_racks)
        self.state[:, 1] = np.random.uniform(10, 80, num_racks)
        self.state[:, 2] = np.random.uniform(20, 50, num_racks)
        
        self.max_safe_temp = 30.0 # Hard limit

    def step_loop(self):
        """Unvectorized (slow) step for Week 1 requirement"""
        new_state = np.zeros_like(self.state)
        for i in range(self.num_racks):
            temp, load, fan = self.state[i]
            # Heat generation based on load, cooling based on fan
            heat_gain = load * 0.1
            cooling = fan * 0.05
            new_temp = temp + heat_gain - cooling
            
            # Add some noise
            new_state[i] = [new_temp, load, fan]
        self.state = new_state
        return self.state

    def step_vectorized(self):
        """Vectorized (fast) step for Week 1 requirement"""
        # Extract columns
        temps = self.state[:, 0]
        loads = self.state[:, 1]
        fans = self.state[:, 2]
        
        # Vectorized math
        heat_gain = loads * 0.25
        cooling = fans * 0.15
        new_temps = temps + heat_gain - cooling
        
        # Update state
        self.state[:, 0] = new_temps
        return self.state

# --- WEEK 1 TIMING TEST ---
if __name__ == "__main__":
    env = DataCentreEnv(1000) 
    
    start = time.time()
    for _ in range(100): env.step_loop()
    loop_time = time.time() - start
    
    start = time.time()
    for _ in range(100): env.step_vectorized()
    vec_time = time.time() - start
    
    print(f"Loop time: {loop_time:.4f}s | Vector time: {vec_time:.4f}s")
    print(f"Speedup: {loop_time/vec_time:.2f}x")