import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def create_fuzzy_system():
    # 1. Define the Antecedents (Inputs) and Consequent (Output)
    temp = ctrl.Antecedent(np.arange(0, 51, 1), 'temp')
    load = ctrl.Antecedent(np.arange(0, 101, 1), 'load')
    fan = ctrl.Consequent(np.arange(0, 101, 1), 'fan')

    # 2. Define Membership Functions (Triangular)
    # Temperature: Cool, Warm, Hot
    temp['cool'] = fuzz.trimf(temp.universe, [0, 0, 25])
    temp['warm'] = fuzz.trimf(temp.universe, [20, 30, 40])
    temp['hot']  = fuzz.trimf(temp.universe, [35, 50, 50])

    # Load: Low, Medium, High
    load['low']  = fuzz.trimf(load.universe, [0, 0, 50])
    load['med']  = fuzz.trimf(load.universe, [30, 50, 70])
    load['high'] = fuzz.trimf(load.universe, [50, 100, 100])

    # Fan Speed: Low, Medium, Max
    fan['low'] = fuzz.trimf(fan.universe, [0, 0, 50])
    fan['med'] = fuzz.trimf(fan.universe, [30, 50, 70])
    fan['max'] = fuzz.trimf(fan.universe, [50, 100, 100])

    # 3. Define Fuzzy Rules
    rule1 = ctrl.Rule(temp['hot'] & load['high'], fan['max'])
    rule2 = ctrl.Rule(temp['hot'] | load['high'], fan['max']) 
    rule3 = ctrl.Rule(temp['warm'] & load['med'], fan['med'])
    rule4 = ctrl.Rule(temp['cool'] & load['low'], fan['low'])
    rule5 = ctrl.Rule(temp['cool'] | load['low'], fan['low']) 

    # 4. Create the Control System
    fan_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
    fan_sim = ctrl.ControlSystemSimulation(fan_ctrl)
    
    return fan_sim

def get_fan_speed(temp_val, load_val):
    """Returns the crisp fan speed value based on fuzzy logic."""
    fan_sim = create_fuzzy_system()
    
    # Input values (clip to prevent out-of-bounds errors)
    fan_sim.input['temp'] = np.clip(temp_val, 0, 50)
    fan_sim.input['load'] = np.clip(load_val, 0, 100)
    
    try:
        fan_sim.compute()
        return fan_sim.output['fan']
    except:
        return 50.0 # Fallback if no rules trigger

if __name__ == "__main__":
    print("--- Week 4 Fuzzy Logic Test ---")
    test_cases = [(20, 20), (35, 80), (28, 50), (45, 90)]
    for t, l in test_cases:
        speed = get_fan_speed(t, l)
        print(f"Temp: {t}C, Load: {l}% -> Fuzzy Fan Speed: {speed:.2f}%")