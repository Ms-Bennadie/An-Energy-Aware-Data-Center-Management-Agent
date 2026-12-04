import numpy as np
from collections import deque

# State: A tuple of loads for each rack, e.g., (20, 80, 50)
# Action: (source_rack_index, dest_rack_index, amount_to_move)
# Goal: All racks < 60% load

def get_neighbors(state, max_load=60.0):
    """Generates possible next states by moving 10% load from a hot rack to a cool one."""
    neighbors = []
    num_racks = len(state)
    
    for i in range(num_racks):
        if state[i] > max_load: # Only move load from racks that are too hot
            for j in range(num_racks):
                if i != j and state[j] + 10 <= 100: # Can't exceed 100% capacity
                    # Create new state
                    new_state = list(state)
                    new_state[i] -= 10
                    new_state[j] += 10
                    action = (i, j, 10)
                    neighbors.append((tuple(new_state), action))
    return neighbors

def bfs(start_state, max_load=60.0):
    """Breadth-First Search to find shortest path to a safe state."""
    queue = deque([(start_state, [])])
    visited = set([start_state])
    nodes_expanded = 0
    
    while queue:
        current_state, path = queue.popleft()
        nodes_expanded += 1
        
        # Check if goal met (all racks below max_load)
        if max(current_state) <= max_load:
            return path, nodes_expanded
            
        for next_state, action in get_neighbors(current_state, max_load):
            if next_state not in visited:
                visited.add(next_state)
                queue.append((next_state, path + [action]))
                
    return None, nodes_expanded

def a_star(start_state, max_load=60.0):
    """A* Search using heuristic: sum of loads over the limit."""
    # Using a simple priority queue (list sorted by f_score for simplicity in this mini-project)
    open_set = [(0, start_state, [])] 
    visited = set([start_state])
    nodes_expanded = 0
    
    def heuristic(state):
        # Admissible heuristic: how much load needs to move
        return sum(max(0, load - max_load) for load in state) / 10.0

    while open_set:
        open_set.sort(key=lambda x: x[0]) # Get lowest f_score
        f_score, current_state, path = open_set.pop(0)
        nodes_expanded += 1
        
        if max(current_state) <= max_load:
            return path, nodes_expanded
            
        for next_state, action in get_neighbors(current_state, max_load):
            if next_state not in visited:
                visited.add(next_state)
                g_score = len(path) + 1
                h_score = heuristic(next_state)
                open_set.append((g_score + h_score, next_state, path + [action]))
                
    return None, nodes_expanded

if __name__ == "__main__":
    # Test with a hot data centre state
    start_state = (80, 30, 50, 70, 20) 
    
    print("--- Week 3 Search ---")
    bfs_path, bfs_nodes = bfs(start_state)
    print(f"BFS found path in {len(bfs_path)} steps. Expanded {bfs_nodes} nodes.")
    
    astar_path, astar_nodes = a_star(start_state)
    print(f"A* found path in {len(astar_path)} steps. Expanded {astar_nodes} nodes.")
    
    if bfs_nodes > astar_nodes:
        print("A* was more efficient (expanded fewer nodes), as expected!")